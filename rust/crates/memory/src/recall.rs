use std::collections::{BTreeMap, HashMap};

use clanker_dynamics::{receive, Params};
use clanker_vadugwi::{Raw, Vadugwi};

use crate::store::EpisodeId;
use crate::web::{Web, WordId};
use crate::{Episode, Origin};

/// How many associated words one cue word may wake.
const FANOUT: usize = 16;
/// Activation an associated word receives per unit of association.
const SPREAD: f64 = 0.5;
/// Share of a remark's context passed to the remark that followed it.
const FOLLOW: f64 = 0.6;
/// Feeling distance at which resonance has fallen to 1/e.
const RESONANCE_SCALE: f64 = 64.0;
/// Intent is what a speaker does, not how they feel; it is left out of
/// feeling distances.
const FEELING: Raw = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0];
/// A story is a lesson at best, so fiction yields to anything real that
/// fits equally well.
const FICTION_WEIGHT: f64 = 0.75;

/// What prompts a recall.
#[derive(Clone, Copy, Debug)]
pub struct Cue<'a> {
    /// The words in the air: usually what the listener just said.
    pub text: &'a str,
    /// How the listener feels now.
    pub state: Vadugwi,
    /// Where they should end up; their baseline.
    pub target: Vadugwi,
}

/// One episode that came to mind, with the reasons.
#[derive(Clone, Debug, PartialEq)]
pub struct Recalled {
    /// Which episode.
    pub id: EpisodeId,
    /// `context * (resonance + (progress + 1) / 2) / 2`, times 0.75 for
    /// fiction.
    pub score: f64,
    /// How strongly the cue's word web lit this episode, relative to the
    /// information in the cue itself.
    pub context: f64,
    /// How close the episode's beginning is to the listener's state, 0..=1.
    pub resonance: f64,
    /// Fraction of the listener's distance from target that telling this
    /// episode is predicted to close, -1..=1.
    pub progress: f64,
    /// The listener's predicted state after hearing it.
    pub predicted: Vadugwi,
    /// The activated words that brought it up, strongest first.
    pub via: Vec<String>,
}

pub(crate) fn recall(
    web: &Web,
    episodes: &[Episode],
    cue: &Cue<'_>,
    limit: usize,
    params: &Params,
    listener: Option<&str>,
    next_in_thread: &[Option<u32>],
) -> Vec<Recalled> {
    let cue_words = web.known_words(cue.text);
    if cue_words.is_empty() {
        return Vec::new();
    }

    // A BTreeMap keeps every floating-point sum below in one fixed order.
    let mut activation: BTreeMap<WordId, f64> = BTreeMap::new();
    for &w in &cue_words {
        for (other, strength) in web.associates(w, FANOUT) {
            *activation.entry(other).or_default() += SPREAD * strength;
        }
    }
    for level in activation.values_mut() {
        *level = level.min(1.0);
    }
    for &w in &cue_words {
        activation.insert(w, 1.0);
    }

    let cue_information: f64 = cue_words.iter().map(|&w| web.information(w)).sum();
    let mut lit: HashMap<u32, f64> = HashMap::new();
    for (&w, &level) in &activation {
        let weight = level * web.information(w);
        for &episode in web.episodes_with(w) {
            *lit.entry(episode).or_default() += weight;
        }
    }

    // What came next is part of the memory. Each lit remark passes a share
    // of its context to the one that followed it in the same conversation
    // or book, so "it split and I thought it was ruined" brings up "I glued
    // it and it came out better" even though they share no words.
    let carried: Vec<(u32, f64)> = lit
        .iter()
        .filter_map(|(&index, &sum)| next_in_thread[index as usize].map(|n| (n, FOLLOW * sum)))
        .collect();
    for (index, sum) in carried {
        *lit.entry(index).or_default() += sum;
    }

    let gap_now = cue.state.distance_sq(cue.target, &FEELING).sqrt();
    // Everyone's memories shaped the web above. What may be told back is
    // narrower: a confidence stays with the person who shared it.
    let tellable = |index: u32| match (&episodes[index as usize].origin, listener) {
        (Origin::Told(who), Some(listener)) => who == listener,
        _ => true,
    };
    let mut out: Vec<Recalled> = lit
        .into_iter()
        .filter(|&(index, _)| tellable(index))
        .map(|(index, sum)| {
            let episode = &episodes[index as usize];
            let context = sum / cue_information;
            let resonance =
                (-episode.before.distance_sq(cue.state, &FEELING).sqrt() / RESONANCE_SCALE).exp();
            let predicted = receive(cue.state, episode.telling(), params);
            let gap_then = predicted.distance_sq(cue.target, &FEELING).sqrt();
            let progress = ((gap_now - gap_then) / gap_now.max(1.0)).clamp(-1.0, 1.0);
            let mut via: Vec<(WordId, f64)> = web
                .words_of(index)
                .iter()
                .filter_map(|w| activation.get(w).map(|a| (*w, a * web.information(*w))))
                .collect();
            via.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            Recalled {
                id: EpisodeId(u64::from(index)),
                score: context * (resonance + (progress + 1.0) / 2.0) / 2.0
                    * if episode.origin.is_fiction() {
                        FICTION_WEIGHT
                    } else {
                        1.0
                    },
                context,
                resonance,
                progress,
                predicted,
                via: via
                    .into_iter()
                    .take(3)
                    .map(|(w, _)| web.word(w).to_owned())
                    .collect(),
            }
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    out.truncate(limit);
    out
}
