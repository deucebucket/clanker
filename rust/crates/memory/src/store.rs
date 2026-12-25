use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::Path;

use clanker_dynamics::Params;
use clanker_vadugwi::{Raw, Vadugwi};

use crate::log::{Log, OpenError};
use crate::recall::{recall, Cue, Recalled};
use crate::tagger::{tag, Kinds, Parsed, Part};
use crate::voice::{closing, sentences, Voice};
use crate::web::Web;
use crate::{Episode, Origin};

/// Bonus, in log-likelihood, for a word of the cue's own context.
const CONTEXT_PULL: f64 = 2.0;
/// Bonus for a word that has come to feel like the wanted reply.
const FEELING_PULL: f64 = 2.0;
/// Words the web ties to each cue word that may be drawn on.
const COMPOSE_FANOUT: usize = 12;
/// Intent is not a feeling a word carries.
const FEELING: Raw = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0];

/// Ties looked at before choosing the ones whose feeling fits.
const LINK_POOL: usize = 48;

/// A tie from one word to another. The tie has a feeling of its own: how
/// things read when the two words were together, which can differ from how
/// either word reads in other company.
#[derive(Clone, Copy, Debug)]
pub struct Link<'a> {
    /// The word at the other end.
    pub word: &'a str,
    /// How much more often the two meet than chance would have it.
    pub strength: f64,
    /// How things read, on average, when the two were together.
    pub feeling: Vadugwi,
    /// How many memories carry both.
    pub shared: usize,
}

/// A word that has tipped into something understood, and the section of
/// memory behind it.
#[derive(Clone, Copy, Debug)]
pub struct Concept<'a> {
    /// The word.
    pub word: &'a str,
    /// How many memories carry it.
    pub weight: usize,
}

/// Position of an episode in the store, in the order remembered.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct EpisodeId(pub u64);

/// A durable store of episodes with associative recall.
pub struct MemoryStore {
    log: Log,
    episodes: Vec<Episode>,
    web: Web,
    voice: Voice,
    by_person: BTreeMap<String, Vec<u64>>,
    /// For each episode, the next one from the same conversation or book.
    next_in_thread: Vec<Option<u32>>,
    thread_tail: HashMap<Origin, u32>,
    kinds: Kinds,
    dropped_bytes: u64,
}

impl MemoryStore {
    /// Open the store at `path`, creating it if absent. An incomplete final
    /// record left by a crash is dropped; any other damage is an error.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, OpenError> {
        let opened = Log::open(path.as_ref())?;
        let mut store = Self {
            log: opened.log,
            episodes: Vec::with_capacity(opened.episodes.len()),
            web: Web::default(),
            voice: Voice::default(),
            by_person: BTreeMap::new(),
            next_in_thread: Vec::new(),
            thread_tail: HashMap::new(),
            kinds: Kinds::default(),
            dropped_bytes: opened.dropped_bytes,
        };
        for episode in opened.episodes {
            store.index(episode);
        }
        Ok(store)
    }

    /// Bytes of an incomplete final record dropped when this store opened.
    pub fn dropped_bytes(&self) -> u64 {
        self.dropped_bytes
    }

    /// Number of episodes held.
    pub fn len(&self) -> usize {
        self.episodes.len()
    }

    /// Whether the store holds nothing.
    pub fn is_empty(&self) -> bool {
        self.episodes.is_empty()
    }

    /// The episode with this id.
    pub fn get(&self, id: EpisodeId) -> Option<&Episode> {
        self.episodes.get(usize::try_from(id.0).ok()?)
    }

    fn index(&mut self, episode: Episode) {
        let n = self.episodes.len() as u32;
        self.web.add_episode(&episode.text, episode.after);
        for sentence in episode.text.split(['.', '!', '?', ';']) {
            let parsed = tag(sentence, &self.kinds);
            self.kinds.learn(&parsed);
        }
        self.next_in_thread.push(None);
        if let Origin::Told(who) = &episode.origin {
            self.by_person
                .entry(who.clone())
                .or_default()
                .push(u64::from(n));
        }
        // A conversation or a book has an order; things lived are separate.
        let mut answering = None;
        if episode.origin != Origin::Lived {
            if let Some(previous) = self.thread_tail.insert(episode.origin.clone(), n) {
                self.next_in_thread[previous as usize] = Some(n);
                answering = closing(&self.episodes[previous as usize].text);
            }
        }
        self.voice.add(&episode.text, episode.felt, answering);
        self.episodes.push(episode);
    }

    /// What a word brings to mind, best first. With a `mood`, a tie counts
    /// for more the closer its own feeling is to that mood: the same word
    /// leads to different places when said in different spirits.
    pub fn links(&self, word: &str, mood: Option<Vadugwi>, limit: usize) -> Vec<Link<'_>> {
        let Some(id) = self.web.id(&word.to_lowercase()) else {
            return Vec::new();
        };
        let mut out: Vec<(f64, Link<'_>)> = self
            .web
            .associates(id, LINK_POOL.max(limit))
            .into_iter()
            .map(|(other, strength)| {
                let (feeling, shared) = self.link_feeling(id, other);
                let fit = mood.map_or(1.0, |m| {
                    (-feeling.distance_sq(m, &FEELING).sqrt() / 64.0).exp()
                });
                (
                    strength * fit,
                    Link {
                        word: self.web.word(other),
                        strength,
                        feeling,
                        shared,
                    },
                )
            })
            .collect();
        out.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.word.cmp(b.1.word)));
        out.into_iter().take(limit).map(|(_, link)| link).collect()
    }

    fn link_feeling(&self, a: u32, b: u32) -> (Vadugwi, usize) {
        let shared = self.web.shared(a, b);
        let mut sum = [0.0; 7];
        for &n in &shared {
            for (total, x) in sum.iter_mut().zip(self.episodes[n as usize].felt.to_raw()) {
                *total += x;
            }
        }
        let mean = sum.map(|x| x / shared.len().max(1) as f64);
        (Vadugwi::from_raw(&mean), shared.len())
    }

    /// Sort a sentence into its parts, using everything counted so far.
    pub fn parse(&self, text: &str) -> Parsed {
        tag(text, &self.kinds)
    }

    /// What a word could be, from the clear spots it has been met in.
    pub fn could_be(&self, word: &str) -> Vec<(Part, u32)> {
        self.kinds.could_be(&word.to_lowercase())
    }

    /// Whether a word has been met from enough sides to count as understood.
    pub fn understands(&self, word: &str) -> bool {
        self.web.id(word).is_some_and(|id| self.web.understood(id))
    }

    /// Every word the mind has come to understand, heaviest first.
    pub fn concepts(&self) -> Vec<Concept<'_>> {
        self.web
            .concepts()
            .into_iter()
            .map(|(id, weight)| Concept {
                word: self.web.word(id),
                weight,
            })
            .collect()
    }

    /// Store one episode. It is on the device when this returns.
    pub fn remember(&mut self, episode: Episode) -> io::Result<EpisodeId> {
        Ok(self.remember_all(vec![episode])?.0)
    }

    /// Store several episodes with one flush. Returns the first id and the
    /// count.
    pub fn remember_all(&mut self, episodes: Vec<Episode>) -> io::Result<(EpisodeId, usize)> {
        self.log.append(&episodes)?;
        let first = EpisodeId(self.episodes.len() as u64);
        let count = episodes.len();
        for episode in episodes {
            self.index(episode);
        }
        Ok((first, count))
    }

    /// The words most strongly tied to `word` by shared episodes, strongest
    /// first.
    pub fn associates(&self, word: &str, limit: usize) -> Vec<(String, f64)> {
        let Some(id) = self.web.id(&word.to_lowercase()) else {
            return Vec::new();
        };
        self.web
            .associates(id, limit)
            .into_iter()
            .map(|(w, strength)| (self.web.word(w).to_owned(), strength))
            .collect()
    }

    /// How episodes containing `word` have tended to end, with the number of
    /// episodes behind that. This is what the word has come to mean here,
    /// learned from experience.
    pub fn feeling_of(&self, word: &str) -> Option<(Vadugwi, usize)> {
        self.web
            .id(&word.to_lowercase())
            .map(|id| self.web.feeling(id))
    }

    /// Whether each write waits for the device (the default). Turn it off
    /// for bulk loading and call [`MemoryStore::flush`] at the end.
    pub fn flush_each_write(&mut self, on: bool) {
        self.log.flush_each = on;
    }

    /// Push everything written so far to the device.
    pub fn flush(&mut self) -> io::Result<()> {
        self.log.flush()
    }

    /// The episodes a cue brings to mind, best first.
    pub fn recall(&self, cue: &Cue<'_>, limit: usize, params: &Params) -> Vec<Recalled> {
        recall(
            &self.web,
            &self.episodes,
            cue,
            limit,
            params,
            None,
            &self.next_in_thread,
        )
    }

    /// The episodes a cue brings to mind that may be told to `listener`.
    ///
    /// Every memory, whoever shared it, shapes the word web the cue travels
    /// through, so context learned from one person helps with another. But
    /// what someone told the mind is only ever told back to them; lived and
    /// read memories are open to all.
    pub fn recall_for(
        &self,
        listener: &str,
        cue: &Cue<'_>,
        limit: usize,
        params: &Params,
    ) -> Vec<Recalled> {
        recall(
            &self.web,
            &self.episodes,
            cue,
            limit,
            params,
            Some(listener),
            &self.next_in_thread,
        )
    }

    /// New sentences for `listener`, put together from the word orders the
    /// mind has met, best first.
    ///
    /// Words are pulled into the sentence by two things: belonging to the
    /// context of `cue` (its words and what the web ties to them), and
    /// having come to feel, in the mind's experience, like `wanted`, the
    /// coordinate the reply should read as. What comes back are candidates:
    /// the caller reads them and keeps the one that lands best.
    ///
    /// The sentences are built from the word order of everything the mind
    /// has heard and read, mixed. A candidate is never a stored memory word
    /// for word.
    pub fn compose(
        &self,
        _listener: &str,
        cue: &Cue<'_>,
        wanted: Vadugwi,
        limit: usize,
    ) -> Vec<String> {
        let mut pull: HashMap<String, f64> = HashMap::new();
        for id in self.web.known_words(cue.text) {
            pull.insert(self.web.word(id).to_owned(), CONTEXT_PULL);
            if !self.web.understood(id) {
                continue;
            }
            let ties = self.web.associates(id, COMPOSE_FANOUT);
            let strongest = ties.first().map_or(1.0, |t| t.1);
            for (tied, strength) in ties {
                let entry = pull.entry(self.web.word(tied).to_owned()).or_default();
                let (felt, _) = self.link_feeling(id, tied);
                let fit = (-felt.distance_sq(wanted, &FEELING).sqrt() / 64.0).exp();
                *entry = entry.max(CONTEXT_PULL * 0.75 * (0.5 + 0.5 * fit) * strength / strongest);
            }
        }
        for (word, context) in pull.iter_mut() {
            let id = self.web.id(word).expect("pulled words come from the web");
            let (feeling, seen) = self.web.feeling(id);
            if seen >= 2 {
                let apart = feeling.distance_sq(wanted, &FEELING).sqrt();
                *context += FEELING_PULL * (-apart / 64.0).exp();
            }
        }
        self.voice
            .compose(&pull, wanted, closing(cue.text).unwrap_or(0), limit * 4)
            .into_iter()
            .filter(|text| self.is_new(text))
            .take(limit)
            .collect()
    }

    /// A composed sentence must be new: not any stored memory word for word.
    fn is_new(&self, text: &str) -> bool {
        let words: Vec<String> = sentences(text).flatten().collect();
        let Some(first) = self.web.known_words(text).into_iter().next() else {
            return true;
        };
        !self.web.episodes_with(first).iter().any(|&n| {
            sentences(&self.episodes[n as usize].text)
                .flatten()
                .eq(words.iter().cloned())
        })
    }

    /// Everything `who` has told the mind, oldest first.
    pub fn told_by(&self, who: &str) -> Vec<EpisodeId> {
        self.by_person
            .get(who)
            .map_or_else(Vec::new, |ids| ids.iter().map(|&n| EpisodeId(n)).collect())
    }

    /// What `who` tends to talk about: the words that turn up in their
    /// memories more than chance would put there, strongest first. A person
    /// is a node in the web like any word, tied to the words they have used.
    pub fn about(&self, who: &str, limit: usize) -> Vec<(String, f64)> {
        let Some(theirs) = self.by_person.get(who) else {
            return Vec::new();
        };
        let mut uses: BTreeMap<u32, u32> = BTreeMap::new();
        for &n in theirs {
            for &w in self.web.words_of(n as u32) {
                *uses.entry(w).or_default() += 1;
            }
        }
        let mut out: Vec<(u32, f64)> = uses
            .into_iter()
            .map(|(w, n)| (w, self.tie(theirs.len(), w, n)))
            .filter(|&(_, strength)| strength > 0.0)
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out.truncate(limit);
        out.into_iter()
            .map(|(w, strength)| (self.web.word(w).to_owned(), strength))
            .collect()
    }

    /// What `who` has said that mentions `word`, oldest first.
    pub fn told_by_about(&self, who: &str, word: &str) -> Vec<EpisodeId> {
        let (Some(theirs), Some(id)) = (self.by_person.get(who), self.web.id(&word.to_lowercase()))
        else {
            return Vec::new();
        };
        let with_word = self.web.episodes_with(id);
        theirs
            .iter()
            .filter(|&&n| with_word.binary_search(&(n as u32)).is_ok())
            .map(|&n| EpisodeId(n))
            .collect()
    }

    /// Who this sounds like. With no face to go by, a person is known by
    /// what they talk about: each known person is scored by how strongly
    /// the words of `text` are tied to them, and those with any tie are
    /// returned, likeliest first. Two people with the same name are simply
    /// two ids here; their memories tell them apart.
    pub fn recognise(&self, text: &str, limit: usize) -> Vec<(String, f64)> {
        let mut scores: BTreeMap<&str, f64> = BTreeMap::new();
        for w in self.web.known_words(text) {
            let mut shared: BTreeMap<&str, u32> = BTreeMap::new();
            for &n in self.web.episodes_with(w) {
                if let Origin::Told(who) = &self.episodes[n as usize].origin {
                    *shared.entry(who).or_default() += 1;
                }
            }
            for (who, n) in shared {
                let tie = self.tie(self.by_person[who].len(), w, n);
                if tie > 0.0 {
                    *scores.entry(who).or_default() += tie * self.web.information(w);
                }
            }
        }
        let mut out: Vec<(String, f64)> = scores
            .into_iter()
            .map(|(who, score)| (who.to_owned(), score))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out.truncate(limit);
        out
    }

    /// Tie between a person with `theirs` episodes and a word they used in
    /// `shared` of them: the same chance-corrected measure that ties two
    /// words.
    fn tie(&self, theirs: usize, word: u32, shared: u32) -> f64 {
        let pair = (theirs * self.web.episodes_with(word).len()) as f64;
        (f64::from(shared) - pair / self.web.episodes() as f64) / pair.sqrt()
    }

    /// Everyone who has told the mind something.
    pub fn people(&self) -> impl Iterator<Item = &str> {
        self.by_person.keys().map(String::as_str)
    }
}
