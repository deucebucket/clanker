use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::path::{Path, PathBuf};

use clanker_dynamics::{express, receive, solve, ContagionEstimator, Params, Reach};
use clanker_memory::{Cue, Episode, EpisodeId, MemoryStore, OpenError, Origin, Recalled};
use clanker_vadugwi::{Raw, Vadugwi};

use crate::saved::{self, Person, Saved};
use crate::{Disposition, Reader};

/// How much squared drive the default contagion shares are worth before
/// observed turns outweigh them.
const PRIOR_WEIGHT: f64 = 20_000.0;
/// Share of the way back to its baseline the mind's mood drifts before each
/// thing it hears: without it a temperament would only be a rate, not a place.
const REST: f64 = 0.2;
/// How many of the latest tellings are not repeated.
const NO_REPEAT: usize = 4;
/// How many passages later a passage's ending is taken from, when reading.
const ARC: usize = 3;

/// Candidates composed and read before one is chosen.
const DRAFTS: usize = 12;
/// Intent is left out when asking how close a listener is to baseline.
const FEELING: Raw = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0];

/// A sentence the mind put together itself.
#[derive(Clone, Debug, PartialEq)]
pub struct Composed {
    /// The sentence.
    pub text: String,
    /// How it reads.
    pub reading: Vadugwi,
    /// Where the listener is predicted to land on hearing it.
    pub predicted: Vadugwi,
    /// Fraction of the listener's distance to baseline it is predicted to
    /// close.
    pub progress: f64,
}

/// What the mind made of one thing said to it.
#[derive(Clone, Debug, PartialEq)]
pub struct Reply {
    /// What it says back: a memory, word for word. `None` when nothing it
    /// remembers both fits the context and would help.
    pub text: Option<String>,
    /// The memory behind `text`, with the reasons it was chosen.
    pub recalled: Option<Recalled>,
    /// Where that memory came from.
    pub origin: Option<Origin>,
    /// A new sentence built from the words it knows, steered toward the
    /// reading that would best move the speaker to baseline and chosen from
    /// several drafts by where each is predicted to land them. `None` when
    /// no draft would help.
    pub composed: Option<Composed>,
    /// Every draft that was composed and read, in the order composed.
    pub drafts: Vec<Composed>,
    /// The reading the ideal reply would have. `None` when drafting is off.
    pub wanted: Option<Vadugwi>,
    /// The reading of what was said.
    pub heard: Vadugwi,
    /// The speaker's tracked state after saying it.
    pub speaker: Vadugwi,
    /// The mind's own state after hearing it.
    pub own: Vadugwi,
}

struct Unsettled {
    /// What they said, waiting to learn how it turned out.
    text: String,
    /// How it read.
    felt: Vadugwi,
    /// Their state before they said it.
    before: Vadugwi,
    /// What the mind told them in answer, if anything.
    told: Option<Vadugwi>,
}

/// A mind with a memory, a temperament and a growing sense of how its words
/// land.
pub struct Mind<R: Reader> {
    reader: R,
    store: MemoryStore,
    state_path: PathBuf,
    durable: bool,
    disposition: Disposition,
    /// How the mind's own state moves: the default physics under its outlook.
    own_params: Params,
    /// How listeners move: the default physics with learned contagion.
    listener_params: Params,
    estimator: ContagionEstimator,
    own: Vadugwi,
    people: BTreeMap<String, Person>,
    unsettled: BTreeMap<String, Unsettled>,
    recent: VecDeque<EpisodeId>,
    composing: bool,
}

impl<R: Reader> Mind<R> {
    /// Open the mind whose memories live at `store_path`, creating it if
    /// absent. Its mood, the people it knows and what it has learned are
    /// kept beside the store in a file with the extension `mind`.
    ///
    /// With `durable` every turn reaches the device before `hear` returns.
    /// Without it, call [`Mind::close`] to be sure of that.
    pub fn open(
        store_path: impl AsRef<Path>,
        reader: R,
        disposition: Disposition,
        durable: bool,
    ) -> Result<Self, OpenError> {
        let mut store = MemoryStore::open(store_path.as_ref())?;
        store.flush_each_write(durable);
        let state_path = store_path.as_ref().with_extension("mind");
        let saved = saved::load(&state_path)?.unwrap_or(Saved {
            own: disposition.baseline,
            estimator: ContagionEstimator::new(),
            people: BTreeMap::new(),
        });
        let mut mind = Self {
            reader,
            store,
            state_path,
            durable,
            disposition,
            own_params: Params::default().with_outlook(disposition.outlook),
            listener_params: Params::default(),
            estimator: saved.estimator,
            own: saved.own,
            people: saved.people,
            unsettled: BTreeMap::new(),
            recent: VecDeque::new(),
            composing: true,
        };
        mind.relearn();
        Ok(mind)
    }

    /// Whether it drafts sentences of its own as well as recalling memories
    /// (on by default). Drafting reads every draft, so it is the slow part
    /// of a turn.
    pub fn compose_replies(&mut self, on: bool) {
        self.composing = on;
    }

    /// Its temperament.
    pub fn disposition(&self) -> Disposition {
        self.disposition
    }

    /// The memories.
    pub fn memory(&self) -> &MemoryStore {
        &self.store
    }

    /// The mind's own current state.
    pub fn own(&self) -> Vadugwi {
        self.own
    }

    /// The tracked state of someone it has heard from.
    pub fn state_of(&self, who: &str) -> Option<Vadugwi> {
        self.people.get(who).map(|p| p.state)
    }

    /// Per axis, how much of what the mind says carries over to a listener,
    /// as learned so far.
    pub fn learned_contagion(&self) -> Raw {
        self.listener_params.contagion
    }

    /// How many answered turns the learning rests on.
    pub fn turns_learned_from(&self) -> u64 {
        self.estimator.turns()
    }

    /// `who` said `text`.
    ///
    /// The mind reads it, updates its picture of the speaker and its own
    /// mood, settles what it now knows about their previous remark (how it
    /// turned out, and how the mind's answer landed), and answers.
    pub fn hear(&mut self, who: &str, text: &str) -> io::Result<Reply> {
        let heard = self.reader.read(text)?;
        let known = self.people.get(who).copied();
        let before = known.map_or(Vadugwi::NEUTRAL, |p| p.state);
        let speaker = express(before, heard, &self.listener_params);

        if let Some(last) = self.unsettled.remove(who) {
            if let (Some(told), Some(prior)) = (last.told, known) {
                // Raw readings on both sides: the smoothed state lags, and a
                // lagging observation would teach the mind that its words
                // barely matter.
                self.estimator
                    .observe(prior.last_heard, told, heard, &Params::default());
                self.relearn();
            }
            self.store.remember(Episode {
                text: last.text,
                felt: last.felt,
                before: last.before,
                after: speaker,
                origin: Origin::Told(who.to_owned()),
            })?;
        }

        self.own = receive(self.rested(), heard, &self.own_params);
        self.people.insert(
            who.to_owned(),
            Person {
                state: speaker,
                last_heard: heard,
            },
        );

        let target = self.disposition.baseline;
        let cue = Cue {
            text,
            state: speaker,
            target,
        };
        let recalled = self
            .store
            .recall_for(who, &cue, NO_REPEAT + 8, &self.listener_params)
            .into_iter()
            .find(|r| r.progress > 0.0 && !self.recent.contains(&r.id));

        // The exact solve is the costly step of a turn, so it runs only when
        // a reply is going to be drafted toward it.
        let wanted = self.composing.then(|| {
            solve(
                speaker,
                target,
                &FEELING,
                &Reach::ENGINE,
                &self.listener_params,
            )
            .message
        });
        let apart = speaker.distance_sq(target, &FEELING).sqrt();
        let mut drafts = Vec::new();
        let candidates = match wanted {
            Some(wanted) => self.store.compose(who, &cue, wanted, DRAFTS),
            None => Vec::new(),
        };
        for text in candidates {
            let reading = self.reader.read(&text)?;
            let predicted = receive(speaker, reading, &self.listener_params);
            let progress = if apart > 0.0 {
                1.0 - predicted.distance_sq(target, &FEELING).sqrt() / apart
            } else {
                0.0
            };
            drafts.push(Composed {
                text,
                reading,
                predicted,
                progress,
            });
        }
        let composed = drafts
            .iter()
            .filter(|d| d.progress > 0.0)
            .max_by(|a, b| a.progress.total_cmp(&b.progress))
            .cloned();

        let chosen = recalled
            .as_ref()
            .and_then(|r| self.store.get(r.id))
            .cloned();
        if let Some(r) = &recalled {
            self.recent.push_back(r.id);
            if self.recent.len() > NO_REPEAT {
                self.recent.pop_front();
            }
        }
        self.unsettled.insert(
            who.to_owned(),
            Unsettled {
                text: text.to_owned(),
                felt: heard,
                before,
                told: chosen.as_ref().map(Episode::telling),
            },
        );
        self.save()?;

        Ok(Reply {
            text: chosen.as_ref().map(|e| e.text.clone()),
            origin: chosen.map(|e| e.origin),
            recalled,
            composed,
            drafts,
            wanted,
            heard,
            speaker,
            own: self.own,
        })
    }

    /// Read a book. Each whole sentence becomes a memory marked as read, fiction
    /// or not, whose beginning is the mood of the story so far and whose
    /// ending is the mood a few passages on. Returns the number kept.
    ///
    /// Reading moves the mind's own mood only as a listener to the story;
    /// nothing in it is stored as having happened.
    pub fn read_book(&mut self, title: &str, fiction: bool, text: &str) -> io::Result<usize> {
        let passages = clanker_memory::passages(text);
        let mut moods = Vec::with_capacity(passages.len() + 1);
        moods.push(Vadugwi::NEUTRAL);
        let mut readings = Vec::with_capacity(passages.len());
        for passage in &passages {
            let read = self.reader.read(passage)?;
            readings.push(read);
            moods.push(express(*moods.last().unwrap(), read, &Params::default()));
            self.own = receive(self.rested(), read, &self.own_params);
        }
        let origin = |title: &str| {
            if fiction {
                Origin::ReadAsFiction(title.to_owned())
            } else {
                Origin::ReadAsFact(title.to_owned())
            }
        };
        let episodes: Vec<Episode> = passages
            .iter()
            .enumerate()
            .map(|(n, passage)| Episode {
                text: passage.clone(),
                felt: readings[n],
                before: moods[n],
                after: moods[(n + 1 + ARC).min(passages.len())],
                origin: origin(title),
            })
            .collect();
        let (_, kept) = self.store.remember_all(episodes)?;
        self.save()?;
        Ok(kept)
    }

    /// Settle every open remark as it stands and flush everything.
    pub fn close(mut self) -> io::Result<()> {
        for (who, last) in std::mem::take(&mut self.unsettled) {
            let after = self.people.get(&who).map_or(last.before, |p| p.state);
            self.store.remember(Episode {
                text: last.text,
                felt: last.felt,
                before: last.before,
                after,
                origin: Origin::Told(who),
            })?;
        }
        self.store.flush()?;
        self.durable = true;
        self.save()
    }

    fn rested(&self) -> Vadugwi {
        let (own, home) = (self.own.to_raw(), self.disposition.baseline.to_raw());
        Vadugwi::from_raw(&std::array::from_fn(|k| own[k] + REST * (home[k] - own[k])))
    }

    fn relearn(&mut self) {
        self.listener_params.contagion = self
            .estimator
            .estimate(&Params::default().contagion, PRIOR_WEIGHT);
    }

    fn save(&self) -> io::Result<()> {
        let saved = Saved {
            own: self.own,
            estimator: self.estimator.clone(),
            people: self.people.clone(),
        };
        saved::save(&self.state_path, &saved, self.durable)
    }
}
