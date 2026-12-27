use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::path::{Path, PathBuf};

use clanker_dynamics::{express, receive, solve, ContagionEstimator, Params, Reach};
use clanker_memory::{Cue, Fluency, Marked, MemoryStore, OpenError, Recalled};
use clanker_vadugwi::{Raw, Reading, Vadugwi};

use crate::saved::{self, Person, Saved};
use crate::{read_all, Disposition, Reader};

/// How much squared drive the default contagion shares are worth before
/// observed turns outweigh them.
const PRIOR_WEIGHT: f64 = 20_000.0;
/// Share of the way back to its baseline the mind's mood drifts before each
/// thing it hears: without it a temperament would only be a rate, not a place.
const REST: f64 = 0.2;
/// How many of its latest replies are not repeated.
const NO_REPEAT: usize = 4;
/// Replies put together and read before one is chosen.
const DRAFTS: usize = 24;
// What drafts are chosen by was fitted on 1,171 blind comparisons with an
// older voice, and then between good replies to everyday remarks and good
// replies to feelings, on sets that no final test uses.

/// How much it counts that the whole of a draft answers what was said.
const ANSWERS: f64 = 0.64;
/// How much it counts that a draft holds together at its weakest join. It
/// tells the mind's own sentences from recited ones, and not good from bad.
const HOLDS: f64 = 0.13;
/// How much it counts how replies with a draft's words and joins went over,
/// whatever they answered. More of this and it hides behind what does after
/// anything: "Really?", "Why do you think that?"
const TAUGHT: f64 = 0.2;
/// How much it counts how its words went over after the words of the remark.
const CALLED: f64 = 1.0;
/// How much it counts that a draft is worn.
const WORN: f64 = -0.2;
/// How much it counts that the words of a draft suit the feeling of the
/// remark, by the feelings they have answered before.
const ATTUNED: f64 = 1.5;
/// How much it counts that a draft says more, by the logarithm of its words.
/// Most of what is weighed is an average, so without this a mind that has
/// been corrected learns to say next to nothing.
const SAYS: f64 = 0.44;
/// How much each sentence after the first counts: one good thought is
/// oftener spoiled than helped by another.
const MORE: f64 = -0.1;
/// How much the first round over a tutor's lessons changes. Each later round
/// changes less.
const LESSON: f64 = 0.5;
/// How much of that goes to how long the replies were.
const LENGTH: f64 = 0.2;
/// How much it still counts, among finished drafts, how likely a draft was to
/// be put together.
const FIT: f64 = 0.13;
/// How much it counts that a draft leaves someone who is off level nearer the
/// aim, per hundred points nearer. In 143,857 three-turn runs of real
/// conversation people were better after a warmer reply. On 2,000 remarks the
/// words with both of these pick the real reply out of ten 51% of the time,
/// against 52% by words alone: the price of steering.
const STEER: f64 = 0.32;
/// How far off level, in points, counts as needing all the help there is.
const NEED: f64 = 100.0;
/// Words brought to mind for a reply.
const IN_MIND: usize = 12;
/// Intent is left out when asking how close a listener is to baseline.
const FEELING: Raw = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0];

/// A reply the mind put together, and what it expects of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Composed {
    /// The reply.
    pub text: String,
    /// How it reads.
    pub reading: Vadugwi,
    /// Where the listener is predicted to land on hearing it.
    pub predicted: Vadugwi,
    /// Fraction of the listener's distance to baseline it is predicted to
    /// close.
    pub progress: f64,
    /// How much nearer the aim it leaves the listener, in hundreds of
    /// points, if it carries over halfway. Someone at level needs no moving,
    /// so this counts in proportion to how far off level they are.
    pub steers: f64,
    /// How well its words follow one another and answer what was said.
    pub fit: f64,
    /// How well its feeling suits the feeling of what was said, going by how
    /// people answer each other.
    pub suits: f64,
    /// How well the whole of it answers what was said, by its words.
    pub answers: f64,
    /// How well it holds together, by the least likely join in it.
    pub holds: f64,
    /// How replies with its words and joins went over before.
    pub taught: f64,
    /// The same of its words after these words of what was said.
    pub called: f64,
    /// How worn it is: how often it would have come up by itself.
    pub worn: f64,
    /// How well its words suit the feeling of what was said, by the feelings
    /// they have answered before.
    pub attuned: f64,
}

/// A remark and several replies to it, marked by a tutor.
#[derive(Clone, Debug, PartialEq)]
pub struct Lesson {
    /// What was said.
    pub remark: String,
    /// The replies.
    pub drafts: Vec<Marked>,
}

fn sentences(text: &str) -> f64 {
    let ends = |w: &&str| w.ends_with(['.', '?', '!']);
    text.split_whitespace().filter(ends).count().max(1) as f64
}

fn says(text: &str) -> f64 {
    (text.split_whitespace().count() as f64).ln_1p()
}

impl Lesson {
    /// Read lessons: a remark on a line of its own, then each reply on a
    /// line that opens with `*` if it was among the best, `+` if it was good
    /// or `-` if not, with any words that were wrong after a tab, and an empty
    /// line at the end.
    pub fn parse(text: &str) -> Vec<Self> {
        let marked = |line: &str| {
            let (mark, rest) = line.split_once(' ')?;
            let (good, best) = match mark {
                "*" => (true, true),
                "+" => (true, false),
                "-" => (false, false),
                _ => return None,
            };
            let (text, wrong) = rest.split_once('\t').unwrap_or((rest, ""));
            Some(Marked {
                text: text.to_owned(),
                good,
                best,
                wrong: wrong.split_whitespace().map(str::to_owned).collect(),
            })
        };
        text.split("\n\n")
            .filter_map(|part| {
                let mut lines = part.trim_matches('\n').lines();
                Some(Self {
                    remark: lines.next()?.to_owned(),
                    drafts: lines.filter_map(marked).collect(),
                })
            })
            .collect()
    }
}

impl Composed {
    /// What the mind chooses by: how the whole of it answers, how its
    /// feeling suits, and where it leaves the listener.
    pub fn worth(&self) -> f64 {
        ANSWERS * self.answers
            + HOLDS * self.holds
            + STEER * self.steers
            + FIT * self.fit
            + TAUGHT * self.taught
            + CALLED * self.called
            + WORN * self.worn
            + ATTUNED * self.attuned
            + SAYS * says(&self.text)
            + MORE * (sentences(&self.text) - 1.0)
    }
}

/// What the mind made of one thing said to it.
#[derive(Clone, Debug, PartialEq)]
pub struct Reply {
    /// What it says back. `None` when it has learned no way to answer.
    pub said: Option<Composed>,
    /// The thing it was asked for, when `said` fills the place a question
    /// left open with something the mind knows.
    pub filled: Option<String>,
    /// Every reply it considered, in the order composed.
    pub drafts: Vec<Composed>,
    /// The words that came to mind, strongest first.
    pub recalled: Vec<Recalled>,
    /// The reading the ideal reply would have. `None` when composing is off.
    pub wanted: Option<Vadugwi>,
    /// What was made of the remark: its feeling, and each word's class.
    pub heard: Reading,
    /// How it landed on the mind, to whom "you" is itself.
    pub landed: Reading,
    /// The speaker's tracked state after saying it.
    pub speaker: Vadugwi,
    /// The mind's own state after hearing it.
    pub own: Vadugwi,
}

/// The last exchange with someone: held while they talk, never written.
struct Last {
    /// What they said.
    text: String,
    /// What the mind answered, and how that read.
    told: Option<(String, Vadugwi)>,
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
    last: BTreeMap<String, Last>,
    recent: VecDeque<String>,
    composing: bool,
}

impl<R: Reader> Mind<R> {
    /// What reads sentences for this mind.
    pub fn reader(&self) -> &R {
        &self.reader
    }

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
            last: BTreeMap::new(),
            recent: VecDeque::new(),
            composing: true,
        };
        mind.relearn();
        Ok(mind)
    }

    /// Whether it answers (on by default). Reading every draft is the slow
    /// part of a turn, so listening alone is much faster.
    pub fn compose_replies(&mut self, on: bool) {
        self.composing = on;
    }

    /// Know something about itself from the start: its name, say.
    pub fn know_self(&mut self, thing: &str, value: &str) -> io::Result<()> {
        self.store.know_self(thing, value)
    }

    /// Change how its voice weighs what it has counted.
    pub fn set_fluency(&mut self, fluency: Fluency) {
        self.store.set_fluency(fluency);
    }

    /// Its temperament.
    pub fn disposition(&self) -> Disposition {
        self.disposition
    }

    /// The words it holds.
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
    /// The mind reads it, learns how its last answer landed, works out what
    /// is being asked, puts replies together from the words it has weights
    /// for, and says the one that hangs together and whose feeling best
    /// suits the feeling of the remark. Then it learns from the remark
    /// and lets it go.
    pub fn hear(&mut self, who: &str, text: &str) -> io::Result<Reply> {
        let heard = self.reader.read(text)?;
        let known = self.people.get(who).copied();
        let before = known.map_or(Vadugwi::NEUTRAL, |p| p.state);
        let speaker = express(before, heard.felt, &self.listener_params);
        let last = self.last.remove(who);

        if let (Some((_, told)), Some(prior)) = (last.as_ref().and_then(|l| l.told.as_ref()), known)
        {
            // Raw readings on both sides: the smoothed state lags, and a
            // lagging observation would teach the mind that its words
            // barely matter.
            self.estimator
                .observe(prior.last_heard, *told, heard.felt, &Params::default());
            self.relearn();
        }
        let landed = self.reader.lands(text)?;
        self.own = receive(self.rested(), landed.felt, &self.own_params);
        self.people.insert(
            who.to_owned(),
            Person {
                state: speaker,
                last_heard: heard.felt,
            },
        );

        let target = self.aim(speaker);
        let earlier = last.as_ref().and_then(|l| l.told.as_ref());
        let cue = Cue {
            text,
            felt: heard.felt,
            earlier: earlier.map(|(said, _)| said.as_str()),
            state: speaker,
            target,
        };
        let recalled = self.store.recall(who, &cue, IN_MIND, &self.listener_params);
        let mut drafts = Vec::new();
        let mut filled = None;
        let mut wanted = None;
        if self.composing {
            let best = solve(
                speaker,
                target,
                &FEELING,
                &Reach::ENGINE,
                &self.listener_params,
            );
            wanted = Some(best.message);
            // Something asked for and known is the answer, however it lands.
            if let Some(answer) = self.store.fill(who, text) {
                drafts.push(self.draft(speaker, heard.felt, 0.0, answer.text)?);
                filled = Some(answer.thing);
            } else {
                for (fit, text) in self.store.speak(&cue, &recalled, DRAFTS) {
                    let draft = self.weighed(speaker, &cue, fit, text)?;
                    drafts.push(draft);
                }
            }
        }
        let said = drafts
            .iter()
            .filter(|d| filled.is_some() || !self.recent.contains(&d.text))
            .max_by(|a, b| a.worth().total_cmp(&b.worth()))
            .cloned();
        if let Some(said) = &said {
            self.recent.push_back(said.text.clone());
            if self.recent.len() > NO_REPEAT {
                self.recent.pop_front();
            }
        }

        let answering = last
            .as_ref()
            .and_then(|l| l.told.as_ref())
            .map(|(said, read)| (said.as_str(), *read));
        let earlier = last.as_ref().map(|l| l.text.as_str());
        self.store
            .hear(who, earlier, answering, text, &heard, speaker)?;
        self.last.insert(
            who.to_owned(),
            Last {
                text: text.to_owned(),
                told: said.as_ref().map(|s| (s.text.clone(), s.reading)),
            },
        );
        self.save()?;

        Ok(Reply {
            said,
            filled,
            drafts,
            recalled,
            wanted,
            heard,
            landed,
            speaker,
            own: self.own,
        })
    }

    /// Where a reply should leave someone: at the mind's own baseline, but
    /// never less glad, able or worthy than they already are.
    fn aim(&self, listener: Vadugwi) -> Vadugwi {
        let home = self.disposition.baseline;
        Vadugwi {
            v: home.v.max(listener.v),
            d: home.d.max(listener.d),
            w: home.w.max(listener.w),
            ..home
        }
    }

    fn draft(
        &mut self,
        listener: Vadugwi,
        heard: Vadugwi,
        fit: f64,
        text: String,
    ) -> io::Result<Composed> {
        let target = self.aim(listener);
        let aim = self.aim(heard).to_raw();
        let reading = self.reader.read(&text)?.felt;
        let predicted = receive(listener, reading, &self.listener_params);
        let apart = listener.distance_sq(target, &FEELING).sqrt();
        let progress = if apart > 0.0 {
            1.0 - predicted.distance_sq(target, &FEELING).sqrt() / apart
        } else {
            0.0
        };
        // From what was just said, not the smoothed state, and halfway rather
        // than by the learned shares, which swing widely in the first turns.
        let from = heard.to_raw();
        let to = reading.to_raw();
        let off = |x: Raw| -> f64 {
            let parts = (0..7).map(|k| FEELING[k] * (x[k] - aim[k]).powi(2));
            parts.sum::<f64>().sqrt()
        };
        let halfway = std::array::from_fn(|k| (from[k] + to[k]) / 2.0);
        let need = heard.distance_sq(Vadugwi::NEUTRAL, &FEELING).sqrt() / NEED;
        let steers = need.min(1.0) * (off(from) - off(halfway)) / 100.0;
        Ok(Composed {
            text,
            reading,
            predicted,
            progress,
            steers,
            fit,
            suits: self.store.suits(heard, reading),
            answers: 0.0,
            holds: 0.0,
            taught: 0.0,
            called: 0.0,
            worn: 0.0,
            attuned: 0.0,
        })
    }

    /// A draft with everything the mind chooses by.
    fn weighed(
        &mut self,
        listener: Vadugwi,
        cue: &Cue<'_>,
        fit: f64,
        text: String,
    ) -> io::Result<Composed> {
        let [taught, called] = self.store.taught(cue, &text);
        Ok(Composed {
            answers: self.store.answering(cue, &text),
            holds: self.store.holds(cue, &text),
            taught,
            called,
            worn: self.store.worn(cue, &text),
            attuned: self.store.attuned(cue, &text),
            ..self.draft(listener, cue.felt, fit, text)?
        })
    }

    /// Learn from a tutor's marks on replies: which words and joins go over,
    /// and which do not. Returns how many lessons had something to teach,
    /// which takes a good reply and a bad one.
    pub fn tutor(&mut self, lessons: &[Lesson], rounds: usize) -> io::Result<usize> {
        let mut ready = Vec::new();
        for lesson in lessons {
            let good = lesson.drafts.iter().filter(|d| d.good).count();
            let best = lesson.drafts.iter().filter(|d| d.best).count();
            if good == 0 || (good == lesson.drafts.len() && (best == 0 || best == good)) {
                continue;
            }
            let felt = self.reader.read(&lesson.remark)?.felt;
            let cue = Cue {
                text: &lesson.remark,
                felt,
                earlier: None,
                state: felt,
                target: self.aim(felt),
            };
            let mut worth = Vec::new();
            for draft in &lesson.drafts {
                let weighed = self.weighed(felt, &cue, 0.0, draft.text.clone())?;
                worth.push(weighed.worth() - TAUGHT * weighed.taught - CALLED * weighed.called);
            }
            ready.push((cue, &lesson.drafts, worth));
        }
        // Long replies are marked down more often. That is learned apart and
        // then left out, so that no word is blamed for the company it kept.
        let mut long = -SAYS;
        for round in 0..rounds {
            let rate = LESSON / (1 + round) as f64;
            for (cue, drafts, worth) in &ready {
                let lengths = drafts.iter().map(|d| says(&d.text));
                let worth: Vec<f64> = lengths
                    .clone()
                    .zip(worth)
                    .map(|(l, w)| w + long * l)
                    .collect();
                let moves = self.store.lesson(cue, drafts, &worth, rate);
                long += LENGTH * rate * lengths.zip(moves).map(|(l, m)| l * m).sum::<f64>();
            }
        }
        self.store.settle()?;
        Ok(ready.len())
    }

    /// Read a book, and keep what it does to the weights. Returns how many
    /// sentences went by. Reading moves the mind's own mood as a listener.
    pub fn read_book(&mut self, text: &str) -> io::Result<usize> {
        let sentences = clanker_memory::passages(text);
        for sentence in &sentences {
            let reading = self.reader.read(sentence)?;
            self.own = receive(self.rested(), reading.felt, &self.own_params);
            self.store.read(sentence, &reading);
        }
        self.store.settle()?;
        self.save()?;
        Ok(sentences.len())
    }

    /// Listen to someone else's conversation, turn by turn with how each
    /// read, and learn which words answer which. Call [`Mind::rest`] after
    /// the last one.
    pub fn overhear(&mut self, turns: &[(&str, &Reading)]) {
        if let Some((text, reading)) = turns.first() {
            self.store.read(text, reading);
        }
        for (n, pair) in turns.windows(2).enumerate() {
            let ((before, felt), (text, reading)) = (pair[0], pair[1]);
            let earlier = n.checked_sub(1).map(|n| turns[n].0);
            self.store
                .overhear(earlier, (before, felt.felt), text, reading);
        }
    }

    /// Listen to a file of conversations: one turn per line, a blank line
    /// between them. Returns how many turns went by.
    pub fn overhear_all(
        &mut self,
        repo_root: &Path,
        talk: &str,
        engines: usize,
    ) -> io::Result<usize> {
        let turns: Vec<&str> = talk.lines().filter(|l| !l.trim().is_empty()).collect();
        let readings = read_all(repo_root, &turns, engines)?;
        let mut at = turns.iter().copied().zip(&readings);
        for conversation in talk.split("\n\n") {
            let n = conversation
                .lines()
                .filter(|l| !l.trim().is_empty())
                .count();
            let part: Vec<_> = at.by_ref().take(n).collect();
            self.overhear(&part);
        }
        self.store.fade();
        // Words can only be sorted once it is known how they are used, and
        // which kinds follow which only once they are sorted.
        self.store.sort();
        turns.iter().for_each(|turn| self.store.shape(turn));
        self.rest()?;
        Ok(turns.len())
    }

    /// Let what was met only once fade, and settle the rest.
    pub fn rest(&mut self) -> io::Result<()> {
        self.store.fade();
        self.store.settle()
    }

    /// Flush everything.
    pub fn close(mut self) -> io::Result<()> {
        self.store.flush_each_write(true);
        self.store.settle()?;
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
