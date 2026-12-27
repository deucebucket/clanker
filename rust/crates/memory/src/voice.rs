//! How words follow one another, and which words answer which.
//!
//! The voice holds counts only: how often a word came after another word or
//! pair of words, and how often a word turned up in the reply to a remark
//! that carried some other word. It speaks by searching for a path through
//! those counts, so a reply is put together, never looked up.
//!
//! Two words back is too short a view: "what do you have" and "do you have
//! any advice" share a middle, and step by step nothing is wrong with the two
//! run together. So every word also attends to every earlier pair of words in
//! its sentence, near or far, and a sentence is weighed as a whole.
//!
//! Speaking goes in that order: pick the words worth saying, order a sentence
//! toward each of them, then weigh the whole.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use clanker_vadugwi::Vadugwi;

use crate::claims::{claims, Names, Owner, NAME};
use crate::codec::{Pack, Unpack};
use crate::manner::band;
use crate::passages::full_stop_ends;
use crate::shape::{Before, Kind as Sort, Shape, Used, OWN_KIND, SORTABLE};
use crate::tone::Tone;
use crate::web::is_small;

type Token = u32;
/// Before the first word of a sentence read on its own.
const START: Token = 0;
/// One token per way a sentence can close: `.`, `?`, `!`.
const ENDS: [char; 3] = ['.', '?', '!'];
/// The one talking has finished.
const STOP: Token = 4;
/// Before the first word of a reply.
const TURN: Token = 5;
/// The value the other person just gave: whatever they said their name was.
const VALUE: Token = 6;
/// The speaker's own name.
const OWN: Token = 7;
const FIRST_WORD: Token = 8;
/// Marks a cue that is one word, not a pair.
const ALONE: Token = Token::MAX;
/// Marks a cue that is how the remark read, not a word in it.
const FEELING: Token = Token::MAX - 1;
/// Marks a cue that is a word of the line before the remark, which the mind
/// itself said if it is in the conversation. What such a word leads to two
/// lines on is counted apart: after "I'm so annoyed" and "Me?" comes
/// something else than after "I'm so annoyed".
const EARLIER: Token = Token::MAX - 2;
/// Counts the replies that had a line before the remark. A word of that line
/// is rare or common among such lines, not among all that was ever heard.
const ANY_EARLIER: (Token, Token) = (START, EARLIER);

/// Marks an answer that is two words side by side: "sorry" answers bad news
/// whoever is sorry, and "I'm sorry" says who. The rest is its number.
const PAIR: Token = 1 << 31;
/// Replies a pair must have been in to be counted as an answer.
const PAIR_LEAST: u32 = 40;
/// Times a pair must have answered a cue for the tie to be kept when the rest
/// fades. There are many more pairs than words, and most of these ties are
/// one conversation heard twice.
const PAIR_TIE: u32 = 3;

/// Pretended meetings that keep a rare cue from shouting when a finished
/// reply is judged.
const FINE_DOUBT: f64 = 32.0;

/// Pretended meetings when a join between words is judged.
const JOIN_DOUBT: f64 = 20.0;

/// How fast what was taught is let go of when it comes up again, so that no
/// word is praised or blamed without end.
const FORGET: f64 = 0.02;
/// How often a reply that fits should be chosen, against one that also shows
/// it was listening.
const MERELY_GOOD: f64 = 0.3;
/// How much what was taught of a word after the words of a remark counts
/// against what was taught of the word alone.
const LISTENED: f64 = 1.5;
/// Pretended meetings when a word is judged by the feelings it answers.
const ANSWERS_DOUBT: f64 = 30.0;
/// Pretended meetings when a word is judged by the feelings it draws.
const DRAWS_DOUBT: f64 = 60.0;
/// Times a word must have answered something before its tone means anything.
const TONE_LEAST: u32 = 8;
/// Words up to which a sentence is too short to be a recital.
const BRIEF: usize = 4;
/// What a word loses for being crossed out.
const CROSSED: f64 = 0.1;

/// Paths kept alive at each step of the search.
const BEAM: usize = 120;
/// Paths kept alive that open with the same two words, so that one common
/// opening does not crowd out every other way to answer.
const SAME_OPENING: usize = 8;
/// Longest reply, in words and closing marks.
const MAX_WORDS: usize = 22;
/// Shortest sentence worth saying when nothing is known about replying.
const MIN_WORDS: usize = 4;
/// Cues met fewer times than this say nothing yet.
const CUE_LEAST: u32 = 5;
/// What a kind of sentence never met going on this way is given instead of
/// nothing, when words are weighed that someone really said.
const RARE: f64 = 1e-5;
/// Pretended meetings that keep a rarely met pair from judging the rest of a
/// sentence.
const FAR_DOUBT: f64 = 20.0;
/// Ways to go on from one path that are weighed against its whole sentence.
const ATTENDED: usize = 60;
/// Words picked before anything is said.
const PICKED: usize = 8;
/// Most telling cues whose answers are looked through for words to pick.
const PICKED_FROM: usize = 8;
/// Paths kept alive for each picked word beside the likeliest.
const PLACES: usize = 6;
/// Drafts kept for each picked word.
const EACH: usize = 3;
/// Pretended meetings that keep a rarely met pair from promising a word.
const PROMISE_DOUBT: f64 = 5.0;
/// How sure word order alone must be to call a sentence a question.
const SURE: f64 = 0.9;

/// How the voice weighs what it has counted. Fitted on real conversations
/// it had not learned from (`crates/mind/examples/fit.rs`), never on a
/// particular line.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Fluency {
    /// Weight of the two-word context against the one-word context.
    pub pair: f64,
    /// How strongly words that tend to answer the remark are favoured.
    pub pull: f64,
    /// Pretended meetings that keep a rare cue from shouting.
    pub doubt: f64,
    /// How cues add up: at 1 they are averaged, so many plain words drown
    /// one telling word; at 0 each counts in full.
    pub share: f64,
    /// How much two words side by side count as an answer against one.
    pub sides: f64,
    /// How strongly words that came to mind are favoured.
    pub mind: f64,
    /// How much of a reply's plain likelihood is held against it: a reply
    /// that would do after anything answers nothing.
    pub bland: f64,
    /// How much it counts that every word belongs with the whole of its
    /// sentence, and not only with the two before it, while it is built.
    pub whole: f64,
    /// How much it counts that every kind of word is where such a kind goes.
    pub shape: f64,
    /// How strongly a sentence is ordered toward the words picked for it.
    pub toward: f64,
    /// How much it counts that the telling words of a reply were picked.
    pub picked: f64,
    /// How much a word of the line before counts against one of the remark
    /// itself. All are weighed together, so the less the remark says, the
    /// more the line before it decides.
    pub earlier: f64,
    /// How much it counts, while a sentence is built, how replies with these
    /// words and joins went over.
    pub taught: f64,
    /// How much it counts, while a sentence is built, that its words suit
    /// the feeling of the remark.
    pub tone: f64,
}

/// One of several replies to the same remark, marked.
#[derive(Clone, Debug, PartialEq)]
pub struct Marked {
    /// The reply.
    pub text: String,
    /// Whether it was a fitting thing to say.
    pub good: bool,
    /// Whether it was among the best of the fitting ones.
    pub best: bool,
    /// The words in it that were wrong.
    pub wrong: Vec<String>,
}

impl Default for Fluency {
    fn default() -> Self {
        Self {
            pair: 0.7,
            pull: 2.5,
            doubt: 128.0,
            share: 0.75,
            sides: 1.0,
            mind: 0.5,
            bland: 1.0,
            whole: 1.0,
            shape: 2.0,
            toward: 1.0,
            picked: 0.5,
            earlier: 0.35,
            taught: 1.0,
            tone: 0.5,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Step {
    count: u32,
    /// Times this was in a sentence that asked. "It is" tells and "is it"
    /// asks: the same words, and the order says which.
    asked: u32,
    /// Times a comma came before this word here.
    commas: u32,
}

/// What has followed one context, by token.
#[derive(Default)]
struct Followers {
    total: u32,
    asked: u32,
    next: BTreeMap<Token, Step>,
}

impl Followers {
    fn add(&mut self, token: Token, step: Step) {
        self.total += step.count;
        self.asked += step.asked;
        let held = self.next.entry(token).or_default();
        held.count += step.count;
        held.asked += step.asked;
        held.commas += step.commas;
    }

    /// How often each kind of sentence has been here.
    fn kinds(&self) -> Kinds {
        [f64::from(self.total - self.asked), f64::from(self.asked)]
    }

    /// How often `token` came next in each kind of sentence.
    fn met(&self, token: Token) -> Kinds {
        self.next.get(&token).map_or([0.0; 2], |s| {
            [f64::from(s.count - s.asked), f64::from(s.asked)]
        })
    }
}

/// What has come later in the sentence, anywhere after a pair of words.
#[derive(Default)]
struct Later {
    /// Everything that did, let go of or not.
    total: u32,
    next: BTreeMap<Token, u32>,
}

/// One number for sentences that tell, one for sentences that ask.
type Kinds = [f64; 2];

/// How far the words so far belong to a sentence that tells or that asks.
#[derive(Clone, Copy)]
struct Kind(Kinds);

impl Kind {
    /// Take the next word, with how likely each kind of sentence is to go on
    /// with it, and return how likely it was. At the opening of a sentence
    /// the two chances also carry how common each kind is there.
    fn hear(&mut self, opening: bool, next: Kinds) -> f64 {
        let held = if opening { [1.0; 2] } else { self.0 };
        let both = [held[0] * next[0], held[1] * next[1]];
        let p = both[0] + both[1];
        if p > 0.0 {
            self.0 = both.map(|b| b / p);
        }
        p
    }
}

/// Whether a sentence opens after this token.
fn opens(token: Token) -> bool {
    token < STOP || token == TURN || token == START
}

/// How often a word has been written with a capital inside a sentence.
#[derive(Clone, Copy, Default)]
struct Case {
    seen: u32,
    upper: u32,
}

#[derive(Default)]
pub(crate) struct Voice {
    ids: HashMap<String, Token>,
    words: Vec<String>,
    cases: Vec<Case>,
    one: HashMap<Token, Followers>,
    two: HashMap<(Token, Token), Followers>,
    /// What each pair has been followed by later on. A sentence's first word
    /// is paired with [`START`].
    far: HashMap<(Token, Token), Later>,
    /// How often each word came late enough in a sentence to be counted there.
    late: Vec<u32>,
    lates: u32,
    /// Replies met.
    replies: u32,
    /// Replies each word turned up in.
    used: Vec<u32>,
    /// Remarks each cue turned up in that were answered.
    cues: HashMap<(Token, Token), u32>,
    /// For each cue, how often each word turned up in the reply.
    answers: HashMap<(Token, Token), BTreeMap<Token, u32>>,
    /// Pairs of neighbours in replies, by number, and the replies each was in.
    pairs: HashMap<(Token, Token), Token>,
    paired: Vec<((Token, Token), u32)>,
    /// How replies went over that held each word (under [`ALONE`]) or join.
    taught: HashMap<(Token, Token), f32>,
    /// The same for a word of a reply after a word of the remark.
    listened: HashMap<Token, BTreeMap<Token, f32>>,
    /// The feelings each word answers and those it draws, and of all words.
    tones: Vec<[Tone; 2]>,
    usual_tones: [Tone; 2],
    /// The kinds of words, and which follow which.
    pub shape: Shape,
    pub fluency: Fluency,
}

/// The first of a word's two tones: the feelings it answers.
const ANSWERED: usize = 0;
/// The second: the feelings it draws.
const DREW: usize = 1;

/// What a remark comes to for whoever answers it.
struct Heard {
    words: BTreeSet<Token>,
    /// What was taught of each word of a reply after the words of it.
    calls_for: HashMap<Token, f64>,
    /// How glad or sorry it is, by how it reads and by how people have
    /// answered its words: about 1 for a hundred points of valence.
    glad: f64,
}

/// What marks on replies change: what was taught of words and joins, and of
/// words after words of the remark.
#[derive(Default)]
pub(crate) struct Changes {
    makings: Vec<(Token, Token, f32)>,
    listened: Vec<(Token, Token, f32)>,
}

/// What a reply is being put together for.
pub(crate) struct Moment<'a> {
    /// What was said.
    pub text: &'a str,
    /// How it read.
    pub felt: Vadugwi,
    /// The line it was said in answer to.
    pub earlier: Option<&'a str>,
    /// A bonus for words that belong to the moment.
    pub pull: &'a HashMap<String, f64>,
    /// The mind's own name.
    pub own_name: Option<&'a str>,
    pub names: &'a Names,
}

struct Spoken {
    low: String,
    upper: bool,
    comma: bool,
}

/// The sentences of a text: their words in order, and which of [`ENDS`]
/// closed each (a sentence with no closing mark counts as `.`).
fn parse(text: &str) -> Vec<(Vec<Spoken>, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut push = |piece: &str, kind: usize| {
        let mut words: Vec<Spoken> = Vec::new();
        let mut comma = false;
        for chunk in piece.split_whitespace() {
            for w in chunk.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '\u{2019}')) {
                let w = w.replace('\u{2019}', "'");
                let w = w.trim_matches('\'');
                if !w.is_empty() {
                    words.push(Spoken {
                        low: w.to_lowercase(),
                        upper: w.chars().next().is_some_and(char::is_uppercase),
                        comma: std::mem::take(&mut comma),
                    });
                }
            }
            comma = chunk.ends_with(',') && !words.is_empty();
        }
        if !words.is_empty() {
            out.push((words, kind));
        }
    };
    for (at, c) in text.char_indices() {
        let Some(kind) = ENDS.iter().position(|&e| e == c) else {
            continue;
        };
        if c == '.' && !full_stop_ends(text, at) {
            continue;
        }
        push(&text[start..at], kind);
        start = at + c.len_utf8();
    }
    push(&text[start..], 0);
    out
}

/// The single word given as a value in a remark: the "Robin" of "my name is
/// Robin". A reply that says it back is saying back whatever was given.
fn given(text: &str, names: &Names) -> Option<String> {
    claims(text, names)
        .into_iter()
        .find(|c| c.owner == Owner::Speaker && !c.value.contains(' '))
        .map(|c| c.value.to_lowercase())
}

fn own_name(text: &str, names: &Names) -> Option<String> {
    claims(text, names)
        .into_iter()
        .find(|c| c.owner == Owner::Speaker && c.thing == NAME && !c.value.contains(' '))
        .map(|c| c.value.to_lowercase())
}

/// One token that may come next.
struct Next {
    token: Token,
    /// How likely in each kind of sentence.
    alone: Kinds,
    /// The same, with the moment taken into account.
    given: Kinds,
    /// Whether it has been met after both words before it, in each kind.
    met: [bool; 2],
}

/// How a moment tilts the choice of words.
struct Gains<'a> {
    voice: &'a Voice,
    /// How telling each cue is, and what answered it.
    cues: Vec<(f64, &'a BTreeMap<Token, u32>)>,
    /// What every answer gains from not having been met with the cues.
    none: f64,
    /// What each gains on top from having been.
    met: HashMap<Token, f64>,
    pull: HashMap<Token, f64>,
    value: bool,
    own: bool,
}

impl<'a> Gains<'a> {
    fn new(voice: &'a Voice, moment: &Moment<'_>, value: Option<&str>) -> Self {
        let how = &voice.fluency;
        let mut cues = voice.telling(moment, value);
        let most = cues.iter().map(|c| c.0).fold(1e-9, f64::max);
        let told = cues.iter().map(|c| c.0 / most).sum::<f64>();
        let whole = most * told.max(1.0).powf(how.share);
        cues.iter_mut().for_each(|c| c.0 *= how.pull / whole);
        let none = cues
            .iter()
            .map(|(tells, _, met)| tells * (how.doubt / (met + how.doubt)).ln())
            .sum();
        let mut met: HashMap<Token, f64> = HashMap::new();
        for (tells, answers, _) in &cues {
            for (&answer, &n) in *answers {
                let pretended = how.doubt * voice.usual(answer);
                *met.entry(answer).or_default() += tells * (f64::from(n) / pretended).ln_1p();
            }
        }
        let pull = moment
            .pull
            .iter()
            .filter_map(|(w, &p)| voice.ids.get(w).map(|&id| (id, p * how.mind)))
            .collect();
        Self {
            voice,
            cues: cues.into_iter().map(|c| (c.0, c.1)).collect(),
            none,
            met,
            pull,
            value: value.is_some(),
            own: moment.own_name.is_some(),
        }
    }

    /// Whether there is anything to put in a slot.
    fn may(&self, token: Token) -> bool {
        (token != VALUE || self.value) && (token != OWN || self.own)
    }

    fn pulls(&self, token: Token) -> bool {
        self.pull.get(&token).is_some_and(|&p| p > 0.0)
    }

    /// What a word gains by itself.
    fn of(&self, token: Token) -> f64 {
        if token == STOP {
            return 0.0;
        }
        self.none
            + self.met.get(&token).copied().unwrap_or(0.0)
            + self.pull.get(&token).copied().unwrap_or(0.0)
    }

    /// What a word gains by coming after another.
    fn beside(&self, before: Token, token: Token) -> f64 {
        let Some(&pair) = self.voice.pairs.get(&(before, token)) else {
            return 0.0;
        };
        if self.voice.paired[(pair ^ PAIR) as usize].1 < PAIR_LEAST {
            return 0.0;
        }
        self.voice.fluency.sides * (self.none + self.met.get(&pair).copied().unwrap_or(0.0))
    }
}

impl Voice {
    /// Learn the word order of a text read on its own.
    pub fn read(&mut self, text: &str) {
        for (sentence, kind) in parse(text) {
            let (mut a, mut b) = (START, START);
            let mut whole = vec![START];
            for (n, word) in sentence.iter().enumerate() {
                let token = self.meet(word, n > 0);
                whole.push(token);
                self.step(&mut a, &mut b, token, word.comma, kind == 1);
            }
            whole.push(1 + kind as Token);
            self.step(&mut a, &mut b, 1 + kind as Token, false, kind == 1);
            self.sentence(&whole);
        }
    }

    /// Learn a reply: its word order, and which words answered `before`,
    /// which read as `felt`.
    /// `earlier` is the line `before` was said in answer to.
    pub fn reply(
        &mut self,
        earlier: Option<&str>,
        before: &str,
        felt: Vadugwi,
        text: &str,
        reads: Vadugwi,
        names: &Names,
    ) {
        let value = given(before, names);
        let own = own_name(text, names);
        let (mut a, mut b) = (TURN, TURN);
        let mut used: BTreeSet<Token> = BTreeSet::new();
        let mut beside: BTreeSet<(Token, Token)> = BTreeSet::new();
        for (sentence, kind) in parse(text) {
            let mut whole = vec![START];
            for (n, word) in sentence.iter().enumerate() {
                let token = if value.as_ref() == Some(&word.low) {
                    VALUE
                } else if own.as_ref() == Some(&word.low) {
                    OWN
                } else {
                    self.meet(word, n > 0)
                };
                used.insert(token);
                beside.insert((b, token));
                whole.push(token);
                self.step(&mut a, &mut b, token, word.comma, kind == 1);
            }
            used.insert(1 + kind as Token);
            beside.insert((b, 1 + kind as Token));
            whole.push(1 + kind as Token);
            self.step(&mut a, &mut b, 1 + kind as Token, false, kind == 1);
            self.sentence(&whole);
        }
        if used.is_empty() {
            return;
        }
        self.step(&mut a, &mut b, STOP, false, false);

        for text in [Some(before), earlier].into_iter().flatten() {
            for (sentence, _) in parse(text) {
                for word in &sentence {
                    self.intern(&word.low);
                }
            }
        }
        self.replies += 1;
        self.tones.resize(self.words.len(), Default::default());
        for &token in &used {
            self.used[token as usize] += 1;
            self.tones[token as usize][ANSWERED].add(felt);
            self.usual_tones[ANSWERED].add(felt);
        }
        for token in self.spoken(before) {
            self.tones[token as usize][DREW].add(reads);
            self.usual_tones[DREW].add(reads);
        }
        for pair in beside {
            let pair = self.pair(pair);
            self.paired[(pair ^ PAIR) as usize].1 += 1;
            used.insert(pair);
        }
        let mut cues = self.cues_of(before, felt, value.as_deref(), false);
        cues.extend(self.cues_before(earlier));
        for cue in cues {
            *self.cues.entry(cue).or_default() += 1;
            let answers = self.answers.entry(cue).or_default();
            for &token in &used {
                *answers.entry(token).or_default() += 1;
            }
        }
    }

    /// The words of a text that it knows, each once.
    fn spoken(&self, text: &str) -> BTreeSet<Token> {
        let words = parse(text).into_iter().flat_map(|(words, _)| words);
        words
            .filter_map(|w| self.ids.get(&w.low).copied())
            .collect()
    }

    /// The number a pair goes by as an answer.
    fn pair(&mut self, pair: (Token, Token)) -> Token {
        let new = self.paired.len() as Token | PAIR;
        let held = *self.pairs.entry(pair).or_insert(new);
        if held == new {
            self.paired.push((pair, 0));
        }
        held
    }

    fn step(&mut self, a: &mut Token, b: &mut Token, token: Token, comma: bool, asks: bool) {
        let step = Step {
            count: 1,
            asked: u32::from(asks),
            commas: u32::from(comma),
        };
        self.one.entry(*b).or_default().add(token, step);
        self.two.entry((*a, *b)).or_default().add(token, step);
        (*a, *b) = (*b, token);
    }

    /// Tie every pair of words in a sentence to each word that came later.
    fn sentence(&mut self, whole: &[Token]) {
        self.late.resize(self.words.len(), 0);
        for (at, &token) in whole.iter().enumerate().skip(3) {
            self.late[token as usize] += 1;
            self.lates += 1;
            for pair in whole[..at - 1].windows(2) {
                let later = self.far.entry((pair[0], pair[1])).or_default();
                later.total += 1;
                *later.next.entry(token).or_default() += 1;
            }
        }
    }

    /// How far `token` clashes with everything already in its sentence: 0 when
    /// it belongs there at least as well as chance, less when not. Each earlier pair is asked, and is listened
    /// to as far as it is well known.
    fn belongs(&self, earlier: &[&Later], token: Token) -> f64 {
        let met = self.late.get(token as usize).copied().unwrap_or(0);
        let usual = (f64::from(met) + 0.5) / f64::from(self.lates + 1);
        let (mut sum, mut weight) = (0.0, 0.0);
        for later in earlier {
            let total = f64::from(later.total);
            let n = f64::from(later.next.get(&token).copied().unwrap_or(0));
            let known = total / (total + FAR_DOUBT);
            let tie = ((n + FAR_DOUBT * usual) / (total + FAR_DOUBT) / usual).ln();
            sum += known * tie;
            weight += known;
        }
        // Only a clash counts. Rewarding a good fit made it recite: over half
        // of its longer sentences were then ones it had heard, against a
        // quarter this way and a quarter of what people say themselves.
        if weight > 0.0 {
            (sum / weight).min(0.0)
        } else {
            0.0
        }
    }

    fn meet(&mut self, word: &Spoken, inside: bool) -> Token {
        let token = self.intern(&word.low);
        if inside {
            let case = &mut self.cases[token as usize];
            case.seen += 1;
            case.upper += u32::from(word.upper);
        }
        token
    }

    fn intern(&mut self, word: &str) -> Token {
        if self.words.is_empty() {
            self.words = vec![String::new(); FIRST_WORD as usize];
            self.cases = vec![Case::default(); FIRST_WORD as usize];
            self.used = vec![0; FIRST_WORD as usize];
        }
        if let Some(&id) = self.ids.get(word) {
            return id;
        }
        let id = self.words.len() as Token;
        self.ids.insert(word.to_owned(), id);
        self.words.push(word.to_owned());
        self.cases.push(Case::default());
        self.used.push(0);
        id
    }

    /// Everything in a remark that a reply could be answering: its words,
    /// its neighbouring pairs, whether it asks, and how it read.
    ///
    /// With `judge` a sentence also asks when its word order does, question
    /// mark or not. Learning goes by the mark alone, so that what is learned
    /// does not depend on what was learned before it.
    fn cues_of(
        &self,
        text: &str,
        felt: Vadugwi,
        value: Option<&str>,
        judge: bool,
    ) -> Vec<(Token, Token)> {
        let mut out = vec![(band(felt), FEELING)];
        for (sentence, kind) in parse(text) {
            let mut before = None;
            let words = sentence.iter().map(|w| {
                if value == Some(&w.low) {
                    Some(VALUE)
                } else {
                    self.ids.get(&w.low).copied()
                }
            });
            let asks = kind == 1 || (judge && self.asks(&sentence));
            for token in words.chain(asks.then_some(Some(2))) {
                if let Some(token) = token {
                    out.push((token, ALONE));
                    if let Some(before) = before {
                        out.push((before, token));
                    }
                }
                before = token;
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The words of the line before a remark, as cues.
    fn cues_before(&self, earlier: Option<&str>) -> BTreeSet<(Token, Token)> {
        let sentences = earlier.map(parse).unwrap_or_default();
        let words = sentences.iter().flat_map(|(sentence, _)| sentence);
        let mut cues: BTreeSet<_> = words
            .filter_map(|w| Some((*self.ids.get(&w.low)?, EARLIER)))
            .collect();
        if !cues.is_empty() {
            cues.insert(ANY_EARLIER);
        }
        cues
    }

    /// Everything a moment holds that has been met often enough to go by:
    /// how telling it is, what answered it, and how often it was met.
    fn telling(
        &self,
        moment: &Moment<'_>,
        value: Option<&str>,
    ) -> Vec<(f64, &BTreeMap<Token, u32>, f64)> {
        let mut cues = self.cues_of(moment.text, moment.felt, value, true);
        cues.extend(self.cues_before(moment.earlier));
        let earliers = self.cues.get(&ANY_EARLIER).copied().unwrap_or(0);
        cues.into_iter()
            .filter(|&cue| cue != ANY_EARLIER)
            .filter_map(|cue| {
                let met = *self.cues.get(&cue)?;
                let answers = self.answers.get(&cue)?;
                // Squared, so that one telling word outweighs many plain ones.
                let (of, counts) = if cue.1 == EARLIER {
                    (earliers, self.fluency.earlier)
                } else {
                    (self.replies, 1.0)
                };
                let tells = (f64::from(of) / f64::from(met)).ln().powi(2);
                (met >= CUE_LEAST && counts > 0.0).then_some((
                    tells * counts,
                    answers,
                    f64::from(met),
                ))
            })
            .collect()
    }

    /// Sort every word into a kind by the words beside it, going by the
    /// counts already held.
    pub fn sort(&mut self) {
        let mut met = vec![0u32; self.words.len()];
        for followers in self.one.values() {
            for (&t, step) in &followers.next {
                met[t as usize] += step.count;
            }
        }
        // An exclamation closes a sentence the way a full stop does.
        met[1] += std::mem::take(&mut met[3]);
        let mut order: Vec<Token> = (1..self.words.len() as Token)
            .filter(|&t| !(STOP..FIRST_WORD).contains(&t) && met[t as usize] >= SORTABLE)
            .collect();
        order.sort_by_key(|&t| (std::cmp::Reverse(met[t as usize]), t));
        let rest = order.split_off(order.len().min(OWN_KIND));
        let mut own: Vec<(Token, Sort)> = (0..).zip(&order).map(|(k, &t)| (t, k)).collect();
        if let Some(&(_, stop)) = own.iter().find(|o| o.0 == 1) {
            own.push((3, stop));
        }
        let columns = OWN_KIND + 2;
        let mut column = vec![OWN_KIND + 1; self.words.len()];
        own.iter()
            .for_each(|&(t, k)| column[t as usize] = usize::from(k));
        // As the word before, a closing mark is just the start of a sentence.
        let left = |t: Token| {
            if opens(t) {
                OWN_KIND
            } else {
                column[t as usize]
            }
        };
        let right = |t: Token| column[t as usize];
        let mut row = vec![usize::MAX; self.words.len()];
        let mut used: Vec<Used> = Vec::with_capacity(rest.len());
        for &token in &rest {
            row[token as usize] = used.len();
            used.push(Used {
                token,
                met: met[token as usize],
                beside: Vec::new(),
            });
        }
        let mut stands = |token: Token, column: usize, n: f32| {
            if let Some(used) = used.get_mut(row[token as usize]) {
                used.beside.push((column, n));
            }
        };
        for (&b, followers) in &self.one {
            for (&t, step) in &followers.next {
                stands(t, left(b), step.count as f32);
                stands(b, columns + right(t), step.count as f32);
            }
        }
        for (&(a, _), followers) in self.two.iter().filter(|((_, b), _)| !opens(*b)) {
            for (&t, step) in &followers.next {
                stands(t, 2 * columns + left(a), 0.5 * step.count as f32);
                stands(a, 3 * columns + right(t), 0.5 * step.count as f32);
            }
        }
        self.shape.sort(self.words.len(), &own, &used, 4 * columns);
    }

    /// The sentences of a text as kinds, closing marks and all. None while
    /// words are not sorted.
    pub fn shapes(&self, text: &str) -> Vec<Vec<Sort>> {
        if !self.shape.is_sorted() {
            return Vec::new();
        }
        let kind = |w: &Spoken| {
            self.ids
                .get(&w.low)
                .map_or(crate::shape::UNSORTED, |&t| self.shape.kind(t))
        };
        parse(text)
            .iter()
            .map(|(sentence, close)| {
                let mut kinds: Vec<Sort> = sentence.iter().map(kind).collect();
                kinds.push(self.shape.kind(1 + *close as Token));
                kinds
            })
            .collect()
    }

    /// Let go of anything met fewer than `least` times.
    pub fn fade(&mut self, least: u32) {
        fn thin(f: &mut Followers, least: u32) -> bool {
            f.next.retain(|_, s| s.count >= least);
            f.total = f.next.values().map(|s| s.count).sum();
            f.asked = f.next.values().map(|s| s.asked).sum();
            f.total > 0
        }
        self.one.retain(|_, f| thin(f, least));
        self.two.retain(|_, f| thin(f, least));
        // The total stays whole: a pair that has been followed by a hundred
        // different words once each is well known, and ties to none of them.
        self.shape.fade(least);
        self.far.retain(|_, l| {
            l.next.retain(|_, n| *n >= least);
            l.total >= least
        });
        if least > 1 {
            self.cues.retain(|_, n| *n >= CUE_LEAST);
        }
        // Pairs too rare to answer anything are let go of, and the rest
        // numbered again.
        let least_pair = if least > 1 { PAIR_LEAST } else { 0 };
        let mut kept: Vec<((Token, Token), u32)> = Vec::new();
        let to: Vec<Option<Token>> = self
            .paired
            .iter()
            .map(|&(pair, n)| {
                (n >= least_pair).then(|| {
                    kept.push((pair, n));
                    (kept.len() - 1) as Token | PAIR
                })
            })
            .collect();
        self.pairs = (PAIR..).zip(&kept).map(|(n, k)| (k.0, n)).collect();
        self.paired = kept;
        let cues = &self.cues;
        self.answers.retain(|cue, answers| {
            *answers = std::mem::take(answers)
                .into_iter()
                .filter(|&(t, n)| {
                    n >= if least > 1 && t & PAIR != 0 {
                        least.max(PAIR_TIE)
                    } else {
                        least
                    }
                })
                .filter_map(|(t, n)| {
                    let t = if t & PAIR == 0 {
                        Some(t)
                    } else {
                        to[(t ^ PAIR) as usize]
                    };
                    t.map(|t| (t, n))
                })
                .collect();
            cues.contains_key(cue)
        });
    }

    /// Add another voice's counts to this one.
    pub fn absorb(&mut self, other: &Voice) {
        let ids: Vec<Token> = other
            .words
            .iter()
            .enumerate()
            .map(|(n, w)| {
                if n < FIRST_WORD as usize {
                    n as Token
                } else {
                    self.intern(w)
                }
            })
            .collect();
        let to = |t: Token| ids.get(t as usize).copied().unwrap_or(t);
        let cue = |(a, b): (Token, Token)| (if b == FEELING { a } else { to(a) }, to(b));
        for (n, &id) in ids.iter().enumerate() {
            self.cases[id as usize].seen += other.cases[n].seen;
            self.cases[id as usize].upper += other.cases[n].upper;
            self.used[id as usize] += other.used[n];
        }
        for (&b, followers) in &other.one {
            let held = self.one.entry(to(b)).or_default();
            followers
                .next
                .iter()
                .for_each(|(&t, &s)| held.add(to(t), s));
        }
        for (&(a, b), followers) in &other.two {
            let held = self.two.entry((to(a), to(b))).or_default();
            followers
                .next
                .iter()
                .for_each(|(&t, &s)| held.add(to(t), s));
        }
        for (&(a, b), later) in &other.far {
            let held = self.far.entry((to(a), to(b))).or_default();
            held.total += later.total;
            for (&t, n) in &later.next {
                *held.next.entry(to(t)).or_default() += n;
            }
        }
        self.late.resize(self.words.len(), 0);
        for (n, met) in other.late.iter().enumerate() {
            self.late[ids[n] as usize] += met;
        }
        self.lates += other.lates;
        self.replies += other.replies;
        self.shape.absorb(&other.shape);
        for (&(a, b), w) in &other.taught {
            *self.taught.entry((to(a), to(b))).or_default() += w;
        }
        for (&a, after) in &other.listened {
            let held = self.listened.entry(to(a)).or_default();
            for (&t, w) in after {
                *held.entry(to(t)).or_default() += w;
            }
        }
        self.tones.resize(self.words.len(), Default::default());
        for (n, tones) in other.tones.iter().enumerate() {
            let held = &mut self.tones[ids[n] as usize];
            held.iter_mut().zip(tones).for_each(|(a, b)| a.absorb(b));
        }
        let usual = self.usual_tones.iter_mut().zip(&other.usual_tones);
        usual.for_each(|(a, b)| a.absorb(b));
        for (&c, n) in &other.cues {
            *self.cues.entry(cue(c)).or_default() += n;
        }
        let pairs: Vec<Token> = other
            .paired
            .iter()
            .map(|&((a, b), n)| {
                let pair = self.pair((to(a), to(b)));
                self.paired[(pair ^ PAIR) as usize].1 += n;
                pair
            })
            .collect();
        for (&c, answers) in &other.answers {
            let held = self.answers.entry(cue(c)).or_default();
            for (&t, n) in answers {
                let t = if t & PAIR == 0 {
                    to(t)
                } else {
                    pairs[(t ^ PAIR) as usize]
                };
                *held.entry(t).or_default() += n;
            }
        }
    }

    pub fn pack(&self, out: &mut Pack) {
        fn followers(out: &mut Pack, f: &Followers) {
            out.u32(f.next.len() as u32);
            for (&token, step) in &f.next {
                out.u32(token);
                out.u32(step.count);
                out.u32(step.asked);
                out.u32(step.commas);
            }
        }
        out.u32(self.words.len() as u32);
        for (n, word) in self.words.iter().enumerate() {
            out.text(word);
            out.u32(self.cases[n].seen);
            out.u32(self.cases[n].upper);
            out.u32(self.used[n]);
        }
        out.table(&self.one, |out, b, f| {
            out.u32(b);
            followers(out, f);
        });
        out.table(&self.two, |out, (a, b), f| {
            out.u32(a);
            out.u32(b);
            followers(out, f);
        });
        out.table(&self.far, |out, (a, b), later| {
            out.u32(a);
            out.u32(b);
            out.u32(later.total);
            out.u32(later.next.len() as u32);
            for (&token, &n) in &later.next {
                out.u32(token);
                out.u32(n);
            }
        });
        out.u32(self.late.len() as u32);
        self.late.iter().for_each(|&n| out.u32(n));
        out.u32(self.replies);
        out.table(&self.cues, |out, (a, b), &n| {
            out.u32(a);
            out.u32(b);
            out.u32(n);
        });
        self.pack_pairs(out);
        out.table(&self.answers, |out, (a, b), answers| {
            out.u32(a);
            out.u32(b);
            out.u32(answers.len() as u32);
            for (&token, &n) in answers {
                out.u32(token);
                out.u32(n);
            }
        });
        self.shape.pack(out);
        out.table(&self.taught, |out, (a, b), &w| {
            out.u32(a);
            out.u32(b);
            out.f32s(&[w]);
        });
        out.table(&self.listened, |out, a, after| {
            out.u32(a);
            out.u32(after.len() as u32);
            for (&token, &w) in after {
                out.u32(token);
                out.f32s(&[w]);
            }
        });
        out.u32(self.tones.len() as u32);
        self.tones.iter().flatten().for_each(|t| t.pack(out));
    }

    fn pack_pairs(&self, out: &mut Pack) {
        out.u32(self.paired.len() as u32);
        for &((a, b), n) in &self.paired {
            out.u32(a);
            out.u32(b);
            out.u32(n);
        }
    }

    /// Files before version 5 have no ties to later words, before 6 no kinds
    /// of words and no pairs that answer, before 7 nothing taught, and before
    /// 8 no tones and nothing taught of words after words.
    pub fn unpack(from: &mut Unpack<'_>, version: u8) -> Option<Self> {
        let (far, shape) = (version >= 5, version >= 6);
        let mut voice = Self::default();
        let words = from.u32()?;
        for n in 0..words {
            let word = from.text()?;
            if n >= FIRST_WORD {
                if voice.intern(&word) != n {
                    return None;
                }
            } else if n == 0 {
                voice.intern("");
                voice.ids.clear();
                voice.words.truncate(FIRST_WORD as usize);
                voice.cases.truncate(FIRST_WORD as usize);
                voice.used.truncate(FIRST_WORD as usize);
            }
            voice.cases[n as usize] = Case {
                seen: from.u32()?,
                upper: from.u32()?,
            };
            voice.used[n as usize] = from.u32()?;
        }
        let known = |t: Token| (t < words).then_some(t);
        let followers = |from: &mut Unpack<'_>| {
            let mut f = Followers::default();
            for _ in 0..from.u32()? {
                let token = known(from.u32()?)?;
                let step = Step {
                    count: from.u32()?,
                    asked: from.u32()?,
                    commas: from.u32()?,
                };
                if step.asked > step.count {
                    return None;
                }
                f.add(token, step);
            }
            Some(f)
        };
        for _ in 0..from.u32()? {
            let b = from.u32()?;
            voice.one.insert(b, followers(from)?);
        }
        for _ in 0..from.u32()? {
            let pair = (from.u32()?, from.u32()?);
            voice.two.insert(pair, followers(from)?);
        }
        if far {
            for _ in 0..from.u32()? {
                let pair = (from.u32()?, from.u32()?);
                let mut later = Later {
                    total: from.u32()?,
                    ..Later::default()
                };
                for _ in 0..from.u32()? {
                    later.next.insert(known(from.u32()?)?, from.u32()?);
                }
                voice.far.insert(pair, later);
            }
            for n in 0..from.u32()? {
                known(n)?;
                let met = from.u32()?;
                voice.late.push(met);
                voice.lates = voice.lates.checked_add(met)?;
            }
        }
        voice.replies = from.u32()?;
        for _ in 0..from.u32()? {
            let cue = (from.u32()?, from.u32()?);
            voice.cues.insert(cue, from.u32()?);
        }
        if shape {
            for n in 0..from.u32()? {
                let pair = (known(from.u32()?)?, known(from.u32()?)?);
                if voice.pair(pair) != n | PAIR {
                    return None;
                }
                voice.paired[n as usize].1 = from.u32()?;
            }
        }
        let paired = voice.paired.len() as u32;
        for _ in 0..from.u32()? {
            let cue = (from.u32()?, from.u32()?);
            let mut answers = BTreeMap::new();
            for _ in 0..from.u32()? {
                let answer = from.u32()?;
                if answer & PAIR == 0 {
                    known(answer)?;
                } else if answer ^ PAIR >= paired {
                    return None;
                }
                answers.insert(answer, from.u32()?);
            }
            voice.answers.insert(cue, answers);
        }
        if shape {
            voice.shape = Shape::unpack(from)?;
        }
        if version >= 7 {
            for _ in 0..from.u32()? {
                let (a, b) = (from.u32()?, known(from.u32()?)?);
                if a != ALONE {
                    known(a)?;
                }
                let [w] = from.f32s()?;
                if !w.is_finite() {
                    return None;
                }
                voice.taught.insert((a, b), w);
            }
        }
        if version >= 8 {
            for _ in 0..from.u32()? {
                let a = known(from.u32()?)?;
                let mut after = BTreeMap::new();
                for _ in 0..from.u32()? {
                    let (token, [w]) = (known(from.u32()?)?, from.f32s()?);
                    if !w.is_finite() {
                        return None;
                    }
                    after.insert(token, w);
                }
                voice.listened.insert(a, after);
            }
            for n in 0..from.u32()? {
                known(n)?;
                let tones = [Tone::unpack(from)?, Tone::unpack(from)?];
                let usual = voice.usual_tones.iter_mut().zip(&tones);
                usual.for_each(|(a, b)| a.absorb(b));
                voice.tones.push(tones);
            }
        }
        Some(voice)
    }

    /// The word that announces `thing` most often ("a", "the"), if it is
    /// usually announced.
    pub fn marker(&self, thing: &str) -> Option<&str> {
        let thing = *self.ids.get(&thing.to_lowercase())?;
        let after = |b: Token| {
            let step = self.one.get(&b).and_then(|f| f.next.get(&thing));
            step.map_or(0, |s| s.count)
        };
        let all: u32 = self.one.keys().map(|&b| after(b)).sum();
        ["a", "an", "the"]
            .into_iter()
            .filter_map(|m| Some((after(*self.ids.get(m)?), m)))
            .max()
            .filter(|&(n, _)| n > 0 && n * 3 >= all)
            .map(|(_, m)| m)
    }

    /// Weights held: word orders, and answering ties.
    pub fn size(&self) -> (usize, usize) {
        (
            self.two.values().map(|f| f.next.len()).sum(),
            self.answers.values().map(BTreeMap::len).sum(),
        )
    }

    /// How likely each kind of sentence is to go on with `token`.
    fn chance(
        &self,
        pair: Option<&Followers>,
        single: &Followers,
        b: Token,
        token: Token,
    ) -> Kinds {
        let share = |f: &Followers, k: usize| {
            // At an opening the kind is not settled yet: both share one whole.
            let whole = if opens(b) {
                f64::from(f.total)
            } else {
                f.kinds()[k]
            };
            (whole > 0.0).then(|| f.met(token)[k] / whole)
        };
        std::array::from_fn(|k| {
            let one = share(single, k).unwrap_or(0.0);
            match pair.and_then(|f| share(f, k)) {
                Some(two) => self.fluency.pair * two + (1.0 - self.fluency.pair) * one,
                None => one,
            }
        })
    }

    /// Whether the order of its words makes a sentence a question.
    fn asks(&self, sentence: &[Spoken]) -> bool {
        let (mut a, mut b) = (TURN, TURN);
        let mut kind = Kind([0.5; 2]);
        for word in sentence {
            let Some(&token) = self.ids.get(&word.low) else {
                (a, b) = (b, ALONE);
                continue;
            };
            if let Some(single) = self.one.get(&b) {
                let next = self.chance(self.two.get(&(a, b)), single, b, token);
                if next != [0.0; 2] {
                    kind.hear(opens(b), next.map(|p| p.max(RARE)));
                }
            }
            (a, b) = (b, token);
        }
        kind.0[1] > SURE
    }

    /// What may follow two tokens, with how likely each is there and how
    /// likely once the moment is taken into account.
    fn follow(&self, a: Token, b: Token, gains: &Gains<'_>) -> Vec<Next> {
        let Some(single) = self.one.get(&b) else {
            return Vec::new();
        };
        let pair = self.two.get(&(a, b));
        let mut out: Vec<Next> = single
            .next
            .keys()
            .filter_map(|&token| {
                if !gains.may(token) {
                    return None;
                }
                let alone = self.chance(pair, single, b, token);
                let gain = (gains.of(token) + gains.beside(b, token)).exp();
                Some(Next {
                    token,
                    alone,
                    given: alone.map(|p| p * gain),
                    met: pair.map_or([true; 2], |p| p.met(token).map(|n| n > 0.0)),
                })
            })
            .collect();
        // Shares of one whole again, so that a moment full of telling words
        // does not make every path look good.
        let mut whole: Kinds = std::array::from_fn(|k| out.iter().map(|n| n.given[k]).sum());
        if opens(b) {
            whole = [whole[0] + whole[1]; 2];
        }
        for n in &mut out {
            for (g, w) in n.given.iter_mut().zip(whole) {
                *g /= w.max(f64::MIN_POSITIVE);
            }
        }
        out
    }

    /// The words a reply to this moment would most tellingly hold, with how
    /// much each would say, the most telling at 1.
    fn pick(&self, gains: &Gains<'_>) -> Vec<(Token, f64)> {
        let mut cues = gains.cues.clone();
        cues.sort_by(|a, b| b.0.total_cmp(&a.0));
        let about: BTreeSet<Token> = cues
            .iter()
            .take(PICKED_FROM)
            .flat_map(|(_, answers)| answers.keys().copied())
            .filter(|&t| t & PAIR == 0 && self.tells(t))
            .collect();
        let mut out: Vec<(Token, f64)> = about
            .into_iter()
            .filter_map(|t| {
                let gain = gains.of(t);
                (gain > 0.0).then(|| (t, (self.usual(t) * gain.exp()).min(1.0) * gain))
            })
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out.truncate(PICKED);
        let most = out.first().map_or(1.0, |x| x.1);
        out.iter_mut().for_each(|x| x.1 /= most);
        out
    }

    /// Whether a word says something by itself.
    fn tells(&self, token: Token) -> bool {
        token >= FIRST_WORD && !is_small(&self.words[token as usize])
    }

    /// The share of replies a word, or a pair of them, turns up in.
    fn usual(&self, token: Token) -> f64 {
        let used = if token & PAIR == 0 {
            self.used[token as usize]
        } else {
            self.paired[(token ^ PAIR) as usize].1
        };
        (f64::from(used) + 0.5) / f64::from(self.replies + 1)
    }

    /// How much likelier each picked word is to still be said once a
    /// sentence has come to these two words.
    fn promises(&self, a: Token, b: Token, picked: &[(Token, f64)]) -> Vec<f64> {
        if opens(b) {
            return vec![0.0; picked.len()];
        }
        let next = self.two.get(&(a, b));
        let (pair, met) = if opens(a) {
            let first = (START..FIRST_WORD).filter(|&o| opens(o));
            let met = first.filter_map(|o| Some(self.one.get(&o)?.next.get(&b)?.count));
            ((START, b), met.sum())
        } else {
            ((a, b), next.map_or(0, |f| f.total))
        };
        let far = self.far.get(&pair);
        let met = f64::from(met);
        let promise = |&(t, _): &(Token, f64)| {
            let usual = self.usual(t);
            let soon = next.map_or(0.0, |f| {
                let n = f.next.get(&t).map_or(0, |s| s.count);
                f64::from(n) / f64::from(f.total.max(1))
            });
            let later = far.map_or(0, |l| l.next.get(&t).copied().unwrap_or(0));
            let n = soon * met + f64::from(later);
            let p = (n + PROMISE_DOUBT * usual) / (met + PROMISE_DOUBT);
            (p.min(1.0) / usual).ln()
        };
        picked.iter().map(promise).collect()
    }

    /// What a remark comes to for whoever answers it.
    fn hears(&self, moment: &Moment<'_>) -> Heard {
        let words: BTreeSet<Token> = self
            .tokens(moment, moment.text)
            .into_iter()
            .flatten()
            .collect();
        let share = LISTENED / (words.len().max(1) as f64).sqrt();
        let mut calls_for: HashMap<Token, f64> = HashMap::new();
        for after in words.iter().filter_map(|w| self.listened.get(w)) {
            for (&token, &w) in after {
                *calls_for.entry(token).or_default() += share * f64::from(w);
            }
        }
        let (mut draws, mut all) = (0.0, 0.0);
        for token in self.spoken(moment.text) {
            let Some(tones) = self.tones.get(token as usize) else {
                continue;
            };
            let met = f64::from(tones[DREW].count.max(1));
            let tells = (f64::from(self.replies.max(1)) / met).ln().max(0.0);
            draws += tells * tones[DREW].lean(&self.usual_tones[DREW], DRAWS_DOUBT)[0];
            all += tells;
        }
        let reads = f64::from(moment.felt.v) - 128.0;
        Heard {
            words,
            calls_for,
            // People answer much more evenly than they are spoken to.
            glad: reads / 100.0 + draws / f64::max(all, 1e-9) / 10.0,
        }
    }

    /// How well a word suits the feeling of a remark, by the feelings it has
    /// answered before: above 0 if they were alike, below if opposite.
    fn tone(&self, token: Token, heard: &Heard) -> Option<f64> {
        let tone = &self.tones.get(token as usize)?[ANSWERED];
        let lean = || tone.lean(&self.usual_tones[ANSWERED], ANSWERS_DOUBT)[0];
        (tone.count >= TONE_LEAST).then(|| lean() / 20.0 * heard.glad)
    }

    /// How well the words of a reply suit the feeling of the remark.
    pub fn attuned(&self, moment: &Moment<'_>, text: &str) -> f64 {
        let heard = self.hears(moment);
        let words: BTreeSet<Token> = self.tokens(moment, text).into_iter().flatten().collect();
        let tones: Vec<f64> = words.iter().filter_map(|&t| self.tone(t, &heard)).collect();
        tones.iter().sum::<f64>() / tones.len().max(1) as f64
    }

    /// What was taught of going on from one word to the next in answer to
    /// what was heard, and how well the next suits the feeling of it.
    fn told(&self, before: Token, token: Token, heard: &Heard) -> f64 {
        let of = |m| self.taught.get(&m).map_or(0.0, |&w| f64::from(w));
        let (word, tone) = if token == STOP {
            (0.0, 0.0)
        } else {
            let called = heard.calls_for.get(&token).copied().unwrap_or(0.0);
            let tone = self.tone(token, heard).unwrap_or(0.0);
            (of((ALONE, token)) + called, tone)
        };
        self.fluency.taught * (word + of((before, token))) + self.fluency.tone * tone
    }

    fn worth(&self, given: f64, alone: f64, words: usize) -> f64 {
        (given - self.fluency.bland * alone) / words.max(1) as f64
    }

    /// A reply as tokens, its closing marks among them. `None` is a word
    /// never met.
    fn tokens(&self, moment: &Moment<'_>, text: &str) -> Vec<Option<Token>> {
        let value = given(moment.text, moment.names);
        let own = own_name(text, moment.names);
        let mut tokens = Vec::new();
        for (sentence, kind) in parse(text) {
            tokens.extend(sentence.iter().map(|w| {
                if value.as_ref() == Some(&w.low) {
                    Some(VALUE)
                } else if own.as_ref() == Some(&w.low) {
                    Some(OWN)
                } else {
                    self.ids.get(&w.low).copied()
                }
            }));
            tokens.push(Some(1 + kind as Token));
        }
        tokens
    }

    /// The words of a reply and the joins between them, each once.
    fn makings(&self, moment: &Moment<'_>, text: &str) -> BTreeSet<(Token, Token)> {
        let mut out = BTreeSet::new();
        let mut before = Some(TURN);
        for token in self.tokens(moment, text).into_iter().chain([Some(STOP)]) {
            out.extend(token.filter(|&t| t != STOP).map(|t| (ALONE, t)));
            out.extend(before.zip(token));
            before = token;
        }
        out
    }

    /// What was taught of the words and joins of a reply, whatever they
    /// answer, and what was taught of its words after those of the remark.
    fn went(&self, makings: &BTreeSet<(Token, Token)>, heard: &Heard) -> [f64; 2] {
        let mut sums = [0.0; 2];
        for making in makings {
            sums[0] += self.taught.get(making).map_or(0.0, |&w| f64::from(w));
            if let (ALONE, word) = making {
                sums[1] += heard.calls_for.get(word).copied().unwrap_or(0.0);
            }
        }
        sums.map(|sum| sum / (makings.len().max(1) as f64).sqrt())
    }

    /// How well the words and joins of a reply have gone over before, by
    /// what the mind was told of its replies: after anything, and beyond
    /// that after a remark with these words.
    pub fn taught(&self, moment: &Moment<'_>, text: &str) -> [f64; 2] {
        self.went(&self.makings(moment, text), &self.hears(moment))
    }

    /// What marks on several replies to one moment change: words and joins of
    /// good ones gain what those of bad ones lose, the more so the further
    /// the mind was from choosing right. `worth` is what each is worth to it
    /// by everything else it weighs. Returned beside the changes is how much
    /// more, or less, often each reply should have been chosen.
    pub fn lesson(
        &self,
        moment: &Moment<'_>,
        drafts: &[Marked],
        worth: &[f64],
        rate: f64,
    ) -> (Changes, Vec<f64>) {
        let deserves = |d: &Marked| match (d.good, d.best) {
            (true, true) => 1.0,
            (true, false) => MERELY_GOOD,
            (false, _) => 0.0,
        };
        let heard = self.hears(moment);
        let deserved: f64 = drafts.iter().map(deserves).sum();
        let makings: Vec<_> = drafts
            .iter()
            .map(|d| self.makings(moment, &d.text))
            .collect();
        let all: Vec<f64> = makings
            .iter()
            .zip(worth)
            .map(|(m, w)| w + self.went(m, &heard).iter().sum::<f64>())
            .collect();
        let most = all.iter().copied().fold(f64::MIN, f64::max);
        let shares: Vec<f64> = all.iter().map(|x| (x - most).exp()).collect();
        let whole: f64 = shares.iter().sum();
        let mut changes: BTreeMap<(Token, Token), f64> = BTreeMap::new();
        let mut moves = Vec::new();
        for ((draft, makings), share) in drafts.iter().zip(&makings).zip(shares) {
            let wanted = deserves(draft) / deserved;
            moves.push(wanted - share / whole);
            let by = rate * (wanted - share / whole) / (makings.len().max(1) as f64).sqrt();
            for &making in makings {
                *changes.entry(making).or_default() += by;
            }
        }
        let forgets = |held: Option<&f32>| rate * FORGET * held.map_or(0.0, |&w| f64::from(w));
        let share = LISTENED / (heard.words.len().max(1) as f64).sqrt();
        let mut listened = Vec::new();
        for (&(_, token), by) in changes.iter().filter(|((a, _), _)| *a == ALONE) {
            for &word in &heard.words {
                let held = self.listened.get(&word).and_then(|after| after.get(&token));
                listened.push((word, token, (by * share - forgets(held)) as f32));
            }
        }
        for (making, by) in &mut changes {
            *by -= forgets(self.taught.get(making));
        }
        for word in drafts.iter().flat_map(|d| &d.wrong) {
            if let Some(&t) = self.ids.get(&word.to_lowercase()) {
                *changes.entry((ALONE, t)).or_default() -= rate * CROSSED;
            }
        }
        let makings = changes.into_iter().map(|((a, b), by)| (a, b, by as f32));
        let makings = makings.collect();
        (Changes { makings, listened }, moves)
    }

    /// Make the changes of a lesson worked out by `by`, which may know the
    /// words under other numbers.
    pub fn learn(&mut self, changes: &Changes, by: Option<&[String]>) {
        let mut to = |t: Token| match by {
            Some(words) if t >= FIRST_WORD && t != ALONE => self.intern(&words[t as usize]),
            _ => t,
        };
        let mut known = |changes: &[(Token, Token, f32)]| -> Vec<(Token, Token, f32)> {
            let known = changes.iter().map(|&(a, b, by)| (to(a), to(b), by));
            known.collect()
        };
        let (makings, listened) = (known(&changes.makings), known(&changes.listened));
        for (a, b, change) in makings {
            *self.taught.entry((a, b)).or_default() += change;
        }
        for (word, token, change) in listened {
            let after = self.listened.entry(word).or_default();
            *after.entry(token).or_default() += change;
        }
    }

    /// The words it knows, by number.
    pub fn words(&self) -> &[String] {
        &self.words
    }

    /// How likely `text` is as a reply to the moment, and how likely it is
    /// after anything at all, in log-likelihood over the words that could
    /// be weighed, and how many those were.
    pub fn weigh(&self, moment: &Moment<'_>, text: &str) -> (f64, f64, usize) {
        let value = given(moment.text, moment.names);
        let gains = Gains::new(self, moment, value.as_deref());
        let (mut a, mut b) = (TURN, TURN);
        let (mut with, mut without, mut words) = (0.0, 0.0, 0);
        let mut kinds = [Kind([0.5; 2]); 2];
        let mut tokens = self.tokens(moment, text);
        tokens.push(Some(STOP));
        for token in tokens {
            let Some(token) = token else {
                (a, b) = (b, ALONE);
                continue;
            };
            let next = self.follow(a, b, &gains);
            if let Some(n) = next.iter().find(|n| n.token == token) {
                let given = kinds[0].hear(opens(b), n.given.map(|p| p.max(RARE)));
                let alone = kinds[1].hear(opens(b), n.alone.map(|p| p.max(RARE)));
                with += given.ln();
                without += alone.ln();
                words += 1;
            }
            (a, b) = (b, token);
        }
        (with, without, words)
    }

    /// How well a finished reply answers the moment as a whole: how much
    /// likelier each two words side by side in it are there than anywhere,
    /// averaged, so that length earns nothing and one part that clashes with
    /// what was said brings all of it down.
    ///
    /// Putting words in order needs doubt, or rare ties lead it astray. A
    /// finished reply can be judged more finely, and has to be: "cancer" and
    /// "rejected" are rare, and say the most. Where two words have not been
    /// side by side often enough to tell, the second speaks for itself.
    pub fn answering(&self, moment: &Moment<'_>, text: &str) -> f64 {
        let value = given(moment.text, moment.names);
        let cues = self.telling(moment, value.as_deref());
        let told: f64 = cues.iter().map(|c| c.0).sum();
        let mut parts: BTreeSet<Token> = BTreeSet::new();
        let mut before = Some(TURN);
        {
            for token in self.tokens(moment, text) {
                let pair = before.zip(token).and_then(|p| self.pairs.get(&p));
                let told = pair.filter(|&&p| self.paired[(p ^ PAIR) as usize].1 >= PAIR_LEAST);
                let alone = token.filter(|&t| self.used[t as usize] >= CUE_LEAST);
                parts.extend(told.copied().or(alone));
                before = token;
            }
        }
        if parts.is_empty() || told <= 0.0 {
            return 0.0;
        }
        let gain = |part: &Token| -> f64 {
            let usual = self.usual(*part);
            let each = cues.iter().map(|(tells, answers, met)| {
                let n = f64::from(answers.get(part).copied().unwrap_or(0));
                tells * ((n + FINE_DOUBT * usual) / (met + FINE_DOUBT) / usual).ln()
            });
            each.sum::<f64>() / told
        };
        parts.iter().map(gain).sum::<f64>() / parts.len() as f64
    }

    /// How likely each step from two words to the next is in a reply, by
    /// logarithm, sentence by sentence.
    fn joins(&self, moment: &Moment<'_>, text: &str) -> Vec<Vec<f64>> {
        let (mut a, mut b) = (TURN, TURN);
        let mut out = vec![Vec::new()];
        for token in self.tokens(moment, text) {
            let token = token.unwrap_or(ALONE);
            let met = |f: Option<&Followers>| {
                f.map_or((0.0, 0.0), |f| {
                    let n = f.next.get(&token).map_or(0, |s| s.count);
                    (f64::from(n), f64::from(f.total))
                })
            };
            let (n, all) = met(self.one.get(&b));
            let one = (n + JOIN_DOUBT * RARE) / (all + JOIN_DOUBT);
            let (n, all) = met(self.two.get(&(a, b)));
            let two = (n + JOIN_DOUBT * one) / (all + JOIN_DOUBT);
            out.last_mut().expect("never empty").push(two.ln());
            if opens(token) {
                out.push(Vec::new());
            }
            (a, b) = (b, token);
        }
        out.retain(|sentence| !sentence.is_empty());
        out
    }

    /// How well a reply holds together: the log-likelihood of its least
    /// likely step from two words to the next. A sentence is as sound as its
    /// weakest join, and "look at!" is one bad join among good ones.
    pub fn holds(&self, moment: &Moment<'_>, text: &str) -> f64 {
        let joins = self.joins(moment, text);
        joins.into_iter().flatten().fold(0.0, f64::min)
    }

    /// How worn the most worn sentence of a reply is: how often it would
    /// have come up by itself in everything heard, by logarithm, and 0 if
    /// never. No sentence is kept to tell this by. It is what the steps from
    /// word to word come to, so a saying shows itself. Everyone says "Sounds
    /// fun!", so only a sentence of some length can be worn.
    pub fn worn(&self, moment: &Moment<'_>, text: &str) -> f64 {
        let heard = f64::from(self.replies.max(1)).ln();
        let joins = self.joins(moment, text);
        let long = joins.iter().filter(|s| s.len() > BRIEF + 1);
        let come_up = long.map(|s| heard + s.iter().sum::<f64>());
        come_up.fold(0.0, f64::max)
    }

    /// Up to `limit` replies to a moment with how well each answers it,
    /// best first.
    pub fn speak(&self, moment: &Moment<'_>, limit: usize) -> Vec<(f64, String)> {
        struct Path<'a> {
            tokens: Vec<Token>,
            given: f64,
            alone: f64,
            /// How well every word belongs with the rest of its sentence.
            whole: f64,
            /// What the pairs of the sentence so far lead to, all but the
            /// last pair, which word order has already weighed.
            earlier: Vec<&'a Later>,
            /// The kinds its sentence has gone through.
            before: Before,
            /// How far it leads to the words picked.
            toward: f64,
            /// What kind of sentence it is in, with the moment and without.
            kinds: [Kind; 2],
            pulled: bool,
        }
        let value = given(moment.text, moment.names);
        let gains = Gains::new(self, moment, value.as_deref());
        let heard = self.hears(moment);
        let conversing = !gains.cues.is_empty();
        let start = if conversing { TURN } else { START };
        let mut live = vec![Path {
            tokens: vec![start, start],
            given: 0.0,
            alone: 0.0,
            whole: 0.0,
            earlier: Vec::new(),
            before: Before::NOTHING,
            toward: 0.0,
            kinds: [Kind([0.5; 2]); 2],
            pulled: false,
        }];
        let mut done: Vec<(f64, Vec<Token>)> = Vec::new();
        let picked = self.pick(&gains);
        let all = picked.iter().map(|x| x.1).sum::<f64>().max(1e-9);
        let mut promises: HashMap<(Token, Token), Vec<f64>> = HashMap::new();
        // The share of what a reply tells that is what it was to tell, so
        // that saying more is not by itself saying better.
        let tells = |tokens: &[Token]| {
            let said = picked.iter().filter(|(t, _)| tokens.contains(t));
            let telling = tokens.iter().filter(|&&t| self.tells(t)).count();
            self.fluency.picked * said.map(|x| x.1).sum::<f64>() / (telling + 1) as f64
        };
        // Many paths end in the same two words.
        let mut follow: HashMap<(Token, Token), Vec<Next>> = HashMap::new();
        for _ in 0..=MAX_WORDS {
            let mut grown: Vec<Path<'_>> = Vec::new();
            for path in &live {
                let n = path.tokens.len();
                let (a, b) = (path.tokens[n - 2], path.tokens[n - 1]);
                if (1..STOP).contains(&b) && !conversing {
                    if path.pulled && n - 3 >= MIN_WORDS {
                        let worth = self.worth(path.given + path.whole, path.alone, n - 2);
                        done.push((worth, path.tokens[2..].to_vec()));
                    }
                    continue;
                }
                let next = follow.entry((a, b)).or_insert_with(|| {
                    let mut next = self.follow(a, b, &gains);
                    for n in &mut next {
                        for k in (0..2).filter(|&k| !n.met[k]) {
                            (n.given[k], n.alone[k]) = (0.0, 0.0);
                        }
                    }
                    next.retain(|n| n.met != [false; 2]);
                    next
                });
                let mut ways: Vec<(f64, f64, [Kind; 2], Token)> = Vec::new();
                for next in next.iter() {
                    let mut kinds = path.kinds;
                    let with = kinds[0].hear(opens(b), next.given);
                    let without = kinds[1].hear(opens(b), next.alone);
                    if with <= 0.0 || without <= 0.0 {
                        continue;
                    }
                    let (given, alone) = (path.given + with.ln(), path.alone + without.ln());
                    let taught = self.told(b, next.token, &heard);
                    if next.token == STOP {
                        let worth = self.worth(given + path.whole + taught, alone, n - 1);
                        done.push((worth + tells(&path.tokens), path.tokens[2..].to_vec()));
                        continue;
                    }
                    let said = &path.tokens[2..];
                    // "the" comes round again at once; a telling word does not.
                    let small = is_small(&self.words[next.token as usize]);
                    let since = if small { 2 } else { 10 };
                    let lately = &said[said.len().saturating_sub(since)..];
                    if (next.token > STOP && lately.contains(&next.token))
                        || said.windows(3).any(|w| w == [a, b, next.token])
                    {
                        continue;
                    }
                    ways.push((given + taught, alone, kinds, next.token));
                }
                ways.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.3.cmp(&y.3)));
                ways.truncate(ATTENDED);
                for (given, alone, kinds, token) in ways {
                    let belongs = self.belongs(&path.earlier, token);
                    let kind = self.shape.kind(token);
                    let clash = if self.shape.is_sorted() {
                        self.shape.clash(&path.before, kind)
                    } else {
                        0.0
                    };
                    let mut tokens = path.tokens.clone();
                    tokens.push(token);
                    let ahead = promises
                        .entry((b, token))
                        .or_insert_with(|| self.promises(b, token, &picked));
                    let toward: f64 = picked
                        .iter()
                        .zip(ahead)
                        .map(|(&(t, says), ahead)| {
                            says * if tokens.contains(&t) {
                                -self.usual(t).ln()
                            } else {
                                *ahead
                            }
                        })
                        .sum();
                    let mut earlier = Vec::new();
                    if token > STOP && !opens(b) {
                        earlier.clone_from(&path.earlier);
                        let pair = if opens(a) { (START, b) } else { (a, b) };
                        earlier.extend(self.far.get(&pair));
                    }
                    grown.push(Path {
                        tokens,
                        given,
                        alone,
                        whole: path.whole
                            + self.fluency.whole * belongs
                            + self.fluency.shape * clash,
                        earlier,
                        before: if opens(token) {
                            Before::NOTHING
                        } else {
                            path.before.then(kind)
                        },
                        toward: self.fluency.toward * toward / all,
                        kinds,
                        pulled: path.pulled || gains.pulls(token),
                    });
                }
            }
            // What people would likely say, and holds together, is kept; which
            // of it answers this remark and not just any is asked of the
            // finished replies.
            let worth = |p: &Path<'_>| p.given + p.whole + p.toward;
            grown.sort_by(|a, b| {
                worth(b)
                    .total_cmp(&worth(a))
                    .then_with(|| a.tokens.cmp(&b.tokens))
            });
            let mut openings: HashMap<[Token; 2], usize> = HashMap::new();
            grown.retain(|p| {
                let [_, _, first, second, ..] = p.tokens[..] else {
                    return true;
                };
                let kept = openings.entry([first, second]).or_default();
                *kept += 1;
                *kept <= SAME_OPENING
            });
            // Paths that say a picked word are kept beside the likeliest.
            let mut places = vec![PLACES; picked.len()];
            let mut at = 0;
            grown.retain(|p| {
                at += 1;
                let mut kept = at <= BEAM;
                for (place, (t, _)) in places.iter_mut().zip(&picked) {
                    if *place > 0 && p.tokens.contains(t) {
                        *place -= 1;
                        kept = true;
                    }
                }
                kept
            });
            live = grown;
        }
        done.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut met: HashSet<Vec<Token>> = HashSet::new();
        done.retain(|(_, tokens)| {
            // Drafts that differ only in how they close are one draft.
            met.insert(tokens.iter().copied().filter(|&t| t >= STOP).collect())
        });
        // Each picked word gets a few drafts of its own, or every draft would
        // be a way of saying the likeliest thing.
        if !picked.is_empty() {
            let mut had: HashMap<Option<Token>, usize> = HashMap::new();
            done.retain(|(_, tokens)| {
                let about = picked.iter().map(|x| x.0).find(|t| tokens.contains(t));
                let had = had.entry(about).or_default();
                *had += 1;
                *had <= EACH
            });
        }
        done.truncate(limit);
        done.into_iter()
            .map(|(score, tokens)| (score, self.write(&tokens, value.as_deref(), moment)))
            .collect()
    }

    fn write(&self, tokens: &[Token], value: Option<&str>, moment: &Moment<'_>) -> String {
        let mut text = String::new();
        let mut opening = true;
        let mut context = (TURN, TURN);
        for &token in tokens {
            if (1..STOP).contains(&token) {
                text.push(ENDS[(token - 1) as usize]);
                opening = true;
            } else {
                let word = match token {
                    VALUE => value.unwrap_or(""),
                    OWN => moment.own_name.unwrap_or(""),
                    _ => self.words[token as usize].as_str(),
                };
                let step = self
                    .two
                    .get(&context)
                    .and_then(|f| f.next.get(&token))
                    .copied()
                    .unwrap_or_default();
                if !opening && step.commas * 2 > step.count {
                    text.push(',');
                }
                if !text.is_empty() {
                    text.push(' ');
                }
                let case = self.cases[token as usize];
                if opening || token == VALUE || token == OWN || case.upper * 2 > case.seen {
                    let mut chars = word.chars();
                    text.extend(chars.next().into_iter().flat_map(char::to_uppercase));
                    text.push_str(chars.as_str());
                } else {
                    text.push_str(word);
                }
                opening = false;
            }
            context = (context.1, token);
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn say(voice: &Voice, text: &str, v: u8) -> Vec<String> {
        let moment = Moment {
            text,
            felt: Vadugwi {
                v,
                ..Vadugwi::NEUTRAL
            },
            earlier: None,
            pull: &HashMap::new(),
            own_name: Some("Clanker"),
            names: &Names::new(),
        };
        voice.speak(&moment, 3).into_iter().map(|d| d.1).collect()
    }

    /// Five hundred words that each answer glad or sorry remarks, and five
    /// hundred that each draw glad or sorry replies. Every one has to be
    /// known for what it is, though a remark with a drawing word in it reads
    /// as nothing much, and as well after being learned in two halves and
    /// saved.
    #[test]
    fn words_learn_the_feelings_they_answer_and_draw() {
        let at = |v| Vadugwi {
            v,
            ..Vadugwi::NEUTRAL
        };
        let names = Names::new();
        let (mut whole, mut half, mut rest) =
            (Voice::default(), Voice::default(), Voice::default());
        for round in 0..20 {
            let part = if round < 10 { &mut half } else { &mut rest };
            for n in 0..500_u32 {
                let glad = n.is_multiple_of(2);
                let (felt, reads) = if glad { (190, 160) } else { (70, 100) };
                for voice in [&mut whole, &mut *part] {
                    let answer = format!("answer{n}x");
                    voice.reply(None, "so", at(felt), &answer, at(128), &names);
                    let draw = format!("draw{n}x");
                    voice.reply(None, &draw, at(128), "right", at(reads), &names);
                }
            }
        }
        half.absorb(&rest);
        let mut packed = Pack::default();
        half.pack(&mut packed);
        let again = Voice::unpack(&mut Unpack(&packed.0), 8).unwrap();
        let pull = HashMap::new();
        for n in 0..500_u32 {
            let attuned = |voice: &Voice, said: &str, v: u8, reply: u32| {
                let moment = Moment {
                    text: said,
                    felt: at(v),
                    earlier: None,
                    pull: &pull,
                    own_name: None,
                    names: &names,
                };
                voice.attuned(&moment, &format!("answer{reply}x"))
            };
            let side = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
            for v in [30, 90, 160, 220] {
                let to = if v > 128 { side } else { -side };
                assert!(attuned(&whole, "hm", v, n) * to > 0.0, "{n} at {v}");
            }
            let draws = format!("draw{n}x");
            for reply in [0, 1] {
                let to = if reply == 0 { side } else { -side };
                let felt = attuned(&whole, &draws, 128, reply);
                assert!(felt * to > 0.0, "{draws} {reply} {felt}");
                let same = attuned(&again, &draws, 128, reply);
                assert!((felt - same).abs() < 1e-9, "{felt} {same}");
            }
        }
    }

    /// "It is" tells, "what is it" asks, with or without the mark, and the
    /// two are not run together into "I'm not sure what is it?".
    #[test]
    fn it_tells_asking_from_telling() {
        let mut voice = Voice::default();
        let names = Names::new();
        for (before, text) in [
            ("I found something", "What is it?"),
            ("Can you help", "Sure, what is it?"),
            ("Is that yours", "I'm not sure what it is."),
            ("Is that yours", "It is."),
            ("Look at this", "I know what it is."),
            ("Look at this", "Where is it?"),
        ] {
            for _ in 0..8 {
                voice.reply(
                    None,
                    before,
                    Vadugwi::NEUTRAL,
                    text,
                    Vadugwi::NEUTRAL,
                    &names,
                );
            }
        }
        let asks = |text: &str| voice.asks(&parse(text)[0].0);
        for text in ["what is it", "where is it.", "sure, what is it"] {
            assert!(asks(text), "{text}");
        }
        for text in ["it is", "i know what it is", "I'm not sure what it is"] {
            assert!(!asks(text), "{text}");
        }
        for before in [
            "Can you help",
            "Is that yours",
            "I found something",
            "Look at this",
        ] {
            for said in say(&voice, before, 128) {
                for sentence in said.split_inclusive(['.', '?']) {
                    let order = sentence.contains("is it");
                    assert_eq!(order, sentence.ends_with('?'), "{before}: {said}");
                }
            }
        }
    }

    /// Replies are learned from pairs of turns, a given name is said back
    /// whoever gives it, and the feeling of a remark chooses the reply.
    #[test]
    fn it_learns_which_words_answer_which() {
        let mut voice = Voice::default();
        let names = Names::new();
        let at = |v| Vadugwi {
            v,
            ..Vadugwi::NEUTRAL
        };
        for name in ["Ashley", "Tom", "Priya", "Lee", "Omar", "Ines", "Kofi"] {
            voice.reply(
                None,
                &format!("My name is {name}."),
                at(128),
                &format!("Nice to meet you, {name}!"),
                at(128),
                &names,
            );
            voice.reply(
                None,
                "How are you?",
                at(128),
                "I'm well, thanks!",
                at(128),
                &names,
            );
            voice.reply(
                None,
                "My dog ran off",
                at(60),
                "I'm sorry to hear that.",
                at(100),
                &names,
            );
            voice.reply(
                None,
                "My dog came home",
                at(200),
                "I'm glad to hear that!",
                at(180),
                &names,
            );
        }
        assert_eq!(
            say(&voice, "my name is robin", 128)[0],
            "Nice to meet you, Robin!"
        );
        assert_eq!(say(&voice, "how are you?", 128)[0], "I'm well, thanks!");
        assert_eq!(say(&voice, "my cat", 60)[0], "I'm sorry to hear that.");
        assert_eq!(say(&voice, "my cat", 200)[0], "I'm glad to hear that!");
    }

    /// Two things people say share a middle, so step by step nothing is wrong
    /// with running one into the other. Weighed as a whole it falls apart,
    /// however many subjects there are and however far apart the ends are.
    #[test]
    fn two_sentences_run_together_fall_apart() {
        let mut voice = Voice::default();
        let names = Names::new();
        let subjects = ["bread", "tea", "rope", "paint", "string", "soap", "glue"];
        for (n, thing) in subjects.iter().enumerate() {
            let other = subjects[(n + 3) % subjects.len()];
            for _ in 0..12 {
                for text in [
                    "What do you have?".to_owned(),
                    format!("Do you have any {thing}?"),
                    format!("Do you have any {thing} and some {other} for the shop?"),
                    "Who said that you have to go?".to_owned(),
                ] {
                    voice.reply(
                        None,
                        "Come in",
                        Vadugwi::NEUTRAL,
                        &text,
                        Vadugwi::NEUTRAL,
                        &names,
                    );
                }
            }
        }
        let belongs = |voice: &Voice, text: &str| {
            let (sentence, kind) = &parse(text)[0];
            let mut whole = vec![START];
            whole.extend(sentence.iter().map(|w| voice.ids[&w.low]));
            whole.push(1 + *kind as Token);
            let pairs: Vec<Option<&Later>> = whole
                .windows(2)
                .map(|p| voice.far.get(&(p[0], p[1])))
                .collect();
            let scores = (3..whole.len()).map(|at| {
                let earlier: Vec<&Later> = pairs[..at - 2].iter().copied().flatten().collect();
                voice.belongs(&earlier, whole[at])
            });
            scores.sum::<f64>() / whole.len() as f64
        };
        for thing in subjects {
            for tail in ["", " and some soap for the shop"] {
                let good = belongs(&voice, &format!("Do you have any {thing}{tail}?"));
                let bad = belongs(&voice, &format!("What do you have any {thing}{tail}?"));
                assert!(good > bad, "{thing}{tail}: {good} against {bad}");
            }
        }
        let run_on = |s: &String| s.contains("What do you have any");
        assert!(!say(&voice, "Come in", 128).iter().any(run_on));

        // What the weights say survives being let fade, saved and joined.
        voice.fade(2);
        let mut packed = Pack::default();
        voice.pack(&mut packed);
        let again = Voice::unpack(&mut Unpack(&packed.0), 8).unwrap();
        let mut joined = Voice::default();
        joined.absorb(&again);
        let text = "Do you have any rope and some tea for the shop?";
        assert_eq!(belongs(&voice, text), belongs(&again, text));
        assert_eq!(belongs(&voice, text), belongs(&joined, text));
    }
}
