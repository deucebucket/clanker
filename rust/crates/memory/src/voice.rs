//! How the words it has met follow one another, and how to put new
//! sentences together from that.
//!
//! Every remark and passage is also a sequence. The voice counts which word
//! follows which pair and which single word, and composes by searching for
//! sequences that are likely under those counts while being pulled toward
//! the words a moment calls for. Nothing here knows grammar: a composed
//! sentence is only ever a path through word orders that were actually
//! heard or read.

use std::collections::HashMap;

use crate::passages::full_stop_ends;

use clanker_vadugwi::Vadugwi;

type Token = u32;
const START: Token = 0;
/// One end token per way a sentence can close: `.`, `?`, `!`.
const ENDS: [char; 3] = ['.', '?', '!'];
const FIRST_WORD: Token = 1 + ENDS.len() as Token;

/// Paths kept alive at each step of the search.
const BEAM: usize = 48;
/// Continuations tried from each path.
const BRANCH: usize = 12;
/// Longest sentence composed, in words.
const MAX_WORDS: usize = 14;
/// Shortest sentence worth saying.
const MIN_WORDS: usize = 4;
/// Length past which every further word costs.
const EASY_WORDS: usize = 9;
const WORD_COST: f64 = 0.15;
/// Weight of the two-word context against the one-word context. Leaning
/// only on the longer one would replay sentences; the shorter one is what
/// lets two memories join.
const PAIR_WEIGHT: f64 = 0.8;
/// Bonus for a step that has mostly been taken in sentences that read like
/// the wanted reply.
const FEELING_STEP: f64 = 1.5;

#[derive(Default)]
pub(crate) struct Voice {
    ids: HashMap<String, Token>,
    words: Vec<String>,
    after_one: HashMap<Token, Followers>,
    after_two: HashMap<(Token, Token), Followers>,
    /// `answers[k][j]`: how often a remark ending in `ENDS[k]` was followed,
    /// in the same conversation, by one whose first sentence ends in
    /// `ENDS[j]`.
    answers: [[u32; 3]; 3],
}

/// What has followed one context, in everything the mind has heard or read.
#[derive(Default)]
struct Followers {
    total: u32,
    next: Vec<Follower>,
}

struct Follower {
    token: Token,
    count: u32,
    /// Sum, over the sentences this step was taken in, of how each read.
    feeling: [f32; 6],
}

impl Followers {
    fn add(&mut self, token: Token, felt: &[f32; 6]) {
        self.total += 1;
        let at = match self.next.iter().position(|f| f.token == token) {
            Some(at) => at,
            None => {
                self.next.push(Follower {
                    token,
                    count: 0,
                    feeling: [0.0; 6],
                });
                self.next.len() - 1
            }
        };
        self.next[at].count += 1;
        for (sum, x) in self.next[at].feeling.iter_mut().zip(felt) {
            *sum += x;
        }
    }

    fn chance(&self, token: Token) -> f64 {
        let n = self
            .next
            .iter()
            .find(|f| f.token == token)
            .map_or(0, |f| f.count);
        f64::from(n) / f64::from(self.total)
    }
}

/// The sentences of a text: their words in order, lowercased, and which of
/// [`ENDS`] closed each (a sentence with no closing mark counts as `.`).
fn parse(text: &str) -> Vec<(Vec<String>, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut push = |piece: &str, kind: usize| {
        let words: Vec<String> = piece
            .split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '\u{2019}'))
            .map(|w| w.replace('\u{2019}', "'").trim_matches('\'').to_lowercase())
            .filter(|w| !w.is_empty())
            .collect();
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

/// The words of a text in order, lowercased, split into sentences.
pub(crate) fn sentences(text: &str) -> impl Iterator<Item = Vec<String>> {
    parse(text).into_iter().map(|(words, _)| words)
}

/// How the last sentence of a text closes, as an index into [`ENDS`].
pub(crate) fn closing(text: &str) -> Option<usize> {
    parse(text).last().map(|&(_, kind)| kind)
}

impl Voice {
    /// Learn the word order of `text`, which read as `felt`. `answering` is
    /// how the remark before it in the same conversation closed.
    pub fn add(&mut self, text: &str, felt: Vadugwi, answering: Option<usize>) {
        if self.words.is_empty() {
            self.words = vec![String::new(); FIRST_WORD as usize];
        }
        let raw = felt.to_raw();
        let felt: [f32; 6] = std::array::from_fn(|k| raw[k] as f32);
        for (n, (sentence, kind)) in parse(text).into_iter().enumerate() {
            if let (0, Some(asked)) = (n, answering) {
                self.answers[asked][kind] += 1;
            }
            let (mut one, mut two) = (START, START);
            let tokens: Vec<Token> = sentence.into_iter().map(|w| self.intern(w)).collect();
            for token in tokens.into_iter().chain([1 + kind as Token]) {
                self.after_one.entry(two).or_default().add(token, &felt);
                self.after_two
                    .entry((one, two))
                    .or_default()
                    .add(token, &felt);
                (one, two) = (two, token);
            }
        }
    }

    fn intern(&mut self, word: String) -> Token {
        if let Some(&id) = self.ids.get(&word) {
            return id;
        }
        let id = self.words.len() as Token;
        self.ids.insert(word.clone(), id);
        self.words.push(word);
        id
    }

    /// Up to `limit` sentences, best first.
    ///
    /// `pull` gives each word a bonus for belonging to the moment; a
    /// sentence must contain at least one such word. Each step is also
    /// favoured when the sentences it was taken in read like `wanted`, and
    /// the sentence closes the way remarks have tended to close after one
    /// that closed like `answering`: what follows a question is mostly not
    /// another question.
    pub fn compose(
        &self,
        pull: &HashMap<String, f64>,
        wanted: Vadugwi,
        answering: usize,
        limit: usize,
    ) -> Vec<String> {
        let pull: HashMap<Token, f64> = pull
            .iter()
            .filter_map(|(w, &p)| self.ids.get(w).map(|&id| (id, p)))
            .collect();
        let wanted = wanted.to_raw();
        let asked: f64 = self.answers[answering]
            .iter()
            .map(|&n| f64::from(n) + 1.0)
            .sum();
        let close = |kind: usize| ((f64::from(self.answers[answering][kind]) + 1.0) / asked).ln();

        struct Path {
            tokens: Vec<Token>,
            score: f64,
            pulled: bool,
        }
        let mut live = vec![Path {
            tokens: Vec::new(),
            score: 0.0,
            pulled: false,
        }];
        let mut done: Vec<(f64, Vec<Token>, usize)> = Vec::new();

        for _ in 0..=MAX_WORDS {
            let mut grown: Vec<Path> = Vec::new();
            for path in &live {
                let n = path.tokens.len();
                let two = if n >= 1 { path.tokens[n - 1] } else { START };
                let one = if n >= 2 { path.tokens[n - 2] } else { START };
                let Some(single) = self.after_one.get(&two) else {
                    continue;
                };
                let pair = self.after_two.get(&(one, two));
                let mut options: Vec<(Token, f64)> = single
                    .next
                    .iter()
                    .filter(|f| {
                        f.token < FIRST_WORD
                            || !path.tokens.contains(&f.token)
                            || !pull.contains_key(&f.token)
                    })
                    .map(|f| {
                        let p = PAIR_WEIGHT * pair.map_or(0.0, |p| p.chance(f.token))
                            + (1.0 - PAIR_WEIGHT) * single.chance(f.token);
                        let apart: f64 = (0..6)
                            .map(|k| {
                                (f64::from(f.feeling[k]) / f64::from(f.count) - wanted[k]).powi(2)
                            })
                            .sum::<f64>()
                            .sqrt();
                        let fit = FEELING_STEP * (-apart / 64.0).exp();
                        (
                            f.token,
                            p.ln() + fit + pull.get(&f.token).copied().unwrap_or(0.0),
                        )
                    })
                    .collect();
                options.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                for (token, gain) in options.into_iter().take(BRANCH) {
                    if token < FIRST_WORD {
                        let kind = (token - 1) as usize;
                        if n >= MIN_WORDS && path.pulled {
                            let long = n.saturating_sub(EASY_WORDS) as f64 * WORD_COST;
                            let score = (path.score + gain + close(kind)) / (n + 1) as f64 - long;
                            done.push((score, path.tokens.clone(), kind));
                        }
                    } else if n < MAX_WORDS {
                        let mut tokens = path.tokens.clone();
                        tokens.push(token);
                        grown.push(Path {
                            tokens,
                            score: path.score + gain,
                            pulled: path.pulled || pull.get(&token).is_some_and(|&p| p > 0.0),
                        });
                    }
                }
            }
            grown.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.tokens.cmp(&b.tokens))
            });
            grown.truncate(BEAM);
            live = grown;
        }

        done.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        done.dedup_by(|a, b| a.1 == b.1);
        done.truncate(limit);
        done.into_iter()
            .map(|(_, tokens, kind)| {
                let words: Vec<&str> = tokens
                    .iter()
                    .map(|&t| self.words[t as usize].as_str())
                    .collect();
                let mut text = words.join(" ");
                if let Some(first) = text.chars().next() {
                    text.replace_range(..first.len_utf8(), &first.to_uppercase().to_string());
                }
                text.push(ENDS[kind]);
                text
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_keep_their_closing_marks() {
        let parsed = parse("Why did it break? I don't know. Fix it! and then");
        let kinds: Vec<usize> = parsed.iter().map(|p| p.1).collect();
        assert_eq!(kinds, [1, 0, 2, 0]);
        assert_eq!(parsed[1].0, ["i", "don't", "know"]);
        assert_eq!(closing("are you there?"), Some(1));
        assert_eq!(closing("..."), None);
    }

    /// A question is answered with a statement once the voice has heard
    /// conversations go that way, and steps are chosen by the feeling of
    /// the sentences they came from.
    #[test]
    fn it_learns_how_to_close_and_which_steps_feel_right() {
        let glad = Vadugwi {
            v: 220,
            ..Vadugwi::NEUTRAL
        };
        let grim = Vadugwi {
            v: 30,
            ..Vadugwi::NEUTRAL
        };
        let mut voice = Voice::default();
        for _ in 0..20 {
            voice.add("how is the old garden doing?", Vadugwi::NEUTRAL, None);
            voice.add("the old garden is full of flowers.", glad, Some(1));
            voice.add("the old garden is full of weeds.", grim, Some(1));
            voice.add(
                "is the old garden full of flowers?",
                Vadugwi::NEUTRAL,
                Some(0),
            );
        }
        let pull = HashMap::from([("garden".to_owned(), 1.0)]);
        let bright = voice.compose(&pull, glad, 1, 1);
        let bleak = voice.compose(&pull, grim, 1, 1);
        assert_eq!(bright, ["The old garden is full of flowers."]);
        assert_eq!(bleak, ["The old garden is full of weeds."]);
        assert!(voice.compose(&pull, glad, 0, 1)[0].ends_with('?'));
    }
}
