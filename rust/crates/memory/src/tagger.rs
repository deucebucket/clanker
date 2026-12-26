//! Sorting a sentence into its parts.
//!
//! A small closed set of words is known outright: the ones every sentence
//! is held together with ("hey", "do", "you", "at", "the"). Every other
//! word is labelled by where it stands, and each time a word is met in a
//! spot that leaves no doubt, that is counted. The counts settle the spots
//! that do leave doubt, so the more the mind reads, the better it sorts.

use std::collections::HashMap;

use crate::codec::{Pack, Unpack};

/// The job a word is doing in a sentence.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Part {
    /// Gets attention before the sentence starts: "hey".
    Opener,
    /// The one talking: "i", "my".
    Speaker,
    /// The one talked to: "you".
    Listener,
    /// Someone or something else already known: "she", "it".
    Other,
    /// Carries the action without being it: "do", "was", "can".
    Helper,
    /// Announces a thing: "the", "a", "this".
    Marker,
    /// Ties what follows to the rest: "at", "with".
    Link,
    /// Joins two statements: "and", "because".
    Joiner,
    /// Asks: "who", "why".
    Asker,
    /// When or how often: "times", "always", "yesterday".
    When,
    /// Turns the statement around: "not".
    Not,
    /// What is done.
    Action,
    /// Who or what: a person, place or object.
    Thing,
    /// What something is like.
    Describer,
}

impl Part {
    /// A short lowercase name.
    pub fn name(self) -> &'static str {
        match self {
            Part::Opener => "opener",
            Part::Speaker => "speaker",
            Part::Listener => "listener",
            Part::Other => "other",
            Part::Helper => "helper",
            Part::Marker => "marker",
            Part::Link => "link",
            Part::Joiner => "joiner",
            Part::Asker => "asker",
            Part::When => "when",
            Part::Not => "not",
            Part::Action => "action",
            Part::Thing => "thing",
            Part::Describer => "describer",
        }
    }
}

const CLOSED: &[(Part, &[&str])] = &[
    (
        Part::Opener,
        &[
            "hey", "hi", "hello", "yo", "oh", "well", "okay", "ok", "hmm", "um", "uh", "yeah",
            "yes", "nah", "please", "thanks",
        ],
    ),
    (
        Part::Speaker,
        &[
            "i", "me", "my", "mine", "myself", "i'm", "im", "i've", "i'll", "i'd", "we", "us",
            "our",
        ],
    ),
    (
        Part::Listener,
        &["you", "your", "yours", "yourself", "you're", "youre"],
    ),
    (
        Part::Other,
        &[
            "he", "him", "his", "she", "her", "hers", "they", "them", "their", "it", "its",
            "someone", "everyone", "nobody", "anybody", "somebody",
        ],
    ),
    (
        Part::Helper,
        &[
            "do",
            "does",
            "did",
            "can",
            "could",
            "will",
            "would",
            "should",
            "shall",
            "may",
            "might",
            "must",
            "am",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "don't",
            "dont",
            "doesn't",
            "didn't",
            "can't",
            "cant",
            "won't",
            "wont",
            "wouldn't",
            "couldn't",
            "shouldn't",
            "isn't",
            "aren't",
            "wasn't",
            "weren't",
        ],
    ),
    (
        Part::Marker,
        &[
            "the", "a", "an", "this", "that", "these", "those", "some", "any", "every", "each",
        ],
    ),
    (
        Part::Link,
        &[
            "at", "in", "on", "out", "to", "from", "with", "of", "for", "about", "by", "near",
            "under", "over", "into", "through", "after", "before", "during", "between", "like",
        ],
    ),
    (
        Part::Joiner,
        &[
            "and", "or", "but", "because", "if", "while", "so", "than", "then",
        ],
    ),
    (
        Part::Asker,
        &["who", "what", "when", "where", "why", "how", "which"],
    ),
    (
        Part::When,
        &[
            "time",
            "times",
            "once",
            "twice",
            "always",
            "often",
            "sometimes",
            "again",
            "today",
            "tonight",
            "yesterday",
            "tomorrow",
            "now",
            "ever",
            "still",
            "already",
        ],
    ),
    (Part::Not, &["not", "never", "no"]),
];

/// Helpers that say what something is, so a describer may follow.
const BEING: &[&str] = &[
    "am", "is", "are", "was", "were", "be", "been", "being", "isn't", "aren't", "wasn't", "weren't",
];
/// Words that own what follows, and so announce a thing as a marker does.
const OWNERS: &[&str] = &["my", "our", "your", "his", "her", "their", "its"];

fn closed(word: &str) -> Option<Part> {
    CLOSED
        .iter()
        .find(|(_, words)| words.contains(&word))
        .map(|&(part, _)| part)
}

/// One word and the job it was found doing.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Tagged {
    /// The word, lowercased.
    pub word: String,
    /// Its job here.
    pub part: Part,
    /// Whether where it stood left no doubt. Only these are learned from.
    pub sure: bool,
}

/// A thing as it was said, with the word that tied it in.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Phrase {
    /// The link it came after, if any: the "at" of "at the log cabin".
    pub via: Option<String>,
    /// Its words in order; the last is the thing itself.
    pub words: Vec<String>,
}

/// A sentence sorted into its parts.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Parsed {
    /// Every word with its job.
    pub words: Vec<Tagged>,
    /// Whether it asks something.
    pub question: bool,
    /// The word that opened it.
    pub opener: Option<String>,
    /// Who or what acts.
    pub actor: Option<String>,
    /// What is done.
    pub action: Option<String>,
    /// The things after the action: what it lands on, where, with what.
    pub things: Vec<Phrase>,
    /// When or how often.
    pub when: Vec<String>,
}

/// What the mind has counted about words it was never told the job of.
#[derive(Default)]
pub struct Kinds {
    /// For each word: times surely seen as an action, a thing, a describer.
    counts: HashMap<String, [u32; 3]>,
}

fn slot(part: Part) -> Option<usize> {
    match part {
        Part::Action => Some(0),
        Part::Thing => Some(1),
        Part::Describer => Some(2),
        _ => None,
    }
}

impl Kinds {
    /// Count every word of `parsed` that stood where there was no doubt.
    pub fn learn(&mut self, parsed: &Parsed) {
        for tagged in parsed.words.iter().filter(|t| t.sure) {
            if let Some(k) = slot(tagged.part) {
                self.counts.entry(tagged.word.clone()).or_default()[k] += 1;
            }
        }
    }

    /// What a word could be, most often first, with how often it was
    /// surely seen as each. Empty for a word never met in a clear spot.
    pub fn could_be(&self, word: &str) -> Vec<(Part, u32)> {
        let Some(counts) = self.counts.get(word) else {
            return Vec::new();
        };
        let mut out: Vec<(Part, u32)> = [Part::Action, Part::Thing, Part::Describer]
            .into_iter()
            .zip(*counts)
            .filter(|&(_, n)| n > 0)
            .collect();
        out.sort_by_key(|a| std::cmp::Reverse(a.1));
        out
    }

    pub(crate) fn pack(&self, out: &mut Pack) {
        let mut words: Vec<_> = self.counts.iter().collect();
        words.sort_unstable();
        out.u32(words.len() as u32);
        for (word, counts) in words {
            out.text(word);
            counts.iter().for_each(|&n| out.u32(n));
        }
    }

    pub(crate) fn absorb(&mut self, other: &Kinds) {
        for (word, counts) in &other.counts {
            let held = self.counts.entry(word.clone()).or_default();
            held.iter_mut().zip(counts).for_each(|(a, b)| *a += b);
        }
    }

    pub(crate) fn unpack(from: &mut Unpack<'_>) -> Option<Self> {
        let mut kinds = Self::default();
        for _ in 0..from.u32()? {
            let word = from.text()?;
            let counts = [from.u32()?, from.u32()?, from.u32()?];
            kinds.counts.insert(word, counts);
        }
        Some(kinds)
    }

    fn seen(&self, word: &str) -> [u32; 3] {
        self.counts.get(word).copied().unwrap_or_default()
    }
}

/// Sort `text` into its parts, settling doubtful spots with `kinds`.
pub fn tag(text: &str, kinds: &Kinds) -> Parsed {
    let words: Vec<String> = text
        .split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '\u{2019}'))
        .map(|w| w.replace('\u{2019}', "'").trim_matches('\'').to_lowercase())
        .filter(|w| !w.is_empty())
        .collect();
    let known: Vec<Option<Part>> = words.iter().map(|w| closed(w)).collect();
    let n = words.len();
    let mut tags: Vec<Option<(Part, bool)>> = known.iter().map(|k| k.map(|p| (p, true))).collect();

    let mut i = 0;
    while i < n {
        if known[i].is_some() {
            i += 1;
            continue;
        }
        // A run of words the closed set does not cover.
        let mut end = i;
        while end < n && known[end].is_none() {
            end += 1;
        }
        let before = i
            .checked_sub(1)
            .map(|j| (words[j].as_str(), known[j].expect("closed")));
        let after = known.get(end).copied().flatten();
        let announces = |p: Part| {
            matches!(
                p,
                Part::Marker | Part::Speaker | Part::Listener | Part::Other
            )
        };
        let run = &words[i..end];
        let len = run.len();

        // The last word of the run may be the action when a thing or the
        // end follows; counts and the "-ed" ending say whether it is.
        let acts = |word: &str, thing_follows: bool| {
            let seen = kinds.seen(word);
            let action = seen[0]
                + if word.ends_with("ed") { 2 } else { 0 }
                + if thing_follows { 2 } else { 0 };
            let thing = seen[1].max(seen[2]) + 1;
            action > thing
        };
        let thing_follows = after.is_some_and(announces);

        match before {
            // "the log cabin", "my brother": a thing, the last word its head.
            Some((w, p))
                if p == Part::Marker || OWNERS.contains(&w) || (p == Part::Link && w != "to") =>
            {
                let split = len >= 2 && acts(&run[len - 1], thing_follows);
                let head = if split { len - 2 } else { len - 1 };
                for (k, slot) in tags[i..end].iter_mut().enumerate() {
                    *slot = Some(if k < head {
                        (Part::Describer, false)
                    } else if k == head {
                        (Part::Thing, len == 1)
                    } else {
                        (Part::Action, false)
                    });
                }
            }
            // "it was terrible": what follows being is what it is like,
            // unless counts know the word as an action ("was running").
            Some((w, Part::Helper)) if BEING.contains(&w) => {
                let seen = kinds.seen(&run[0]);
                let part = if seen[0] > seen[2] + seen[1] {
                    Part::Action
                } else {
                    Part::Describer
                };
                // One plain word after being is a clear case of a describer.
                let clear = part == Part::Describer
                    && len == 1
                    && !run[0].ends_with("ing")
                    && !run[0].ends_with("ed");
                tags[i] = Some((part, clear));
                for slot in &mut tags[i + 1..end] {
                    *slot = Some((Part::Thing, false));
                }
            }
            // "you remember", "do ... remember", "to fix": an action, then
            // anything left in the run is what it lands on.
            Some((
                _,
                Part::Speaker
                | Part::Listener
                | Part::Other
                | Part::Helper
                | Part::Link
                | Part::Not,
            )) => {
                tags[i] = Some((Part::Action, true));
                for (k, slot) in tags[i + 1..end].iter_mut().enumerate() {
                    *slot = Some(if i + 1 + k == end - 1 {
                        (Part::Thing, false)
                    } else {
                        (Part::Describer, false)
                    });
                }
            }
            // Start of a statement, or after a joiner, opener or asker.
            _ => {
                if len == 1 {
                    let seen = kinds.seen(&run[0]);
                    let part = if seen[0] > seen[1] || (seen[0] == seen[1] && thing_follows) {
                        Part::Action
                    } else {
                        Part::Thing
                    };
                    tags[i] = Some((part, false));
                } else {
                    let split = acts(&run[len - 1], thing_follows);
                    let head = if split { len - 2 } else { len - 1 };
                    for (k, slot) in tags[i..end].iter_mut().enumerate() {
                        *slot = Some(if k < head {
                            (Part::Describer, false)
                        } else if k == head {
                            (Part::Thing, false)
                        } else {
                            (Part::Action, false)
                        });
                    }
                }
            }
        }
        i = end;
    }

    let tagged: Vec<Tagged> = words
        .into_iter()
        .zip(tags)
        .map(|(word, tag)| {
            let (part, sure) = tag.expect("every word is tagged");
            Tagged { word, part, sure }
        })
        .collect();
    outline(text, tagged)
}

fn outline(text: &str, words: Vec<Tagged>) -> Parsed {
    let first = words.iter().find(|t| t.part != Part::Opener);
    let question = text.trim_end().ends_with('?')
        || first.is_some_and(|t| matches!(t.part, Part::Asker))
        || (first.is_some_and(|t| t.part == Part::Helper)
            && words
                .iter()
                .any(|t| matches!(t.part, Part::Speaker | Part::Listener | Part::Other)));
    let opener = words
        .first()
        .filter(|t| t.part == Part::Opener)
        .map(|t| t.word.clone());
    let at = words.iter().position(|t| t.part == Part::Action);
    let action = at.map(|k| words[k].word.clone());
    let actor = words[..at.unwrap_or(words.len())]
        .iter()
        .rev()
        .find(|t| {
            matches!(
                t.part,
                Part::Speaker | Part::Listener | Part::Other | Part::Thing
            )
        })
        .map(|t| t.word.clone());
    let when = words
        .iter()
        .filter(|t| t.part == Part::When)
        .map(|t| t.word.clone())
        .collect();

    let mut things = Vec::new();
    let mut via: Option<String> = None;
    let mut run: Vec<String> = Vec::new();
    for tagged in &words[at.map_or(0, |k| k + 1)..] {
        match tagged.part {
            Part::Describer => run.push(tagged.word.clone()),
            Part::Thing => {
                run.push(tagged.word.clone());
                things.push(Phrase {
                    via: via.take(),
                    words: std::mem::take(&mut run),
                });
            }
            Part::Link => {
                run.clear();
                via = Some(tagged.word.clone());
            }
            Part::Marker | Part::Speaker | Part::Listener | Part::Other => run.clear(),
            _ => {
                run.clear();
                via = None;
            }
        }
    }
    Parsed {
        words,
        question,
        opener,
        actor,
        action,
        things,
        when,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts(parsed: &Parsed) -> Vec<(&str, Part)> {
        parsed
            .words
            .iter()
            .map(|t| (t.word.as_str(), t.part))
            .collect()
    }

    #[test]
    fn the_log_cabin_question_is_sorted_into_its_parts() {
        let parsed = tag(
            "hey, do you remember the times at the log cabin?",
            &Kinds::default(),
        );
        assert_eq!(
            parts(&parsed),
            [
                ("hey", Part::Opener),
                ("do", Part::Helper),
                ("you", Part::Listener),
                ("remember", Part::Action),
                ("the", Part::Marker),
                ("times", Part::When),
                ("at", Part::Link),
                ("the", Part::Marker),
                ("log", Part::Describer),
                ("cabin", Part::Thing),
            ]
        );
        assert!(parsed.question);
        assert_eq!(parsed.opener.as_deref(), Some("hey"));
        assert_eq!(parsed.actor.as_deref(), Some("you"));
        assert_eq!(parsed.action.as_deref(), Some("remember"));
        assert_eq!(parsed.when, ["times"]);
        assert_eq!(
            parsed.things,
            [Phrase {
                via: Some("at".into()),
                words: vec!["log".into(), "cabin".into()]
            }]
        );
    }

    #[test]
    fn a_person_and_an_object_are_both_found() {
        let parsed = tag("The wretch destroyed the cottage.", &Kinds::default());
        assert_eq!(parsed.actor.as_deref(), Some("wretch"));
        assert_eq!(parsed.action.as_deref(), Some("destroyed"));
        assert_eq!(
            parsed.things,
            [Phrase {
                via: None,
                words: vec!["cottage".into()]
            }]
        );
        assert!(!parsed.question);
    }

    #[test]
    fn counting_clear_cases_settles_unclear_ones() {
        let mut kinds = Kinds::default();
        let unclear = "the old statue fell";
        assert_eq!(tag(unclear, &kinds).action, None);
        for clear in [
            "it fell",
            "i fell",
            "they fell",
            "the statue is here",
            "a statue was there",
        ] {
            let parsed = tag(clear, &kinds);
            kinds.learn(&parsed);
        }
        assert_eq!(kinds.could_be("fell"), [(Part::Action, 3)]);
        assert_eq!(kinds.could_be("statue"), [(Part::Thing, 2)]);
        let parsed = tag(unclear, &kinds);
        assert_eq!(parsed.actor.as_deref(), Some("statue"));
        assert_eq!(parsed.action.as_deref(), Some("fell"));
    }
}
