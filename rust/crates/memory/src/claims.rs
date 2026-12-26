//! Statements and questions as the same shape.
//!
//! "My name is Robin" ties an owner, a thing and a value. "What is your
//! name?" is that shape with the value missing, so answering it is filling
//! the hole.

use std::collections::HashMap;

/// The thing that tells one person from another.
pub(crate) const NAME: &str = "name";

/// Whose thing it is, from where the one talking stands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Owner {
    /// The one talking: "my".
    Speaker,
    /// The one talked to: "your".
    Listener,
}

/// An owner, a thing, and what it is said to be: one word each, so what is
/// kept is a tie between words and never a piece of a sentence.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Claim {
    /// Whose it is.
    pub owner: Owner,
    /// The thing: "name", "sister".
    pub thing: String,
    /// The word that ties them: "is", "are", "was", "were".
    pub verb: String,
    /// The word for what it is, as written.
    pub value: String,
}

/// What a question leaves open.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Ask {
    /// What someone's thing is: "what is your name?"
    Value(Owner, String),
    /// Who someone is: "who are you?"
    Who(Owner),
    /// How someone is: "how are you?"
    State(Owner),
}

/// How often each value has been met filling the name slot.
pub(crate) type Names = HashMap<String, u32>;

struct Word {
    low: String,
    raw: String,
    /// Whether a new clause can start here.
    fresh: bool,
}

const LEADS: &[&str] = &[
    "hey", "hi", "hello", "yo", "oh", "well", "okay", "ok", "yeah", "yes", "there", "so", "and",
    "but", "no", "actually", "sorry", "btw", "also",
];
const BEING: &[&str] = &["is", "are", "was", "were"];
const STOPS: &[&str] = &[
    "and", "but", "or", "because", "so", "if", "what", "who", "how", "why", "when", "where", "not",
    "never", "do", "does", "did", "can", "is", "are", "was", "were", "am", "i", "you", "in", "on",
    "at", "of", "to", "for", "from", "with", "by", "that", "than",
];
const EXPANDED: &[(&str, &[&str])] = &[
    ("i'm", &["I", "am"]),
    ("im", &["I", "am"]),
    ("you're", &["you", "are"]),
    ("youre", &["you", "are"]),
    ("what's", &["what", "is"]),
    ("whats", &["what", "is"]),
    ("who's", &["who", "is"]),
    ("where's", &["where", "is"]),
    ("name's", &["name", "is"]),
];

fn words(sentence: &str) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::new();
    let mut fresh = true;
    for chunk in sentence.split_whitespace() {
        let raw = chunk
            .replace('\u{2019}', "'")
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_owned();
        let low = raw.to_lowercase();
        if !low.is_empty() {
            match EXPANDED.iter().find(|(short, _)| *short == low) {
                Some((_, long)) => {
                    for (n, w) in long.iter().enumerate() {
                        out.push(Word {
                            low: w.to_lowercase(),
                            raw: (*w).to_owned(),
                            fresh: fresh && n == 0,
                        });
                    }
                    fresh = false;
                }
                None => {
                    let lead = fresh && LEADS.contains(&low.as_str());
                    out.push(Word { low, raw, fresh });
                    fresh = lead;
                }
            }
        }
        fresh |= chunk.ends_with([',', ';', ':', '-']);
    }
    out
}

/// The sentences of a remark, each with whether it closes as a question.
fn split(text: &str) -> impl Iterator<Item = (Vec<Word>, bool)> + '_ {
    text.split_inclusive(['.', '!', '?', '\n'])
        .map(|s| (words(s), s.trim_end().ends_with('?')))
        .filter(|(w, _)| !w.is_empty())
}

fn owner(word: &str) -> Option<Owner> {
    match word {
        "my" => Some(Owner::Speaker),
        "your" => Some(Owner::Listener),
        _ => None,
    }
}

/// Everything a remark states about the one talking or the one talked to.
pub(crate) fn claims(text: &str, names: &Names) -> Vec<Claim> {
    let mut out = Vec::new();
    for (words, question) in split(text) {
        if question {
            continue;
        }
        for at in 0..words.len() {
            if !words[at].fresh {
                continue;
            }
            let rest = &words[at + 1..];
            let found = if let Some(owner) = owner(&words[at].low) {
                owned(owner, rest)
            } else {
                match (words[at].low.as_str(), rest.first().map(|w| &*w.low)) {
                    ("i", Some("am")) => called(Owner::Speaker, &rest[1..], names),
                    ("you", Some("are")) => called(Owner::Listener, &rest[1..], names),
                    _ => None,
                }
            };
            out.extend(found);
        }
    }
    out
}

fn owned(owner: Owner, rest: &[Word]) -> Option<Claim> {
    let k = rest.iter().position(|w| BEING.contains(&w.low.as_str()))?;
    if k == 0 || k > 3 || rest[..k].iter().any(|w| STOPS.contains(&w.low.as_str())) {
        return None;
    }
    let thing = rest[k - 1].low.clone();
    let value: Vec<&Word> = rest[k + 1..]
        .iter()
        .take_while(|w| !w.fresh && !STOPS.contains(&w.low.as_str()))
        .collect();
    // "a very good nurse" is headed by its last word, "Robin Lee" by its first.
    let head = if thing == NAME {
        value.first()
    } else {
        value.last()
    }?;
    Some(Claim {
        owner,
        verb: rest[k].low.clone(),
        value: head.raw.clone(),
        thing,
    })
}

/// "I'm Robin": one word alone, written as a name or already met as one.
fn called(owner: Owner, rest: &[Word], names: &Names) -> Option<Claim> {
    let word = rest.first()?;
    if rest.get(1).is_some_and(|w| !w.fresh) || STOPS.contains(&word.low.as_str()) {
        return None;
    }
    let capital = word.raw.chars().next().is_some_and(char::is_uppercase)
        && word.raw.chars().any(char::is_lowercase);
    if !capital && names.get(&word.low).is_none_or(|&n| n < 2) {
        return None;
    }
    Some(Claim {
        owner,
        thing: NAME.to_owned(),
        verb: "is".to_owned(),
        value: word.raw.clone(),
    })
}

/// What a remark asks for, when it asks about the two people talking.
pub(crate) fn ask(text: &str) -> Option<Ask> {
    split(text).filter_map(|(w, mark)| ask_one(&w, mark)).last()
}

fn ask_one(words: &[Word], mark: bool) -> Option<Ask> {
    let from = words
        .iter()
        .position(|w| !LEADS.contains(&w.low.as_str()))?;
    let words = &words[from..];
    let low: Vec<&str> = words.iter().map(|w| &*w.low).collect();
    let who = |w: &str| match w {
        "i" => Some(Owner::Speaker),
        "you" => Some(Owner::Listener),
        _ => None,
    };
    if let ["who" | "how", "am" | "are" | "have", person, tail @ ..] = low.as_slice() {
        if let Some(owner) = who(person) {
            if low[0] == "who" && tail.is_empty() {
                return Some(Ask::Who(owner));
            }
            let plain = |w: &&str| {
                matches!(
                    *w,
                    "doing" | "feeling" | "been" | "today" | "tonight" | "now"
                )
            };
            if low[0] == "how" && tail.iter().all(plain) {
                return Some(Ask::State(owner));
            }
        }
    }
    let at = low.iter().position(|w| owner(w).is_some())?;
    let thing = &words[at + 1..];
    let open = match low[..at] {
        ["what" | "who" | "where", "is" | "are" | "was" | "were"] => true,
        [.., "know" | "remember" | "recall"] => mark,
        [.., "me"] => low[0] == "tell" || low[0] == "remind",
        _ => false,
    };
    let plain = !thing.is_empty()
        && thing.len() <= 3
        && !thing.iter().any(|w| STOPS.contains(&w.low.as_str()));
    let head = thing.last().filter(|_| open && plain)?;
    Some(Ask::Value(owner(low[at])?, head.low.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(text: &str) -> Option<(Owner, String, String)> {
        let names = Names::from([("robin".to_owned(), 5)]);
        claims(text, &names)
            .into_iter()
            .next()
            .map(|c| (c.owner, c.thing, c.value))
    }

    #[test]
    fn statements_tie_an_owner_a_thing_and_a_value() {
        use Owner::{Listener, Speaker};
        for (text, owner, thing, value) in [
            ("My name is Robin.", Speaker, "name", "Robin"),
            ("hey, my name's robin", Speaker, "name", "robin"),
            ("Hi there! I'm Ashley.", Speaker, "name", "Ashley"),
            ("i'm robin", Speaker, "name", "robin"),
            ("Your name is Clanker", Listener, "name", "Clanker"),
            ("my sister is a nurse", Speaker, "sister", "nurse"),
            ("My name is Robin Lee.", Speaker, "name", "Robin"),
            (
                "my brother is a very good cook in Ohio",
                Speaker,
                "brother",
                "cook",
            ),
            (
                "My favorite color is blue, I think",
                Speaker,
                "color",
                "blue",
            ),
        ] {
            assert_eq!(
                one(text),
                Some((owner, thing.into(), value.into())),
                "{text}"
            );
        }
        for text in [
            "What? That can't be your name.",
            "What is your name?",
            "i am tired",
            "I'm a student.",
            "my name is not robin",
            "so, you really are slow",
        ] {
            assert_eq!(one(text), None, "{text}");
        }
    }

    #[test]
    fn questions_leave_one_place_open() {
        use Owner::{Listener, Speaker};
        for (text, want) in [
            (
                "What is your name?",
                Some(Ask::Value(Listener, "name".into())),
            ),
            ("whats my name", Some(Ask::Value(Speaker, "name".into()))),
            (
                "do you remember my name?",
                Some(Ask::Value(Speaker, "name".into())),
            ),
            ("Hi, who are you?", Some(Ask::Who(Listener))),
            ("who am i", Some(Ask::Who(Speaker))),
            ("Hi, how are you?", Some(Ask::State(Listener))),
            ("how are you doing today?", Some(Ask::State(Listener))),
            ("What do you think of my hat?", None),
            ("how are you going to fix it?", None),
            ("My name is Robin.", None),
        ] {
            assert_eq!(ask(text), want, "{text}");
        }
    }
}
