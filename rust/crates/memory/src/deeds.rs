//! Who did what to what, as ties between single words.
//!
//! "I built a table out of wood" ties *built* to *table*, and to *wood* by
//! way of *of*. "What did I build?" is the same shape with one place open.

use std::collections::BTreeMap;

use crate::codec::{Pack, Unpack};
use crate::tagger::{Parsed, Part};

/// For each action, what it landed on, by the word that tied it in (empty
/// when it landed directly). A later telling replaces an earlier one.
#[derive(Default)]
pub(crate) struct Deeds {
    told: u32,
    held: BTreeMap<String, BTreeMap<String, (u32, String)>>,
}

fn by_speaker(parsed: &Parsed) -> bool {
    matches!(parsed.actor.as_deref(), Some("i" | "we" | "i've"))
}

/// Whether two words look like forms of one word: "built" and "build".
/// Forms that share too little ("went", "go") are not recognised.
fn alike(a: &str, b: &str) -> bool {
    let shared = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
    let longer = a.chars().count().max(b.chars().count());
    a == b || (shared >= 3 && shared * 5 >= longer * 3)
}

impl Deeds {
    /// Learn what the one talking says they did.
    pub fn learn(&mut self, parsed: &Parsed) {
        let denied = |w: &str| w.ends_with("n't") || matches!(w, "cant" | "dont" | "wont");
        if parsed.question
            || !by_speaker(parsed)
            || parsed
                .words
                .iter()
                .any(|t| t.part == Part::Not || denied(&t.word))
        {
            return;
        }
        let Some(action) = &parsed.action else { return };
        for thing in &parsed.things {
            let Some(head) = thing.words.last() else {
                continue;
            };
            self.told += 1;
            let via = thing.via.clone().unwrap_or_default();
            self.held
                .entry(action.clone())
                .or_default()
                .insert(via, (self.told, head.clone()));
        }
    }

    /// The action and the thing that fill the place left open by "what did
    /// I build?". The latest told, when several would.
    pub fn fill(&self, asked: &Parsed) -> Option<(&str, &str)> {
        let opens = asked.words.iter().find(|t| t.part != Part::Opener)?;
        if opens.word != "what" || !by_speaker(asked) || !asked.things.is_empty() {
            return None;
        }
        let action = asked.action.as_deref()?;
        self.held
            .iter()
            .filter(|(told, _)| alike(told, action))
            .filter_map(|(told, things)| things.get("").map(|(n, thing)| (n, told, thing)))
            .max()
            .map(|(_, told, thing)| (told.as_str(), thing.as_str()))
    }

    pub fn absorb(&mut self, later: Deeds) {
        for (action, things) in later.held {
            let held = self.held.entry(action).or_default();
            for (via, (n, thing)) in things {
                held.insert(via, (self.told + n, thing));
            }
        }
        self.told += later.told;
    }

    pub fn pack(&self, out: &mut Pack) {
        out.u32(self.told);
        out.u32(self.held.len() as u32);
        for (action, things) in &self.held {
            out.text(action);
            out.u32(things.len() as u32);
            for (via, (n, thing)) in things {
                out.text(via);
                out.u32(*n);
                out.text(thing);
            }
        }
    }

    pub fn unpack(from: &mut Unpack<'_>) -> Option<Self> {
        let mut deeds = Self {
            told: from.u32()?,
            ..Self::default()
        };
        for _ in 0..from.u32()? {
            let action = from.text()?;
            let mut things = BTreeMap::new();
            for _ in 0..from.u32()? {
                things.insert(from.text()?, (from.u32()?, from.text()?));
            }
            deeds.held.insert(action, things);
        }
        Some(deeds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tagger::{tag, Kinds};

    #[test]
    fn a_question_is_the_same_shape_with_one_place_open() {
        let kinds = Kinds::default();
        let mut deeds = Deeds::default();
        for told in [
            "I built a table out of wood.",
            "I painted the fence",
            "I didn't build a boat",
            "you built a wall",
            "did I build a shed?",
        ] {
            deeds.learn(&tag(told, &kinds));
        }
        let ask =
            |deeds: &Deeds, q: &str| deeds.fill(&tag(q, &kinds)).map(|(a, t)| format!("{a} {t}"));
        assert_eq!(ask(&deeds, "What did I build?").unwrap(), "built table");
        assert_eq!(
            ask(&deeds, "hey, what did I paint?").unwrap(),
            "painted fence"
        );
        for open in ["What did I break?", "What did you build?", "I build"] {
            assert_eq!(ask(&deeds, open), None, "{open}");
        }
        let mut later = Deeds::default();
        later.learn(&tag("I built a chair", &kinds));
        deeds.absorb(later);
        assert_eq!(ask(&deeds, "What did I build?").unwrap(), "built chair");
    }
}
