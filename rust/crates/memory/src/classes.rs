//! How the engine has classed each word, counted.

use std::collections::{BTreeMap, HashMap};

use clanker_vadugwi::{Class, Phase, Sorted};

use crate::codec::{Pack, Unpack};

struct Held {
    phase: Phase,
    counts: BTreeMap<Class, u32>,
}

/// For every word met: its phase, and how often it was each class. A word
/// is not one class for good: "fine" is rest after "I'm" and plain elsewhere.
#[derive(Default)]
pub(crate) struct Classes(HashMap<String, Held>);

impl Classes {
    fn add(&mut self, word: &str, phase: Phase, class: Class, n: u32) {
        let held = self.0.entry(word.to_owned()).or_insert_with(|| Held {
            phase,
            counts: BTreeMap::new(),
        });
        held.phase = phase;
        *held.counts.entry(class).or_default() += n;
    }

    pub fn learn(&mut self, words: &[Sorted]) {
        for w in words {
            self.add(&w.word, w.phase, w.class, 1);
        }
    }

    pub fn phase(&self, word: &str) -> Option<Phase> {
        self.0.get(word).map(|h| h.phase)
    }

    /// Every class a word has been, most often first.
    pub fn of(&self, word: &str) -> Vec<(Class, u32)> {
        let mut out: Vec<(Class, u32)> = self
            .0
            .get(word)
            .into_iter()
            .flat_map(|h| h.counts.iter().map(|(&c, &n)| (c, n)))
            .collect();
        out.sort_by_key(|&(c, n)| (std::cmp::Reverse(n), c));
        out
    }

    pub fn absorb(&mut self, other: &Classes) {
        for (word, held) in &other.0 {
            for (&class, &n) in &held.counts {
                self.add(word, held.phase, class, n);
            }
        }
    }

    pub fn pack(&self, out: &mut Pack) {
        let words: BTreeMap<_, _> = self.0.iter().collect();
        out.u32(words.len() as u32);
        for (word, held) in words {
            out.text(word);
            out.u32(held.phase as u32);
            out.u32(held.counts.len() as u32);
            for (&class, &n) in &held.counts {
                out.u32(class as u32);
                out.u32(n);
            }
        }
    }

    pub fn unpack(from: &mut Unpack<'_>) -> Option<Self> {
        let mut classes = Self::default();
        for _ in 0..from.u32()? {
            let word = from.text()?;
            let phase = *Phase::ALL.get(from.u32()? as usize)?;
            for _ in 0..from.u32()? {
                let class = *Class::ALL.get(from.u32()? as usize)?;
                classes.add(&word, phase, class, from.u32()?);
            }
        }
        Some(classes)
    }
}
