//! What is learned survives restarts, crashes and damage, exactly.

use std::fs;
use std::path::{Path, PathBuf};

use clanker_dynamics::Params;
use clanker_memory::{Cue, MemoryStore, OpenError};
use clanker_testkit::SplitMix64;
use clanker_vadugwi::{Class, Phase, Reading, Sorted, Vadugwi};

const WORDS: [&str; 24] = [
    "wood", "statue", "shop", "river", "boat", "storm", "garden", "rose", "winter", "stove",
    "letter", "sister", "train", "city", "music", "guitar", "bread", "oven", "horse", "field",
    "doctor", "fever", "window", "rain",
];

fn fresh(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir.join("mind.words")
}

fn open(path: &Path) -> MemoryStore {
    let mut store = MemoryStore::open(path).unwrap();
    store.flush_each_write(false);
    store
}

/// A made-up sentence with a reading for every word.
fn sentence(rng: &mut SplitMix64) -> (String, Reading) {
    let n = 3 + rng.below(6) as usize;
    let words: Vec<&str> = (0..n)
        .map(|_| WORDS[rng.below(WORDS.len() as u64) as usize])
        .collect();
    let sorted = words
        .iter()
        .map(|w| Sorted {
            word: (*w).to_owned(),
            class: Class::ALL[rng.below(27) as usize],
            phase: Phase::ALL[w.len() % 3],
        })
        .collect();
    let reading = Reading {
        felt: Vadugwi::from_bytes(rng.next_bytes7()),
        words: sorted,
    };
    (format!("the {}.", words.join(" ")), reading)
}

/// Everything the store will tell about what it holds.
fn told(store: &MemoryStore) -> String {
    let mut out = format!(
        "{} {:?} {}\n",
        store.len(),
        store.ties(),
        store.understood()
    );
    for word in WORDS {
        out += &format!(
            "{:?}\n{:?}\n",
            store.entry(word),
            store.links(word, None, 30)
        );
    }
    for who in store.people() {
        out += &format!(
            "{who} {} {:?}\n",
            store.remarks_by(who),
            store.about(who, 9)
        );
        for text in ["the wood and the river", "is it a letter?", "rain"] {
            let cue = Cue {
                text,
                felt: Vadugwi::NEUTRAL,
                earlier: None,
                state: Vadugwi::NEUTRAL,
                target: Vadugwi::NEUTRAL,
            };
            let recalled = store.recall(who, &cue, 9, &Params::default());
            out += &format!("{recalled:?}\n{:?}\n", store.speak(&cue, &recalled, 5));
        }
    }
    out
}

/// Teach `turns` turns of three people, reopening whenever `reopen` says to
/// and settling whenever `settle` does.
fn teach(
    path: &Path,
    turns: u64,
    reopen: impl Fn(u64) -> bool,
    settle: impl Fn(u64) -> bool,
) -> MemoryStore {
    let mut rng = SplitMix64::new(0x570);
    let mut store = open(path);
    for n in 0..turns {
        let who = ["ana", "brian", "chidi"][(n % 3) as usize];
        let (before, felt) = sentence(&mut rng);
        let (text, reading) = sentence(&mut rng);
        let after = Vadugwi::from_bytes(rng.next_bytes7());
        let said = (before.as_str(), felt.felt);
        store
            .hear(who, Some(&before), Some(said), &text, &reading, after)
            .unwrap();
        if settle(n) {
            store.settle().unwrap();
        }
        if reopen(n) {
            drop(store);
            store = open(path);
        }
    }
    store
}

/// 1,500 turns learned in one sitting, or with a restart after every 37th,
/// or settled every 101st and restarted every 53rd, leave the same mind.
#[test]
fn restarts_and_settling_change_nothing() {
    let whole = teach(&fresh("whole"), 1500, |_| false, |_| false);
    let expected = told(&whole);
    assert!(expected.len() > 20_000);
    let restarted = teach(&fresh("restarted"), 1500, |n| n % 37 == 0, |_| false);
    assert_eq!(told(&restarted), expected);
    let settled = teach(&fresh("settled"), 1500, |n| n % 53 == 0, |n| n % 101 == 0);
    assert_eq!(told(&settled), expected);
}

/// The machine dies after the settled file is written but before the fresh
/// one is cleared. Nothing is counted twice.
#[test]
fn a_crash_while_settling_counts_nothing_twice() {
    let path = fresh("crash");
    let mut store = teach(&path, 300, |_| false, |n| n == 150);
    let expected = told(&store);
    let left = path.with_extension("fresh");
    let before = fs::read(&left).unwrap();
    store.settle().unwrap();
    drop(store);
    fs::write(&left, before).unwrap();
    assert_eq!(told(&open(&path)), expected);
}

/// Any single flipped bit and any cut in either file is refused, never
/// read as something else and never a panic.
#[test]
fn damage_is_refused() {
    let path = fresh("damage");
    drop(teach(&path, 60, |_| false, |n| n == 30));
    let mut rng = SplitMix64::new(0xDA);
    for file in [path.clone(), path.with_extension("fresh")] {
        let good = fs::read(&file).unwrap();
        for n in 0..1500 {
            let mut bad = good.clone();
            let at = rng.below(good.len() as u64) as usize;
            if n % 3 == 0 {
                bad.truncate(at);
            } else {
                bad[at] ^= 1 << rng.below(8);
            }
            fs::write(&file, &bad).unwrap();
            assert!(
                matches!(MemoryStore::open(&path), Err(OpenError::Damaged(_))),
                "{file:?} damaged at {at} was accepted"
            );
        }
        fs::write(&file, good).unwrap();
    }
    MemoryStore::open(&path).unwrap();
}
