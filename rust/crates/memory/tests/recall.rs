//! Words bring up the words they belong with, feelings and all, and what
//! people say of themselves is kept apart by who said it.

use std::path::{Path, PathBuf};

use clanker_dynamics::Params;
use clanker_memory::{Cue, MemoryStore};
use clanker_testkit::SplitMix64;
use clanker_vadugwi::{Reading, Vadugwi};

fn open(name: &str) -> MemoryStore {
    let path: PathBuf = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    for ext in ["words", "fresh"] {
        let _ = std::fs::remove_file(path.with_extension(ext));
    }
    let mut store = MemoryStore::open(path.with_extension("words")).unwrap();
    store.flush_each_write(false);
    store
}

fn feeling(v: u8) -> Vadugwi {
    Vadugwi {
        v,
        ..Vadugwi::NEUTRAL
    }
}

/// 60 hidden topics of 12 words each, 12,000 sentences drawing mostly from
/// one topic with a third of the words from anywhere. Each word's strongest
/// ties must be to its own topic.
#[test]
fn words_find_the_company_they_keep() {
    let mut rng = SplitMix64::new(0xC0);
    let mut store = open("topics");
    let word = |topic: u64, n: u64| format!("t{topic}w{n}");
    for _ in 0..12_000 {
        let topic = rng.below(60);
        let words: Vec<String> = (0..8)
            .map(|k| {
                if k % 3 == 2 {
                    word(rng.below(60), rng.below(12))
                } else {
                    word(topic, rng.below(12))
                }
            })
            .collect();
        store.read(&words.join(" "), &Reading::from(Vadugwi::NEUTRAL));
    }
    let (mut own, mut all) = (0, 0);
    for topic in 0..60 {
        for n in 0..12 {
            for link in store.links(&word(topic, n), None, 8) {
                all += 1;
                own += usize::from(link.word.starts_with(&format!("t{topic}w")));
            }
        }
    }
    assert_eq!(all, 60 * 12 * 8);
    assert!(own * 100 >= all * 98, "{own} of {all} ties stay in topic");
}

/// "wood" was met in the warm shop and in the fire. Which comes to mind
/// first depends on the mood it is said in.
#[test]
fn the_same_word_leads_elsewhere_in_another_mood() {
    let mut store = open("mood");
    for _ in 0..40 {
        store.read("wood shop grandpa carving", &feeling(210).into());
        store.read("wood fire ash ruin", &feeling(40).into());
        store.read("train city letter", &feeling(128).into());
    }
    let first = |v| store.links("wood", Some(feeling(v)), 3);
    let warm: Vec<String> = first(210).into_iter().map(|l| l.word).collect();
    let bleak: Vec<String> = first(40).into_iter().map(|l| l.word).collect();
    assert!(
        warm.iter()
            .all(|w| ["shop", "grandpa", "carving"].contains(&&**w)),
        "{warm:?}"
    );
    assert!(
        bleak
            .iter()
            .all(|w| ["fire", "ash", "ruin"].contains(&&**w)),
        "{bleak:?}"
    );
    assert_eq!(first(210)[0].feeling.v, 210);
    assert_eq!(first(40)[0].feeling.v, 40);
}

/// 300 people each say their name, a relative's work and what they made,
/// some correcting themselves later. Asked, every one gets their own answer.
#[test]
fn three_hundred_people_get_their_own_answers() {
    const NAMES: [&str; 10] = [
        "Robin", "Brian", "Ana", "Chidi", "Priya", "Tom", "Lee", "Omar", "Ines", "Kofi",
    ];
    const WORK: [&str; 7] = [
        "nurse", "cook", "driver", "teacher", "farmer", "painter", "judge",
    ];
    const MADE: [&str; 6] = ["table", "boat", "fence", "chair", "shed", "ladder"];
    let mut rng = SplitMix64::new(0x300);
    let mut store = open("many");
    let mut pick = |from: &[&'static str]| from[rng.below(from.len() as u64) as usize];
    let mut truth = Vec::new();
    for n in 0..300 {
        let who = format!("person#{n}");
        let (name, work, made) = (pick(&NAMES), pick(&WORK), pick(&MADE));
        let mut say = |text: String| {
            let calm = Vadugwi::NEUTRAL;
            store
                .hear(&who, None, None, &text, &calm.into(), calm)
                .unwrap();
        };
        if n % 4 == 0 {
            say(format!("My brother is a {}.", pick(&WORK)));
            say(format!("I built a {} last year.", pick(&MADE)));
        }
        say(format!("Hi, my name is {name}."));
        say(format!("my brother is a {work}"));
        say(format!("I built a {made} out of wood."));
        say("What is your name?".to_owned());
        truth.push((who, name, work, made));
    }
    for (who, name, work, made) in truth {
        let ask = |q: &str| {
            store
                .fill(&who, q)
                .unwrap_or_else(|| panic!("{who}: {q}"))
                .text
        };
        assert_eq!(ask("What is my name?"), format!("Your name is {name}."));
        assert_eq!(ask("who am i"), format!("You are {name}."));
        assert_eq!(
            ask("What is my brother?"),
            format!("Your brother is a {work}.")
        );
        assert_eq!(ask("What did I build?"), format!("You built a {made}."));
        assert_eq!(store.fill(&who, "What is my sister?"), None);
        assert_eq!(
            store.fill(&who, "What is your name?"),
            None,
            "never told it"
        );
    }
}

/// Two people called Brian, told apart by what they talk about.
#[test]
fn two_brians_are_told_apart_by_their_words() {
    let mut rng = SplitMix64::new(0xB2);
    let mut store = open("brians");
    let topics = [
        ["sister", "wreck", "hospital", "puppy", "insurance"],
        ["guitar", "stage", "drummer", "tour", "amp"],
    ];
    let mut line = |t: usize| {
        let mut w = || topics[t][rng.below(5) as usize];
        format!("{} and {} today", w(), w())
    };
    for n in 0..400 {
        let text = line(n % 2);
        let calm = Vadugwi::NEUTRAL;
        store
            .hear(
                ["brian#1", "brian#2"][n % 2],
                None,
                None,
                &text,
                &calm.into(),
                calm,
            )
            .unwrap();
    }
    for n in 0..200 {
        let who = store.recognise(&line(n % 2), 1);
        assert_eq!(who[0].0, ["brian#1", "brian#2"][n % 2]);
    }
}

/// What comes to mind for someone low leans toward what would lift them.
#[test]
fn what_comes_to_mind_leans_toward_what_helps() {
    let mut store = open("help");
    for _ in 0..40 {
        store.read("statue split ruin", &feeling(50).into());
        store.read("statue mended proud", &feeling(200).into());
        store.read("river boat rain", &feeling(128).into());
    }
    let cue = Cue {
        text: "the statue",
        felt: feeling(60),
        earlier: None,
        state: feeling(60),
        target: Vadugwi::NEUTRAL,
    };
    let recalled = store.recall("sam", &cue, 4, &Params::default());
    let words: Vec<&str> = recalled.iter().map(|r| r.word.as_str()).collect();
    assert_eq!(words, ["mended", "proud", "ruin", "split"]);
    assert!(recalled.iter().all(|r| r.via == "statue" && !r.theirs));
}
