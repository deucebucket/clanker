//! People as nodes in the web: what each one talks about, telling two
//! people with the same name apart, and keeping confidences.

// Axes are addressed by index throughout; indexed loops read plainest.
#![allow(clippy::needless_range_loop)]

use std::fs;
use std::path::{Path, PathBuf};

use clanker_dynamics::Params;
use clanker_memory::{Cue, Episode, MemoryStore, Origin};
use clanker_testkit::SplitMix64;
use clanker_vadugwi::Vadugwi;

const PEOPLE: u64 = 300;
const TOPICS: u64 = 120;
const TOPIC_WORDS: u64 = 25;

fn fresh(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_file(&path);
    path
}

fn favourites(person: u64) -> [u64; 3] {
    let mut rng = SplitMix64::new(0x9E00 + person);
    let a = rng.below(TOPICS);
    let b = (a + 1 + rng.below(TOPICS - 1)) % TOPICS;
    let mut c = rng.below(TOPICS);
    while c == a || c == b {
        c = rng.below(TOPICS);
    }
    [a, b, c]
}

fn remark(rng: &mut SplitMix64, person: u64) -> String {
    let topic = favourites(person)[rng.below(3) as usize];
    let mut words = Vec::new();
    for _ in 0..5 {
        words.push(format!("t{topic}w{}", rng.below(TOPIC_WORDS)));
    }
    for _ in 0..4 {
        words.push(format!("n{}", rng.below(1500)));
    }
    words.join(" ")
}

fn told(rng: &mut SplitMix64, who: String, text: String) -> Episode {
    Episode {
        text,
        felt: Vadugwi::from_bytes(rng.next_bytes7()),
        before: Vadugwi::from_bytes(rng.next_bytes7()),
        after: Vadugwi::from_bytes(rng.next_bytes7()),
        origin: Origin::Told(who),
    }
}

/// 300 people, 60,000 remarks. Half of them are called Brian.
fn crowd(path: &Path) -> MemoryStore {
    let mut rng = SplitMix64::new(0x9E01);
    let mut store = MemoryStore::open(path).unwrap();
    store.flush_each_write(false);
    let batch: Vec<Episode> = (0..60_000)
        .map(|_| {
            let person = rng.below(PEOPLE);
            let text = remark(&mut rng, person);
            told(&mut rng, name(person), text)
        })
        .collect();
    store.remember_all(batch).unwrap();
    store.flush().unwrap();
    store
}

fn name(person: u64) -> String {
    if person.is_multiple_of(2) {
        format!("brian#{person}")
    } else {
        format!("user{person}")
    }
}

#[test]
fn a_person_is_known_by_what_they_talk_about() {
    let path = fresh("people.clkmem");
    drop(crowd(&path));
    let store = MemoryStore::open(&path).unwrap();
    assert_eq!(store.people().count(), PEOPLE as usize);
    assert_eq!(
        store
            .people()
            .map(|p| store.told_by(p).len())
            .sum::<usize>(),
        60_000
    );

    // What each person is "about" is their three favourite topics.
    for person in 0..PEOPLE {
        let who = name(person);
        let about = store.about(&who, 30);
        assert_eq!(about.len(), 30, "{who}");
        for (word, _) in &about {
            let topic: u64 = word[1..word.find('w').unwrap()].parse().unwrap();
            assert!(
                word.starts_with('t') && favourites(person).contains(&topic),
                "{who}: {word}"
            );
        }
        let (word, _) = &about[0];
        let theirs = store.told_by_about(&who, word);
        assert!(!theirs.is_empty());
        for id in theirs {
            let episode = store.get(id).unwrap();
            assert_eq!(episode.origin, Origin::Told(who.clone()));
            assert!(episode.text.split(' ').any(|w| w == word));
        }
    }

    // People share interests (each topic has about seven fans here), so
    // one remark narrows it down and a few settle it. Six fresh remarks,
    // never stored, are traced to whoever would say them, including the
    // right Brian out of 150.
    let mut rng = SplitMix64::new(0x9E02);
    let (mut right, mut right_brian, mut brians, mut shortlisted) = (0, 0, 0, 0);
    const TRIALS: usize = 3000;
    for _ in 0..TRIALS {
        let person = rng.below(PEOPLE);
        let one = remark(&mut rng, person);
        let shortlist = store.recognise(&one, 10);
        shortlisted += usize::from(shortlist.iter().any(|(who, _)| *who == name(person)));
        let several: Vec<String> = (0..6).map(|_| remark(&mut rng, person)).collect();
        let guess = store.recognise(&several.join(" "), 3);
        let hit = guess.first().is_some_and(|(who, _)| *who == name(person));
        right += usize::from(hit);
        if person.is_multiple_of(2) {
            brians += 1;
            right_brian += usize::from(hit);
        }
    }
    assert!(
        shortlisted * 100 >= TRIALS * 90,
        "one remark shortlisted {shortlisted} of {TRIALS}"
    );
    assert!(right * 100 >= TRIALS * 90, "recognised {right} of {TRIALS}");
    assert!(
        right_brian * 100 >= brians * 90,
        "right Brian {right_brian} of {brians}"
    );
    assert!(store.recognise("zeppelin quasar", 3).is_empty());
}

/// Everyone's remarks build one web, but a remark is only ever told back to
/// the person who made it.
#[test]
fn confidences_stay_with_their_owner_while_the_web_is_shared() {
    let path = fresh("confidences.clkmem");
    let store = crowd(&path);
    let params = Params::default();
    let mut rng = SplitMix64::new(0x9E03);
    let (mut told_back, mut shared_web) = (0usize, 0usize);
    for _ in 0..1500 {
        let person = rng.below(PEOPLE);
        let who = name(person);
        let text = remark(&mut rng, person);
        let cue = Cue {
            text: &text,
            state: Vadugwi::from_bytes(rng.next_bytes7()),
            target: Vadugwi::NEUTRAL,
        };
        let own = store.recall_for(&who, &cue, 50, &params);
        for r in &own {
            assert_eq!(store.get(r.id).unwrap().origin, Origin::Told(who.clone()));
        }
        told_back += own.len();
        // Unrestricted, the same cue reaches other people's remarks: the
        // web it travelled through was built from everyone's.
        let everyone = store.recall(&cue, 50, &params);
        let theirs = Origin::Told(who);
        shared_web += usize::from(
            everyone
                .iter()
                .any(|r| store.get(r.id).unwrap().origin != theirs),
        );
    }
    assert!(
        told_back >= 1500 * 20,
        "only {told_back} memories were tellable"
    );
    assert!(
        shared_web >= 1400,
        "other people's remarks surfaced in {shared_web} of 1500"
    );
}

/// What came next is part of the memory: a remark brings up the one that
/// followed it in the same conversation, even with no words in common.
#[test]
fn a_remark_brings_up_what_followed_it() {
    let path = fresh("threads.clkmem");
    let mut rng = SplitMix64::new(0x9E04);
    let mut store = MemoryStore::open(&path).unwrap();
    store.flush_each_write(false);
    const PAIRS: u64 = 5000;
    let mut batch = Vec::new();
    for n in 0..PAIRS {
        let who = format!("p{}", n % 50);
        batch.push(told(&mut rng, who.clone(), format!("trouble{n} began{n}")));
        batch.push(told(&mut rng, who, format!("outcome{n} settled{n}")));
    }
    store.remember_all(batch).unwrap();
    store.flush().unwrap();
    drop(store);
    let store = MemoryStore::open(&path).unwrap();
    let params = Params::default();
    for n in 0..PAIRS {
        let text = format!("trouble{n}");
        let cue = Cue {
            text: &text,
            state: Vadugwi::NEUTRAL,
            target: Vadugwi::NEUTRAL,
        };
        let texts: Vec<&str> = store
            .recall_for(&format!("p{}", n % 50), &cue, 10, &params)
            .iter()
            .map(|r| store.get(r.id).unwrap().text.as_str())
            .collect();
        assert_eq!(texts.len(), 2, "pair {n}: {texts:?}");
        assert!(
            texts.contains(&format!("outcome{n} settled{n}").as_str()),
            "pair {n}: {texts:?}"
        );
    }
}

/// The voice is one mixture of everything heard and read: a sentence
/// composed for one person draws on what other people and books have said.
/// A word tips into something understood once enough memories carry it,
/// and only then are its ties to other words followed.
#[test]
fn the_voice_is_a_mixture_and_heavy_words_tip_into_concepts() {
    let path = fresh("voices.clkmem");
    let mut rng = SplitMix64::new(0x9E05);
    let mut store = MemoryStore::open(&path).unwrap();
    store.flush_each_write(false);
    let mut batch = Vec::new();
    for person in 0..200u64 {
        for k in 0..12 {
            let text = format!(
                "the garden has word{person}x flowers and word{person}y{k} paths in spring."
            );
            batch.push(told(&mut rng, format!("p{person}"), text));
        }
    }
    batch.push(told(
        &mut rng,
        "p0".into(),
        "a lone heron stood there.".into(),
    ));
    store.remember_all(batch).unwrap();
    store.flush().unwrap();

    assert!(store.understands("garden") && store.understands("word7x"));
    assert!(!store.understands("heron") && !store.understands("word7y3"));
    let concepts = store.concepts();
    assert_eq!(concepts[0].weight, 2400);
    assert!(concepts.windows(2).all(|w| w[0].weight >= w[1].weight));
    assert!(concepts.iter().all(|c| c.weight >= 8));

    let mut borrowed = 0;
    for person in 0..200u64 {
        let who = format!("p{person}");
        let cue = Cue {
            text: "tell me about the garden flowers",
            state: Vadugwi::NEUTRAL,
            target: Vadugwi::NEUTRAL,
        };
        let own = format!("word{person}x");
        for sentence in store.compose(&who, &cue, Vadugwi::NEUTRAL, 12) {
            borrowed += sentence
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| {
                    w.starts_with("word")
                        && !w.starts_with(&own)
                        && !w.starts_with(&format!("word{person}y"))
                })
                .count();
        }
    }
    assert!(
        borrowed > 200,
        "only {borrowed} words came from other people"
    );
}
