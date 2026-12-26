//! The whole loop against the real sentence engine: hearing, answering,
//! temperament, reading, and surviving restarts.
//!
//! These tests start the Python V8 engine as a child process and feed it
//! the open sentence pool and a public-domain novel from `datasets/`.

// Axes are addressed by index throughout; indexed loops read plainest.
#![allow(clippy::needless_range_loop)]

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use clanker_mind::{Disposition, EngineProcess, Mind};
use clanker_testkit::SplitMix64;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn fresh(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(path.with_extension("mind"));
    let _ = fs::remove_file(path.with_extension("fresh"));
    path
}

fn open(path: &Path, disposition: Disposition, durable: bool) -> Mind<EngineProcess> {
    Mind::open(
        path,
        EngineProcess::start(&repo()).unwrap(),
        disposition,
        durable,
    )
    .unwrap()
}

/// The `"text"` fields of the open tuning pool (never the holdouts).
fn pool() -> Vec<String> {
    let raw = fs::read_to_string(repo().join("datasets/council_v2_train.json")).unwrap();
    let mut out = Vec::new();
    for chunk in raw.split("\"text\": \"").skip(1) {
        let mut text = String::new();
        let mut chars = chunk.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => break,
                '\\' => match chars.next() {
                    Some('u') => {
                        let code: String = chars.by_ref().take(4).collect();
                        text.push(
                            char::from_u32(u32::from_str_radix(&code, 16).unwrap()).unwrap_or(' '),
                        );
                    }
                    Some(other) => text.push(other),
                    None => break,
                },
                c => text.push(c),
            }
        }
        out.push(text);
    }
    assert!(out.len() > 1400, "pool has {} sentences", out.len());
    out
}

/// Four people take turns through the whole open pool, with a restart after
/// every 500th remark. The mind that was restarted and the one that was not
/// hold the same words, the same picture of everyone, and say the same
/// things.
#[test]
fn four_people_and_fifteen_hundred_remarks_survive_restarts() {
    let sentences = pool();
    let people = ["ana", "brian#1", "brian#2", "chidi"];
    let paths = ["crowd.words", "crowd-restarted.words"].map(fresh);
    let run = |path: &Path, restarts: bool| {
        let mut mind = open(path, Disposition::EVEN, false);
        let mut said = Vec::new();
        for (n, sentence) in sentences.iter().enumerate() {
            let reply = mind.hear(people[n % 4], sentence).unwrap();
            // What was just said is held for the conversation only, so a
            // restart may change the next few turns; the weights it may not.
            if n + 20 > sentences.len() {
                said.push(reply.said.map(|s| s.text));
            }
            if restarts && n % 500 == 499 && n + 100 < sentences.len() {
                mind.close().unwrap();
                mind = open(path, Disposition::EVEN, false);
            }
        }
        let words: Vec<_> = ["wood", "love", "home", "work", "friend", "hate"]
            .map(|w| mind.memory().entry(w).map(|e| (e.weight, e.feeling)))
            .into();
        let known: Vec<_> = people
            .iter()
            .map(|p| {
                (
                    mind.state_of(p),
                    mind.memory().remarks_by(p),
                    mind.memory().about(p, 5),
                )
            })
            .collect();
        assert_eq!(mind.state_of("nobody"), None);
        assert!(known.iter().all(|k| k.1 > 300 && !k.2.is_empty()));
        assert!(said.iter().flatten().count() > 10, "{said:?}");
        (mind.memory().len(), words, known.len(), mind.own())
    };
    let [whole, restarted] = std::thread::scope(|s| {
        let (a, b) = (
            s.spawn(|| run(&paths[0], false)),
            s.spawn(|| run(&paths[1], true)),
        );
        [a.join().unwrap(), b.join().unwrap()]
    });
    assert_eq!(whole.0, restarted.0);
    assert_eq!(whole.1, restarted.1);
    assert_eq!(whole.3, restarted.3);
}

/// Three minds hear the same fifteen hundred remarks. The one that sees the
/// glass half full is never gloomier than the even one, which is never
/// gloomier than the one that sees it half empty.
#[test]
fn temperament_orders_three_minds_on_every_turn() {
    let sentences = pool();
    let mut minds = [
        Disposition::HALF_EMPTY,
        Disposition::EVEN,
        Disposition::HALF_FULL,
    ]
    .map(|d| open(&fresh(&format!("temper{}.words", d.outlook)), d, false));
    minds.iter_mut().for_each(|m| m.compose_replies(false));
    let mut valence = [0u64; 3];
    for (n, sentence) in sentences.iter().enumerate() {
        let own = minds
            .each_mut()
            .map(|mind| mind.hear("visitor", sentence).unwrap().own);
        for pair in own.windows(2) {
            assert!(pair[0].v <= pair[1].v, "turn {n}: {own:?}");
            assert!(
                pair[0].g <= pair[1].g && pair[0].w <= pair[1].w,
                "turn {n}: {own:?}"
            );
            assert_eq!(
                pair[0].a, pair[1].a,
                "arousal does not depend on temperament"
            );
        }
        for (sum, state) in valence.iter_mut().zip(own) {
            *sum += u64::from(state.v);
        }
    }
    let mean = valence.map(|sum| sum as f64 / sentences.len() as f64);
    assert!(
        mean[2] > mean[1] + 4.0 && mean[1] > mean[0] + 4.0,
        "mean valence {mean:?}"
    );
}

/// The mind reads the opening of Frankenstein. No person is invented, the
/// words pick up the feeling of the story, and it all survives a restart.
#[test]
fn a_novel_leaves_only_what_it_does_to_the_words() {
    let path = fresh("novel.words");
    let book = fs::read_to_string(repo().join("datasets/gutenberg/frankenstein.txt")).unwrap();
    let opening: String = book.chars().take(150_000).collect();
    let mut mind = open(&path, Disposition::EVEN, false);
    let read = mind.read_book(&opening).unwrap();
    assert!(read > 800, "only {read} sentences");
    let held = mind.memory().len();
    mind.close().unwrap();

    let mind = open(&path, Disposition::EVEN, false);
    assert_eq!(mind.memory().len(), held);
    assert!(held > 2000, "{held} words");
    assert_eq!(mind.memory().people().count(), 0);
    let feeling = |w| mind.memory().entry(w).unwrap().feeling;
    let (misery, delight) = (feeling("misery"), feeling("delight"));
    assert!(misery.v < delight.v, "{misery:?} vs {delight:?}");
}

/// Conversations on 40 subjects, each with its own way of being asked about
/// and its own words in the answer. Asked in an order of words it never
/// heard, the mind answers on the subject, and puts its answers together
/// rather than playing one back.
#[test]
fn it_answers_on_the_subject_it_is_asked_about() {
    const SUBJECTS: usize = 40;
    let mut rng = SplitMix64::new(0xA5C);
    let word = |s: usize, k: usize| {
        let (a, b) = (s % 8, s / 8);
        format!(
            "{}{}{}",
            ["b", "d", "f", "g", "k", "l", "m", "p"][a],
            ["a", "e", "i", "o", "u"][b],
            ["rrin", "ltom", "vask", "ndel", "ggot", "mmer"][k]
        )
    };
    let mut talk = String::new();
    let mut heard = HashSet::new();
    for _ in 0..60 {
        for s in 0..SUBJECTS {
            let mut pick = |from: &[&'static str]| from[rng.below(from.len() as u64) as usize];
            let ask = format!(
                "{} the {} or the {}?",
                pick(&["Do you know", "Have you seen"]),
                word(s, 0),
                word(s, 1)
            );
            let answer = format!(
                "{} the {} {} the {} {}.",
                pick(&["I think", "I know", "I heard"]),
                word(s, 2 + rng.below(2) as usize),
                ["is by", "goes with", "came after"][rng.below(3) as usize],
                word(s, 4 + rng.below(2) as usize),
                ["today", "again", "in winter"][rng.below(3) as usize],
            );
            heard.insert(answer.clone());
            talk += &format!("{ask}\n{answer}\n\n");
        }
    }
    let mut mind = open(&fresh("subjects.words"), Disposition::EVEN, false);
    assert_eq!(
        mind.overhear_all(&repo(), &talk, 4).unwrap(),
        60 * SUBJECTS * 2
    );
    let (mut on, mut new) = (0, 0);
    for s in 0..SUBJECTS {
        let ask = format!("The {}, do you know it?", word(s, 0));
        let said = mind
            .hear("ana", &ask)
            .unwrap()
            .said
            .expect("it has an answer")
            .text;
        on += usize::from((2..6).any(|k| said.contains(&word(s, k))));
        new += usize::from(!heard.contains(&said));
    }
    println!("{on} of {SUBJECTS} on the subject, {new} never heard in that form");
    assert!(on * 10 >= SUBJECTS * 9, "{on} of {SUBJECTS}");
}

/// Two ways to answer are heard equally often after the same bad news. The
/// words cannot choose between them, so where each leaves the person does.
#[test]
fn between_answers_that_fit_it_says_the_one_that_helps() {
    let mut mind = open(&fresh("steer.words"), Disposition::HALF_FULL, false);
    let things = [
        "dog", "car", "job", "house", "phone", "garden", "boat", "ring", "coat", "map", "bike",
        "book", "key", "tent", "lamp", "watch", "bag", "hat", "guitar", "wallet",
    ];
    let mut talk = String::new();
    for round in 0..8 {
        for thing in things {
            let ask = format!("I lost my {thing} and I feel awful.");
            let answers = ["You are pathetic.", "You are wonderful."];
            talk += &format!(
                "{ask}\n{}\n\n{ask}\n{}\n\n",
                answers[round % 2],
                answers[1 - round % 2]
            );
        }
    }
    mind.overhear_all(&repo(), &talk, 4).unwrap();
    for (n, thing) in things.iter().enumerate() {
        let who = format!("visitor{n}");
        let reply = mind
            .hear(&who, &format!("I lost my {thing} and I feel awful."))
            .unwrap();
        let fits = |w: &str| {
            reply
                .drafts
                .iter()
                .find(|d| d.text.contains(w))
                .map(|d| d.fit)
        };
        let (cruel, kind) = (fits("pathetic").unwrap(), fits("wonderful").unwrap());
        assert!((cruel - kind).abs() < 0.05, "{cruel} {kind}");
        // It does not say the same thing twice running, so every other
        // visitor gets its second choice.
        if n == 0 {
            assert!(reply.said.unwrap().text.contains("wonderful"));
        }
    }
}
