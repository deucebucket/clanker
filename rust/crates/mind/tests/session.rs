//! The whole loop against the real sentence engine: hearing, remembering,
//! answering from memory, temperament, reading, and surviving restarts.
//!
//! These tests start the Python V8 engine as a child process and feed it
//! the open sentence pool and a public-domain novel from `datasets/`.

// Axes are addressed by index throughout; indexed loops read plainest.
#![allow(clippy::needless_range_loop)]

use std::fs;
use std::path::{Path, PathBuf};

use clanker_memory::Origin;
use clanker_mind::{Disposition, EngineProcess, Mind};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn fresh(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(path.with_extension("mind"));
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

/// Someone tells the mind about a failure and then how it worked out. After
/// a restart, when they are low about something similar, the mind offers
/// the part that worked out. Nobody else's memory is used to do it.
#[test]
fn a_failure_that_worked_out_is_offered_back_after_a_restart() {
    let path = fresh("statue.clkmem");
    let split = "the wood statue i carved split down the middle and i thought it was ruined";
    let mended = "i fixed the statue and it looks beautiful now, i am so happy";
    let stove = "my wood stove finally works and the cabin is warm";

    let mut mind = open(&path, Disposition::EVEN, true);
    let first = mind.hear("sam", split).unwrap();
    assert!(
        first.heard.v < 110,
        "the failure should read negative: {:?}",
        first.heard
    );
    assert_eq!(first.text, None, "an empty mind has nothing to say");
    let second = mind.hear("sam", mended).unwrap();
    assert!(
        second.heard.v > 140,
        "the repair should read positive: {:?}",
        second.heard
    );
    mind.hear("lee", stove).unwrap();
    mind.close().unwrap();

    let mut mind = open(&path, Disposition::EVEN, true);
    assert_eq!(mind.memory().len(), 3);
    assert_eq!(mind.memory().told_by("sam").len(), 2);
    let tied: Vec<String> = mind
        .memory()
        .associates("wood", 20)
        .into_iter()
        .map(|(w, _)| w)
        .collect();
    assert!(
        tied.contains(&"carved".to_owned()) && tied.contains(&"stove".to_owned()),
        "{tied:?}"
    );

    // Sam is low about something similar, and says so more than once.
    let mut offered = None;
    for remark in [
        "i wasted all that wood and the whole thing is ruined",
        "i ruined the wood again and i feel like a failure",
        "everything i make out of wood ends up ruined",
    ] {
        let low = mind.hear("sam", remark).unwrap();
        assert!(low.speaker.v < 128);
        assert_ne!(low.text.as_deref(), Some(stove), "that one is Lee's");
        if low.text.as_deref() == Some(mended) {
            offered = Some(low);
            break;
        }
    }
    let low = offered.expect("the repair was never offered");
    assert_eq!(low.origin, Some(Origin::Told("sam".into())));
    let recalled = low.recalled.unwrap();
    assert!(recalled.progress > 0.0);
    assert!(
        recalled.predicted.v > low.speaker.v,
        "telling it should lift them"
    );

    // Lee asks about wood too. Sam's statue is not Lee's to hear about.
    let lee = mind
        .hear("lee", "the wood pile got soaked and i feel useless")
        .unwrap();
    assert!(
        lee.origin.is_none() || lee.origin == Some(Origin::Told("lee".into())),
        "{lee:#?}"
    );
    assert_ne!(lee.text.as_deref(), Some(mended));
    assert_ne!(lee.text.as_deref(), Some(split));
}

/// Four people take turns through the whole open pool. Everything each one
/// said is kept under their name in order, the mind's picture of each of
/// them and of itself survives a restart exactly, and it never tells one
/// person what another said.
#[test]
fn four_people_and_fifteen_hundred_remarks_survive_a_restart() {
    let path = fresh("crowd.clkmem");
    let sentences = pool();
    let people = ["ana", "brian#1", "brian#2", "chidi"];
    let mut said: Vec<Vec<&str>> = vec![Vec::new(); people.len()];

    let mut mind = open(&path, Disposition::EVEN, false);
    let (mut answered, mut lifted) = (0, 0);
    for (n, sentence) in sentences.iter().enumerate() {
        let who = n % people.len();
        let reply = mind.hear(people[who], sentence).unwrap();
        said[who].push(sentence);
        if let Some(origin) = &reply.origin {
            assert_eq!(*origin, Origin::Told(people[who].to_owned()), "turn {n}");
            let recalled = reply.recalled.as_ref().unwrap();
            assert!(recalled.progress > 0.0, "turn {n}");
            answered += 1;
            lifted += usize::from(recalled.predicted.v >= reply.speaker.v);
        }
    }
    assert!(
        answered >= 100,
        "it only found something to say {answered} times"
    );
    assert!(
        lifted * 10 >= answered * 7,
        "{lifted} of {answered} answers lifted valence"
    );
    let own = mind.own();
    let states: Vec<_> = people.iter().map(|p| mind.state_of(p).unwrap()).collect();
    let learned = (mind.turns_learned_from(), mind.learned_contagion());
    assert!(learned.0 > 0);
    mind.close().unwrap();

    let mind = open(&path, Disposition::EVEN, false);
    assert_eq!(mind.memory().len(), sentences.len());
    assert_eq!(mind.own(), own);
    assert_eq!(
        (mind.turns_learned_from(), mind.learned_contagion()),
        learned
    );
    for (who, name) in people.iter().enumerate() {
        assert_eq!(mind.state_of(name), Some(states[who]));
        let kept: Vec<&str> = mind
            .memory()
            .told_by(name)
            .into_iter()
            .map(|id| mind.memory().get(id).unwrap().text.as_str())
            .collect();
        assert_eq!(kept, said[who], "{name}");
        assert!(!mind.memory().about(name, 5).is_empty());
    }
    assert_eq!(mind.state_of("nobody"), None);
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
    .map(|d| open(&fresh(&format!("temper{}.clkmem", d.outlook)), d, false));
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

/// The mind reads the opening of Frankenstein as fiction. Every passage is
/// kept as something read, no person is invented, the words pick up the
/// feeling of the story, and when a passage is offered to someone it is
/// labelled as fiction.
#[test]
fn a_novel_is_kept_as_fiction() {
    let path = fresh("novel.clkmem");
    let book = fs::read_to_string(repo().join("datasets/gutenberg/frankenstein.txt")).unwrap();
    let opening: String = book.chars().take(150_000).collect();

    let mut mind = open(&path, Disposition::EVEN, false);
    let kept = mind.read_book("Frankenstein", true, &opening).unwrap();
    assert!(kept > 800, "only {kept} passages");
    mind.close().unwrap();

    let mut mind = open(&path, Disposition::EVEN, false);
    assert_eq!(mind.memory().len(), kept);
    assert_eq!(mind.memory().people().count(), 0);
    let fiction = Origin::ReadAsFiction("Frankenstein".into());
    for n in 0..kept as u64 {
        assert_eq!(
            mind.memory()
                .get(clanker_memory::EpisodeId(n))
                .unwrap()
                .origin,
            fiction
        );
    }
    let (misery, seen) = mind.memory().feeling_of("misery").unwrap();
    let (delight, _) = mind.memory().feeling_of("delight").unwrap();
    assert!(
        seen >= 2 && misery.v < delight.v,
        "misery {misery:?} vs delight {delight:?}"
    );

    let mut offered = 0;
    for remark in [
        "i feel such misery and i am alone",
        "my father and my friends are far away",
        "the ice and the cold frightened me on the voyage",
        "i was happy when my sister wrote me a letter",
    ] {
        let reply = mind.hear("reader", remark).unwrap();
        if let Some(origin) = reply.origin {
            assert_eq!(
                origin, fiction,
                "the only other memories are the reader's own"
            );
            offered += 1;
        }
    }
    assert!(offered >= 1, "nothing from the book was ever offered");
}

/// After reading part of a novel and hearing the open pool, the mind
/// composes its own sentences. Each one is new (not any stored memory word
/// for word), and by the engine's own reading it moves the speaker toward
/// baseline.
#[test]
fn it_composes_new_sentences_that_land() {
    let path = fresh("voice.clkmem");
    let book = fs::read_to_string(repo().join("datasets/gutenberg/frankenstein.txt")).unwrap();
    let part: String = book.chars().take(220_000).collect();
    let sentences = pool();
    let (heard, asked) = sentences.split_at(sentences.len() - 300);

    let mut mind = open(&path, Disposition::HALF_FULL, false);
    mind.read_book("Frankenstein", true, &part).unwrap();
    for (n, sentence) in heard.iter().enumerate() {
        mind.hear(["ana", "brian", "chidi"][n % 3], sentence)
            .unwrap();
    }
    let stored: std::collections::HashSet<String> = (0..mind.memory().len() as u64)
        .map(|n| {
            normal(
                &mind
                    .memory()
                    .get(clanker_memory::EpisodeId(n))
                    .unwrap()
                    .text,
            )
        })
        .collect();

    let (mut composed, mut progress, mut shown) = (0usize, 0.0, Vec::new());
    for (n, sentence) in asked.iter().enumerate() {
        let who = format!("visitor{n}");
        let reply = mind.hear(&who, sentence).unwrap();
        let Some(c) = reply.composed else { continue };
        assert!(c.progress > 0.0);
        assert!(c.text.split(' ').count() >= 4);
        assert!(
            !stored.contains(&normal(&c.text)),
            "replayed a memory: {}",
            c.text
        );
        composed += 1;
        progress += c.progress;
        if shown.len() < 14 {
            shown.push(format!("{sentence:?} -> {:?} ({:.2})", c.text, c.progress));
        }
    }
    println!(
        "composed {composed} of {}; mean progress {:.3}",
        asked.len(),
        progress / composed as f64
    );
    println!("{}", shown.join("\n"));
    assert!(
        composed * 2 >= asked.len(),
        "composed only {composed} of {}",
        asked.len()
    );
}

fn normal(text: &str) -> String {
    text.split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}
