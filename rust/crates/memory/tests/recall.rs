//! Recall against stores with known structure: does a word bring up its
//! web, and does the episode that fits the feeling win.

// Axes are addressed by index throughout; indexed loops read plainest.
#![allow(clippy::needless_range_loop)]

use std::fs;
use std::path::{Path, PathBuf};

use clanker_dynamics::Params;
use clanker_memory::{Cue, Episode, EpisodeId, MemoryStore, Origin};
use clanker_testkit::SplitMix64;
use clanker_vadugwi::Vadugwi;

fn fresh(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_file(&path);
    path
}

fn feeling(v: u8, a: u8, d: u8, g: u8, w: u8) -> Vadugwi {
    Vadugwi {
        v,
        a,
        d,
        g,
        w,
        ..Vadugwi::NEUTRAL
    }
}

fn near(rng: &mut SplitMix64, centre: Vadugwi, spread: u8) -> Vadugwi {
    let mut b = centre.to_bytes();
    for x in &mut b[..6] {
        let lo = x.saturating_sub(spread);
        *x = rng.range_u8(lo, x.saturating_add(spread));
    }
    Vadugwi::from_bytes(b)
}

#[test]
fn wood_brings_up_shop_and_statue_and_the_fitting_memory_wins() {
    let path = fresh("wood.clkmem");
    let mut store = MemoryStore::open(&path).unwrap();
    let content = feeling(170, 110, 150, 140, 150);
    let crushed = feeling(50, 160, 70, 80, 80);
    let settled = feeling(160, 110, 150, 135, 155);
    let episodes = [
        (
            "spent the afternoon in grandpa's wood shop sanding a table",
            content,
            content,
        ),
        (
            "the wood statue split down the middle, glued it back and it came out better",
            crushed,
            settled,
        ),
        (
            "the shop closed early so we went for ice cream",
            content,
            content,
        ),
        (
            "the statue in the park got knocked over in the storm",
            feeling(90, 150, 100, 110, 128),
            feeling(95, 130, 100, 110, 128),
        ),
        (
            "the rain ruined the picnic and nobody showed up",
            crushed,
            crushed,
        ),
    ];
    for (text, before, after) in episodes {
        store
            .remember(Episode {
                text: text.into(),
                before,
                after,
                felt: after,
                origin: Origin::Lived,
            })
            .unwrap();
    }
    drop(store);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    let store = MemoryStore::open(&path).unwrap();

    let tied: Vec<String> = store
        .associates("wood", 50)
        .into_iter()
        .map(|(w, _)| w)
        .collect();
    assert!(
        tied.contains(&"shop".to_owned()) && tied.contains(&"statue".to_owned()),
        "{tied:?}"
    );
    assert!(!tied.contains(&"picnic".to_owned()) && !tied.contains(&"rain".to_owned()));

    // Someone whose project just failed mentions wood.
    let cue = Cue {
        text: "all that wood wasted",
        state: crushed,
        target: Vadugwi::NEUTRAL,
    };
    let recalled = store.recall(&cue, 10, &Params::default());
    assert_eq!(recalled[0].id, EpisodeId(1), "{recalled:#?}");
    assert!(recalled[0].progress > 0.0);
    assert!(recalled[0].via.contains(&"wood".to_owned()));
    // "wood" reaches the park statue and the ice-cream shop only through
    // the web, since neither mentions wood.
    let ids: Vec<u64> = recalled.iter().map(|r| r.id.0).collect();
    assert!(ids.contains(&2) && ids.contains(&3), "{ids:?}");
    // The picnic shares the feeling but none of the context: it never surfaces.
    assert!(!ids.contains(&4));

    assert!(store
        .recall(
            &Cue {
                text: "zeppelin",
                ..cue
            },
            10,
            &Params::default()
        )
        .is_empty());
}

/// 50,000 episodes over 200 planted topics. One topic word as the cue must
/// surface that topic and nothing else, including episodes that never use
/// the cue word itself.
#[test]
fn a_cue_word_retrieves_its_topic_through_the_web() {
    const TOPICS: u64 = 200;
    const TOPIC_WORDS: u64 = 30;
    let path = fresh("topics.clkmem");
    let mut rng = SplitMix64::new(0x7E01);
    let mut store = MemoryStore::open(&path).unwrap();
    let mut topic_of = Vec::new();
    let mut batch = Vec::new();
    for _ in 0..50_000 {
        let topic = rng.below(TOPICS);
        let mut words = Vec::new();
        while words.len() < 8 {
            let w = format!("t{topic}w{}", rng.below(TOPIC_WORDS));
            if !words.contains(&w) {
                words.push(w);
            }
        }
        for _ in 0..6 {
            words.push(format!("n{}", rng.below(2000)));
        }
        topic_of.push(topic);
        batch.push(Episode {
            text: words.join(" "),
            before: Vadugwi::from_bytes(rng.next_bytes7()),
            after: Vadugwi::from_bytes(rng.next_bytes7()),
            felt: Vadugwi::from_bytes(rng.next_bytes7()),
            origin: Origin::Lived,
        });
    }
    store.remember_all(batch).unwrap();
    drop(store);
    let store = MemoryStore::open(&path).unwrap();
    let params = Params::default();

    let (mut returned, mut on_topic, mut via_web, mut top_ten_hits) = (0u64, 0u64, 0u64, 0u64);
    const QUERIES: u64 = 2000;
    for _ in 0..QUERIES {
        let topic = rng.below(TOPICS);
        let word = format!("t{topic}w{}", rng.below(TOPIC_WORDS));
        let cue = Cue {
            text: &word,
            state: Vadugwi::from_bytes(rng.next_bytes7()),
            target: Vadugwi::NEUTRAL,
        };
        let recalled = store.recall(&cue, 400, &params);
        assert!(recalled.windows(2).all(|p| p[0].score >= p[1].score));
        for (rank, r) in recalled.iter().enumerate() {
            let hit = topic_of[r.id.0 as usize] == topic;
            returned += 1;
            on_topic += u64::from(hit);
            top_ten_hits += u64::from(hit && rank < 10);
            let text = &store.get(r.id).unwrap().text;
            via_web += u64::from(hit && !text.split(' ').any(|w| w == word));
        }
    }
    assert_eq!(top_ten_hits, QUERIES * 10, "top ten must be all on topic");
    assert!(
        on_topic as f64 >= 0.99 * returned as f64,
        "{on_topic} of {returned} on topic"
    );
    assert!(
        returned >= QUERIES * 200,
        "only {returned} episodes surfaced"
    );
    assert!(
        via_web >= QUERIES * 100,
        "only {via_web} surfaced without the cue word"
    );
}

/// 3,000 groups of 21 episodes that share exactly the same words. In each,
/// one episode began where the listener is now and ended at their baseline.
/// Context cannot separate them; the feeling must.
#[test]
fn among_equal_contexts_the_memory_that_fits_the_feeling_wins() {
    const GROUPS: usize = 3000;
    let path = fresh("feeling.clkmem");
    let mut rng = SplitMix64::new(0x7E02);
    let mut store = MemoryStore::open(&path).unwrap();
    let mut planted = Vec::new();
    let mut batch = Vec::new();
    for group in 0..GROUPS {
        let state = feeling(
            rng.range_u8(20, 90),
            rng.range_u8(100, 200),
            rng.range_u8(30, 110),
            rng.range_u8(40, 110),
            rng.range_u8(30, 110),
        );
        let slot = rng.below(21) as usize;
        for n in 0..21 {
            let (before, after) = if n == slot {
                (
                    near(&mut rng, state, 6),
                    near(&mut rng, Vadugwi::NEUTRAL, 6),
                )
            } else {
                (
                    Vadugwi::from_bytes(rng.next_bytes7()),
                    Vadugwi::from_bytes(rng.next_bytes7()),
                )
            };
            batch.push(Episode {
                text: format!("g{group}a g{group}b g{group}c"),
                before,
                after,
                felt: after,
                origin: Origin::Lived,
            });
        }
        planted.push((state, EpisodeId((group * 21 + slot) as u64)));
    }
    store.remember_all(batch).unwrap();
    drop(store);
    let store = MemoryStore::open(&path).unwrap();
    let params = Params::default();
    let weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0];

    let mut wins = 0;
    for (group, (state, want)) in planted.iter().enumerate() {
        let text = format!("g{group}b");
        let cue = Cue {
            text: &text,
            state: *state,
            target: Vadugwi::NEUTRAL,
        };
        let recalled = store.recall(&cue, 21, &params);
        assert_eq!(recalled.len(), 21);
        assert!(recalled
            .iter()
            .all(|r| (r.context - recalled[0].context).abs() < 1e-9));
        if recalled[0].id == *want {
            wins += 1;
            let before = state.distance_sq(Vadugwi::NEUTRAL, &weights);
            let after = recalled[0]
                .predicted
                .distance_sq(Vadugwi::NEUTRAL, &weights);
            assert!(after < before, "group {group}: telling it did not help");
        }
    }
    assert!(
        wins * 100 >= GROUPS * 98,
        "planted memory won {wins} of {GROUPS}"
    );
}

/// Words take on the feeling of how their episodes ended, and a true story
/// outranks an identical one from a novel.
#[test]
fn words_learn_their_feeling_and_fiction_yields_to_fact() {
    let path = fresh("origins.clkmem");
    let mut rng = SplitMix64::new(0x7E03);
    let mut store = MemoryStore::open(&path).unwrap();
    store.flush_each_write(false);
    let (good, bad) = (
        feeling(200, 120, 170, 170, 180),
        feeling(40, 150, 60, 70, 60),
    );
    let mut batch = Vec::new();
    for n in 0..20_000 {
        let (word, after) = if n % 2 == 0 {
            ("harvest", good)
        } else {
            ("drought", bad)
        };
        let text = format!("{word} season{} field{}", rng.below(50), rng.below(50));
        let origin = if n % 4 < 2 {
            Origin::ReadAsFiction("The Long Summer".into())
        } else {
            Origin::Told("Mara".into())
        };
        batch.push(Episode {
            text,
            before: bad,
            after: near(&mut rng, after, 10),
            felt: after,
            origin,
        });
    }
    store.remember_all(batch).unwrap();
    store.flush().unwrap();
    drop(store);
    let store = MemoryStore::open(&path).unwrap();

    let (harvest, seen) = store.feeling_of("Harvest").unwrap();
    let (drought, _) = store.feeling_of("drought").unwrap();
    assert_eq!(seen, 10_000);
    assert!(
        harvest.v.abs_diff(200) <= 2 && drought.v.abs_diff(40) <= 2,
        "{harvest:?} {drought:?}"
    );
    assert_eq!(store.feeling_of("monsoon"), None);

    let cue = Cue {
        text: "harvest",
        state: bad,
        target: Vadugwi::NEUTRAL,
    };
    let recalled = store.recall(&cue, 10_000, &Params::default());
    assert_eq!(recalled.len(), 10_000);
    let fiction = |r: &clanker_memory::Recalled| store.get(r.id).unwrap().origin.is_fiction();
    let first_fiction = recalled.iter().position(fiction).unwrap();
    let real_before_it = recalled[..first_fiction].len();
    assert!(
        real_before_it >= 4_000,
        "fiction first surfaced at rank {first_fiction}"
    );
    assert!(recalled.iter().filter(|r| fiction(r)).count() == 5_000);
}

/// A tie between two words carries its own feeling. 400 materials are each
/// met with one word in bright company and another in grim company; said in
/// a bright mood a material must lead to the first, in a grim mood to the
/// second, and each tie must remember how it felt.
#[test]
fn a_word_leads_to_different_places_in_different_moods() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("links.clkmem");
    let _ = fs::remove_file(&path);
    let mut rng = SplitMix64::new(0x11CC);
    let bright = Vadugwi {
        v: 200,
        a: 140,
        d: 150,
        u: 0,
        g: 150,
        w: 170,
        i: 128,
    };
    let grim = Vadugwi {
        v: 50,
        a: 150,
        d: 90,
        u: 40,
        g: 90,
        w: 80,
        i: 128,
    };
    let near = |rng: &mut SplitMix64, centre: Vadugwi| {
        let mut b = centre.to_bytes();
        for x in b.iter_mut().take(6) {
            *x = (i32::from(*x) + rng.below(21) as i32 - 10).clamp(0, 255) as u8;
        }
        Vadugwi::from_bytes(b)
    };
    let mut batch = Vec::new();
    for m in 0..400 {
        for k in 0..30 {
            for (tone, centre) in [("glad", bright), ("sore", grim)] {
                let felt = near(&mut rng, centre);
                batch.push(Episode {
                    text: format!(
                        "material{m} {tone}{m} filler{} filler{}",
                        rng.below(5000),
                        k * 7 + m
                    ),
                    felt,
                    before: Vadugwi::NEUTRAL,
                    after: felt,
                    origin: Origin::Lived,
                });
            }
        }
    }
    let mut store = MemoryStore::open(&path).unwrap();
    store.flush_each_write(false);
    store.remember_all(batch).unwrap();
    store.flush().unwrap();
    drop(store);
    let store = MemoryStore::open(&path).unwrap();

    for m in 0..400 {
        let word = format!("material{m}");
        let up = store.links(&word, Some(bright), 3);
        let down = store.links(&word, Some(grim), 3);
        assert_eq!(up[0].word, format!("glad{m}"), "{word} in a bright mood");
        assert_eq!(down[0].word, format!("sore{m}"), "{word} in a grim mood");
        assert_eq!(up[0].shared, 30);
        assert!(
            (i32::from(up[0].feeling.v) - 200).abs() <= 4,
            "{:?}",
            up[0].feeling
        );
        assert!(
            (i32::from(down[0].feeling.v) - 50).abs() <= 4,
            "{:?}",
            down[0].feeling
        );
        let plain: Vec<&str> = store.links(&word, None, 2).iter().map(|l| l.word).collect();
        assert!(
            plain.contains(&format!("glad{m}").as_str())
                && plain.contains(&format!("sore{m}").as_str())
        );
    }
    assert!(store.links("nosuchword", Some(bright), 3).is_empty());
}

/// The sorter learns from clear cases. A made-up language of 300 things,
/// 300 actions and 100 describers is read in 30,000 sentences where each
/// word's job is plain from where it stands. Sentences that leave doubt
/// ("the zib mave", "nar zib mave the pel") must then be sorted correctly,
/// and must mostly not be before anything was read.
#[test]
fn the_sorter_learns_word_jobs_from_clear_cases() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sorter.clkmem");
    let _ = fs::remove_file(&path);
    let mut rng = SplitMix64::new(0x7A66);
    let thing = |k: u64| format!("zib{k}");
    let action = |k: u64| format!("mave{k}");
    let describer = |k: u64| format!("nar{k}");
    let doubtful = |rng: &mut SplitMix64| {
        let (t, a, d, o) = (
            rng.below(300),
            rng.below(300),
            rng.below(100),
            rng.below(300),
        );
        match rng.below(3) {
            0 => (
                format!("the {} {}", thing(t), action(a)),
                thing(t),
                action(a),
            ),
            1 => (
                format!("the {} {} {}", describer(d), thing(t), action(a)),
                thing(t),
                action(a),
            ),
            _ => (
                format!(
                    "{} {} {} the {}",
                    describer(d),
                    thing(t),
                    action(a),
                    thing(o)
                ),
                thing(t),
                action(a),
            ),
        }
    };
    let score = |store: &MemoryStore, rng: &mut SplitMix64| {
        let mut right = 0;
        for _ in 0..3000 {
            let (text, actor, act) = doubtful(rng);
            let parsed = store.parse(&text);
            if parsed.actor.as_deref() == Some(&actor) && parsed.action.as_deref() == Some(&act) {
                right += 1;
            }
        }
        right
    };

    let mut store = MemoryStore::open(&path).unwrap();
    store.flush_each_write(false);
    let untaught = score(&store, &mut rng);

    let mut batch = Vec::new();
    for _ in 0..30_000 {
        let (t, a, d, o) = (
            rng.below(300),
            rng.below(300),
            rng.below(100),
            rng.below(300),
        );
        let text = match rng.below(5) {
            0 => format!("they {} the {}.", action(a), thing(o)),
            1 => format!("it will {} a {} today.", action(a), thing(o)),
            2 => format!("the {} is {}.", thing(t), describer(d)),
            3 => format!(
                "i {} with the {} and it was {}.",
                action(a),
                thing(t),
                describer(d)
            ),
            _ => format!("did you {} this {}?", action(a), thing(o)),
        };
        batch.push(Episode {
            text,
            felt: Vadugwi::NEUTRAL,
            before: Vadugwi::NEUTRAL,
            after: Vadugwi::NEUTRAL,
            origin: Origin::ReadAsFact("primer".into()),
        });
    }
    store.remember_all(batch).unwrap();
    store.flush().unwrap();
    drop(store);
    let store = MemoryStore::open(&path).unwrap();

    let taught = score(&store, &mut rng);
    assert!(
        untaught < 1500,
        "{untaught} of 3000 sorted right before reading anything"
    );
    assert!(
        taught >= 2970,
        "only {taught} of 3000 sorted right after reading"
    );
    for k in 0..300 {
        assert_eq!(
            store.could_be(&action(k)).first().map(|c| c.0),
            Some(clanker_memory::Part::Action)
        );
        assert_eq!(
            store.could_be(&thing(k)).first().map(|c| c.0),
            Some(clanker_memory::Part::Thing)
        );
    }
    for k in 0..100 {
        assert_eq!(
            store.could_be(&describer(k)).first().map(|c| c.0),
            Some(clanker_memory::Part::Describer)
        );
    }
}
