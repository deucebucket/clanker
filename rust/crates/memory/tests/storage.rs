//! The store against a real file: restart, crash, and corruption.

// Axes are addressed by index throughout; indexed loops read plainest.
#![allow(clippy::needless_range_loop)]

use std::fs;
use std::path::{Path, PathBuf};

use clanker_dynamics::Params;
use clanker_memory::{Cue, Episode, EpisodeId, MemoryStore, OpenError, Origin};
use clanker_testkit::SplitMix64;
use clanker_vadugwi::Vadugwi;

fn fresh(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_file(&path);
    path
}

fn episode(rng: &mut SplitMix64, vocabulary: u64) -> Episode {
    let words: Vec<String> = (0..6 + rng.below(12))
        .map(|_| format!("w{}", rng.below(vocabulary)))
        .collect();
    Episode {
        text: words.join(" "),
        before: Vadugwi::from_bytes(rng.next_bytes7()),
        after: Vadugwi::from_bytes(rng.next_bytes7()),
        felt: Vadugwi::from_bytes(rng.next_bytes7()),
        origin: match rng.below(4) {
            0 => Origin::Lived,
            1 => Origin::Told(format!("person {}", rng.below(40))),
            2 => Origin::ReadAsFact(format!("almanac {}", rng.below(40))),
            _ => Origin::ReadAsFiction(format!("a novel — 第{}巻", rng.below(40))),
        },
    }
}

fn small_store(path: &Path, count: usize) -> (Vec<Episode>, Vec<u64>) {
    let texts = [
        "",
        "x",
        "naïve café — 木工",
        "the statue split down the middle",
    ];
    let mut rng = SplitMix64::new(0x5701);
    let mut store = MemoryStore::open(path).unwrap();
    let (mut episodes, mut ends) = (Vec::new(), Vec::new());
    for n in 0..count {
        let mut e = episode(&mut rng, 50);
        if n % 5 == 0 {
            e.text = texts[(n / 5) % texts.len()].to_owned();
        }
        store.remember(e.clone()).unwrap();
        episodes.push(e);
        ends.push(fs::metadata(path).unwrap().len());
    }
    (episodes, ends)
}

/// 200,000 episodes written, the store dropped, the file reopened: every
/// episode comes back identical and recall gives the same answers.
#[test]
fn two_hundred_thousand_episodes_survive_a_restart() {
    const TOTAL: usize = 200_000;
    let path = fresh("restart.clkmem");
    let params = Params::default();
    let cues: Vec<(String, Vadugwi)> = {
        let mut rng = SplitMix64::new(0x5702);
        (0..300)
            .map(|_| {
                let text = format!(
                    "w{} w{} w{}",
                    rng.below(5000),
                    rng.below(5000),
                    rng.below(5000)
                );
                (text, Vadugwi::from_bytes(rng.next_bytes7()))
            })
            .collect()
    };
    let ask = |store: &MemoryStore| -> Vec<_> {
        cues.iter()
            .map(|(text, state)| {
                let cue = Cue {
                    text,
                    state: *state,
                    target: Vadugwi::NEUTRAL,
                };
                store.recall(&cue, 10, &params)
            })
            .collect()
    };

    let mut rng = SplitMix64::new(0x5703);
    let mut store = MemoryStore::open(&path).unwrap();
    let mut written = 0;
    while written < TOTAL {
        if written % 20_000 == 0 {
            let id = store.remember(episode(&mut rng, 5000)).unwrap();
            assert_eq!(id, EpisodeId(written as u64));
            written += 1;
        }
        let batch: Vec<Episode> = (0..4_999.min(TOTAL - written))
            .map(|_| episode(&mut rng, 5000))
            .collect();
        let (first, count) = store.remember_all(batch).unwrap();
        assert_eq!(first, EpisodeId(written as u64));
        written += count;
    }
    assert_eq!(store.len(), TOTAL);
    let answers_before = ask(&store);
    assert!(answers_before.iter().filter(|a| a.len() == 10).count() >= 290);
    drop(store);

    let store = MemoryStore::open(&path).unwrap();
    assert_eq!(store.len(), TOTAL);
    assert_eq!(store.dropped_bytes(), 0);
    let mut rng = SplitMix64::new(0x5703);
    for n in 0..TOTAL {
        assert_eq!(
            store.get(EpisodeId(n as u64)),
            Some(&episode(&mut rng, 5000)),
            "episode {n}"
        );
    }
    assert_eq!(store.get(EpisodeId(TOTAL as u64)), None);
    assert_eq!(ask(&store), answers_before);
}

/// Cut the file at every byte offset, as a crash mid-write would. Opening
/// always succeeds, returns exactly the records that were complete, and the
/// store keeps working afterwards.
#[test]
fn a_crash_at_any_byte_loses_only_the_unfinished_record() {
    let path = fresh("crash-source.clkmem");
    let (episodes, ends) = small_store(&path, 40);
    let bytes = fs::read(&path).unwrap();
    let cut_path = fresh("crash-cut.clkmem");
    let extra = Episode {
        text: "after the crash".into(),
        ..episodes[0].clone()
    };

    for cut in 0..=bytes.len() {
        fs::write(&cut_path, &bytes[..cut]).unwrap();
        let mut store = MemoryStore::open(&cut_path).unwrap();
        let complete = ends.iter().filter(|&&end| end <= cut as u64).count();
        let kept_bytes = if complete == 0 {
            8.min(cut as u64)
        } else {
            ends[complete - 1]
        };
        assert_eq!(store.len(), complete, "cut at {cut}");
        let lost = if cut < 8 {
            cut as u64
        } else {
            cut as u64 - kept_bytes
        };
        assert_eq!(store.dropped_bytes(), lost, "cut at {cut}");
        for (n, e) in episodes[..complete].iter().enumerate() {
            assert_eq!(store.get(EpisodeId(n as u64)), Some(e));
        }
        if cut % 5 == 0 {
            store.remember(extra.clone()).unwrap();
            drop(store);
            let store = MemoryStore::open(&cut_path).unwrap();
            assert_eq!(store.len(), complete + 1, "cut at {cut}");
            assert_eq!(store.dropped_bytes(), 0);
            assert_eq!(store.get(EpisodeId(complete as u64)), Some(&extra));
        }
    }
}

/// Damage any single byte, three different ways. The store never opens:
/// altered data is never handed back as if it were sound, and the error
/// names the record that was hit.
#[test]
fn every_single_byte_flip_is_refused() {
    let path = fresh("flip-source.clkmem");
    let (_, ends) = small_store(&path, 30);
    let bytes = fs::read(&path).unwrap();
    let flip_path = fresh("flip.clkmem");
    let mut refused = 0;
    for at in 0..bytes.len() {
        for mask in [0x01u8, 0x80, 0xFF] {
            let mut damaged = bytes.clone();
            damaged[at] ^= mask;
            fs::write(&flip_path, &damaged).unwrap();
            match MemoryStore::open(&flip_path) {
                Err(OpenError::NotAStore) => assert!(at < 8, "byte {at}"),
                Err(OpenError::Corrupt { offset }) => {
                    let record_start = ends
                        .iter()
                        .rev()
                        .find(|&&end| end <= at as u64)
                        .copied()
                        .unwrap_or(8);
                    assert_eq!(offset, record_start, "byte {at}");
                }
                Err(OpenError::Io(e)) => panic!("byte {at}: {e}"),
                Ok(_) => panic!("opened with byte {at} damaged by {mask:#04x}"),
            }
            assert_eq!(
                fs::read(&flip_path).unwrap(),
                damaged,
                "a refused file was modified"
            );
            refused += 1;
        }
    }
    assert_eq!(refused, bytes.len() * 3);
}

#[test]
fn foreign_files_are_refused_untouched() {
    let path = fresh("foreign.bin");
    let mut rng = SplitMix64::new(0x5704);
    for size in (1..2000).step_by(7) {
        let junk: Vec<u8> = (0..size).map(|_| rng.next_u64() as u8).collect();
        fs::write(&path, &junk).unwrap();
        assert!(
            matches!(MemoryStore::open(&path), Err(OpenError::NotAStore)),
            "size {size}"
        );
        assert_eq!(fs::read(&path).unwrap(), junk);
    }
}
