//! Does the mind learn how its words land? A closed world where listeners
//! respond by a hidden rule, and the mind has to find it.

// Axes are addressed by index throughout; indexed loops read plainest.
#![allow(clippy::needless_range_loop)]

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use clanker_dynamics::{receive, Params};
use clanker_mind::{Disposition, Mind, Reader};
use clanker_testkit::SplitMix64;
use clanker_vadugwi::Vadugwi;

/// Reads text whose first word is `@` followed by fourteen hex digits: the
/// coordinate itself. It lets a simulated listener say exactly how they
/// feel, which no real sentence can.
struct Coded;

fn coded(state: Vadugwi, words: &str) -> String {
    let hex: String = state
        .to_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!("@{hex} {words}")
}

impl Reader for Coded {
    /// Text without a code (the mind's own drafts, here) reads as neutral.
    fn read(&mut self, text: &str) -> io::Result<Vadugwi> {
        let hex = text
            .trim_start()
            .strip_prefix('@')
            .and_then(|t| t.get(..14));
        let Some(hex) = hex else {
            return Ok(Vadugwi::NEUTRAL);
        };
        let mut bytes = [0u8; 7];
        for (k, slot) in bytes.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&hex[2 * k..2 * k + 2], 16).unwrap();
        }
        Ok(Vadugwi::from_bytes(bytes))
    }
}

fn fresh(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(path.with_extension("mind"));
    path
}

/// 40 worlds. In each, listeners carry over a hidden share of what they are
/// told. The mind reads a library, then talks with 400 visitors for five
/// turns each, restarting halfway. It must end up knowing the hidden shares.
#[test]
fn the_mind_learns_how_its_words_land_and_keeps_it_across_a_restart() {
    let mut rng = SplitMix64::new(0x1EA2);
    let mut worst: f64 = 0.0;
    for world in 0..40 {
        let truth = Params {
            contagion: std::array::from_fn(|_| 0.1 + 0.8 * rng.unit()),
            ..Params::default()
        };
        let path = fresh(&format!("world{world}.clkmem"));
        let library: String = (0..1500)
            .map(|_| {
                let state = Vadugwi::from_bytes(rng.next_bytes7());
                coded(
                    state,
                    &format!("topic{} topic{}.\n", rng.below(12), rng.below(12)),
                )
            })
            .collect();
        let mut mind = Mind::open(&path, Coded, Disposition::EVEN, false).unwrap();
        mind.compose_replies(false);
        mind.read_book("library", false, &library).unwrap();

        let mut turns_before_restart = 0;
        for visitor in 0..400 {
            if visitor == 200 {
                turns_before_restart = mind.turns_learned_from();
                let learned = mind.learned_contagion();
                mind.close().unwrap();
                mind = Mind::open(&path, Coded, Disposition::EVEN, false).unwrap();
                mind.compose_replies(false);
                assert_eq!(mind.turns_learned_from(), turns_before_restart);
                assert_eq!(mind.learned_contagion(), learned);
            }
            let who = format!("visitor{visitor}");
            let mut state = Vadugwi::from_bytes(rng.next_bytes7());
            for _ in 0..5 {
                let said = coded(state, &format!("topic{}", rng.below(12)));
                let reply = mind.hear(&who, &said).unwrap();
                if let Some(recalled) = reply.recalled {
                    let told = mind.memory().get(recalled.id).unwrap().telling();
                    state = receive(state, told, &truth);
                }
            }
        }
        assert!(
            turns_before_restart > 200,
            "world {world}: {turns_before_restart} turns"
        );
        assert!(mind.turns_learned_from() > 2 * turns_before_restart - 100);
        let learned = mind.learned_contagion();
        for k in 0..7 {
            worst = worst.max((learned[k] - truth.contagion[k]).abs());
        }
    }
    assert!(worst < 0.08, "worst share error {worst}");
}
