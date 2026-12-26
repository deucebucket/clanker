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
use clanker_vadugwi::{Reading, Vadugwi};

/// Reads a word made of an `x` and fourteen hex digits as the coordinate
/// itself, so a simulated listener can say exactly how they feel.
struct Coded;

fn coded(state: Vadugwi) -> String {
    let hex: Vec<String> = state
        .to_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!("x{}", hex.concat())
}

impl Reader for Coded {
    fn read(&mut self, text: &str) -> io::Result<Reading> {
        let code = text
            .split(|c: char| !c.is_alphanumeric())
            .find(|w| w.len() == 15 && w.starts_with(['x', 'X']));
        let Some(hex) = code else {
            return Ok(Vadugwi::NEUTRAL.into());
        };
        let bytes =
            std::array::from_fn(|k| u8::from_str_radix(&hex[1 + 2 * k..3 + 2 * k], 16).unwrap());
        Ok(Vadugwi::from_bytes(bytes).into())
    }
}

fn fresh(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(path.with_extension("mind"));
    let _ = fs::remove_file(path.with_extension("fresh"));
    path
}

/// 20 worlds. In each, listeners carry over a hidden share of what they are
/// told. The mind overhears what people answer, then talks with 200
/// visitors for five turns each, restarting halfway. It must end up knowing
/// the hidden shares.
#[test]
fn the_mind_learns_how_its_words_land_and_keeps_it_across_a_restart() {
    let worst = std::thread::scope(|s| {
        let worlds: Vec<_> = (0..4)
            .map(|part| {
                s.spawn(move || (0..20).skip(part).step_by(4).map(world).fold(0.0, f64::max))
            })
            .collect();
        worlds
            .into_iter()
            .map(|w| w.join().unwrap())
            .fold(0.0, f64::max)
    });
    assert!(worst < 0.1, "worst share error {worst}");
}

/// The largest error in what one world's mind learned.
fn world(world: u64) -> f64 {
    let mut rng = SplitMix64::new(0x1EA2 + world);
    let truth = Params {
        contagion: std::array::from_fn(|_| 0.1 + 0.8 * rng.unit()),
        ..Params::default()
    };
    let path = fresh(&format!("world{world}.words"));
    let open = || Mind::open(&path, Coded, Disposition::EVEN, false).unwrap();
    let mut mind = open();
    let calm = Reading::from(Vadugwi::NEUTRAL);
    for topic in 0..12 {
        for _ in 0..8 {
            let ask = format!("topic{topic}");
            let say = coded(Vadugwi::from_bytes(rng.next_bytes7()));
            for _ in 0..5 {
                mind.overhear(&[(&ask, &calm), (&say, &calm)]);
            }
        }
    }
    let mut halfway = 0;
    for visitor in 0..200 {
        if visitor == 100 {
            halfway = mind.turns_learned_from();
            let learned = mind.learned_contagion();
            mind.close().unwrap();
            mind = open();
            assert_eq!(mind.turns_learned_from(), halfway);
            assert_eq!(mind.learned_contagion(), learned);
        }
        let who = format!("visitor{visitor}");
        let mut state = Vadugwi::from_bytes(rng.next_bytes7());
        for _ in 0..5 {
            let said = format!("topic{} {}", rng.below(12), coded(state));
            if let Some(said) = mind.hear(&who, &said).unwrap().said {
                state = receive(state, said.reading, &truth);
            }
        }
    }
    assert!(halfway > 200, "world {world}: {halfway} turns");
    assert!(mind.turns_learned_from() > 2 * halfway - 50);
    let learned = mind.learned_contagion();
    (0..7)
        .map(|k| (learned[k] - truth.contagion[k]).abs())
        .fold(0.0, f64::max)
}
