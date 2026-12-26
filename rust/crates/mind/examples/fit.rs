//! Fit how the voice weighs its counts, on conversations it has not learned.
//!
//! `fit <repo> <conversations> [report]`: learns from nine tenths, fits on half of
//! the rest and reports on the other half. Two measures: log-likelihood per
//! word of the replies people really gave, and how often the real reply is
//! picked out of ten (chance is 10%).

use std::fs;

use clanker_memory::{Cue, Fluency, MemoryStore, Recalled};
use clanker_mind::read_all;
use clanker_testkit::SplitMix64;
use clanker_vadugwi::{Reading, Vadugwi};

type Talk = Vec<(String, Reading)>;
type Asked<'a> = (Cue<'a>, Vec<Recalled>, Vec<&'a (String, Reading)>);

fn likelihood(store: &MemoryStore, asked: &[Asked<'_>]) -> f64 {
    let (mut sum, mut words) = (0.0, 0);
    for (cue, recalled, options) in asked {
        let (given, _, n) = store.weigh(cue, recalled, &options[0].0);
        sum += given;
        words += n;
    }
    sum / words as f64
}

/// Share of real replies picked, with feeling counting for nothing, 0.05,
/// 0.1, 0.2 and 1.
fn picked(store: &MemoryStore, asked: &[Asked<'_>], bland: f64) -> [f64; 5] {
    let mut right = [0; 5];
    for (cue, recalled, options) in asked {
        let mut best = [(f64::NEG_INFINITY, 0); 5];
        for (k, (text, reading)) in options.iter().enumerate() {
            let (given, alone, n) = store.weigh(cue, recalled, text);
            let words = (given - bland * alone) / n.max(1) as f64;
            let feels = store.suits(cue.felt, reading.felt);
            let scores = [0.0, 0.05, 0.1, 0.2, 1.0].map(|w| words + w * feels);
            for (b, score) in best.iter_mut().zip(scores) {
                if score > b.0 {
                    *b = (score, k);
                }
            }
        }
        for (n, b) in right.iter_mut().zip(best) {
            *n += usize::from(b.1 == 0);
        }
    }
    right.map(|n| 100.0 * n as f64 / asked.len() as f64)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let text = fs::read_to_string(&args[1])?;
    let mut talks: Vec<&str> = text
        .split("\n\n")
        .filter(|t| !t.trim().is_empty())
        .collect();
    let mut rng = SplitMix64::new(0xF17);
    for k in (1..talks.len()).rev() {
        talks.swap(k, rng.below(k as u64 + 1) as usize);
    }
    let turns: Vec<&str> = talks.iter().flat_map(|t| t.lines()).collect();
    let mut readings = read_all(args[0].as_ref(), &turns, 6)?.into_iter();
    let talks: Vec<Talk> = talks
        .iter()
        .map(|t| {
            let n = t.lines().count();
            t.lines()
                .map(str::to_owned)
                .zip(readings.by_ref().take(n))
                .collect()
        })
        .collect();
    drop(turns);

    let (learn, rest) = talks.split_at(talks.len() - talks.len().min(20_000) / 10);
    let path = std::env::temp_dir().join(format!("clanker-fit-{}.words", std::process::id()));
    let mut store = MemoryStore::open(&path).map_err(|e| format!("{e:?}"))?;
    for talk in learn {
        for pair in talk.windows(2) {
            let (before, after) = (&pair[0], &pair[1]);
            store.overhear(None, (&before.0, before.1.felt), &after.0, &after.1);
        }
    }
    store.fade();
    let pairs: Vec<_> = rest.iter().flat_map(|t| t.windows(2)).collect();
    let params = clanker_dynamics::Params::default();
    let asked: Vec<Asked<'_>> = pairs
        .iter()
        .take(1600)
        .map(|pair| {
            let cue = Cue {
                text: &pair[0].0,
                felt: pair[0].1.felt,
                earlier: None,
                state: pair[0].1.felt,
                target: Vadugwi::NEUTRAL,
            };
            let mut options = vec![&pair[1]];
            while options.len() < 10 {
                let other = pairs[rng.below(pairs.len() as u64) as usize];
                if other[1].0 != pair[1].0 {
                    options.push(&other[1]);
                }
            }
            (cue, store.recall("", &cue, 12, &params), options)
        })
        .collect();
    let (fit, report) = asked.split_at(asked.len() / 2);

    let mut best = Fluency::default();
    let show = |store: &MemoryStore, name: &str, how: Fluency| {
        let l = likelihood(store, report);
        println!(
            "{name}: {l:.4} per word, picked {:.1?}%  {how:?}",
            picked(store, report, how.bland)
        );
    };
    for (name, pull) in [("start", best.pull), ("harder", 1.5)] {
        let how = Fluency {
            pull,
            mind: pull * best.mind,
            ..best
        };
        store.set_fluency(how);
        show(&store, name, how);
    }
    store.set_fluency(best);
    let mut top = likelihood(&store, fit);
    let rounds = if args.len() > 2 { 0 } else { 2 };
    for round in 0..rounds {
        type Set = fn(&mut Fluency, f64);
        let knobs: [(Set, &[f64]); 5] = [
            (|f, x| f.share = x, &[0.0, 0.25, 0.5, 0.75, 1.0]),
            (|f, x| f.pull = x, &[0.25, 0.5, 0.75, 1.0, 1.5, 2.0]),
            (|f, x| f.doubt = x, &[2.0, 8.0, 32.0, 128.0]),
            (|f, x| f.pair = x, &[0.5, 0.7, 0.8, 0.9]),
            (|f, x| f.mind = x, &[0.0, 0.25, 0.5, 1.0, 1.5]),
        ];
        for (set, values) in knobs {
            let tried = best;
            for &x in values {
                let mut how = tried;
                set(&mut how, x);
                if how == best {
                    continue;
                }
                store.set_fluency(how);
                let l = likelihood(&store, fit);
                if l > top {
                    (top, best) = (l, how);
                }
            }
        }
        store.set_fluency(best);
        show(&store, &format!("round {round}"), best);
    }
    let strong: Vec<Asked<'_>> = asked
        .iter()
        .filter(|(cue, ..)| !(80..177).contains(&cue.felt.v))
        .cloned()
        .collect();
    println!(
        "{} after strong feeling: {:.1?}%",
        strong.len(),
        picked(&store, &strong, 1.0)
    );
    for bland in [0.9, 1.0] {
        println!(
            "bland {bland}: fit half {:.1?}%, report half {:.1?}%",
            picked(&store, fit, bland),
            picked(&store, report, bland)
        );
    }
    let _ = fs::remove_file(path);
    Ok(())
}
