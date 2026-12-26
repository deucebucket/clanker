//! Which rule of feeling picks the reply a person really gave out of ten?
//!
//! `landing <repo> <conversations>`: learns from the first four fifths,
//! asks about the rest. Chance is 10%.

// Axes are addressed by index throughout; indexed loops read plainest.
#![allow(clippy::needless_range_loop)]

use std::fs;

use clanker_dynamics::{express, receive, Params};
use clanker_mind::{EngineProcess, Reader};
use clanker_testkit::SplitMix64;
use clanker_vadugwi::Vadugwi;

const FEELING: [f64; 7] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0];

/// Count, sum and sum of squares of each axis.
#[derive(Clone, Copy, Default)]
struct Spread(f64, [f64; 7], [f64; 7]);

impl Spread {
    fn add(&mut self, x: [f64; 7]) {
        self.0 += 1.0;
        for k in 0..7 {
            self.1[k] += x[k];
            self.2[k] += x[k] * x[k];
        }
    }
    fn likelihood(&self, x: [f64; 7]) -> f64 {
        (0..7)
            .map(|k| {
                let mean = self.1[k] / self.0;
                let var = (self.2[k] / self.0 - mean * mean).max(0.0) + 64.0;
                -0.5 * ((x[k] - mean).powi(2) / var + var.ln())
            })
            .sum()
    }
}

fn band(v: u8) -> usize {
    match v {
        0..=79 => 0,
        80..=114 => 1,
        115..=141 => 2,
        142..=176 => 3,
        _ => 4,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut engine = EngineProcess::start(args[0].as_ref())?;
    let mut pairs: Vec<(Vadugwi, Vadugwi)> = Vec::new();
    for talk in fs::read_to_string(&args[1])?.split("\n\n") {
        let felt: Vec<Vadugwi> = talk
            .lines()
            .map(|t| engine.read(t).map(|r| r.felt))
            .collect::<Result<_, _>>()?;
        pairs.extend(felt.windows(2).map(|w| (w[0], w[1])));
    }
    let (known, asked) = pairs.split_at(pairs.len() * 4 / 5);
    let (mut after, mut any) = ([Spread::default(); 5], Spread::default());
    for (remark, reply) in known {
        after[band(remark.v)].add(reply.to_raw());
        any.add(reply.to_raw());
    }
    for (b, s) in after.iter().enumerate() {
        println!(
            "after band {b}: {} replies, mean {:.0?}",
            s.0,
            s.1.map(|x| x / s.0)
        );
    }
    let params = Params::default();
    let mut rng = SplitMix64::new(0xD06);
    let mut right = [[0u32; 2]; 5];
    let mut met = [0u32; 5];
    for (n, (remark, reply)) in asked.iter().enumerate() {
        let mut options = vec![*reply];
        while options.len() < 10 {
            let k = rng.below(asked.len() as u64) as usize;
            if k != n {
                options.push(asked[k].1);
            }
        }
        // Ties are broken by a shuffled order, not by who came first.
        for k in (1..10).rev() {
            options.swap(k, rng.below(k as u64 + 1) as usize);
        }
        let state = express(Vadugwi::NEUTRAL, *remark, &params);
        let nearer =
            |m: &Vadugwi| -receive(state, *m, &params).distance_sq(Vadugwi::NEUTRAL, &FEELING);
        let b = band(remark.v);
        let learned = |m: &Vadugwi| after[b].likelihood(m.to_raw()) - any.likelihood(m.to_raw());
        met[b] += 1;
        let pick = |rule: &dyn Fn(&Vadugwi) -> f64| {
            *options
                .iter()
                .max_by(|x, y| rule(x).total_cmp(&rule(y)))
                .unwrap()
                == *reply
        };
        right[b][0] += u32::from(pick(&nearer));
        right[b][1] += u32::from(pick(&learned));
    }
    for b in 0..5 {
        let of = |k: usize| 100.0 * f64::from(right[b][k]) / f64::from(met[b].max(1));
        println!(
            "band {b}: {} asked; toward baseline {:.1}%, as people answer {:.1}%",
            met[b],
            of(0),
            of(1)
        );
    }
    for text in [
        "I'm sorry to hear that.",
        "That's great!",
        "He's a golden retriever named Buddy.",
        "I love the way it makes me feel.",
        "I'm so sorry, that must be hard.",
    ] {
        let r = engine.read(text)?.felt;
        println!(
            "{:?} {text}: after a sad remark {:+.2}",
            r.to_bytes(),
            after[0].likelihood(r.to_raw()) - any.likelihood(r.to_raw())
        );
    }
    Ok(())
}
