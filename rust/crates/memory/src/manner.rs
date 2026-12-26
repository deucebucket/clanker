//! How people answer a feeling with a feeling, counted.
//!
//! Said to someone low, "I'm sorry" is usual and "that's great" is not, and
//! no rule about cheering people up will say so. The feelings of replies
//! are counted by how the remark before them read, and a draft is judged by
//! how much likelier its feeling is there than anywhere.

use clanker_vadugwi::Vadugwi;

use crate::codec::{Pack, Unpack};

/// Variance, per axis, that a feeling is assumed to have before any is seen.
const LEAST_SPREAD: f64 = 64.0;
/// Replies that must be counted before their feelings mean anything.
const LEAST: u32 = 50;

/// Which of five bands of valence a remark falls in.
pub(crate) fn band(felt: Vadugwi) -> u32 {
    match felt.v {
        0..=79 => 0,
        80..=114 => 1,
        115..=141 => 2,
        142..=176 => 3,
        _ => 4,
    }
}

/// Exact sums, so the order things were learned in does not matter.
#[derive(Clone, Copy, Default)]
struct Spread {
    count: u32,
    sum: [u64; 7],
    squares: [u64; 7],
}

impl Spread {
    fn add(&mut self, other: &Spread) {
        self.count += other.count;
        for k in 0..7 {
            self.sum[k] += other.sum[k];
            self.squares[k] += other.squares[k];
        }
    }

    fn likelihood(&self, x: Vadugwi) -> f64 {
        let n = f64::from(self.count);
        x.to_raw()
            .iter()
            .enumerate()
            .map(|(k, x)| {
                let mean = self.sum[k] as f64 / n;
                let spread = self.squares[k] as f64 / n - mean * mean + LEAST_SPREAD;
                -0.5 * ((x - mean).powi(2) / spread + spread.ln())
            })
            .sum()
    }
}

#[derive(Default)]
pub(crate) struct Manner([Spread; 5]);

impl Manner {
    pub fn learn(&mut self, remark: Vadugwi, reply: Vadugwi) {
        let x = reply.to_bytes().map(u64::from);
        self.0[band(remark) as usize].add(&Spread {
            count: 1,
            sum: x,
            squares: x.map(|x| x * x),
        });
    }

    /// How much likelier a reply that reads as `reply` is after a remark
    /// that read as `remark` than after just any, in log-likelihood.
    pub fn suits(&self, remark: Vadugwi, reply: Vadugwi) -> f64 {
        let here = &self.0[band(remark) as usize];
        if here.count < LEAST {
            return 0.0;
        }
        let mut any = Spread::default();
        self.0.iter().for_each(|s| any.add(s));
        here.likelihood(reply) - any.likelihood(reply)
    }

    pub fn absorb(&mut self, other: &Manner) {
        self.0.iter_mut().zip(&other.0).for_each(|(a, b)| a.add(b));
    }

    pub fn pack(&self, out: &mut Pack) {
        for s in &self.0 {
            out.u32(s.count);
            for x in s.sum.iter().chain(&s.squares) {
                out.u32(*x as u32);
                out.u32((*x >> 32) as u32);
            }
        }
    }

    pub fn unpack(from: &mut Unpack<'_>) -> Option<Self> {
        let mut manner = Self::default();
        for s in &mut manner.0 {
            s.count = from.u32()?;
            for x in s.sum.iter_mut().chain(&mut s.squares) {
                *x = u64::from(from.u32()?) | u64::from(from.u32()?) << 32;
            }
        }
        Some(manner)
    }
}
