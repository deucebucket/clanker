//! What kind of word stands where, over a whole sentence.
//!
//! "It sounds like you're taking care of" is made of steps people take all
//! the time and is still not a sentence: that kind of word has to be followed
//! by something. Word by word there is never enough to go on to see it, so
//! words are first sorted into kinds by the company they keep on either side,
//! with nobody naming the kinds, and then it is counted which kinds follow
//! which run of kinds. The commonest words, which hold sentences together, are
//! each a kind of their own.

use std::collections::{BTreeMap, HashMap};

use crate::codec::{Pack, Unpack};

/// A kind of word. It has a number and no name.
pub(crate) type Kind = u16;

/// The commonest words, each its own kind.
pub(crate) const OWN_KIND: usize = 150;
/// Kinds the other words are sorted into.
const KINDS: usize = 120;
/// Words met less than this are of no known kind.
pub(crate) const SORTABLE: u32 = 8;
/// Rounds of sorting.
const ROUNDS: usize = 12;
/// Of no known kind yet.
pub(crate) const UNSORTED: Kind = (OWN_KIND + KINDS) as Kind;
/// Before the first word.
const BEFORE: Kind = UNSORTED + 1;
/// Kinds looked back at.
const BACK: usize = 4;
/// Pretended meetings that keep one sentence, heard once, from being a path
/// to follow: a shape has to be met many times before it is believed.
const DOUBT: f64 = 600.0;

/// What has followed one run of kinds.
#[derive(Default, Clone, PartialEq, Debug)]
struct Run {
    total: u32,
    /// Different kinds that did, let go of or not.
    kinds: u32,
    next: BTreeMap<Kind, u32>,
}

/// The kind each word is of, and which kinds follow which.
#[derive(Default)]
pub(crate) struct Shape {
    /// By token of the voice this belongs to; empty until words are sorted.
    kind_of: Vec<Kind>,
    runs: HashMap<u64, Run>,
}

/// The last kinds of a sentence so far.
#[derive(Clone, Copy)]
pub(crate) struct Before([Kind; BACK]);

impl Before {
    pub const NOTHING: Self = Self([BEFORE; BACK]);

    pub fn then(mut self, kind: Kind) -> Self {
        self.0.rotate_left(1);
        self.0[BACK - 1] = kind;
        self
    }

    /// The last `n` of them as one number, different for each `n`.
    fn key(&self, n: usize) -> u64 {
        self.0[BACK - n..]
            .iter()
            .fold(0, |key, &k| key << 16 | (u64::from(k) + 1))
    }
}

/// How a word is used: what stands beside it, by column, and how often it
/// was met.
pub(crate) struct Used {
    pub token: u32,
    pub met: u32,
    pub beside: Vec<(usize, f32)>,
}

impl Shape {
    pub fn is_sorted(&self) -> bool {
        !self.kind_of.is_empty()
    }

    pub fn kind(&self, token: u32) -> Kind {
        self.kind_of
            .get(token as usize)
            .copied()
            .unwrap_or(UNSORTED)
    }

    /// Sort words into kinds. `own` are the tokens that are each their own
    /// kind (several may share one), `rest` how every other word is used,
    /// commonest first, over `columns` columns. What was counted by the old
    /// kinds is let go of.
    pub fn sort(&mut self, words: usize, own: &[(u32, Kind)], rest: &[Used], columns: usize) {
        self.runs.clear();
        self.kind_of = vec![UNSORTED; words];
        for &(token, kind) in own {
            self.kind_of[token as usize] = kind;
        }
        let rows: Vec<Vec<f32>> = rest
            .iter()
            .map(|used| {
                let mut row = vec![0.0f32; columns];
                used.beside.iter().for_each(|&(c, n)| row[c] += n);
                let all: f32 = row.iter().sum::<f32>().max(1e-9);
                row.iter_mut().for_each(|x| *x = (*x / all).sqrt());
                row
            })
            .collect();
        // The commonest words are the first middles.
        let mut middles: Vec<Vec<f32>> = rows.iter().take(KINDS).cloned().collect();
        let mut of = vec![0; rows.len()];
        for _ in 0..ROUNDS {
            for middle in &mut middles {
                let long = middle.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                middle.iter_mut().for_each(|x| *x /= long);
            }
            for (row, of) in rows.iter().zip(&mut of) {
                let mut best = (f32::MIN, 0);
                for (k, middle) in middles.iter().enumerate() {
                    let near: f32 = row.iter().zip(middle).map(|(a, b)| a * b).sum();
                    if near > best.0 {
                        best = (near, k);
                    }
                }
                *of = best.1;
            }
            let mut sums = vec![(0.0f32, vec![0.0f32; columns]); middles.len()];
            for ((row, &k), used) in rows.iter().zip(&of).zip(rest) {
                let weight = (used.met as f32).sqrt();
                sums[k].0 += weight;
                for (s, x) in sums[k].1.iter_mut().zip(row) {
                    *s += weight * x;
                }
            }
            for (middle, (weight, sum)) in middles.iter_mut().zip(sums) {
                if weight > 0.0 {
                    *middle = sum;
                }
            }
        }
        for (used, k) in rest.iter().zip(of) {
            self.kind_of[used.token as usize] = (OWN_KIND + k) as Kind;
        }
    }

    /// Count one sentence, closing mark and all, given as kinds.
    pub fn learn(&mut self, sentence: &[Kind]) {
        let mut before = Before::NOTHING;
        for &kind in sentence {
            for n in 0..=BACK {
                let run = self.runs.entry(before.key(n)).or_default();
                let met = run.next.entry(kind).or_default();
                run.total += 1;
                run.kinds += u32::from(*met == 0);
                *met += 1;
            }
            before = before.then(kind);
        }
    }

    /// How far a kind clashes with the run of kinds before it: 0 when it is
    /// as usual there as after the last one alone, less when it is not.
    ///
    /// Only a clash counts, for the same reason as between words: rewarding
    /// a good fit has it recite.
    pub fn clash(&self, before: &Before, kind: Kind) -> f64 {
        let (mut p, mut near) = (1.0 / f64::from(BEFORE), 1.0);
        for n in 0..=BACK {
            let Some(run) = self.runs.get(&before.key(n)) else {
                break;
            };
            let doubt = f64::from(run.kinds) + if n > 1 { DOUBT } else { 0.0 };
            let met = f64::from(run.next.get(&kind).copied().unwrap_or(0));
            p = (met + doubt * p) / (f64::from(run.total) + doubt);
            if n <= 1 {
                near = p;
            }
        }
        (p / near).ln().min(0.0)
    }

    /// Let go of runs and followers met fewer than `least` times.
    pub fn fade(&mut self, least: u32) {
        self.runs.retain(|_, run| {
            run.next.retain(|_, n| *n >= least);
            run.total >= least
        });
    }

    /// Add what another has counted by the same kinds.
    pub fn absorb(&mut self, other: &Shape) {
        for (&key, theirs) in &other.runs {
            let run = self.runs.entry(key).or_default();
            run.total += theirs.total;
            let mut new = theirs.kinds - theirs.next.len() as u32;
            for (&kind, n) in &theirs.next {
                let met = run.next.entry(kind).or_default();
                new += u32::from(*met == 0);
                *met += n;
            }
            run.kinds += new;
        }
    }

    pub fn pack(&self, out: &mut Pack) {
        out.u32(self.kind_of.len() as u32);
        self.kind_of.iter().for_each(|&k| out.u32(u32::from(k)));
        out.table(&self.runs, |out, key, run| {
            out.u32(key as u32);
            out.u32((key >> 32) as u32);
            out.u32(run.total);
            out.u32(run.kinds);
            out.u32(run.next.len() as u32);
            for (&kind, &n) in &run.next {
                out.u32(u32::from(kind));
                out.u32(n);
            }
        });
    }

    pub fn unpack(from: &mut Unpack<'_>) -> Option<Self> {
        let kind = |x: u32| Kind::try_from(x).ok().filter(|&k| k <= UNSORTED);
        let mut shape = Self::default();
        for _ in 0..from.u32()? {
            shape.kind_of.push(kind(from.u32()?)?);
        }
        for _ in 0..from.u32()? {
            let key = u64::from(from.u32()?) | u64::from(from.u32()?) << 32;
            let mut run = Run {
                total: from.u32()?,
                kinds: from.u32()?,
                next: BTreeMap::new(),
            };
            for _ in 0..from.u32()? {
                run.next.insert(kind(from.u32()?)?, from.u32()?);
            }
            if run.next.len() > run.kinds as usize || run.kinds > run.total {
                return None;
            }
            shape.runs.insert(key, run);
        }
        Some(shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sentences of one shape with 40 different words in each place: `a`
    /// thing words, `b` doing words, then a close.
    fn used() -> Vec<Used> {
        let mut out = Vec::new();
        for n in 0..80u32 {
            let doing = n % 2 == 1;
            // Column 0 is before, column 1 after; things stand after 2.
            let beside = if doing {
                vec![(0, 10.0), (3, 9.0 + (n % 3) as f32), (4, 1.0)]
            } else {
                vec![(1, 10.0), (2, 9.0 + (n % 3) as f32), (4, 1.0)]
            };
            out.push(Used {
                token: 10 + n,
                met: 500 - n,
                beside,
            });
        }
        out
    }

    #[test]
    fn words_used_alike_are_of_a_kind() {
        let mut shape = Shape::default();
        assert!(!shape.is_sorted());
        shape.sort(100, &[(1, 0), (3, 0), (2, 1)], &used(), 5);
        assert!(shape.is_sorted());
        assert_eq!(shape.kind(1), shape.kind(3));
        assert_eq!(shape.kind(5), UNSORTED);
        assert_eq!(shape.kind(100_000), UNSORTED);
        let mut kinds = [Vec::new(), Vec::new()];
        for n in 0..80 {
            kinds[n % 2].push(shape.kind(10 + n as u32));
        }
        for things in &kinds[0] {
            assert!(!kinds[1].contains(things), "a thing sorted as a doing");
        }
        let mut again = Shape::default();
        again.sort(100, &[(1, 0), (3, 0), (2, 1)], &used(), 5);
        assert_eq!(shape.kind_of, again.kind_of);
    }

    #[test]
    fn a_sentence_that_stops_too_soon_clashes() {
        let mut shape = Shape::default();
        // 1 2 3 4 0 and 4 0 are sentences; 1 2 3 0 is not, though "3 0"
        // closes one of them.
        for _ in 0..6000 {
            shape.learn(&[1, 2, 3, 4, 0]);
            shape.learn(&[5, 3, 0]);
        }
        let run = |shape: &Shape, kinds: &[Kind]| {
            let mut before = Before::NOTHING;
            let mut clash = 0.0;
            for &k in kinds {
                clash += shape.clash(&before, k);
                before = before.then(k);
            }
            clash
        };
        assert!(run(&shape, &[1, 2, 3, 0]) < run(&shape, &[1, 2, 3, 4, 0]) - 1.0);
        assert!(run(&shape, &[5, 3, 0]) > run(&shape, &[5, 3, 4, 0]) + 1.0);

        shape.kind_of = (0..=UNSORTED).collect();
        shape.fade(2);
        let mut packed = Pack::default();
        shape.pack(&mut packed);
        let held = Shape::unpack(&mut Unpack(&packed.0)).unwrap();
        assert_eq!(held.runs, shape.runs);
        assert_eq!(held.kind_of, shape.kind_of);
        let mut joined = Shape::default();
        joined.absorb(&held);
        assert_eq!(joined.runs, shape.runs);
        for cut in 0..packed.0.len().min(4000) {
            assert!(Shape::unpack(&mut Unpack(&packed.0[..cut])).is_none());
        }
    }

    #[test]
    fn one_hearing_is_not_a_path_to_follow() {
        let mut shape = Shape::default();
        for n in 0..2000u32 {
            let k = |m: u32| (n.wrapping_mul(m) % 97) as Kind;
            shape.learn(&[k(7), k(13), k(29), k(31), 100]);
        }
        let mut before = Before::NOTHING;
        for k in [150, 151, 152] {
            before = before.then(k);
        }
        let usual = shape.clash(&before, 100);
        shape.learn(&[150, 151, 152, 99, 100]);
        assert!(shape.clash(&before, 100) > usual - 1.0);
    }
}
