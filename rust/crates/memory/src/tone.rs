//! What a word is met among: the feeling of the remarks it answers, and of
//! the replies it draws, on all seven channels.
//!
//! "Amazing" answers people who are glad and "tough" people who are not.
//! Nobody has to say so: it is in who said what to whom.

use clanker_vadugwi::Vadugwi;

use crate::codec::{Pack, Unpack};

/// Exact sums, so the order things were learned in does not matter.
#[derive(Clone, Copy, Default)]
pub(crate) struct Tone {
    pub count: u32,
    sum: [u64; 7],
}

impl Tone {
    pub fn add(&mut self, felt: Vadugwi) {
        self.absorb(&Tone {
            count: 1,
            sum: felt.to_bytes().map(u64::from),
        });
    }

    pub fn absorb(&mut self, other: &Tone) {
        self.count += other.count;
        self.sum
            .iter_mut()
            .zip(other.sum)
            .for_each(|(a, b)| *a += b);
    }

    /// How far this lies from what is usual, in points, on each channel.
    /// `doubt` pretended meetings with the usual keep a rare word modest.
    pub fn lean(&self, usual: &Tone, doubt: f64) -> [f64; 7] {
        let (n, all) = (f64::from(self.count), f64::from(usual.count.max(1)));
        std::array::from_fn(|k| (self.sum[k] as f64 - n * usual.sum[k] as f64 / all) / (n + doubt))
    }

    pub fn pack(&self, out: &mut Pack) {
        out.u32(self.count);
        for x in self.sum {
            out.u32(x as u32);
            out.u32((x >> 32) as u32);
        }
    }

    pub fn unpack(from: &mut Unpack<'_>) -> Option<Self> {
        let mut tone = Self {
            count: from.u32()?,
            ..Self::default()
        };
        let most = 255 * u64::from(tone.count);
        for x in &mut tone.sum {
            *x = u64::from(from.u32()?) | u64::from(from.u32()?) << 32;
            if *x > most {
                return None;
            }
        }
        Some(tone)
    }
}
