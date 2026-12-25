//! Bit-exact port of the Python V8 `engine/solver.py`.
//!
//! This is the reference the Python engine and Clanker-LM ran on. The golden
//! suite holds it to the Python outputs byte for byte. New code should use
//! [`crate::receive`], [`crate::express`] and [`crate::solve`].

use clanker_vadugwi::Vadugwi;

use crate::{D, G, V, W};

/// The receiver-inertia weight the Python engine uses by default.
pub const A_WEIGHT: f64 = 0.6;

/// `state_transition(a, b, a_weight)`: blend plus thresholded adjustments.
pub fn state_transition(a: Vadugwi, b: Vadugwi, a_weight: f64) -> Vadugwi {
    let b_weight = 1.0 - a_weight;
    let (ar, br) = (a.to_raw(), b.to_raw());
    let mut c: [f64; 7] = std::array::from_fn(|k| ar[k] * a_weight + br[k] * b_weight);
    let (b_v, b_i) = (i32::from(b.v), i32::from(b.i));

    if b_v < 125 && b_i > 60 {
        let attack_strength = f64::from(128 - b_v) / 128.0;
        let control_boost = f64::from((b_i - 128).max(0)) / 127.0;
        let total = attack_strength * (1.0 + control_boost);
        c[D] -= total * 15.0;
        c[W] -= total * 15.0;
        c[V] -= total * 5.0;
    }

    if b_i > 200 {
        let control_strength = f64::from(b_i - 200) / 55.0;
        c[D] -= control_strength * 12.0;
        if b.d > 128 {
            let d_excess = (c[D] - ar[D] * a_weight) * 0.3;
            c[D] = ar[D] * a_weight + d_excess;
        }
    } else if b_v > 135 && b_i > 155 {
        let heal_strength = f64::from(b_v - 128) / 127.0;
        let connect_boost = f64::from(b_i - 128) / 127.0;
        let total = heal_strength * (1.0 + connect_boost * 0.5);
        c[W] += total * 12.0;
        c[D] += total * 8.0;
    } else if b_i < 40 {
        let withdraw_strength = f64::from(40 - b_i) / 40.0;
        c[G] -= withdraw_strength * 10.0;
        c[D] -= withdraw_strength * 8.0;
        c[W] -= withdraw_strength * 5.0;
    } else if b_i > 60 && b_i < 120 && b_v < 128 {
        let dismiss_strength = f64::from(128 - b_v) / 128.0;
        c[W] -= dismiss_strength * 8.0;
    }

    Vadugwi::from_raw(&c)
}

/// A named region of (Valence, Dominance, Gravity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Zone {
    /// Zone name.
    pub name: &'static str,
    /// Centre on V, D, G.
    pub center: [u8; 3],
    /// Half-width on V, D, G.
    pub radius: [u8; 3],
}

/// `engine/zones_impl.py` `ZONES`, in table order.
pub const ZONES: [Zone; 9] = [
    Zone {
        name: "JOY",
        center: [156, 146, 137],
        radius: [30, 20, 10],
    },
    Zone {
        name: "RAGE",
        center: [77, 175, 160],
        radius: [35, 45, 30],
    },
    Zone {
        name: "GRIEF",
        center: [105, 100, 113],
        radius: [25, 25, 15],
    },
    Zone {
        name: "RESIGNATION",
        center: [120, 117, 124],
        radius: [15, 10, 6],
    },
    Zone {
        name: "ANXIETY",
        center: [101, 93, 134],
        radius: [30, 35, 25],
    },
    Zone {
        name: "CRISIS",
        center: [81, 82, 89],
        radius: [35, 35, 30],
    },
    Zone {
        name: "DEFLECTION",
        center: [124, 122, 128],
        radius: [5, 10, 3],
    },
    Zone {
        name: "EMPOWERMENT",
        center: [149, 131, 131],
        radius: [30, 25, 8],
    },
    Zone {
        name: "NEUTRAL",
        center: [128, 128, 128],
        radius: [8, 8, 8],
    },
];

impl Zone {
    /// Whether a state falls inside the zone on all three of its axes.
    pub fn contains(&self, s: Vadugwi) -> bool {
        [s.v, s.d, s.g]
            .iter()
            .zip(self.center)
            .zip(self.radius)
            .all(|((&x, c), r)| x.abs_diff(c) <= r)
    }
}

/// `solve_for_b_range`: sweep the message's Valence alone, everything else
/// neutral, and return the inclusive ranges that land in `zone`.
pub fn solve_for_b_range(a: Vadugwi, zone: &Zone, temperature_steps: u32) -> Vec<(u8, u8)> {
    let step = (256 / temperature_steps).max(1) as usize;
    let mut ranges: Vec<(u8, u8)> = Vec::new();
    let mut prev: Option<usize> = None;
    for bv in (0..256usize).step_by(step) {
        let b = Vadugwi {
            v: bv as u8,
            ..Vadugwi::NEUTRAL
        };
        if !zone.contains(state_transition(a, b, A_WEIGHT)) {
            continue;
        }
        match (prev, ranges.last_mut()) {
            (Some(p), Some(last)) if bv - p <= step => last.1 = bv as u8,
            _ => ranges.push((bv as u8, bv as u8)),
        }
        prev = Some(bv);
    }
    ranges
}

/// `optimal_b_temperature`: midpoint of the widest valid range (the first
/// one on ties), or `None` when the zone is unreachable.
pub fn optimal_b_temperature(a: Vadugwi, zone: &Zone) -> Option<u8> {
    let mut widest: Option<(u8, u8)> = None;
    for r in solve_for_b_range(a, zone, 256) {
        if widest.is_none_or(|w| r.1 - r.0 > w.1 - w.0) {
            widest = Some(r);
        }
    }
    widest.map(|(lo, hi)| ((u16::from(lo) + u16::from(hi)) / 2) as u8)
}
