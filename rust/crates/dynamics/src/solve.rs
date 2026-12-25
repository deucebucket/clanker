use clanker_vadugwi::{Raw, Vadugwi};

use crate::turn::listener_axis;
use crate::{Force, Params, A, D, G, U, V, W};

const I: usize = 6;

/// The box of messages a speaker can actually produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reach {
    /// Lowest producible byte per axis.
    pub lo: [u8; 7],
    /// Highest producible byte per axis.
    pub hi: [u8; 7],
}

impl Reach {
    /// What the V8 sentence engine can emit: its tanh saturation keeps
    /// V/A/D/G/W inside 8..=248.
    pub const ENGINE: Reach = Reach {
        lo: [8, 8, 8, 0, 8, 8, 0],
        hi: [248, 248, 248, 255, 248, 248, 255],
    };

    /// Every byte.
    pub const FULL: Reach = Reach {
        lo: [0; 7],
        hi: [255; 7],
    };
}

/// The best message for a target, and where it lands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solution {
    /// The message to send.
    pub message: Vadugwi,
    /// The listener's predicted state, unquantized.
    pub outcome: Raw,
    /// Weighted squared distance from `outcome` to the target.
    pub cost: f64,
}

impl Solution {
    /// Per axis, how far the target lies beyond what one message can do.
    pub fn shortfall(&self, target: Vadugwi) -> Raw {
        let t = target.to_raw();
        std::array::from_fn(|k| t[k] - self.outcome[k])
    }
}

/// Find the message within `reach` whose predicted outcome on `state` is
/// closest to `target` under `weights`.
///
/// The result is the exact optimum over all seven bytes. The directed force
/// depends only on the message's Valence and Intent; with those two fixed,
/// every other axis of the outcome is a non-decreasing function of its own
/// message byte, so each is settled by a binary search. The solver sweeps
/// Valence x Intent and searches the rest.
pub fn solve(
    state: Vadugwi,
    target: Vadugwi,
    weights: &Raw,
    reach: &Reach,
    p: &Params,
) -> Solution {
    let x = state.to_raw();
    let t = target.to_raw();
    let cost_of = |k: usize, value: f64| weights[k] * (value - t[k]) * (value - t[k]);
    let nearest = |k: usize, force: &Force| {
        nearest_on_monotone(reach.lo[k], reach.hi[k], t[k], |b| {
            listener_axis(k, &x, f64::from(b), force, p)
        })
    };

    let still = Force::of(128, 128, p);
    let (b_a, c_a) = nearest(A, &still);
    let (b_u, c_u) = nearest(U, &still);
    let fixed_cost = cost_of(A, c_a) + cost_of(U, c_u);

    let mut best: Option<Solution> = None;
    for b_i in reach.lo[I]..=reach.hi[I] {
        let c_i = listener_axis(I, &x, f64::from(b_i), &still, p);
        // Gravity's force term comes from withdrawal alone, so it is the
        // same for every Valence at this Intent.
        let (b_g, c_g) = nearest(G, &Force::of(128, b_i, p));
        let intent_cost = fixed_cost + cost_of(I, c_i) + cost_of(G, c_g);
        for b_v in reach.lo[V]..=reach.hi[V] {
            let force = Force::of(b_v, b_i, p);
            let c_v = listener_axis(V, &x, f64::from(b_v), &force, p);
            let (b_d, c_d) = nearest(D, &force);
            let (b_w, c_w) = nearest(W, &force);
            let cost = intent_cost + cost_of(V, c_v) + cost_of(D, c_d) + cost_of(W, c_w);
            if best.as_ref().is_none_or(|s| cost < s.cost) {
                best = Some(Solution {
                    message: Vadugwi {
                        v: b_v,
                        a: b_a,
                        d: b_d,
                        u: b_u,
                        g: b_g,
                        w: b_w,
                        i: b_i,
                    },
                    outcome: [c_v, c_a, c_d, c_u, c_g, c_w, c_i],
                    cost,
                });
            }
        }
    }
    best.expect("reach is never empty")
}

/// Over `lo..=hi`, the byte whose image under a non-decreasing `f` is
/// nearest `target`, with that image. Ties go to the lower byte.
fn nearest_on_monotone(lo: u8, hi: u8, target: f64, f: impl Fn(u8) -> f64) -> (u8, f64) {
    let (mut left, mut right) = (lo, hi);
    while left < right {
        let mid = left + (right - left) / 2;
        if f(mid) >= target {
            right = mid;
        } else {
            left = mid + 1;
        }
    }
    let at = f(left);
    if left > lo {
        let before = f(left - 1);
        if (before - target).abs() <= (at - target).abs() {
            return (left - 1, before);
        }
    }
    (left, at)
}
