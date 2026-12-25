use clanker_vadugwi::{Axis, Raw, Vadugwi};

use crate::settle::inertia;
use crate::{Force, Params, A, D};

/// Fits the contagion share of each axis from observed turns.
///
/// For one turn the model says
/// `after - before - force = share * transfer * (1 - inertia) * (message - before)`.
/// Everything but `share` is known, so each axis is a one-parameter
/// least-squares fit through the origin. The estimate is shrunk toward a
/// prior and held inside `0..=1`, which keeps the operator a convex blend
/// whatever the data says.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContagionEstimator {
    drive_sq: Raw,
    drive_moved: Raw,
    turns: u64,
}

impl ContagionEstimator {
    /// An estimator with no evidence.
    pub fn new() -> Self {
        Self::default()
    }

    /// Size of the saved form.
    pub const BYTES: usize = 120;

    /// The accumulated evidence, for saving.
    pub fn to_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        for k in 0..7 {
            out[8 * k..8 * k + 8].copy_from_slice(&self.drive_sq[k].to_le_bytes());
            out[56 + 8 * k..64 + 8 * k].copy_from_slice(&self.drive_moved[k].to_le_bytes());
        }
        out[112..].copy_from_slice(&self.turns.to_le_bytes());
        out
    }

    /// Restore evidence saved by [`ContagionEstimator::to_bytes`].
    pub fn from_bytes(bytes: &[u8; Self::BYTES]) -> Self {
        let f = |at: usize| f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        Self {
            drive_sq: std::array::from_fn(|k| f(8 * k)),
            drive_moved: std::array::from_fn(|k| f(56 + 8 * k)),
            turns: u64::from_le_bytes(bytes[112..].try_into().unwrap()),
        }
    }

    /// Number of turns observed.
    pub fn turns(&self) -> u64 {
        self.turns
    }

    /// Record one turn: the listener was at `before`, heard `message`, and
    /// was next observed at `after`. Axes observed at the edge of the byte
    /// range are skipped, since clamping hides how far they really moved.
    pub fn observe(&mut self, before: Vadugwi, message: Vadugwi, after: Vadugwi, p: &Params) {
        let (x, y, z) = (before.to_raw(), message.to_raw(), after.to_raw());
        let force = Force::of(message.v, message.i, p);
        for k in 0..7 {
            if z[k] <= 0.0 || z[k] >= 255.0 {
                continue;
            }
            let transfer = if k == D {
                force.dominance_transfer
            } else {
                1.0
            };
            let drive =
                transfer * (1.0 - inertia(Axis::ALL[k], x[k], y[k], x[A], p)) * (y[k] - x[k]);
            let moved = z[k] - x[k] - force.delta[k];
            self.drive_sq[k] += drive * drive;
            self.drive_moved[k] += drive * moved;
        }
        self.turns += 1;
    }

    /// The fitted shares. `prior_weight` is how much squared drive the prior
    /// is worth; with no evidence the prior is returned unchanged.
    pub fn estimate(&self, prior: &Raw, prior_weight: f64) -> Raw {
        std::array::from_fn(|k| {
            let denom = self.drive_sq[k] + prior_weight;
            if denom <= 0.0 {
                return prior[k];
            }
            ((self.drive_moved[k] + prior_weight * prior[k]) / denom).clamp(0.0, 1.0)
        })
    }
}
