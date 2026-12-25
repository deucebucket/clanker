use clanker_vadugwi::Axis;

use crate::Params;

/// Move one axis of a state at `x` toward an incoming value `y`.
///
/// `share` is the fraction of the incoming value that applies (1 when the
/// owner spoke, the contagion share when they listened). The step is a convex
/// blend, so the result always lies between `x` and `y`.
///
/// Inertia rises with the state's `arousal`, and recovery is slower than
/// injury: climbing out of low Valence, Gravity or Self-Worth, or coming
/// down from Urgency, meets extra drag in proportion to how far from rest
/// the state is. Falling from a good Valence is slightly easier. Each
/// adjustment scales with depth, so the step is continuous in `x` and `y`.
pub fn settle(axis: Axis, x: f64, y: f64, arousal: f64, share: f64, p: &Params) -> f64 {
    let gain = share * (1.0 - inertia(axis, x, y, arousal, p));
    x + gain * (y - x)
}

pub(crate) fn inertia(axis: Axis, x: f64, y: f64, arousal: f64, p: &Params) -> f64 {
    let base = (p.inertia + (arousal - 128.0) / 255.0 * p.arousal_stickiness)
        .clamp(p.inertia_min, p.inertia_max);
    let below = ((128.0 - x) / 128.0).max(0.0);
    let scaled = match axis {
        Axis::V if y > x => base * (1.0 + p.recovery_drag * below),
        Axis::V if y < x => base * (1.0 - p.positive_ease * ((x - 128.0) / 127.0).max(0.0)),
        Axis::G | Axis::W if y > x => base * (1.0 + p.recovery_drag * below),
        Axis::U if y < x => base * (1.0 + p.recovery_drag * x / 255.0),
        _ => base,
    };
    scaled.clamp(p.inertia_min, p.inertia_max)
}
