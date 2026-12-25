use clanker_vadugwi::{Axis, Raw, Vadugwi};

use crate::{settle, Force, Params, A, D};

/// The owner of `state` said something that reads as `utterance`.
///
/// A person's words are evidence of their own state, nothing more: every axis
/// filters toward the utterance and no directed force applies. Attacking
/// someone does not lower the attacker's own Dominance or Self-Worth.
pub fn express(state: Vadugwi, utterance: Vadugwi, p: &Params) -> Vadugwi {
    Vadugwi::from_raw(&express_raw(state, utterance, p))
}

/// [`express`] before quantization (clamped to the byte range).
pub fn express_raw(state: Vadugwi, utterance: Vadugwi, p: &Params) -> Raw {
    let (x, y) = (state.to_raw(), utterance.to_raw());
    std::array::from_fn(|k| settle(Axis::ALL[k], x[k], y[k], x[A], 1.0, p).clamp(0.0, 255.0))
}

/// The owner of `state` was told something that reads as `message`.
///
/// Each axis moves toward the message by its contagion share, then the
/// message's directed [`Force`] is added.
pub fn receive(state: Vadugwi, message: Vadugwi, p: &Params) -> Vadugwi {
    Vadugwi::from_raw(&receive_raw(state, message, p))
}

/// [`receive`] before quantization (clamped to the byte range).
pub fn receive_raw(state: Vadugwi, message: Vadugwi, p: &Params) -> Raw {
    let (x, y) = (state.to_raw(), message.to_raw());
    let force = Force::of(message.v, message.i, p);
    std::array::from_fn(|k| listener_axis(k, &x, y[k], &force, p))
}

/// One axis of [`receive_raw`], as a function of that axis of the message.
pub(crate) fn listener_axis(k: usize, x: &Raw, y: f64, force: &Force, p: &Params) -> f64 {
    let share = p.contagion[k]
        * if k == D {
            force.dominance_transfer
        } else {
            1.0
        };
    (settle(Axis::ALL[k], x[k], y, x[A], share, p) + force.delta[k]).clamp(0.0, 255.0)
}
