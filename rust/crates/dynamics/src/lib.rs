//! Turn-level VADUGWI dynamics.
//!
//! Two operators move a tracked state from one turn to the next:
//!
//! * [`express`]: the owner of the state spoke. The utterance is evidence
//!   about their own state, so the state is filtered toward it.
//! * [`receive`]: someone else spoke to them. Mood carries over in part, and
//!   a message aimed at the listener pushes their Dominance and Self-Worth.
//!
//! [`solve`] inverts [`receive`]: given a state and a target it returns the
//! message that lands closest, over all seven bytes, exactly.
//! [`ContagionEstimator`] fits how much of a message actually carries over
//! from observed turns.
//!
//! [`legacy`] is the bit-exact port of the Python V8 `engine/solver.py`,
//! kept as the reference these operators replace.

mod calibrate;
mod field;
pub mod legacy;
mod params;
mod settle;
mod solve;
mod turn;

pub use calibrate::ContagionEstimator;
pub use field::Force;
pub use params::Params;
pub use settle::settle;
pub use solve::{solve, Reach, Solution};
pub use turn::{express, express_raw, receive, receive_raw};

pub(crate) const V: usize = 0;
pub(crate) const A: usize = 1;
pub(crate) const D: usize = 2;
pub(crate) const U: usize = 3;
pub(crate) const G: usize = 4;
pub(crate) const W: usize = 5;
