//! The VADUGWI coordinate.
//!
//! Seven bytes: Valence, Arousal, Dominance, Urgency, Gravity, Self-Worth,
//! Intent. Every axis rests at 128 except Urgency, which rests at 0.

mod axis;
mod coord;
mod intent;

pub use axis::Axis;
pub use coord::{quantize, Raw, Vadugwi};
pub use intent::IntentMembership;
