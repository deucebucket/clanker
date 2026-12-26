//! Memory made of words.
//!
//! What is held is words, their weights, how they felt (VADUGWI), their
//! classes, and weighted ties between them. No sentence is ever kept: a
//! text changes the weights and is gone.
//!
//! Remembering is following ties. A word brings up the words it has kept
//! company with ("wood" brings up "shop" and "statue" if they were ever met
//! together), and which of them come first depends on how the listener
//! feels and what would move them toward their baseline. Speaking is
//! putting words in an order the mind has met before, favouring the words
//! that have tended to answer what was said.

mod claims;
mod classes;
mod codec;
mod deeds;
mod manner;
mod passages;
mod shape;
mod store;
mod tagger;
mod tone;
mod voice;
mod web;

pub use claims::{Ask, Owner};
pub use passages::passages;
pub use store::{Cue, Entry, Filled, Link, MemoryStore, OpenError, Recalled};
pub use tagger::{tag, Kinds, Parsed, Part, Phrase, Tagged};
pub use voice::{Fluency, Marked};
