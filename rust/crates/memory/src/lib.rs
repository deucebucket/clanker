//! Word-web episodic memory.
//!
//! An [`Episode`] is a remembered moment: what happened, how it felt when it
//! began, and how it felt once it had settled. Episodes are appended to a
//! checksummed log on disk and indexed by the words they contain.
//!
//! Recall works the way a word brings other words to mind. A cue word
//! activates the words it has shared episodes with ("wood" brings up "shop"
//! and "statue" if they were ever remembered together), and those words
//! bring up their episodes. Among the episodes that surface, the one chosen
//! is the one that fits the context and the listener's feelings best: it
//! began where the listener is now, and telling it is predicted to move them
//! toward the target state.

mod episode;
mod log;
mod passages;
mod recall;
mod store;
mod tagger;
mod voice;
mod web;

pub use episode::{Episode, Origin};
pub use log::OpenError;
pub use passages::passages;
pub use recall::{Cue, Recalled};
pub use store::{Concept, EpisodeId, Link, MemoryStore};
pub use tagger::{tag, Kinds, Parsed, Part, Phrase, Tagged};
