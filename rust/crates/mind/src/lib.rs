//! The conversation loop.
//!
//! A [`Mind`] hears people, keeps what they say as memories, learns how its
//! words land, and answers by telling the memory that fits the moment. It
//! can also read a book, keeping it as something read rather than lived.
//!
//! It answers two ways: by telling a memory word for word, and by composing
//! a new sentence out of word orders it has met, steered toward the reading
//! that would best move the listener and judged by reading its own drafts.
//! It knows no grammar beyond what it has heard or read.

mod disposition;
mod mind;
mod reader;
mod saved;

pub use disposition::Disposition;
pub use mind::{Composed, Mind, Reply};
pub use reader::{EngineProcess, Reader};
