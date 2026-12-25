use clanker_vadugwi::Vadugwi;

/// Where a memory came from. Recall reports it, so something read in a novel
/// is never passed off as something that happened.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Origin {
    /// It happened to the one remembering.
    Lived,
    /// Someone said it; the name is who.
    Told(String),
    /// Read in a work presented as fact; the name is the work.
    ReadAsFact(String),
    /// Read in a work of fiction: a lesson or a story, not evidence.
    ReadAsFiction(String),
}

impl Origin {
    /// Whether this is fiction.
    pub fn is_fiction(&self) -> bool {
        matches!(self, Origin::ReadAsFiction(_))
    }
}

/// One remembered moment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Episode {
    /// What happened, in words.
    pub text: String,
    /// How the words themselves read: what a listener receives on hearing
    /// them.
    pub felt: Vadugwi,
    /// How it felt when it began.
    pub before: Vadugwi,
    /// How it felt once it had settled.
    pub after: Vadugwi,
    /// Where the memory came from.
    pub origin: Origin,
}

impl Episode {
    /// A memory of something that happened to the one remembering, told as
    /// the whole story: its words carry how it turned out.
    pub fn lived(text: impl Into<String>, before: Vadugwi, after: Vadugwi) -> Self {
        Self {
            text: text.into(),
            felt: after,
            before,
            after,
            origin: Origin::Lived,
        }
    }

    /// What a listener receives when this memory is told to them: its
    /// words, offered as an act of connection.
    pub fn telling(&self) -> Vadugwi {
        Vadugwi {
            i: 192,
            ..self.felt
        }
    }
}
