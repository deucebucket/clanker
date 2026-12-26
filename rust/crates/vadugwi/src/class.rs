//! The engine's own classifications, by its own names.

use crate::Vadugwi;

macro_rules! named {
    ($(#[$doc:meta])* $name:ident { $($(#[$each:meta])* $variant:ident = $text:literal,)+ }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
        #[repr(u8)]
        pub enum $name { $($(#[$each])* $variant,)+ }

        impl $name {
            /// Every one, in the engine's order.
            pub const ALL: &'static [Self] = &[$(Self::$variant,)+];

            /// The engine's name for it.
            pub fn name(self) -> &'static str {
                match self { $(Self::$variant => $text,)+ }
            }

            /// The one the engine calls `name`.
            pub fn from_name(name: &str) -> Option<Self> {
                match name { $($text => Some(Self::$variant),)+ _ => None }
            }
        }
    };
}

named! {
    /// What a word does in a sentence: the engine's structural roles
    /// (`ROLES` in `engine/word_classifier.py`), and no others.
    Class {
        /// Flips meaning.
        Inversion = "INVERSION",
        /// Breaks a pattern.
        Surprise = "SURPRISE",
        /// Gives way to power.
        Submission = "SUBMISSION",
        /// Exerts power.
        Power = "POWER",
        /// Moves toward its target.
        PullToward = "PULL_TOWARD",
        /// Moves away from its target.
        PullAway = "PULL_AWAY",
        /// A pull that has ended.
        PullResolved = "PULL_RESOLVED",
        /// The one speaking.
        SelfRef = "SELF_REF",
        /// Someone else.
        OtherRef = "OTHER_REF",
        /// Someone close.
        RelationRef = "RELATION_REF",
        /// Moves something from the self.
        Transfer = "TRANSFER",
        /// Moves something to the self.
        Acquire = "ACQUIRE",
        /// Carries its own feeling.
        Emotional = "EMOTIONAL",
        /// Scales the words near it up.
        Amplifier = "AMPLIFIER",
        /// Denies.
        Negator = "NEGATOR",
        /// Shrinks what follows.
        Compressor = "COMPRESSOR",
        /// Marks casual talk.
        RegisterCasual = "REGISTER_CASUAL",
        /// Places in time.
        Temporal = "TEMPORAL",
        /// Marks doubt.
        Hedge = "HEDGE",
        /// Joins.
        Connector = "CONNECTOR",
        /// Cuts what came before.
        Chopper = "CHOPPER",
        /// A thing owned.
        Possession = "POSSESSION",
        /// A means.
        Method = "METHOD",
        /// Closes.
        Finality = "FINALITY",
        /// Rest.
        Peace = "PEACE",
        /// Noise of thinking.
        Filler = "FILLER",
        /// Carries nothing of its own.
        Neutral = "NEUTRAL",
    }
}

named! {
    /// How firmly a word holds its feeling (`engine/phase.py`).
    Phase {
        /// Never flips.
        Solid = "SOLID",
        /// Context can flip it.
        Liquid = "LIQUID",
        /// Holds nothing of its own; context fills it.
        Gas = "GAS",
    }
}

/// One word of a text as the engine sorted it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Sorted {
    /// The word, lowercased.
    pub word: String,
    /// What it did there.
    pub class: Class,
    /// How firmly it holds its feeling.
    pub phase: Phase,
}

/// What the engine made of a text: how it felt, and what each word did.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Reading {
    /// How it read.
    pub felt: Vadugwi,
    /// Its words, in order.
    pub words: Vec<Sorted>,
}

impl From<Vadugwi> for Reading {
    fn from(felt: Vadugwi) -> Self {
        Self {
            felt,
            words: Vec::new(),
        }
    }
}
