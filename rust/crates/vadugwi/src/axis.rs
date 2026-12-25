/// One of the seven dimensions, in byte order.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Axis {
    /// Valence: bad (0) to good (255).
    V,
    /// Arousal: calm to intense.
    A,
    /// Dominance: helpless to in control.
    D,
    /// Urgency: none (0) to critical.
    U,
    /// Gravity: crushing (0) to weightless.
    G,
    /// Self-worth: shattered to strong.
    W,
    /// Intent: withdraw, deflect, neutral, connect, control.
    I,
}

impl Axis {
    /// All axes in byte order.
    pub const ALL: [Axis; 7] = [
        Axis::V,
        Axis::A,
        Axis::D,
        Axis::U,
        Axis::G,
        Axis::W,
        Axis::I,
    ];

    /// Position of this axis in the 7-byte coordinate.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Resting value: 0 for Urgency, 128 for everything else.
    pub const fn rest(self) -> u8 {
        match self {
            Axis::U => 0,
            _ => 128,
        }
    }
}
