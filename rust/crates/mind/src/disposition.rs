use clanker_vadugwi::Vadugwi;

/// A temperament: where the mind rests and how it weathers things.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Disposition {
    /// The state it rests at and steers a conversation toward.
    pub baseline: Vadugwi,
    /// -1 (glass half empty) to 1 (glass half full): how readily it
    /// recovers from bad states and holds on to good ones.
    pub outlook: f64,
}

impl Disposition {
    /// Rests at neutral; recovers a little slower than it is hurt.
    pub const EVEN: Disposition = Disposition {
        baseline: Vadugwi::NEUTRAL,
        outlook: 0.0,
    };

    /// Rests a little bright, light and sure of itself; shakes things off.
    pub const HALF_FULL: Disposition = Disposition {
        baseline: Vadugwi {
            v: 152,
            a: 128,
            d: 140,
            u: 0,
            g: 142,
            w: 144,
            i: 128,
        },
        outlook: 0.75,
    };

    /// Rests a little low and heavy; bad news lingers.
    pub const HALF_EMPTY: Disposition = Disposition {
        baseline: Vadugwi {
            v: 104,
            a: 128,
            d: 116,
            u: 0,
            g: 114,
            w: 112,
            i: 128,
        },
        outlook: -0.75,
    };
}
