use crate::Axis;

/// Unquantized coordinate, in byte order. Used inside the math; quantize at
/// the boundary.
pub type Raw = [f64; 7];

/// A quantized VADUGWI coordinate.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Vadugwi {
    /// Valence.
    pub v: u8,
    /// Arousal.
    pub a: u8,
    /// Dominance.
    pub d: u8,
    /// Urgency.
    pub u: u8,
    /// Gravity.
    pub g: u8,
    /// Self-worth.
    pub w: u8,
    /// Intent.
    pub i: u8,
}

impl Default for Vadugwi {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

impl Vadugwi {
    /// The resting state: 128 everywhere, Urgency 0.
    pub const NEUTRAL: Vadugwi = Vadugwi {
        v: 128,
        a: 128,
        d: 128,
        u: 0,
        g: 128,
        w: 128,
        i: 128,
    };

    /// Build from the 7-byte wire form.
    pub const fn from_bytes(b: [u8; 7]) -> Self {
        Self {
            v: b[0],
            a: b[1],
            d: b[2],
            u: b[3],
            g: b[4],
            w: b[5],
            i: b[6],
        }
    }

    /// The 7-byte wire form.
    pub const fn to_bytes(self) -> [u8; 7] {
        [self.v, self.a, self.d, self.u, self.g, self.w, self.i]
    }

    /// Value on one axis.
    pub const fn get(self, axis: Axis) -> u8 {
        self.to_bytes()[axis.index()]
    }

    /// Lift to floats for the math.
    pub fn to_raw(self) -> Raw {
        let b = self.to_bytes();
        std::array::from_fn(|k| f64::from(b[k]))
    }

    /// Quantize a raw coordinate: clamp to the byte range, round half to even.
    pub fn from_raw(raw: &Raw) -> Self {
        Self::from_bytes(std::array::from_fn(|k| quantize(raw[k])))
    }

    /// Weighted squared distance to `other`.
    pub fn distance_sq(self, other: Vadugwi, weights: &Raw) -> f64 {
        let (x, y) = (self.to_raw(), other.to_raw());
        (0..7)
            .map(|k| weights[k] * (x[k] - y[k]) * (x[k] - y[k]))
            .sum()
    }
}

/// Clamp to `0..=255` and round half to even, matching Python's
/// `int(round(max(0, min(255, x))))`.
pub fn quantize(x: f64) -> u8 {
    x.clamp(0.0, 255.0).round_ties_even() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_rounds_half_to_even_and_clamps() {
        assert_eq!(quantize(0.5), 0);
        assert_eq!(quantize(1.5), 2);
        assert_eq!(quantize(2.5), 2);
        assert_eq!(quantize(254.5), 254);
        assert_eq!(quantize(-3.0), 0);
        assert_eq!(quantize(999.0), 255);
    }

    #[test]
    fn bytes_round_trip_for_every_axis_value() {
        for k in 0..7 {
            for x in 0..=255u8 {
                let mut b = Vadugwi::NEUTRAL.to_bytes();
                b[k] = x;
                let c = Vadugwi::from_bytes(b);
                assert_eq!(c.to_bytes(), b);
                assert_eq!(c.get(Axis::ALL[k]), x);
                assert_eq!(Vadugwi::from_raw(&c.to_raw()), c);
            }
        }
    }
}
