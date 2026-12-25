/// How strongly an Intent byte belongs to each of the five landmarks.
///
/// The landmarks sit at 0 (withdraw), 64 (deflect), 128 (neutral),
/// 192 (connect) and 255 (control). Each membership is a triangle peaking at
/// its landmark and reaching zero at the neighbours, so the five always sum
/// to one and every membership is continuous in the Intent byte. Anything
/// built from them inherits that continuity, which threshold tests on the raw
/// byte do not have.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct IntentMembership {
    /// Pulling away.
    pub withdraw: f64,
    /// Avoiding, not engaging.
    pub deflect: f64,
    /// No direction.
    pub neutral: f64,
    /// Reaching toward the listener.
    pub connect: f64,
    /// Directing or commanding the listener.
    pub control: f64,
}

const LANDMARKS: [f64; 5] = [0.0, 64.0, 128.0, 192.0, 255.0];

impl IntentMembership {
    /// Memberships for an Intent byte.
    pub fn of(intent: u8) -> Self {
        let x = f64::from(intent);
        let mut m = [0.0f64; 5];
        for seg in 0..4 {
            let (lo, hi) = (LANDMARKS[seg], LANDMARKS[seg + 1]);
            if x >= lo && x <= hi {
                let t = (x - lo) / (hi - lo);
                m[seg] = 1.0 - t;
                m[seg + 1] = t;
                break;
            }
        }
        Self {
            withdraw: m[0],
            deflect: m[1],
            neutral: m[2],
            connect: m[3],
            control: m[4],
        }
    }

    /// How much the message is aimed at the listener: zero up to neutral,
    /// one from connect upward.
    pub fn toward(&self) -> f64 {
        self.connect + self.control
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_of_unity_and_landmarks() {
        for i in 0..=255u8 {
            let m = IntentMembership::of(i);
            let parts = [m.withdraw, m.deflect, m.neutral, m.connect, m.control];
            assert!(parts.iter().all(|p| (0.0..=1.0).contains(p)), "{i}");
            assert!((parts.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{i}");
        }
        assert_eq!(IntentMembership::of(0).withdraw, 1.0);
        assert_eq!(IntentMembership::of(64).deflect, 1.0);
        assert_eq!(IntentMembership::of(128).neutral, 1.0);
        assert_eq!(IntentMembership::of(192).connect, 1.0);
        assert_eq!(IntentMembership::of(255).control, 1.0);
    }

    #[test]
    fn one_step_never_moves_a_membership_by_more_than_one_landmark_slope() {
        for i in 0..255u8 {
            let (m, n) = (IntentMembership::of(i), IntentMembership::of(i + 1));
            for (p, q) in [
                (m.withdraw, n.withdraw),
                (m.deflect, n.deflect),
                (m.neutral, n.neutral),
                (m.connect, n.connect),
                (m.control, n.control),
                (m.toward(), n.toward()),
            ] {
                assert!((p - q).abs() <= 1.0 / 63.0 + 1e-12, "{i}");
            }
        }
    }
}
