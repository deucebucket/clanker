use clanker_vadugwi::Raw;

/// Constants of the turn-level operators.
///
/// The inertia terms mirror the sentence physics (`engine/pendulum.py`
/// `M_AROUSAL_SCALE`, `M_NEGATIVITY_BIAS`, `M_POSITIVITY_EASE`, `M_MIN`,
/// `M_MAX`), so one rule governs both timescales. The force magnitudes are
/// the peaks of the legacy branch adjustments. `contagion` is a prior:
/// [`crate::ContagionEstimator`] refits it from observed turns.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// Share of the previous state kept per turn at neutral arousal.
    pub inertia: f64,
    /// Extra inertia across the full arousal range: an activated state is
    /// harder to move.
    pub arousal_stickiness: f64,
    /// Extra inertia when recovering from a bad state, at full depth.
    pub recovery_drag: f64,
    /// Inertia given up when falling from a good valence, at full height.
    pub positive_ease: f64,
    /// Inertia floor: a state is never deaf.
    pub inertia_min: f64,
    /// Inertia ceiling: a state is never locked.
    pub inertia_max: f64,
    /// Per axis, the share of a speaker's coordinate that carries over to
    /// the listener. Intent is zero: a listener does not adopt the speaker's
    /// intent.
    pub contagion: Raw,
    /// Dominance and Self-Worth lost per unit of attack.
    pub attack: f64,
    /// Valence lost per unit of attack, beyond mood carry-over.
    pub attack_valence: f64,
    /// Dominance lost under a full command.
    pub command: f64,
    /// How much of a commanding speaker's Dominance is kept from carrying
    /// over to the listener (1 blocks all of it under full control).
    pub command_shield: f64,
    /// Self-Worth gained per unit of support.
    pub support_worth: f64,
    /// Dominance gained per unit of support.
    pub support_dominance: f64,
    /// Gravity lost when the speaker fully withdraws.
    pub withdraw_gravity: f64,
    /// Dominance lost when the speaker fully withdraws.
    pub withdraw_dominance: f64,
    /// Self-Worth lost when the speaker fully withdraws.
    pub withdraw_worth: f64,
    /// Self-Worth lost under a full dismissal.
    pub dismiss_worth: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            inertia: 0.6,
            arousal_stickiness: 0.25,
            recovery_drag: 0.15,
            positive_ease: 0.10,
            inertia_min: 0.30,
            inertia_max: 0.95,
            contagion: [1.0, 1.0, 0.5, 1.0, 1.0, 0.25, 0.0],
            attack: 15.0,
            attack_valence: 5.0,
            command: 12.0,
            command_shield: 1.0,
            support_worth: 15.0,
            support_dominance: 10.0,
            withdraw_gravity: 10.0,
            withdraw_dominance: 8.0,
            withdraw_worth: 5.0,
            dismiss_worth: 8.0,
        }
    }
}

impl Params {
    /// The same physics seen through a temperament. `outlook` runs from -1
    /// (glass half empty) to 1 (glass half full).
    ///
    /// At 0 nothing changes: recovery is slower than injury. Toward 1 the
    /// asymmetry shrinks and then reverses, so that at 1 a bad state lifts
    /// as easily as a neutral one fell and a good valence resists erosion.
    /// Toward -1 it deepens to three times the default.
    pub fn with_outlook(mut self, outlook: f64) -> Self {
        let tilt = 1.0 - 2.0 * outlook.clamp(-1.0, 1.0);
        self.recovery_drag *= tilt;
        self.positive_ease *= tilt;
        self
    }

    /// The plain blend `C = w*A + (1-w)*B` on every axis: no adaptive
    /// inertia, full carry-over, no directed force. This is the base term of
    /// the legacy operator.
    pub fn linear(a_weight: f64) -> Self {
        Self {
            inertia: a_weight,
            arousal_stickiness: 0.0,
            recovery_drag: 0.0,
            positive_ease: 0.0,
            inertia_min: 0.0,
            inertia_max: 1.0,
            contagion: [1.0; 7],
            attack: 0.0,
            attack_valence: 0.0,
            command: 0.0,
            command_shield: 0.0,
            support_worth: 0.0,
            support_dominance: 0.0,
            withdraw_gravity: 0.0,
            withdraw_dominance: 0.0,
            withdraw_worth: 0.0,
            dismiss_worth: 0.0,
        }
    }
}
