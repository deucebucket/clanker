use clanker_vadugwi::{IntentMembership, Raw};

use crate::{Params, D, G, V, W};

/// The push a message exerts on its listener beyond mood carry-over.
///
/// It depends only on the message's Valence and Intent, through the intent
/// memberships, so it is continuous in both bytes:
///
/// * attack: negative valence aimed at the listener, doubled under control;
/// * command: control intent, whatever the valence;
/// * support: positive valence with connect intent;
/// * withdrawal: the speaker pulling away;
/// * dismissal: negative valence with deflect intent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Force {
    /// Additive change per axis.
    pub delta: Raw,
    /// Fraction of the speaker's Dominance that may carry over: a commanding
    /// speaker's power does not become the listener's.
    pub dominance_transfer: f64,
}

impl Force {
    /// The force of a message with the given Valence and Intent bytes.
    pub fn of(valence: u8, intent: u8, p: &Params) -> Self {
        let m = IntentMembership::of(intent);
        let v = f64::from(valence);
        let neg = ((128.0 - v) / 128.0).max(0.0);
        let pos = ((v - 128.0) / 127.0).max(0.0);

        let attack = neg * m.toward() * (1.0 + m.control);
        let support = pos * m.connect;
        let dismissal = neg * m.deflect;

        let mut delta = [0.0; 7];
        delta[V] = -p.attack_valence * attack;
        delta[D] = -p.attack * attack - p.command * m.control + p.support_dominance * support
            - p.withdraw_dominance * m.withdraw;
        delta[W] = -p.attack * attack + p.support_worth * support
            - p.withdraw_worth * m.withdraw
            - p.dismiss_worth * dismissal;
        delta[G] = -p.withdraw_gravity * m.withdraw;
        Self {
            delta,
            dominance_transfer: 1.0 - p.command_shield * m.control,
        }
    }
}
