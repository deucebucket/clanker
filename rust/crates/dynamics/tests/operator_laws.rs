//! Laws the turn operators must obey, checked exhaustively where the domain
//! allows (every byte triple per axis) and over millions of random turns
//! where it does not.

// Axes are addressed by index throughout; indexed loops read plainest.
#![allow(clippy::needless_range_loop)]

use std::thread;

use clanker_dynamics::legacy::state_transition;
use clanker_dynamics::{express, express_raw, receive, receive_raw, settle, Params};
use clanker_testkit::SplitMix64;
use clanker_vadugwi::{Axis, Vadugwi};

const EPS: f64 = 1e-9;
const SHARES: [f64; 3] = [1.0, 0.5, 0.25];

fn random(rng: &mut SplitMix64) -> Vadugwi {
    Vadugwi::from_bytes(rng.next_bytes7())
}

fn bytes() -> impl Iterator<Item = f64> {
    (0..=255u16).map(f64::from)
}

fn per_axis(check: impl Fn(Axis) + Sync) {
    thread::scope(|s| {
        for axis in Axis::ALL {
            let check = &check;
            s.spawn(move || check(axis));
        }
    });
}

/// 7 axes x 3 shares x 256^3 = 352 million steps.
#[test]
fn settle_never_overshoots_and_rises_with_the_incoming_value() {
    let p = Params::default();
    per_axis(|axis| {
        for share in SHARES {
            for arousal in bytes() {
                for x in bytes() {
                    let mut prev = f64::NEG_INFINITY;
                    for y in bytes() {
                        let out = settle(axis, x, y, arousal, share, &p);
                        assert!(
                            out >= x.min(y) - EPS && out <= x.max(y) + EPS,
                            "{axis:?} {x} {y}"
                        );
                        assert!(out >= prev - EPS, "{axis:?} x={x} y={y} a={arousal}");
                        prev = out;
                    }
                    assert_eq!(settle(axis, x, x, arousal, share, &p), x);
                }
            }
        }
    });
}

/// A better-off state stays better-off after hearing the same thing.
#[test]
fn settle_preserves_the_order_of_states() {
    let p = Params::default();
    per_axis(|axis| {
        for share in SHARES {
            for arousal in bytes() {
                for y in bytes() {
                    let mut prev = f64::NEG_INFINITY;
                    for x in bytes() {
                        let out = settle(axis, x, y, arousal, share, &p);
                        assert!(out >= prev - EPS, "{axis:?} x={x} y={y} a={arousal}");
                        prev = out;
                    }
                }
            }
        }
    });
}

#[test]
fn an_activated_state_moves_less() {
    let p = Params::default();
    per_axis(|axis| {
        for x in bytes() {
            for y in bytes() {
                let mut prev = f64::INFINITY;
                for arousal in bytes() {
                    let moved = (settle(axis, x, y, arousal, 1.0, &p) - x).abs();
                    assert!(moved <= prev + EPS, "{axis:?} x={x} y={y} a={arousal}");
                    prev = moved;
                }
            }
        }
    });
}

#[test]
fn recovery_is_slower_than_injury() {
    let p = Params::default();
    for arousal in bytes() {
        for depth in 1..=128u16 {
            let depth = f64::from(depth);
            for axis in [Axis::V, Axis::G, Axis::W] {
                let healed = settle(axis, 128.0 - depth, 128.0, arousal, 1.0, &p) - (128.0 - depth);
                let hurt = 128.0 - settle(axis, 128.0, 128.0 - depth, arousal, 1.0, &p);
                assert!(healed <= hurt + EPS, "{axis:?} depth={depth} a={arousal}");
            }
            let calmed = depth - settle(Axis::U, depth, 0.0, arousal, 1.0, &p);
            let alarmed = settle(Axis::U, 0.0, depth, arousal, 1.0, &p);
            assert!(calmed <= alarmed + EPS, "U depth={depth} a={arousal}");
        }
    }
    // Strict somewhere, or the law is vacuous.
    let healed = settle(Axis::V, 28.0, 128.0, 128.0, 1.0, &p) - 28.0;
    let hurt = 128.0 - settle(Axis::V, 128.0, 28.0, 128.0, 1.0, &p);
    assert!(healed < hurt - 1.0);
}

#[test]
fn neutral_is_a_fixed_point() {
    let p = Params::default();
    assert_eq!(
        receive(Vadugwi::NEUTRAL, Vadugwi::NEUTRAL, &p),
        Vadugwi::NEUTRAL
    );
    assert_eq!(
        express(Vadugwi::NEUTRAL, Vadugwi::NEUTRAL, &p),
        Vadugwi::NEUTRAL
    );
}

#[test]
fn speaking_only_filters_the_speaker_toward_their_words() {
    let p = Params::default();
    let mut rng = SplitMix64::new(0xE0);
    for _ in 0..5_000_000 {
        let (state, said) = (random(&mut rng), random(&mut rng));
        let (x, y, out) = (state.to_raw(), said.to_raw(), express_raw(state, said, &p));
        for k in 0..7 {
            assert!(out[k] >= x[k].min(y[k]) - EPS && out[k] <= x[k].max(y[k]) + EPS);
        }
    }
}

/// The legacy operator applied its "attack on the receiver" terms to the
/// speaker's own tracked state. Under `express` hostile words never cost the
/// speaker Dominance or Self-Worth they did not themselves express.
#[test]
fn hostile_words_do_not_wound_their_speaker() {
    let p = Params::default();
    let mut rng = SplitMix64::new(0xE1);
    let mut legacy_wounds = 0u32;
    for _ in 0..2_000_000 {
        let state = random(&mut rng);
        let mut said = random(&mut rng);
        said.v = rng.range_u8(0, 100);
        said.i = rng.range_u8(160, 255);
        said.d = rng.range_u8(state.d, 255);
        said.w = rng.range_u8(state.w, 255);
        let after = express(state, said, &p);
        assert!(
            after.d >= state.d && after.w >= state.w,
            "{state:?} {said:?}"
        );
        let old = state_transition(state, said, 0.6);
        legacy_wounds += u32::from(old.d < state.d || old.w < state.w);
    }
    assert!(
        legacy_wounds > 1_000_000,
        "legacy wounded the speaker {legacy_wounds} times"
    );
}

#[test]
fn a_listener_keeps_their_own_intent() {
    let p = Params::default();
    let mut rng = SplitMix64::new(0xE2);
    for _ in 0..2_000_000 {
        let (state, message) = (random(&mut rng), random(&mut rng));
        assert_eq!(receive(state, message, &p).i, state.i);
    }
}

#[test]
fn aim_decides_the_sign_of_the_push() {
    const D: usize = 2;
    const W: usize = 5;
    let p = Params::default();
    let mut rng = SplitMix64::new(0xE3);
    for _ in 0..3_000_000 {
        let (state, message) = (random(&mut rng), random(&mut rng));
        let aimless = Vadugwi { i: 128, ..message };
        let (hit, base) = (
            receive_raw(state, message, &p),
            receive_raw(state, aimless, &p),
        );
        if message.v < 128 && message.i > 128 {
            assert!(hit[W] <= base[W] + EPS, "attack raised worth: {message:?}");
        }
        if message.v > 128 && message.i > 128 && message.i <= 192 {
            assert!(
                hit[W] >= base[W] - EPS && hit[D] >= base[D] - EPS,
                "{message:?}"
            );
        }
        if message.i < 64 {
            assert!(
                hit[W] <= base[W] + EPS && hit[4] <= base[4] + EPS,
                "{message:?}"
            );
        }
    }
}

/// One step of any message or state byte moves the outcome by at most 3 on
/// any axis. The legacy operator jumps by more than 60 at its thresholds.
#[test]
fn outcomes_are_continuous_in_every_byte() {
    let p = Params::default();
    let mut rng = SplitMix64::new(0xE4);
    let (mut worst, mut legacy_worst) = (0u8, 0u8);
    for _ in 0..5_000_000 {
        let (state, message) = (random(&mut rng), random(&mut rng));
        let k = rng.below(7) as usize;
        let mut bumped = message.to_bytes();
        if bumped[k] == 255 {
            continue;
        }
        bumped[k] += 1;
        let bumped = Vadugwi::from_bytes(bumped);
        let jump = |a: Vadugwi, b: Vadugwi| {
            (0..7)
                .map(|j| a.to_bytes()[j].abs_diff(b.to_bytes()[j]))
                .max()
                .unwrap()
        };
        worst = worst.max(jump(
            receive(state, message, &p),
            receive(state, bumped, &p),
        ));
        worst = worst.max(jump(
            receive(message, state, &p),
            receive(bumped, state, &p),
        ));
        worst = worst.max(jump(
            express(state, message, &p),
            express(state, bumped, &p),
        ));
        worst = worst.max(jump(
            express(message, state, &p),
            express(bumped, state, &p),
        ));
        legacy_worst = legacy_worst.max(jump(
            state_transition(state, message, 0.6),
            state_transition(state, bumped, 0.6),
        ));
    }
    assert!(worst <= 3, "worst one-step jump {worst}");
    assert!(
        legacy_worst >= 60,
        "legacy worst one-step jump {legacy_worst}"
    );
}

#[test]
fn linear_params_are_the_plain_blend() {
    let mut rng = SplitMix64::new(0xE5);
    for _ in 0..2_000_000 {
        let (state, message) = (random(&mut rng), random(&mut rng));
        let w = 0.05 + 0.9 * rng.unit();
        let out = receive_raw(state, message, &Params::linear(w));
        let (x, y) = (state.to_raw(), message.to_raw());
        for k in 0..7 {
            assert!((out[k] - (x[k] * w + y[k] * (1.0 - w))).abs() < 1e-9);
        }
    }
}

/// Hearing or saying the same thing over and over settles; it never cycles.
/// Speaking settles within the rounding dead-band of the words themselves.
#[test]
fn a_repeated_turn_settles() {
    let p = Params::default();
    let dead_band = (0.5 / (1.0 - p.inertia_max)).ceil() as u8;
    let mut rng = SplitMix64::new(0xE6);
    for _ in 0..200_000 {
        let (start, message) = (random(&mut rng), random(&mut rng));
        for speaking in [false, true] {
            let step = |s| {
                if speaking {
                    express(s, message, &p)
                } else {
                    receive(s, message, &p)
                }
            };
            let (mut state, mut turns) = (start, 0);
            loop {
                let next = step(state);
                if next == state {
                    break;
                }
                state = next;
                turns += 1;
                assert!(
                    turns < 5000,
                    "no fixed point from {start:?} under {message:?}"
                );
            }
            if speaking {
                for k in 0..7 {
                    let gap = state.to_bytes()[k].abs_diff(message.to_bytes()[k]);
                    assert!(gap <= dead_band, "axis {k}: {state:?} vs {message:?}");
                }
            }
        }
    }
}

/// Temperament: the convex and order laws hold at every outlook, and a
/// sunnier outlook always recovers at least as far and falls no further.
#[test]
fn outlook_tilts_recovery_without_breaking_the_laws() {
    let outlooks = [-1.0, -0.5, 0.0, 0.5, 1.0];
    per_axis(|axis| {
        for arousal in (0..=255u16).step_by(5).map(f64::from) {
            for x in bytes() {
                let mut gloomier = [f64::NEG_INFINITY; 256];
                for outlook in outlooks {
                    let p = Params::default().with_outlook(outlook);
                    let mut prev = f64::NEG_INFINITY;
                    for (n, y) in bytes().enumerate() {
                        let out = settle(axis, x, y, arousal, 1.0, &p);
                        assert!(out >= x.min(y) - EPS && out <= x.max(y) + EPS);
                        assert!(out >= prev - EPS, "{axis:?} x={x} y={y} o={outlook}");
                        prev = out;
                        if axis != Axis::U {
                            assert!(out >= gloomier[n] - EPS, "{axis:?} x={x} y={y} o={outlook}");
                        }
                        gloomier[n] = out;
                    }
                }
            }
        }
    });
    let lift = |o: f64| {
        settle(
            Axis::V,
            40.0,
            128.0,
            128.0,
            1.0,
            &Params::default().with_outlook(o),
        )
    };
    assert!(lift(1.0) > lift(0.0) + 3.0 && lift(0.0) > lift(-1.0) + 3.0);
}
