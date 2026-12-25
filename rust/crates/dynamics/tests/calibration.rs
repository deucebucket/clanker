//! The contagion estimator: does it recover the truth, and does it stay safe
//! when the data is garbage.

// Axes are addressed by index throughout; indexed loops read plainest.
#![allow(clippy::needless_range_loop)]

use clanker_dynamics::{receive_raw, ContagionEstimator, Params};
use clanker_testkit::SplitMix64;
use clanker_vadugwi::{Raw, Vadugwi};

const PRIOR: Raw = [0.5; 7];
const PRIOR_WEIGHT: f64 = 1000.0;

fn random(rng: &mut SplitMix64) -> Vadugwi {
    Vadugwi::from_bytes(rng.next_bytes7())
}

fn noisy_turn(rng: &mut SplitMix64, truth: &Params, noise: f64) -> (Vadugwi, Vadugwi, Vadugwi) {
    let (before, message) = (random(rng), random(rng));
    let mut after = receive_raw(before, message, truth);
    for value in &mut after {
        *value += noise * (2.0 * rng.unit() - 1.0);
    }
    (before, message, Vadugwi::from_raw(&after))
}

#[test]
fn no_evidence_returns_the_prior() {
    let prior = [0.9, 0.1, 0.5, 0.3, 0.7, 0.25, 0.0];
    assert_eq!(
        ContagionEstimator::new().estimate(&prior, PRIOR_WEIGHT),
        prior
    );
    assert_eq!(ContagionEstimator::new().estimate(&prior, 0.0), prior);
}

/// 300 worlds, each with its own hidden shares, 4,000 noisy turns apiece.
#[test]
fn recovers_planted_shares_from_noisy_turns() {
    let mut rng = SplitMix64::new(0xCA);
    let mut worst: f64 = 0.0;
    for _ in 0..300 {
        let truth = Params {
            contagion: std::array::from_fn(|_| 0.05 + 0.9 * rng.unit()),
            ..Params::default()
        };
        let model = Params::default();
        let mut est = ContagionEstimator::new();
        for _ in 0..4000 {
            let (before, message, after) = noisy_turn(&mut rng, &truth, 4.0);
            est.observe(before, message, after, &model);
        }
        let fitted = est.estimate(&PRIOR, PRIOR_WEIGHT);
        for k in 0..7 {
            worst = worst.max((fitted[k] - truth.contagion[k]).abs());
        }
    }
    assert!(worst < 0.03, "worst share error {worst}");
}

/// Fitted shares predict unseen turns better than the prior they started from.
#[test]
fn fitted_shares_predict_held_out_turns_better() {
    let mut rng = SplitMix64::new(0xCB);
    for _ in 0..100 {
        let truth = Params {
            contagion: std::array::from_fn(|_| 0.05 + 0.9 * rng.unit()),
            ..Params::default()
        };
        let prior_model = Params {
            contagion: PRIOR,
            ..Params::default()
        };
        let mut est = ContagionEstimator::new();
        for _ in 0..2000 {
            let (before, message, after) = noisy_turn(&mut rng, &truth, 4.0);
            est.observe(before, message, after, &prior_model);
        }
        let fitted_model = Params {
            contagion: est.estimate(&PRIOR, PRIOR_WEIGHT),
            ..prior_model.clone()
        };

        let (mut prior_err, mut fitted_err) = (0.0, 0.0);
        for _ in 0..2000 {
            let (before, message, after) = noisy_turn(&mut rng, &truth, 4.0);
            let seen = after.to_raw();
            let a = receive_raw(before, message, &prior_model);
            let b = receive_raw(before, message, &fitted_model);
            for k in 0..7 {
                prior_err += (a[k] - seen[k]).abs();
                fitted_err += (b[k] - seen[k]).abs();
            }
        }
        assert!(
            fitted_err < prior_err,
            "fitted {fitted_err} vs prior {prior_err}"
        );
    }
}

/// Whatever is fed in, the shares stay inside 0..=1, so the operator stays a
/// convex blend.
#[test]
fn garbage_cannot_push_shares_out_of_bounds() {
    let model = Params::default();
    let mut rng = SplitMix64::new(0xCC);
    let mut est = ContagionEstimator::new();
    for turn in 1..=2_000_000u64 {
        est.observe(random(&mut rng), random(&mut rng), random(&mut rng), &model);
        if turn % 50_000 == 0 {
            for weight in [0.0, 1.0, PRIOR_WEIGHT] {
                assert!(est
                    .estimate(&PRIOR, weight)
                    .iter()
                    .all(|s| (0.0..=1.0).contains(s)));
            }
        }
    }
    assert_eq!(est.turns(), 2_000_000);
    assert_eq!(ContagionEstimator::from_bytes(&est.to_bytes()), est);
}
