//! The inverse solver against brute force.

// Axes are addressed by index throughout; indexed loops read plainest.
#![allow(clippy::needless_range_loop)]

use clanker_dynamics::{receive, receive_raw, solve, Params, Reach, Solution};
use clanker_testkit::SplitMix64;
use clanker_vadugwi::{Raw, Vadugwi};

const ONES: Raw = [1.0; 7];

fn random(rng: &mut SplitMix64) -> Vadugwi {
    Vadugwi::from_bytes(rng.next_bytes7())
}

fn random_in(rng: &mut SplitMix64, reach: &Reach) -> Vadugwi {
    Vadugwi::from_bytes(std::array::from_fn(|k| {
        rng.range_u8(reach.lo[k], reach.hi[k])
    }))
}

fn random_weights(rng: &mut SplitMix64) -> Raw {
    std::array::from_fn(|_| {
        if rng.below(5) == 0 {
            0.0
        } else {
            0.1 + 3.0 * rng.unit()
        }
    })
}

fn cost(state: Vadugwi, message: Vadugwi, target: Vadugwi, weights: &Raw, p: &Params) -> f64 {
    let (out, t) = (receive_raw(state, message, p), target.to_raw());
    (0..7)
        .map(|k| weights[k] * (out[k] - t[k]) * (out[k] - t[k]))
        .sum()
}

fn check_consistent(sol: &Solution, state: Vadugwi, target: Vadugwi, weights: &Raw, p: &Params) {
    assert_eq!(sol.outcome, receive_raw(state, sol.message, p));
    assert!((sol.cost - cost(state, sol.message, target, weights, p)).abs() < 1e-9);
}

/// 400 problems, each checked against every message in a random box of up
/// to 6^7 = 279,936 messages.
#[test]
fn matches_brute_force_on_small_boxes() {
    let p = Params::default();
    let mut rng = SplitMix64::new(0x50);
    let mut examined = 0u64;
    for _ in 0..400 {
        let (state, target, weights) =
            (random(&mut rng), random(&mut rng), random_weights(&mut rng));
        let mut reach = Reach::FULL;
        for k in 0..7 {
            let width = rng.range_u8(2, 5);
            reach.lo[k] = rng.range_u8(0, 255 - width);
            reach.hi[k] = reach.lo[k] + width;
        }
        let sol = solve(state, target, &weights, &reach, &p);
        check_consistent(&sol, state, target, &weights, &p);

        let mut best = f64::INFINITY;
        let mut b = reach.lo;
        'all: loop {
            best = best.min(cost(state, Vadugwi::from_bytes(b), target, &weights, &p));
            examined += 1;
            for k in 0..7 {
                if b[k] < reach.hi[k] {
                    b[k] += 1;
                    continue 'all;
                }
                b[k] = reach.lo[k];
            }
            break;
        }
        assert!(
            (sol.cost - best).abs() < 1e-9,
            "solver {} vs brute force {best}",
            sol.cost
        );
    }
    assert!(examined > 10_000_000, "only {examined} messages examined");
}

/// 150 problems over everything the sentence engine can say, each against
/// 100,000 random messages.
#[test]
fn no_sampled_message_beats_the_solution() {
    let p = Params::default();
    let mut rng = SplitMix64::new(0x51);
    for _ in 0..150 {
        let (state, target, weights) =
            (random(&mut rng), random(&mut rng), random_weights(&mut rng));
        let sol = solve(state, target, &weights, &Reach::ENGINE, &p);
        check_consistent(&sol, state, target, &weights, &p);
        for _ in 0..100_000 {
            let message = random_in(&mut rng, &Reach::ENGINE);
            assert!(cost(state, message, target, &weights, &p) >= sol.cost - 1e-9);
        }
    }
}

/// A target some message really produces is recovered to within rounding.
#[test]
fn reachable_targets_are_hit() {
    let p = Params::default();
    let mut rng = SplitMix64::new(0x52);
    for _ in 0..1000 {
        let state = random(&mut rng);
        let target = receive(state, random_in(&mut rng, &Reach::ENGINE), &p);
        let sol = solve(state, target, &ONES, &Reach::ENGINE, &p);
        assert!(
            sol.cost <= 7.0 * 0.25 + 1e-9,
            "cost {} for {state:?} -> {target:?}",
            sol.cost
        );
        assert!(sol
            .shortfall(target)
            .iter()
            .all(|gap| gap.abs() <= 0.5 + 1e-9));
    }
}

/// The legacy backward pass varied Valence alone. Searching all seven bytes
/// can only do as well or better, and usually does much better.
#[test]
fn seven_byte_search_beats_the_valence_sweep() {
    let p = Params::default();
    let mut rng = SplitMix64::new(0x53);
    let (mut solved, mut swept) = (0.0, 0.0);
    for _ in 0..500 {
        let (state, target) = (random(&mut rng), random(&mut rng));
        let sol = solve(state, target, &ONES, &Reach::ENGINE, &p);
        let sweep = (Reach::ENGINE.lo[0]..=Reach::ENGINE.hi[0])
            .map(|v| {
                cost(
                    state,
                    Vadugwi {
                        v,
                        ..Vadugwi::NEUTRAL
                    },
                    target,
                    &ONES,
                    &p,
                )
            })
            .fold(f64::INFINITY, f64::min);
        assert!(sol.cost <= sweep + 1e-9);
        solved += sol.cost;
        swept += sweep;
    }
    assert!(solved < 0.75 * swept, "solved {solved} vs swept {swept}");
}
