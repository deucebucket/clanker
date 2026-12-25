//! The legacy port against the Python V8 engine, byte for byte.
//!
//! Inputs are regenerated from the SplitMix64 streams that
//! `tools/gen_golden.py` used; the golden files hold the Python outputs as
//! one FNV-1a64 per chunk, so a mismatch names the chunk that diverged.

// Axes are addressed by index throughout; indexed loops read plainest.
#![allow(clippy::needless_range_loop)]

use clanker_dynamics::legacy::{optimal_b_temperature, solve_for_b_range, state_transition, ZONES};
use clanker_testkit::{Fnv1a64, SplitMix64};
use clanker_vadugwi::Vadugwi;

const TRANSITIONS: &str = include_str!("../../../golden/legacy_transition.txt");
const EDGES: &str = include_str!("../../../golden/legacy_transition_edges.txt");
const SOLVER: &str = include_str!("../../../golden/legacy_solver.txt");
const CHUNK: usize = 4096;

fn data_lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
}

#[test]
fn every_branch_boundary_matches_python() {
    let mut cases = 0;
    for line in data_lines(EDGES) {
        let n: Vec<u8> = line.split(' ').map(|x| x.parse().unwrap()).collect();
        let a = Vadugwi::from_bytes(n[0..7].try_into().unwrap());
        let b = Vadugwi::from_bytes(n[7..14].try_into().unwrap());
        let want = Vadugwi::from_bytes(n[14..21].try_into().unwrap());
        assert_eq!(state_transition(a, b, 0.6), want, "a={a:?} b={b:?}");
        cases += 1;
    }
    assert_eq!(cases, 4 * 13 * 22 * 5);
}

#[test]
fn four_million_random_transitions_match_python() {
    let mut lines = data_lines(TRANSITIONS);
    let mut total = 0usize;
    while let Some(header) = lines.next() {
        let parts: Vec<&str> = header.split(' ').collect();
        assert_eq!(parts[0], "stream");
        let seed: u64 = parts[1].parse().unwrap();
        let weight: f64 = parts[2].parse().unwrap();
        let chunks: usize = parts[3].parse().unwrap();
        let mut rng = SplitMix64::new(seed);
        for chunk in 0..chunks {
            let want = u64::from_str_radix(lines.next().unwrap(), 16).unwrap();
            let mut hash = Fnv1a64::default();
            for _ in 0..CHUNK {
                let a = Vadugwi::from_bytes(rng.next_bytes7());
                let b = Vadugwi::from_bytes(rng.next_bytes7());
                hash.update(&state_transition(a, b, weight).to_bytes());
            }
            assert_eq!(
                hash.finish(),
                want,
                "seed {seed} weight {weight} chunk {chunk}"
            );
            total += CHUNK;
        }
    }
    assert_eq!(total, 1000 * CHUNK);
}

#[test]
fn zone_solver_matches_python() {
    let mut lines = data_lines(SOLVER);
    let names: Vec<&str> = lines.next().unwrap().split(' ').skip(1).collect();
    assert_eq!(names, ZONES.map(|z| z.name));
    let mut rng = SplitMix64::new(0xC1A4_0010);
    let mut chunks = 0;
    for (chunk, line) in lines.enumerate() {
        let want = u64::from_str_radix(line, 16).unwrap();
        let mut hash = Fnv1a64::default();
        for _ in 0..100 {
            let a = Vadugwi::from_bytes(rng.next_bytes7());
            for zone in &ZONES {
                for steps in [100, 256] {
                    let ranges = solve_for_b_range(a, zone, steps);
                    hash.update(&[ranges.len() as u8]);
                    for (lo, hi) in ranges {
                        hash.update(&[lo, hi]);
                    }
                }
                match optimal_b_temperature(a, zone) {
                    Some(best) => hash.update(&[1, best]),
                    None => hash.update(&[0, 0]),
                }
            }
        }
        assert_eq!(hash.finish(), want, "solver chunk {chunk}");
        chunks += 1;
    }
    assert_eq!(chunks, 20);
}
