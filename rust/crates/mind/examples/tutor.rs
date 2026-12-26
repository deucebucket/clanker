//! Teach a mind from a tutor's marks on its replies.
//!
//! `tutor <store> <repo> <lessons> [rounds]`; for the shape of the lessons
//! see [`clanker_mind::Lesson::parse`].

use std::fs;
use std::time::Instant;

use clanker_mind::{Disposition, EngineProcess, Lesson, Mind};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [store, repo, lessons, how @ ..] = args.as_slice() else {
        return Err("tutor <store> <repo> <lessons> [rounds]".into());
    };
    let rounds = how.first().map_or(Ok(8), |r| r.parse())?;
    let engine = EngineProcess::start(repo.as_ref())?;
    let mut mind =
        Mind::open(store, engine, Disposition::HALF_FULL, false).map_err(|e| format!("{e:?}"))?;
    let start = Instant::now();
    let lessons = Lesson::parse(&fs::read_to_string(lessons)?);
    let taught = mind.tutor(&lessons, rounds)?;
    println!(
        "{taught} of {} lessons taught in {:.1?}",
        lessons.len(),
        start.elapsed()
    );
    Ok(())
}
