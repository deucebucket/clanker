//! Teach a new mind and leave it settled in one file, ready to be served.
//!
//! `teach <store> <repo> <conversations> [book]...`: conversations have one
//! turn per line and a blank line between them. Books are read after.

use std::fs;

use clanker_mind::{Disposition, EngineProcess, Mind};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [store, repo, talk, books @ ..] = args.as_slice() else {
        return Err("teach <store> <repo> <conversations> [book]...".into());
    };
    let engine = EngineProcess::start(repo.as_ref())?;
    let mut mind =
        Mind::open(store, engine, Disposition::HALF_FULL, false).map_err(|e| format!("{e:?}"))?;
    let turns = mind.overhear_all(repo.as_ref(), &fs::read_to_string(talk)?, 6)?;
    println!("{turns} turns, {} words", mind.memory().len());
    for book in books {
        let read = mind.read_book(&fs::read_to_string(book)?)?;
        println!("{book}: {read} sentences, {} words", mind.memory().len());
    }
    mind.rest()?;
    println!("ties {:?}", mind.memory().ties());
    mind.close()?;
    Ok(())
}
