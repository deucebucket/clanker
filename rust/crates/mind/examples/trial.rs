//! Teach a new mind from conversations, then say each line of a file to it.
//!
//! `trial <store> <repo> <conversations> <lines> [bland [pull [whole]]]`: conversations have one
//! turn per line and a blank line between them.

use std::fs;
use std::time::Instant;

use clanker_memory::Fluency;
use clanker_mind::{Disposition, EngineProcess, Mind};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [store, repo, talk, lines, how @ ..] = args.as_slice() else {
        return Err("trial <store> <repo> <conversations> <lines>".into());
    };
    let engine = EngineProcess::start(repo.as_ref())?;
    let mut mind =
        Mind::open(store, engine, Disposition::HALF_FULL, false).map_err(|e| format!("{e:?}"))?;
    if mind.memory().is_empty() {
        let start = Instant::now();
        mind.overhear_all(repo.as_ref(), &fs::read_to_string(talk)?, 6)?;
        mind.know_self("name", "Clanker")?;
        println!("learned in {:.1?}", start.elapsed());
    }
    if let Some(bland) = how.first() {
        mind.set_fluency(Fluency {
            bland: bland.parse()?,
            pull: how
                .get(1)
                .map_or(Ok(Fluency::default().pull), |p| p.parse())?,
            whole: how
                .get(2)
                .map_or(Ok(Fluency::default().whole), |p| p.parse())?,
            ..Fluency::default()
        });
    }
    println!(
        "{} words, ties {:?}",
        mind.memory().len(),
        mind.memory().ties()
    );
    for line in fs::read_to_string(lines)?.lines() {
        let start = Instant::now();
        let reply = mind.hear("robin", line)?;
        let took = start.elapsed();
        println!("\n> {line}   {:?}", reply.heard.felt.to_bytes());
        match &reply.said {
            Some(s) => println!("  {}   [{took:.0?}]", s.text),
            None => println!("  (nothing)"),
        }
        for d in &reply.drafts {
            println!(
                "    {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3}  {}",
                d.fit,
                d.answers,
                d.holds,
                d.suits,
                d.steers,
                d.taught,
                d.worn,
                d.attuned,
                d.called,
                d.text
            );
        }
    }
    Ok(())
}
