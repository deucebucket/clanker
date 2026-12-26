//! What must stay true however the mind changes: it keeps words and never
//! sentences, and it sorts words by the engine's classes and no others.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use clanker_mind::{Disposition, EngineProcess, Mind};
use clanker_vadugwi::{Class, Phase};

/// Letters in a row, spaces included, that count as a piece of a sentence.
const PIECE: usize = 9;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn pieces(text: &[u8]) -> impl Iterator<Item = Vec<u8>> + '_ {
    text.windows(PIECE)
        .filter(|w| w[1..PIECE - 1].contains(&b' '))
        .filter(|w| w.iter().all(|c| c.is_ascii_alphabetic() || *c == b' '))
        .map(<[u8]>::to_ascii_lowercase)
}

#[test]
fn the_classes_are_the_engines_own() {
    let out = Command::new("python3")
        .args([
            "-c",
            "from engine.word_classifier import ROLES; print(' '.join(ROLES))",
        ])
        .current_dir(repo())
        .output()
        .unwrap();
    let engine = String::from_utf8(out.stdout).unwrap();
    let engine: Vec<&str> = engine.split_whitespace().collect();
    let ours: Vec<&str> = Class::ALL.iter().map(|c| c.name()).collect();
    assert_eq!(ours, engine);
}

/// It hears a chapter of a novel, a thousand real remarks from three
/// people and its own replies to them, and nothing it writes to disk holds
/// a piece of any of it.
#[test]
fn no_piece_of_a_sentence_is_ever_written() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("direction");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let open = || {
        let engine = EngineProcess::start(&repo()).unwrap();
        Mind::open(dir.join("mind.words"), engine, Disposition::EVEN, false).unwrap()
    };
    let book = fs::read_to_string(repo().join("datasets/gutenberg/frankenstein.txt")).unwrap();
    let book: String = book.chars().skip(20_000).take(60_000).collect();
    let pool = fs::read_to_string(repo().join("datasets/council_v2_train.json")).unwrap();
    let remarks: Vec<&str> = pool
        .split("\"text\": \"")
        .skip(1)
        .filter_map(|t| t.split('"').next())
        .filter(|t| !t.contains('\\'))
        .take(1000)
        .collect();
    assert_eq!(remarks.len(), 1000);

    let mut mind = open();
    mind.read_book(&book).unwrap();
    let mut given: HashSet<Vec<u8>> = pieces(book.as_bytes()).collect();
    for (n, remark) in remarks.iter().enumerate() {
        let reply = mind.hear(["ana", "brian", "chidi"][n % 3], remark).unwrap();
        given.extend(pieces(remark.as_bytes()));
        given.extend(reply.said.iter().flat_map(|s| pieces(s.text.as_bytes())));
    }
    mind.hear("ana", "My sister is a very good nurse in Ohio.")
        .unwrap();
    given.extend(pieces(b"My sister is a very good nurse in Ohio"));
    assert!(given.len() > 50_000, "only {} pieces", given.len());

    let check = |when: &str| {
        let mut files = 0;
        for file in fs::read_dir(&dir).unwrap() {
            let bytes = fs::read(file.unwrap().path()).unwrap();
            files += 1;
            for piece in pieces(&bytes) {
                let text = String::from_utf8_lossy(&piece).into_owned();
                assert!(!given.contains(&piece), "{when}: kept {text:?}");
            }
        }
        assert!(files >= 2, "{when}: {files} files");
    };
    check("while talking");
    mind.close().unwrap();
    check("after closing");

    // The words themselves are there, with their weights and the engine's
    // classes, after a restart.
    let mind = open();
    let entry = |w: &str| mind.memory().entry(w).unwrap_or_else(|| panic!("no {w}"));
    assert_eq!(entry("not").classes[0].0, Class::Negator);
    assert_eq!(entry("my").classes[0].0, Class::SelfRef);
    assert_eq!(entry("sister").classes[0].0, Class::RelationRef);
    assert_eq!(entry("love").phase, Some(Phase::Solid));
    assert!(entry("love").weight > 5);
    assert_eq!(mind.memory().fact("ana", "sister"), Some("nurse"));
}
