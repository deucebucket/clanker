//! What a mind keeps beside its memories: its own mood, where each person
//! it knows was left, and what it has learned about how its words land.
//!
//! ```text
//! file = "CLKMIND1" own[7] estimator[120] people:u32le (name_len:u16le name state[7] last[7])* fnv1a64:u64le
//! ```
//!
//! Written to a temporary file and renamed into place, so a crash leaves
//! either the old file or the new one.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

use clanker_dynamics::ContagionEstimator;
use clanker_vadugwi::Vadugwi;

const MAGIC: &[u8; 8] = b"CLKMIND1";

/// One person as the mind left them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Person {
    /// Their smoothed state.
    pub state: Vadugwi,
    /// The reading of the last thing they said.
    pub last_heard: Vadugwi,
}

#[derive(Debug, PartialEq)]
pub(crate) struct Saved {
    pub own: Vadugwi,
    pub estimator: ContagionEstimator,
    pub people: BTreeMap<String, Person>,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "mind state file is damaged")
}

pub(crate) fn save(path: &Path, saved: &Saved, durable: bool) -> io::Result<()> {
    let mut buf = Vec::from(MAGIC.as_slice());
    buf.extend_from_slice(&saved.own.to_bytes());
    buf.extend_from_slice(&saved.estimator.to_bytes());
    buf.extend_from_slice(&(saved.people.len() as u32).to_le_bytes());
    for (name, person) in &saved.people {
        let len = u16::try_from(name.len()).map_err(|_| invalid())?;
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&person.state.to_bytes());
        buf.extend_from_slice(&person.last_heard.to_bytes());
    }
    let hash = fnv1a64(&buf);
    buf.extend_from_slice(&hash.to_le_bytes());

    let tmp = path.with_extension("mind.tmp");
    // It names the people the mind knows, so only its owner may read it.
    let _ = fs::remove_file(&tmp);
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&tmp)?;
    file.write_all(&buf)?;
    if durable {
        file.sync_all()?;
    }
    fs::rename(&tmp, path)
}

pub(crate) fn load(path: &Path) -> io::Result<Option<Saved>> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let body_len = bytes.len().checked_sub(8).ok_or_else(invalid)?;
    let (body, hash) = bytes.split_at(body_len);
    if !body.starts_with(MAGIC) || fnv1a64(body).to_le_bytes() != hash {
        return Err(invalid());
    }
    let mut at = MAGIC.len();
    let mut take = |n: usize| -> io::Result<&[u8]> {
        let slice = body.get(at..at + n).ok_or_else(invalid)?;
        at += n;
        Ok(slice)
    };
    let own = Vadugwi::from_bytes(take(7)?.try_into().unwrap());
    let estimator = ContagionEstimator::from_bytes(take(120)?.try_into().unwrap());
    let count = u32::from_le_bytes(take(4)?.try_into().unwrap());
    let mut people = BTreeMap::new();
    for _ in 0..count {
        let len = usize::from(u16::from_le_bytes(take(2)?.try_into().unwrap()));
        let name = std::str::from_utf8(take(len)?)
            .map_err(|_| invalid())?
            .to_owned();
        let state = Vadugwi::from_bytes(take(7)?.try_into().unwrap());
        let last_heard = Vadugwi::from_bytes(take(7)?.try_into().unwrap());
        people.insert(name, Person { state, last_heard });
    }
    Ok(Some(Saved {
        own,
        estimator,
        people,
    }))
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}
