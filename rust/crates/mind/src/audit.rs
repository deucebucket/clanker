//! What was said and answered, one line each, for whoever runs the server to
//! check how the mind behaves.
//!
//! The mind never reads this. It is kept apart from the memory, one file for
//! each day, readable by the owner alone, and thrown away after [`KEPT`] days.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// Days a chat is kept. The page tells visitors this number.
pub const KEPT: u64 = 90;

/// Bytes one day may take, so that nobody can fill the disk by talking.
const MOST: u64 = 50 << 20;

/// The folder chats are written to.
#[derive(Debug)]
pub struct Audit(PathBuf);

impl Audit {
    /// Keep chats in `folder`, making it if it is not there.
    pub fn open(folder: PathBuf) -> io::Result<Self> {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&folder)?;
        Ok(Self(folder))
    }

    /// Add one line, `fields` being the inside of a JSON object.
    pub fn write(&self, fields: &str) -> io::Result<()> {
        self.write_at(now(), fields)
    }

    fn write_at(&self, seconds: u64, fields: &str) -> io::Result<()> {
        let day = seconds / 86_400;
        let path = self.0.join(name(day));
        match path.metadata() {
            Ok(today) if today.len() > MOST => {
                return Err(io::Error::other("today's chats are full"));
            }
            Ok(_) => {}
            Err(_) => self.forget(day)?,
        }
        let (h, m, s) = (seconds / 3600 % 24, seconds / 60 % 60, seconds % 60);
        let line = format!(
            "{{\"at\":\"{}T{h:02}:{m:02}:{s:02}Z\",{fields}}}\n",
            date(day)
        );
        OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(path)?
            .write_all(line.as_bytes())
    }

    /// Remove days too old to keep, and nothing that is not a day of chats.
    fn forget(&self, today: u64) -> io::Result<()> {
        let oldest = name(today.saturating_sub(KEPT - 1));
        for entry in fs::read_dir(&self.0)?.flatten() {
            let file = entry.file_name();
            let Some(file) = file.to_str() else { continue };
            let ours = file.len() == oldest.len()
                && file.starts_with("chats-")
                && file.ends_with(".jsonl");
            if ours && *file < *oldest {
                fs::remove_file(entry.path())?;
            }
        }
        Ok(())
    }
}

fn now() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |d| d.as_secs())
}

fn name(day: u64) -> String {
    format!("chats-{}.jsonl", date(day))
}

/// The date `day` days after the start of 1970, as year-month-day.
fn date(day: u64) -> String {
    // Counted in eras of 400 years from a first of March, so that a leap day
    // comes last in its year.
    let z = day + 719_468;
    let (era, doe) = (z / 146_097, z % 146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    format!("{year:04}-{month:02}-{:02}", doy - (153 * mp + 2) / 5 + 1)
}

/// A short stand-in for a visitor's key. Whoever holds the key itself is that
/// visitor, so the key is not written down.
pub fn mask(key: &str) -> String {
    let hash = key.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    });
    format!("{:08x}", hash >> 32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn dates_follow_the_calendar() {
        let (mut y, mut m, mut d) = (1970u64, 1u64, 1u64);
        for day in 0..200_000 {
            assert_eq!(date(day), format!("{y:04}-{m:02}-{d:02}"));
            let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
            let long = match m {
                2 => 28 + u64::from(leap),
                4 | 6 | 9 | 11 => 30,
                _ => 31,
            };
            d += 1;
            if d > long {
                (d, m) = (1, m + 1);
            }
            if m > 12 {
                (m, y) = (1, y + 1);
            }
        }
    }

    #[test]
    fn chats_are_private_and_old_ones_go() {
        let folder = std::env::temp_dir().join(format!("audit-{}", std::process::id()));
        let audit = Audit::open(folder.clone()).unwrap();
        fs::write(folder.join("notes.txt"), "not a chat").unwrap();
        for day in 20_000..20_400u64 {
            for n in 0..5 {
                audit.write_at(day * 86_400 + n, "\"said\":\"hi\"").unwrap();
            }
            let path = folder.join(name(day));
            assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), 5);
            assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o600);
            let kept = fs::read_dir(&folder).unwrap().count() as u64 - 1;
            assert_eq!(kept, (day - 20_000 + 1).min(KEPT));
        }
        assert!(folder.join("notes.txt").exists());
        assert_eq!(
            folder.metadata().unwrap().permissions().mode() & 0o777,
            0o700
        );
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_key_is_not_written_down() {
        let mut seen = std::collections::HashSet::new();
        for n in 0..20_000u64 {
            let key = format!("{:016x}", n.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mask = mask(&key);
            assert_eq!(mask.len(), 8);
            seen.insert(mask);
        }
        assert!(seen.len() > 19_990);
    }
}
