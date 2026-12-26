//! What the owner thought of replies: kept, or thrown away, and which words
//! in them were wrong.
//!
//! Only the owner may rate, so that strangers cannot spoil the mind. The key
//! that proves it is made here the first time and never leaves by the public
//! address. Ratings are written down apart from the mind, so they outlast it
//! and can teach the next one.

use crate::Version;
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

/// Replies that can still be rated.
const RATEABLE: usize = 500;

/// A remark and the reply it got, waiting to be rated.
#[derive(Clone, Debug, PartialEq)]
pub struct Exchange {
    /// Which reply it is.
    pub id: u64,
    /// What was said to the mind.
    pub heard: String,
    /// What it answered.
    pub said: String,
}

/// A verdict on one reply.
#[derive(Clone, Debug, PartialEq)]
pub struct Rating {
    /// The reply.
    pub id: u64,
    /// Whether it was a good answer. `None` when only words were crossed out,
    /// or when a verdict was taken back.
    pub good: Option<bool>,
    /// The places of the words crossed out, counting words between spaces.
    pub wrong: Vec<usize>,
}

impl Rating {
    /// Read `<id> <good|bad|none> [<place>,<place>...]`.
    pub fn parse(text: &str) -> Option<Self> {
        let mut parts = text.split_whitespace();
        let id = parts.next()?.parse().ok()?;
        let good = match parts.next()? {
            "good" => Some(true),
            "bad" => Some(false),
            "none" => None,
            _ => return None,
        };
        let wrong = parts.next().map_or(Some(Vec::new()), |places| {
            places.split(',').map(|p| p.parse().ok()).collect()
        })?;
        parts.next().is_none().then_some(Self { id, good, wrong })
    }
}

/// The owner's key, the replies that can be rated, and where ratings go.
#[derive(Debug)]
pub struct Ratings {
    key: String,
    file: PathBuf,
    next: u64,
    recent: VecDeque<Exchange>,
}

impl Ratings {
    /// Keep ratings and the key to give them in `folder`. `first` numbers the
    /// first reply, and must be higher than any numbered before a restart.
    pub fn open(folder: &Path, first: u64) -> io::Result<Self> {
        let path = folder.join("owner.key");
        let key = match fs::read_to_string(&path) {
            Ok(key) if key.trim().len() >= 32 => key.trim().to_owned(),
            Ok(_) => return Err(io::Error::other("the owner's key is too short")),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let mut random = [0u8; 24];
                File::open("/dev/urandom")?.read_exact(&mut random)?;
                let key: String = random.iter().map(|b| format!("{b:02x}")).collect();
                let mut new = OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .mode(0o600)
                    .open(&path)?;
                new.write_all(key.as_bytes())?;
                key
            }
            Err(e) => return Err(e),
        };
        Ok(Self {
            key,
            file: folder.join("ratings.jsonl"),
            next: first,
            recent: VecDeque::new(),
        })
    }

    /// The key, to be handed to the owner and nobody else.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Whether `key` is the owner's, taking as long whichever part is wrong.
    pub fn is_owner(&self, key: &str) -> bool {
        key.len() == self.key.len()
            && key
                .bytes()
                .zip(self.key.bytes())
                .fold(0, |wrong, (a, b)| wrong | (a ^ b))
                == 0
    }

    /// Remember a reply so that it can be rated, and give its number.
    pub fn said(&mut self, heard: &str, said: &str) -> u64 {
        let id = self.next;
        self.next += 1;
        if self.recent.len() >= RATEABLE {
            self.recent.pop_front();
        }
        self.recent.push_back(Exchange {
            id,
            heard: heard.to_owned(),
            said: said.to_owned(),
        });
        id
    }

    /// Write a rating down with the `version` that gave the reply, and give back what it was about. The last rating
    /// of a reply is the one that counts. `None` when the reply is too old to
    /// rate or has no such words.
    pub fn rate(
        &self,
        rating: &Rating,
        version: &Version,
        quote: impl Fn(&str) -> String,
    ) -> io::Result<Option<Exchange>> {
        let Some(about) = self.recent.iter().find(|e| e.id == rating.id) else {
            return Ok(None);
        };
        let words = about.said.split_whitespace().count();
        if rating.wrong.iter().any(|&w| w >= words) {
            return Ok(None);
        }
        let line = format!(
            "{{{},\"id\":{},\"heard\":{},\"said\":{},\"good\":{},\"wrong\":{:?}}}\n",
            version.fields(),
            about.id,
            quote(&about.heard),
            quote(&about.said),
            rating.good.map_or("null".to_owned(), |g| g.to_string()),
            rating.wrong
        );
        OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(&self.file)?
            .write_all(line.as_bytes())?;
        Ok(Some(about.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn folder(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn only_the_owner_has_the_key_and_it_is_kept() {
        let folder = folder("ratings-key");
        let ratings = Ratings::open(&folder, 0).unwrap();
        let key = ratings.key().to_owned();
        assert_eq!(key.len(), 48);
        assert!(ratings.is_owner(&key));
        for k in 0..key.len() {
            for c in '0'..='~' {
                let mut other: Vec<char> = key.chars().collect();
                let same = other[k] == c;
                other[k] = c;
                assert_eq!(ratings.is_owner(&other.iter().collect::<String>()), same);
            }
            assert!(!ratings.is_owner(&key[..k]));
        }
        assert!(Ratings::open(&folder, 0).unwrap().is_owner(&key));
        let mode = |f: &str| folder.join(f).metadata().unwrap().permissions().mode() & 0o777;
        assert_eq!(mode("owner.key"), 0o600);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_reply_can_be_rated_while_it_is_recent() {
        let folder = folder("ratings-rate");
        let mut ratings = Ratings::open(&folder, 7).unwrap();
        let mut written = 0;
        let version = Version {
            program: "1.2.3+abc".to_owned(),
            taught: "def".to_owned(),
        };
        for n in 0..2_000u64 {
            let id = ratings.said(&format!("remark {n}"), "one two three");
            assert_eq!(id, n + 7);
            let old = id.saturating_sub(RATEABLE as u64);
            for (id, places, fits) in [
                (id, vec![0, 2], true),
                (id, vec![3], false),
                (old, vec![], false),
            ] {
                let rating = Rating {
                    id,
                    good: Some(n % 2 == 0),
                    wrong: places,
                };
                let about = ratings
                    .rate(&rating, &version, |t| format!("{t:?}"))
                    .unwrap();
                assert_eq!(about.is_some(), fits, "{n}");
                written += usize::from(fits);
            }
        }
        let text = fs::read_to_string(folder.join("ratings.jsonl")).unwrap();
        assert_eq!(text.lines().count(), written);
        let marks = format!("{{{},", version.fields());
        assert!(text.lines().all(|line| line.starts_with(&marks)));
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_rating_is_read_whole_or_not_at_all() {
        for id in 0..5_000u64 {
            for (word, good) in [("good", Some(true)), ("bad", Some(false)), ("none", None)] {
                let wrong = vec![id as usize % 7, 9];
                let text = format!("{id} {word} {},9", id % 7);
                assert_eq!(Rating::parse(&text), Some(Rating { id, good, wrong }));
                let plain = Rating::parse(&format!("{id} {word}")).unwrap();
                assert!(plain.wrong.is_empty());
            }
        }
        for text in [
            "",
            "5",
            "x good",
            "5 fine",
            "5 bad 1,x",
            "5 bad 1 2",
            "5 bad ,",
            "-1 good",
        ] {
            assert_eq!(Rating::parse(text), None, "{text}");
        }
    }
}
