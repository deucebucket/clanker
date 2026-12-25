//! The on-disk log.
//!
//! ```text
//! file    = "CLKMEM03" record*
//! record  = len:u32le  !len:u32le  fnv1a64(payload):u64le  payload
//! payload = felt[7] before[7] after[7] origin:u8 name_len:u16le name(utf-8) text(utf-8)
//! ```
//!
//! A record is only ever appended, so a crash can leave at most one
//! incomplete record at the end; opening drops it. Anything else that fails
//! a check is corruption and opening refuses, so damaged data is never
//! returned as if it were sound.

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use clanker_vadugwi::Vadugwi;

use crate::{Episode, Origin};

const MAGIC: &[u8; 8] = b"CLKMEM03";
const FRAME: usize = 16;
const COORDS: usize = 21;
const HEAD: usize = COORDS + 3;

/// Why a store could not be opened.
#[derive(Debug)]
pub enum OpenError {
    /// The file system refused.
    Io(io::Error),
    /// The file exists but is not a memory store.
    NotAStore,
    /// A complete record failed its checks at this byte offset.
    Corrupt {
        /// Offset of the damaged record.
        offset: u64,
    },
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OpenError::Io(e) => write!(f, "memory store i/o: {e}"),
            OpenError::NotAStore => write!(f, "file is not a memory store"),
            OpenError::Corrupt { offset } => write!(f, "memory store corrupt at byte {offset}"),
        }
    }
}

impl std::error::Error for OpenError {}

impl From<io::Error> for OpenError {
    fn from(e: io::Error) -> Self {
        OpenError::Io(e)
    }
}

pub(crate) struct Log {
    file: File,
    /// Whether every append reaches the device before returning.
    pub flush_each: bool,
}

pub(crate) struct Opened {
    pub log: Log,
    pub episodes: Vec<Episode>,
    pub dropped_bytes: u64,
}

impl Log {
    pub fn open(path: &Path) -> Result<Opened, OpenError> {
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        // Memories are personal: a new store is readable by its owner only.
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;

        if bytes.len() < MAGIC.len() {
            if !MAGIC.starts_with(&bytes) {
                return Err(OpenError::NotAStore);
            }
            let dropped_bytes = bytes.len() as u64;
            file.set_len(0)?;
            file.seek(SeekFrom::Start(0))?;
            file.write_all(MAGIC)?;
            file.sync_all()?;
            return Ok(Opened {
                log: Log {
                    file,
                    flush_each: true,
                },
                episodes: Vec::new(),
                dropped_bytes,
            });
        }
        if &bytes[..MAGIC.len()] != MAGIC {
            return Err(OpenError::NotAStore);
        }

        let mut episodes = Vec::new();
        let mut at = MAGIC.len();
        while bytes.len() - at >= FRAME {
            let corrupt = || OpenError::Corrupt { offset: at as u64 };
            let len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let check = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap());
            let hash = u64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap());
            if check != !len || (len as usize) < HEAD {
                return Err(corrupt());
            }
            let body = at + FRAME;
            if bytes.len() - body < len as usize {
                break;
            }
            let payload = &bytes[body..body + len as usize];
            if fnv1a64(payload) != hash {
                return Err(corrupt());
            }
            episodes.push(decode(payload).ok_or(OpenError::Corrupt { offset: at as u64 })?);
            at = body + len as usize;
        }

        let dropped_bytes = (bytes.len() - at) as u64;
        if dropped_bytes > 0 {
            file.set_len(at as u64)?;
            file.sync_all()?;
        }
        file.seek(SeekFrom::Start(at as u64))?;
        Ok(Opened {
            log: Log {
                file,
                flush_each: true,
            },
            episodes,
            dropped_bytes,
        })
    }

    /// Append records. With `flush_each` they are on the device on return.
    pub fn append(&mut self, episodes: &[Episode]) -> io::Result<()> {
        let too_large = || io::Error::new(io::ErrorKind::InvalidInput, "episode too large");
        let mut buf = Vec::new();
        for e in episodes {
            let (kind, name) = match &e.origin {
                Origin::Lived => (0u8, ""),
                Origin::Told(who) => (1, who.as_str()),
                Origin::ReadAsFact(work) => (2, work.as_str()),
                Origin::ReadAsFiction(work) => (3, work.as_str()),
            };
            let name_len = u16::try_from(name.len()).map_err(|_| too_large())?;
            let len = u32::try_from(HEAD + name.len() + e.text.len()).map_err(|_| too_large())?;
            let start = buf.len();
            buf.extend_from_slice(&len.to_le_bytes());
            buf.extend_from_slice(&(!len).to_le_bytes());
            buf.extend_from_slice(&[0; 8]);
            buf.extend_from_slice(&e.felt.to_bytes());
            buf.extend_from_slice(&e.before.to_bytes());
            buf.extend_from_slice(&e.after.to_bytes());
            buf.push(kind);
            buf.extend_from_slice(&name_len.to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(e.text.as_bytes());
            let hash = fnv1a64(&buf[start + FRAME..]);
            buf[start + 8..start + FRAME].copy_from_slice(&hash.to_le_bytes());
        }
        self.file.write_all(&buf)?;
        if self.flush_each {
            self.file.sync_data()?;
        }
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.file.sync_data()
    }
}

fn decode(payload: &[u8]) -> Option<Episode> {
    let name_len = usize::from(u16::from_le_bytes(
        payload[COORDS + 1..HEAD].try_into().unwrap(),
    ));
    let name = std::str::from_utf8(payload.get(HEAD..HEAD + name_len)?)
        .ok()?
        .to_owned();
    let origin = match (payload[COORDS], name.is_empty()) {
        (0, true) => Origin::Lived,
        (1, _) => Origin::Told(name),
        (2, _) => Origin::ReadAsFact(name),
        (3, _) => Origin::ReadAsFiction(name),
        _ => return None,
    };
    Some(Episode {
        felt: Vadugwi::from_bytes(payload[..7].try_into().unwrap()),
        before: Vadugwi::from_bytes(payload[7..14].try_into().unwrap()),
        after: Vadugwi::from_bytes(payload[14..COORDS].try_into().unwrap()),
        origin,
        text: std::str::from_utf8(&payload[HEAD + name_len..])
            .ok()?
            .to_owned(),
    })
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}
