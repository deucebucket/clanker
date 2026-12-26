//! Which Clanker is running, so that a chat can be traced to what said it.

use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// What decides how a reply comes out, apart from what visitors taught since.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Version {
    /// The release number with a mark of the program and the engine files:
    /// the same files give the same mark, and any change gives another.
    pub program: String,
    /// A mark of the words and weights it was taught.
    pub taught: String,
}

impl Version {
    /// Mark the `program`, the Python files of `engine`, and the mind at
    /// `words`.
    pub fn of(program: &Path, engine: &Path, words: &Path) -> io::Result<Self> {
        let mut files: Vec<PathBuf> = fs::read_dir(engine)?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<io::Result<_>>()?;
        files.retain(|path| path.extension().is_some_and(|e| e == "py"));
        files.sort();
        let mut mark = add(0xCBF2_9CE4_8422_2325, &fs::read(program)?);
        for path in files {
            mark = add(
                mark,
                path.file_name().unwrap_or_default().as_encoded_bytes(),
            );
            mark = add(mark, &fs::read(path)?);
        }
        // The file ends in its own checksum. A mind taught nothing has none.
        let mut sum = [0u8; 8];
        let taught = match File::open(words) {
            Ok(mut file) => {
                file.seek(SeekFrom::End(-8))?;
                file.read_exact(&mut sum)?;
                short(u64::from_le_bytes(sum))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => "untaught".to_owned(),
            Err(e) => return Err(e),
        };
        Ok(Self {
            program: format!("{}+{}", env!("CARGO_PKG_VERSION"), short(mark)),
            taught,
        })
    }

    /// Both marks as fields of a JSON object. Neither holds a character that
    /// needs escaping.
    pub fn fields(&self) -> String {
        format!(
            "\"version\":\"{}\",\"taught\":\"{}\"",
            self.program, self.taught
        )
    }
}

fn short(mark: u64) -> String {
    format!("{:08x}", mark >> 32)
}

fn add(mark: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(mark, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn any_change_gives_another_mark_and_the_same_files_the_same() {
        let at = std::env::temp_dir().join(format!("version-{}", std::process::id()));
        fs::create_dir_all(at.join("engine")).unwrap();
        let (program, words) = (at.join("program"), at.join("mind.words"));
        fs::write(&program, "one").unwrap();
        fs::write(at.join("engine/a.py"), "a").unwrap();
        let of = || Version::of(&program, &at.join("engine"), &words).unwrap();
        assert_eq!(of().taught, "untaught");
        let mut seen = HashSet::new();
        for n in 0..500u64 {
            match n % 3 {
                0 => fs::write(&program, n.to_string()).unwrap(),
                1 => fs::write(at.join("engine/a.py"), n.to_string()).unwrap(),
                _ => fs::write(at.join(format!("engine/b{n}.py")), "").unwrap(),
            }
            let now = of();
            assert_eq!(now, of());
            assert!(seen.insert(now.program), "{n}");
        }
        // What Python leaves behind is not the engine.
        let before = of();
        fs::write(at.join("engine/a.pyc"), "x").unwrap();
        assert_eq!(before, of());
        for n in 1..500u64 {
            let sum = (n << 32).to_le_bytes();
            fs::write(&words, [&b"some words"[..], &sum].concat()).unwrap();
            assert_eq!(of().taught, format!("{n:08x}"));
        }
        fs::remove_dir_all(at).unwrap();
    }
}
