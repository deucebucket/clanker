use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use clanker_vadugwi::Vadugwi;

/// Something that reads a sentence into a VADUGWI coordinate.
pub trait Reader {
    /// Read one piece of text.
    fn read(&mut self, text: &str) -> io::Result<Vadugwi>;
}

/// The Python V8 sentence engine, kept running as a child process.
///
/// This is the reader until the sentence engine itself is ported. Text
/// the engine fails on reads as neutral, so one bad remark cannot stop it.
pub struct EngineProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

const SERVE: &str = "\
import sys
from engine.pendulum import compute_vadug
for line in sys.stdin:
    try:
        r, _ = compute_vadug(line.rstrip('\\n'))
        print(r.v, r.a, r.d, r.u, r.g, r.w, r.i, flush=True)
    except Exception:
        print(128, 128, 128, 0, 128, 128, 128, flush=True)
";

impl EngineProcess {
    /// Start the engine from the repository that contains `engine/`.
    pub fn start(repo_root: &Path) -> io::Result<Self> {
        let mut child = Command::new("python3")
            .args(["-u", "-c", SERVE])
            .current_dir(repo_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let stdin = child.stdin.take().expect("piped");
        let stdout = BufReader::new(child.stdout.take().expect("piped"));
        Ok(Self {
            child,
            stdin,
            stdout,
        })
    }
}

impl Reader for EngineProcess {
    fn read(&mut self, text: &str) -> io::Result<Vadugwi> {
        let line: String = text
            .chars()
            .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
            .collect();
        writeln!(self.stdin, "{line}")?;
        self.stdin.flush()?;
        let mut answer = String::new();
        self.stdout.read_line(&mut answer)?;
        let bad = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "sentence engine gave no reading",
            )
        };
        let mut bytes = [0u8; 7];
        let mut fields = answer.split_whitespace();
        for slot in &mut bytes {
            *slot = fields.next().and_then(|f| f.parse().ok()).ok_or_else(bad)?;
        }
        Ok(Vadugwi::from_bytes(bytes))
    }
}

impl Drop for EngineProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
