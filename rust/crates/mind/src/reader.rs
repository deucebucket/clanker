use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use clanker_vadugwi::{Class, Phase, Reading, Sorted, Vadugwi};

/// Something that reads a text: how it felt, and what each word did.
pub trait Reader {
    /// Read one piece of text.
    fn read(&mut self, text: &str) -> io::Result<Reading>;

    /// How a text lands on whoever it is said to. To them "you" is the self
    /// and "I" is someone else. Alike for a reader that cannot tell.
    fn lands(&mut self, text: &str) -> io::Result<Reading> {
        self.read(text)
    }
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

/// Answers one line per line. A line is whose view to take, a tab, and the
/// text; the answer is the seven axes, then `word|CLASS|PHASE` for
/// each word, all split by tabs.
const SERVE: &str = "\
import sys
from engine.pendulum import compute_vadug
from engine.phase import get_phase
for line in sys.stdin:
    try:
        view, _, text = line.rstrip('\\n').partition('\\t')
        r, c = compute_vadug(text, perspective=view)
        out = [str(x) for x in (r.v, r.a, r.d, r.u, r.g, r.w, r.i)]
        out += ['|'.join((t['word'], t['role'], get_phase(t['word']))) for t in c['trace'] if t['word']]
    except Exception:
        out = ['128', '128', '128', '0', '128', '128', '128']
    print('\\t'.join(out), flush=True)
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

impl EngineProcess {
    /// The system's number for the engine's process.
    pub fn id(&self) -> u32 {
        self.child.id()
    }
}

impl EngineProcess {
    fn read_as(&mut self, view: &str, text: &str) -> io::Result<Reading> {
        let line: String = text
            .chars()
            .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
            .collect();
        writeln!(self.stdin, "{view}\t{line}")?;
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
        let mut fields = answer.trim_end_matches('\n').split('\t');
        for slot in &mut bytes {
            *slot = fields.next().and_then(|f| f.parse().ok()).ok_or_else(bad)?;
        }
        let sorted = |field: &str| {
            let mut parts = field.rsplitn(3, '|');
            let phase = Phase::from_name(parts.next()?)?;
            let class = Class::from_name(parts.next()?)?;
            let word = parts.next()?.to_owned();
            Some(Sorted { word, class, phase })
        };
        // A class this side does not know means the two lists have drifted
        // apart, which must stop everything rather than pass unnoticed.
        let words = fields
            .map(|f| sorted(f).ok_or_else(bad))
            .collect::<io::Result<_>>()?;
        Ok(Reading {
            felt: Vadugwi::from_bytes(bytes),
            words,
        })
    }
}

impl Reader for EngineProcess {
    fn read(&mut self, text: &str) -> io::Result<Reading> {
        self.read_as("speaker", text)
    }

    fn lands(&mut self, text: &str) -> io::Result<Reading> {
        self.read_as("listener", text)
    }
}

/// Read many texts with several engines at once, in the order given.
pub fn read_all(repo_root: &Path, texts: &[&str], engines: usize) -> io::Result<Vec<Reading>> {
    let share = texts.len().div_ceil(engines.max(1)).max(1);
    std::thread::scope(|scope| {
        let parts: Vec<_> = texts
            .chunks(share)
            .map(|part| {
                scope.spawn(move || {
                    let mut engine = EngineProcess::start(repo_root)?;
                    part.iter().map(|t| engine.read(t)).collect()
                })
            })
            .collect();
        let mut out = Vec::with_capacity(texts.len());
        for part in parts {
            let read: io::Result<Vec<Reading>> = part.join().expect("a reader stopped");
            out.extend(read?);
        }
        Ok(out)
    })
}

impl Drop for EngineProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
