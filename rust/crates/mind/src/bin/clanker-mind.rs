//! A local page for talking with a mind and watching it work.
//!
//! ```text
//! clanker-mind <store file> [--repo <path with engine/>] [--outlook full|even|empty] [--port 7717]
//!              [--public <host name>[,<host name>...]] [--talk <conversations>] [--book <text file>]
//!              [--log <folder>] [--rate <folder>]
//! ```
//!
//! An empty mind first learns from the `--talk` file (one turn per line, a
//! blank line between conversations) and then from the `--book`.
//!
//! With `--log` each remark and its reply are written to a file for that day in
//! the folder, for whoever runs the server to check. The mind never reads it.
//!
//! With `--rate` the owner can say which replies were good and which words were
//! wrong, and the folder holds those ratings and the key that proves who the
//! owner is. The page at `/owner` hands the key to the browser that opens it,
//! and answers only to names other than the first public one, which is the one
//! strangers use.
//!
//! With `--public` it listens on every interface and answers requests
//! addressed to one of those host names, for running behind a hosting proxy. Then
//! strangers share one mind, so: a visitor is known by their name plus a key
//! their browser keeps, nobody is shown anyone else, remarks are capped in
//! length and in how fast one address may send them, and nobody can make it
//! read a book.
//!
//! Each connection has its own thread and a fixed time to send its request,
//! so a slow visitor holds up nobody; the mind itself hears one at a time.
//!
//! Listens on 127.0.0.1 only and answers only requests addressed to this
//! machine by a loopback name. Requests that change anything must also
//! carry the header `X-Clanker: 1`, which a page on another site cannot
//! send.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use clanker_mind::{
    mask, Audit, Composed, Disposition, EngineProcess, Meter, Mind, Rating, Ratings, Reply, Tally,
    Usage, Version, KEPT,
};
use clanker_vadugwi::Vadugwi;

const PAGE: &str = include_str!("../../ui/index.html");
const ABOUT: &str = include_str!("../../ui/about.html");
const MAX_BODY: usize = 8 << 20;
const PUBLIC_MAX_BODY: usize = 2000;
const PUBLIC_MAX_REMARK: usize = 400;
/// Connections served at once; more than this are turned away.
const MOST_AT_ONCE: usize = 64;
/// How long a visitor has to send a whole request.
const PATIENCE: Duration = Duration::from_secs(10);
/// Remarks one address may send in a burst, and how long each takes to earn
/// back.
const BURST: f64 = 10.0;
const EARN_BACK: f64 = 3.0;
/// Addresses remembered before those with nothing owing are forgotten.
const PACED: usize = 4096;

/// How the server is exposed.
struct Exposure {
    /// The host names requests may be addressed to; `None` means loopback.
    public: Option<Vec<String>>,
}

/// Who an address stands for. One household is commonly given a whole /64 of
/// IPv6 addresses, so those count as one.
fn household(who: IpAddr) -> IpAddr {
    match who.to_canonical() {
        IpAddr::V6(v6) => IpAddr::V6((v6.to_bits() >> 64 << 64).into()),
        v4 => v4,
    }
}

/// How fast each address has been sending remarks.
#[derive(Default)]
struct Pace(HashMap<IpAddr, (f64, Instant)>);

impl Pace {
    /// Whether this address may send another remark now; if so it is counted.
    fn allow(&mut self, who: IpAddr, now: Instant) -> bool {
        let who = household(who);
        let left = |&(left, at): &(f64, Instant)| {
            (left + now.saturating_duration_since(at).as_secs_f64() / EARN_BACK).min(BURST)
        };
        if self.0.len() >= PACED {
            self.0.retain(|_, seen| left(seen) < BURST);
        }
        let had = self.0.get(&who).map_or(BURST, left);
        let allowed = had >= 1.0;
        self.0
            .insert(who, (if allowed { had - 1.0 } else { had }, now));
        allowed
    }
}

/// Reads from a visitor until a fixed moment, however slowly they send.
struct Until {
    stream: TcpStream,
    end: Instant,
}

impl Read for Until {
    fn read(&mut self, into: &mut [u8]) -> io::Result<usize> {
        let left = self.end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(left))?;
        self.stream.read(into)
    }
}

/// What every connection shares.
struct Shared {
    mind: Mutex<Mind<EngineProcess>>,
    pace: Mutex<Pace>,
    exposure: Exposure,
    tally: Mutex<Tally>,
    /// Where chats are written down, if they are.
    audit: Option<Audit>,
    /// What the owner thought of replies, if they can say.
    ratings: Option<Mutex<Ratings>>,
    package: Package,
    /// Which Clanker this is.
    version: Version,
}

/// Where the parts of the program are, for saying how big they are.
struct Package {
    engine: PathBuf,
    weights: PathBuf,
    /// Bytes of the whole container it is installed in, if it is in one.
    installed: Option<u64>,
}

/// Bytes in the files under `at` that are on the disk numbered `disk`.
fn bytes_under(at: &Path, disk: u64) -> u64 {
    let Ok(entries) = std::fs::read_dir(at) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|e| Some((e.path(), e.path().symlink_metadata().ok()?)))
        .filter(|(_, about)| about.dev() == disk)
        .map(|(path, about)| match about.is_dir() {
            true => bytes_under(&path, disk),
            false => about.len(),
        })
        .sum()
}

fn folder(at: &Path) -> u64 {
    at.metadata()
        .map_or(0, |about| bytes_under(at, about.dev()))
}

/// How big it is and what it has cost to run, for the page about it.
fn facts(shared: &Shared) -> String {
    let (helper, words) = {
        let mind = hold(&shared.mind);
        (mind.reader().id(), mind.memory().len())
    };
    let size = |path: &Path| path.metadata().map_or(0, |about| about.len());
    let now = Meter::start(helper).read();
    let tally = *hold(&shared.tally);
    let (processor, took) = tally.mean().unwrap_or_default();
    let (busy, up) = clanker_mind::since_start(helper).unzip();
    format!(
        "{{{},\"logged\":{},\"words\":{words},\"weights\":{},\"program\":{},\"engine\":{},\"installed\":{},\"replies\":{},\"processor\":{:.4},\"took\":{:.4},\"busy\":{},\"up\":{:.1},\"cores\":{},\"memory\":{},\"all_memory\":{},\"graphics\":{}}}",
        shared.version.fields(),
        shared.audit.as_ref().map_or(0, |_| KEPT),
        size(&shared.package.weights),
        std::env::current_exe().map_or(0, |path| size(&path)),
        folder(&shared.package.engine),
        shared
            .package
            .installed
            .map_or("null".to_owned(), |n| n.to_string()),
        tally.replies,
        processor.as_secs_f64(),
        took.as_secs_f64(),
        busy.map_or("null".to_owned(), |b| format!("{:.2}", b.as_secs_f64())),
        up.unwrap_or_default().as_secs_f64(),
        now.cores,
        now.memory,
        now.all_memory,
        now.graphics
    )
}

/// A thread that died holding the lock may have left the state half
/// changed: stop, and be started again from what is saved.
fn hold<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|_| {
        eprintln!("a request died part way: stopping");
        std::process::exit(1)
    })
}

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut store = None;
    let mut repo = PathBuf::from(".");
    let mut disposition = Disposition::HALF_FULL;
    let mut port = 7717u16;
    let mut exposure = Exposure { public: None };
    let (mut talk, mut book, mut log, mut rate) = (None, None, None, None);
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| bad(&format!("{arg} needs a value")))
        };
        match arg.as_str() {
            "--repo" => repo = PathBuf::from(value()?),
            "--port" => port = value()?.parse().map_err(|_| bad("--port needs a number"))?,
            "--public" => {
                let names = value()?.to_ascii_lowercase();
                exposure.public = Some(names.split(',').map(str::to_owned).collect());
            }
            "--talk" => talk = Some(PathBuf::from(value()?)),
            "--rate" => rate = Some(PathBuf::from(value()?)),
            "--log" => log = Some(PathBuf::from(value()?)),
            "--book" => book = Some(PathBuf::from(value()?)),
            "--outlook" => {
                disposition = match value()?.as_str() {
                    "full" => Disposition::HALF_FULL,
                    "even" => Disposition::EVEN,
                    "empty" => Disposition::HALF_EMPTY,
                    _ => return Err(bad("--outlook is full, even or empty")),
                }
            }
            _ => store = Some(PathBuf::from(arg)),
        }
    }
    let store = store.ok_or_else(|| bad("give the path of the memory file to open or create"))?;
    let reader = EngineProcess::start(&repo)?;
    let mut mind =
        Mind::open(&store, reader, disposition, true).map_err(|e| bad(&format!("{e:?}")))?;

    if mind.memory().is_empty() {
        if let Some(path) = talk {
            mind.overhear_all(&repo, &std::fs::read_to_string(path)?, 4)?;
        }
        if let Some(path) = book {
            mind.read_book(&std::fs::read_to_string(path)?)?;
        }
    }
    mind.know_self("name", "Clanker")?;
    let address = if exposure.public.is_some() {
        "0.0.0.0"
    } else {
        "127.0.0.1"
    };
    let listener = TcpListener::bind((address, port))?;
    println!(
        "mind open at {} holding {} words",
        store.display(),
        mind.memory().len()
    );
    println!("http://{address}:{port}/");
    let version = Version::of(&std::env::current_exe()?, &repo.join("engine"), &store)?;
    println!("version {}, taught {}", version.program, version.taught);
    let shared = Shared {
        mind: Mutex::new(mind),
        pace: Mutex::default(),
        exposure,
        tally: Mutex::default(),
        audit: log.map(Audit::open).transpose()?,
        ratings: rate
            .map(|folder| Ratings::open(&folder, since_1970()).map(Mutex::new))
            .transpose()?,
        package: Package {
            engine: repo.join("engine"),
            weights: store,
            installed: Path::new("/.dockerenv")
                .exists()
                .then(|| folder(Path::new("/"))),
        },
        version,
    };
    let busy = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|threads| {
        use std::sync::atomic::Ordering::SeqCst;
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            if busy.load(SeqCst) >= MOST_AT_ONCE {
                continue;
            }
            busy.fetch_add(1, SeqCst);
            let (shared, busy) = (&shared, &busy);
            let started = std::thread::Builder::new().spawn_scoped(threads, move || {
                if let Err(e) = serve(stream, shared) {
                    eprintln!("request failed: {e}");
                }
                busy.fetch_sub(1, SeqCst);
            });
            if started.is_err() {
                busy.fetch_sub(1, SeqCst);
            }
        }
    });
    Ok(())
}

/// Thousandths of a second since 1970, which no restart can turn back.
fn since_1970() -> u64 {
    let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    since.map_or(0, |d| d.as_millis() as u64)
}

fn bad(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.to_owned())
}

fn serve(stream: TcpStream, shared: &Shared) -> io::Result<()> {
    let exposure = &shared.exposure;
    stream.set_write_timeout(Some(PATIENCE))?;
    let mut reader = BufReader::new(Until {
        stream: stream.try_clone()?,
        end: Instant::now() + PATIENCE,
    });
    let mut from = stream.peer_addr()?.ip();
    // The request line and headers together may not exceed this.
    let mut head = io::Read::take(&mut reader, 16 * 1024);
    let mut line = String::new();
    head.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let (method, path) = (method.to_owned(), path.to_owned());
    let port = stream.local_addr()?.port();
    let (mut length, mut trusted, mut local) = (0usize, false, false);
    let (mut key, mut owner) = (String::new(), String::new());
    let (mut asked_for, mut forwarded) = (String::new(), false);
    loop {
        let mut header = String::new();
        if head.read_line(&mut header)? == 0 || header.trim().is_empty() {
            break;
        }
        if head.limit() == 0 {
            return respond(
                stream,
                "431 Request Header Fields Too Large",
                "text/plain",
                "request head too large",
            );
        }
        if let Some((name, value)) = header.split_once(':') {
            match name.to_ascii_lowercase().as_str() {
                "content-length" => length = value.trim().parse().unwrap_or(0),
                "x-clanker" => trusted = value.trim() == "1",
                "x-clanker-key" => {
                    key = value
                        .trim()
                        .chars()
                        .filter(char::is_ascii_hexdigit)
                        .take(16)
                        .collect();
                }
                // Behind the hosting proxy every visitor has the proxy's own
                // address, and this is where it puts theirs.
                "cf-connecting-ip" => {
                    from = value.trim().parse().unwrap_or(from);
                    forwarded = true;
                }
                "x-clanker-owner" => owner = value.trim().to_owned(),
                "host" => {
                    let host = value.trim().to_ascii_lowercase();
                    local = match &exposure.public {
                        Some(names) => names.contains(&host),
                        None => {
                            host == format!("127.0.0.1:{port}")
                                || host == format!("localhost:{port}")
                        }
                    };
                    asked_for = host;
                }
                _ => {}
            }
        }
    }
    // A page on another site can point its own name at this address; only
    // requests that name this machine are answered.
    if !local {
        return respond(stream, "403 Forbidden", "text/plain", "bad host");
    }
    let public = exposure.public.is_some();
    if length > if public { PUBLIC_MAX_BODY } else { MAX_BODY } {
        return respond(stream, "413 Payload Too Large", "text/plain", "too large");
    }
    let mut body = vec![0u8; length];
    reader.read_exact(&mut body)?;
    let body = String::from_utf8_lossy(&body);

    match (method.as_str(), path.as_str()) {
        ("GET", "/") => respond(stream, "200 OK", "text/html; charset=utf-8", PAGE),
        // Whoever comes by the public name is a stranger, whatever they say.
        ("GET", "/owner") => match (&shared.ratings, &exposure.public) {
            (Some(ratings), Some(names)) if !forwarded && names.first() != Some(&asked_for) => {
                let to = format!("https://{}/#owner={}", names[0], hold(ratings).key());
                redirect(stream, &to)
            }
            _ => respond(stream, "404 Not Found", "text/plain", "not found"),
        },
        ("GET", "/about") => respond(stream, "200 OK", "text/html; charset=utf-8", ABOUT),
        ("GET", "/facts") => respond(stream, "200 OK", "application/json", &facts(shared)),
        ("GET", "/state") => respond(
            stream,
            "200 OK",
            "application/json",
            &state(&hold(&shared.mind), public, None),
        ),
        ("POST", _) if !trusted => {
            respond(stream, "403 Forbidden", "text/plain", "missing X-Clanker")
        }
        ("POST", "/rate") => {
            let Some(ratings) = &shared.ratings else {
                return respond(stream, "404 Not Found", "text/plain", "not found");
            };
            if !hold(ratings).is_owner(&owner) {
                // Guessing is as slow as talking.
                let slow = !hold(&shared.pace).allow(from, Instant::now());
                let status = if slow {
                    "429 Too Many Requests"
                } else {
                    "403 Forbidden"
                };
                return respond(stream, status, "text/plain", "only the owner can rate");
            }
            let Some(rating) = Rating::parse(&body) else {
                return respond(stream, "400 Bad Request", "text/plain", "not a rating");
            };
            match hold(ratings).rate(&rating, &shared.version, quote)? {
                Some(_) => respond(stream, "200 OK", "text/plain", "kept"),
                None => respond(
                    stream,
                    "404 Not Found",
                    "text/plain",
                    "that reply is too old to rate",
                ),
            }
        }
        ("POST", "/hear") => {
            let (name, text) = body.split_once('\n').unwrap_or(("visitor", &body));
            let (name, text) = (name.trim(), text.trim());
            if name.is_empty() || text.is_empty() {
                return respond(stream, "400 Bad Request", "text/plain", "say who and what");
            }
            // Strangers can pick any name, so in public a person is their
            // name and the key their own browser holds: nobody can ask for
            // someone else's memories by typing their name.
            let who = if public {
                if key.len() < 16 || text.chars().count() > PUBLIC_MAX_REMARK {
                    return respond(
                        stream,
                        "400 Bad Request",
                        "text/plain",
                        "too long, or no key",
                    );
                }
                let name: String = name
                    .chars()
                    .filter(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_'))
                    .take(24)
                    .collect();
                format!("{}#{key}", name.trim())
            } else {
                name.to_owned()
            };
            if public && !hold(&shared.pace).allow(from, Instant::now()) {
                return respond(
                    stream,
                    "429 Too Many Requests",
                    "text/plain",
                    "that is a lot at once, wait a few seconds",
                );
            }
            let mut mind = hold(&shared.mind);
            let meter = Meter::start(mind.reader().id());
            let reply = mind.hear(&who, text)?;
            let used = meter.read();
            hold(&shared.tally).add(&used);
            let parts = list(reply.landed.words.iter().map(|w| {
                let seen = mind.memory().entry(&w.word).map_or(0, |e| e.weight);
                format!(
                    "[{},{},{seen},{}]",
                    quote(&w.word),
                    quote(&w.class.name().to_lowercase().replace('_', " ")),
                    quote(w.phase.name())
                )
            }));
            let id = match (&shared.ratings, &reply.said) {
                (Some(ratings), Some(said)) => hold(ratings).said(text, &said.text).to_string(),
                _ => "null".to_owned(),
            };
            let json = format!(
                "{{\"id\":{id},\"parts\":{parts},\"used\":{},\"reply\":{},\"state\":{}}}",
                usage(&used),
                reply_json(&reply),
                state(&mind, public, Some(&who))
            );
            drop(mind);
            if let Some(audit) = &shared.audit {
                let line = format!(
                    "{},\"id\":{id},\"name\":{},\"visitor\":{},\"heard\":{},\"reading\":{},\"said\":{},\"drafts\":{},\"used\":{}",
                    shared.version.fields(),
                    quote(shown(&who, public)),
                    quote(&mask(&key)),
                    quote(text),
                    coord(reply.heard.felt),
                    reply.said.as_ref().map_or("null".to_owned(), draft),
                    list(reply.drafts.iter().map(|d| quote(&d.text))),
                    usage(&used)
                );
                // A full disk must not stop it from answering.
                if let Err(e) = audit.write(&line) {
                    eprintln!("a chat was not logged: {e}");
                }
            }
            respond(stream, "200 OK", "application/json", &json)
        }
        ("POST", "/read") if public => respond(
            stream,
            "403 Forbidden",
            "text/plain",
            "reading is off on the public page",
        ),
        ("POST", "/read") => {
            if body.trim().is_empty() {
                return respond(stream, "400 Bad Request", "text/plain", "give a text");
            }
            let mut mind = hold(&shared.mind);
            let read = mind.read_book(&body)?;
            let json = format!(
                "{{\"read\":{read},\"state\":{}}}",
                state(&mind, public, None)
            );
            drop(mind);
            respond(stream, "200 OK", "application/json", &json)
        }
        _ => respond(stream, "404 Not Found", "text/plain", "not found"),
    }
}

fn respond(mut stream: TcpStream, status: &str, kind: &str, body: &str) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body.as_bytes())
}

fn redirect(mut stream: TcpStream, to: &str) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 303 See Other\r\nLocation: {to}\r\nContent-Length: 0\r\nCache-Control: no-store\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n\r\n"
    )
}

fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '<' => out.push_str("\\u003c"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn coord(v: Vadugwi) -> String {
    format!("{:?}", v.to_bytes())
}

fn list(items: impl Iterator<Item = String>) -> String {
    format!("[{}]", items.collect::<Vec<_>>().join(","))
}

fn draft(c: &Composed) -> String {
    format!(
        "{{\"text\":{},\"reading\":{},\"predicted\":{},\"progress\":{:.4},\"fit\":{:.4},\"suits\":{:.4},\"steers\":{:.4},\"answers\":{:.4},\"worth\":{:.4}}}",
        quote(&c.text),
        coord(c.reading),
        coord(c.predicted),
        c.progress,
        c.fit,
        c.suits,
        c.steers,
        c.answers,
        c.worth()
    )
}

fn reply_json(r: &Reply) -> String {
    let recalled = list(r.recalled.iter().map(|w| {
        format!(
            "{{\"word\":{},\"via\":{},\"strength\":{:.4},\"feeling\":{},\"theirs\":{}}}",
            quote(&w.word),
            quote(&w.via),
            w.strength,
            coord(w.feeling),
            w.theirs
        )
    }));
    format!(
        "{{\"heard\":{},\"speaker\":{},\"own\":{},\"wanted\":{},\"said\":{},\"filled\":{},\"recalled\":{recalled},\"drafts\":{}}}",
        coord(r.heard.felt),
        coord(r.speaker),
        coord(r.own),
        r.wanted.map_or("null".to_owned(), coord),
        r.said.as_ref().map_or("null".to_owned(), draft),
        r.filled.as_ref().map_or("null".to_owned(), |t| quote(t)),
        list(r.drafts.iter().map(draft))
    )
}

fn usage(u: &Usage) -> String {
    format!(
        "{{\"processor\":{},\"took\":{:.4},\"cores\":{},\"memory\":{},\"all_memory\":{},\"graphics\":{}}}",
        u.processor
            .map_or("null".to_owned(), |p| format!("{:.4}", p.as_secs_f64())),
        u.took.as_secs_f64(),
        u.cores,
        u.memory,
        u.all_memory,
        u.graphics
    )
}

/// In public a person's id carries their browser's key; only the name part
/// is ever sent back.
fn shown(who: &str, public: bool) -> &str {
    if public {
        who.rsplit_once('#').map_or(who, |(name, _)| name)
    } else {
        who
    }
}

fn state(mind: &Mind<EngineProcess>, public: bool, caller: Option<&str>) -> String {
    let memory = mind.memory();
    let known = memory.people().count();
    let understood = memory.understood();
    let people = list(
        memory
            .people()
            .filter(|who| !public || caller == Some(*who))
            .map(|who| {
                format!(
                    "{{\"name\":{},\"remarks\":{},\"state\":{},\"about\":{}}}",
                    quote(shown(who, public)),
                    memory.remarks_by(who),
                    mind.state_of(who).map_or("null".to_owned(), coord),
                    list(memory.about(who, 6).into_iter().map(|(w, _)| quote(&w)))
                )
            }),
    );
    let d = mind.disposition();
    format!(
        "{{\"public\":{public},\"words\":{},\"known\":{known},\"understood\":{understood},\"own\":{},\"baseline\":{},\"outlook\":{},\"turns\":{},\"carry\":{:?},\"people\":{people}}}",
        memory.len(),
        coord(mind.own()),
        coord(d.baseline),
        d.outlook,
        mind.turns_learned_from(),
        mind.learned_contagion()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_household_shares_one_allowance() {
        let now = Instant::now();
        for house in 0..300u128 {
            let mut pace = Pace::default();
            let net = (0x2001_0DB8_u128 << 96) | (house << 64);
            let sent = (0..1_000u128)
                .filter(|&n| pace.allow(IpAddr::V6((net | (n * 7_919)).into()), now))
                .count();
            assert_eq!(sent, BURST as usize);
            let next_door = net + (1 << 64);
            assert!(pace.allow(IpAddr::V6(next_door.into()), now));
            for last in 0..=255u8 {
                assert!(pace.allow(IpAddr::from([192, 0, 2, last]), now));
            }
        }
    }

    #[test]
    fn each_address_is_held_to_its_own_pace() {
        let start = Instant::now();
        let mut pace = Pace::default();
        for n in 0..5_000u32 {
            let who = IpAddr::from(n.to_be_bytes());
            let sent = (0..100).filter(|_| pace.allow(who, start)).count();
            assert_eq!(sent, BURST as usize, "address {n}");
        }
        let later = start + Duration::from_secs_f64(EARN_BACK * 4.0 + 0.1);
        for n in 0..5_000u32 {
            let who = IpAddr::from(n.to_be_bytes());
            let sent = (0..100).filter(|_| pace.allow(who, later)).count();
            assert_eq!(sent, 4, "address {n}");
        }
        let much_later = later + Duration::from_secs(3600);
        assert!(pace.allow(IpAddr::from([9, 9, 9, 9]), much_later));
        assert_eq!(pace.0.len(), 1, "the settled ones are forgotten");
    }

    #[test]
    fn a_trickle_does_not_buy_more_time() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut slow = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (stream, _) = listener.accept().unwrap();
        let start = Instant::now();
        let sender = std::thread::spawn(move || {
            while slow.write_all(b"x").is_ok() && start.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        let mut until = Until {
            stream,
            end: start + Duration::from_millis(300),
        };
        let ended = io::copy(&mut until, &mut io::sink());
        assert!(ended.is_err());
        assert!(start.elapsed() < Duration::from_secs(2));
        drop(until);
        sender.join().unwrap();
    }
}
