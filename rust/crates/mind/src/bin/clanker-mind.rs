//! A local page for talking with a mind and watching it work.
//!
//! ```text
//! clanker-mind <store file> [--repo <path with engine/>] [--outlook full|even|empty] [--port 7717]
//!              [--public <host name>[,<host name>...]] [--seed-fiction <title> <text file>]
//! ```
//!
//! With `--public` it listens on every interface and answers requests
//! addressed to one of those host names, for running behind a hosting proxy. Then
//! strangers share one mind, so: a visitor is known by their name plus a key
//! their browser keeps, nobody is shown anyone else, remarks are capped in
//! length, and nobody can make it read a book.
//!
//! Listens on 127.0.0.1 only and answers only requests addressed to this
//! machine by a loopback name. Requests that change anything must also
//! carry the header `X-Clanker: 1`, which a page on another site cannot
//! send.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;

use clanker_memory::Origin;
use clanker_mind::{Composed, Disposition, EngineProcess, Mind, Reply};
use clanker_vadugwi::Vadugwi;

const PAGE: &str = include_str!("../../ui/index.html");
const MAX_BODY: usize = 8 << 20;
const PUBLIC_MAX_BODY: usize = 2000;
const PUBLIC_MAX_REMARK: usize = 400;

/// How the server is exposed.
struct Exposure {
    /// The host names requests may be addressed to; `None` means loopback.
    public: Option<Vec<String>>,
}

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut store = None;
    let mut repo = PathBuf::from(".");
    let mut disposition = Disposition::HALF_FULL;
    let mut port = 7717u16;
    let mut exposure = Exposure { public: None };
    let mut seed = None;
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
            "--seed-fiction" => seed = Some((value()?, PathBuf::from(value()?))),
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

    if let Some((title, path)) = seed {
        if mind.memory().is_empty() {
            let kept = mind.read_book(&title, true, &std::fs::read_to_string(path)?)?;
            println!("read {title} as fiction: {kept} passages");
        }
    }
    let address = if exposure.public.is_some() {
        "0.0.0.0"
    } else {
        "127.0.0.1"
    };
    let listener = TcpListener::bind((address, port))?;
    println!(
        "mind open at {} with {} memories",
        store.display(),
        mind.memory().len()
    );
    println!("http://{address}:{port}/");
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        if let Err(e) = serve(stream, &mut mind, &exposure) {
            eprintln!("request failed: {e}");
        }
    }
    Ok(())
}

fn bad(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.to_owned())
}

fn serve(stream: TcpStream, mind: &mut Mind<EngineProcess>, exposure: &Exposure) -> io::Result<()> {
    stream.set_read_timeout(Some(std::time::Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(std::time::Duration::from_secs(10)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    // The request line and headers together may not exceed this.
    let mut head = io::Read::take(&mut reader, 16 * 1024);
    let mut line = String::new();
    head.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let (method, path) = (method.to_owned(), path.to_owned());
    let port = stream.local_addr()?.port();
    let (mut length, mut trusted, mut local) = (0usize, false, false);
    let mut key = String::new();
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
                "host" => {
                    let host = value.trim().to_ascii_lowercase();
                    local = match &exposure.public {
                        Some(names) => names.contains(&host),
                        None => {
                            host == format!("127.0.0.1:{port}")
                                || host == format!("localhost:{port}")
                        }
                    };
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
        ("GET", "/state") => respond(
            stream,
            "200 OK",
            "application/json",
            &state(mind, public, None),
        ),
        ("POST", _) if !trusted => {
            respond(stream, "403 Forbidden", "text/plain", "missing X-Clanker")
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
            let reply = mind.hear(&who, text)?;
            let parsed = mind.memory().parse(text);
            let parts = list(parsed.words.iter().map(|t| {
                let could_be = mind.memory().could_be(&t.word);
                let seen: u32 = could_be.iter().map(|c| c.1).sum();
                format!("[{},{},{}]", quote(&t.word), quote(t.part.name()), seen)
            }));
            let json = format!(
                "{{\"parts\":{parts},\"reply\":{},\"state\":{}}}",
                reply_json(&reply, public),
                state(mind, public, Some(&who))
            );
            respond(stream, "200 OK", "application/json", &json)
        }
        ("POST", "/read") if public => respond(
            stream,
            "403 Forbidden",
            "text/plain",
            "reading is off on the public page",
        ),
        ("POST", "/read") => {
            let mut lines = body.splitn(3, '\n');
            let title = lines.next().unwrap_or("").trim();
            let fiction = lines.next().unwrap_or("").trim() != "fact";
            let text = lines.next().unwrap_or("");
            if title.is_empty() || text.trim().is_empty() {
                return respond(
                    stream,
                    "400 Bad Request",
                    "text/plain",
                    "give a title and text",
                );
            }
            let kept = mind.read_book(title, fiction, text)?;
            let json = format!(
                "{{\"kept\":{kept},\"state\":{}}}",
                state(mind, public, None)
            );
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
        "{{\"text\":{},\"reading\":{},\"predicted\":{},\"progress\":{:.4}}}",
        quote(&c.text),
        coord(c.reading),
        coord(c.predicted),
        c.progress
    )
}

fn origin(origin: &Origin, public: bool) -> String {
    let (kind, name) = match origin {
        Origin::Lived => ("lived", ""),
        Origin::Told(who) => ("told", shown(who, public)),
        Origin::ReadAsFact(title) => ("fact", title.as_str()),
        Origin::ReadAsFiction(title) => ("fiction", title.as_str()),
    };
    format!("{{\"kind\":\"{kind}\",\"name\":{}}}", quote(name))
}

fn reply_json(r: &Reply, public: bool) -> String {
    let memory = match (&r.text, &r.recalled, &r.origin) {
        (Some(text), Some(rec), Some(from)) => format!(
            "{{\"text\":{},\"origin\":{},\"context\":{:.4},\"resonance\":{:.4},\"progress\":{:.4},\"predicted\":{},\"via\":{}}}",
            quote(text),
            origin(from, public),
            rec.context,
            rec.resonance,
            rec.progress,
            coord(rec.predicted),
            list(rec.via.iter().map(|w| quote(w)))
        ),
        _ => "null".to_owned(),
    };
    format!(
        "{{\"heard\":{},\"speaker\":{},\"own\":{},\"wanted\":{},\"memory\":{memory},\"composed\":{},\"drafts\":{}}}",
        coord(r.heard),
        coord(r.speaker),
        coord(r.own),
        r.wanted.map_or("null".to_owned(), coord),
        r.composed.as_ref().map_or("null".to_owned(), draft),
        list(r.drafts.iter().map(draft))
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
    let understood = memory.concepts().len();
    let people = list(
        memory
            .people()
            .filter(|who| !public || caller == Some(*who))
            .map(|who| {
                format!(
                    "{{\"name\":{},\"remarks\":{},\"state\":{},\"about\":{}}}",
                    quote(shown(who, public)),
                    memory.told_by(who).len(),
                    mind.state_of(who).map_or("null".to_owned(), coord),
                    list(memory.about(who, 6).into_iter().map(|(w, _)| quote(&w)))
                )
            }),
    );
    let d = mind.disposition();
    format!(
        "{{\"public\":{public},\"memories\":{},\"known\":{known},\"understood\":{understood},\"own\":{},\"baseline\":{},\"outlook\":{},\"turns\":{},\"carry\":{:?},\"people\":{people}}}",
        memory.len(),
        coord(mind.own()),
        coord(d.baseline),
        d.outlook,
        mind.turns_learned_from(),
        mind.learned_contagion()
    )
}
