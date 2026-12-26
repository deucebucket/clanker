//! What thinking costs this computer, read from the system and not guessed.

use std::fs;
use std::time::{Duration, Instant};

/// What one stretch of thinking used.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Usage {
    /// Processor time, added up over the thread that thought and the
    /// sentence engine it asked. `None` where the system does not say.
    pub processor: Option<Duration>,
    /// Time on the clock.
    pub took: Duration,
    /// Processor cores in this computer.
    pub cores: usize,
    /// Bytes held by the mind and the sentence engine together.
    pub memory: u64,
    /// Bytes of memory in this computer.
    pub all_memory: u64,
    /// Whether either has a graphics processor open.
    pub graphics: bool,
}

/// A stretch of thinking being measured, on the thread that started it.
#[derive(Debug)]
pub struct Meter {
    helper: String,
    before: Option<Duration>,
    at: Instant,
}

impl Meter {
    /// Start measuring this thread and the process `helper`.
    pub fn start(helper: u32) -> Self {
        let helper = helper.to_string();
        Self {
            before: processor(&helper),
            helper,
            at: Instant::now(),
        }
    }

    /// What has been used since the start.
    pub fn read(&self) -> Usage {
        let after = processor(&self.helper);
        let both = ["self", &self.helper];
        Usage {
            processor: after.zip(self.before).map(|(a, b)| a.saturating_sub(b)),
            took: self.at.elapsed(),
            cores: cores(&fs::read_to_string("/proc/cpuinfo").unwrap_or_default()),
            memory: both
                .iter()
                .map(|who| {
                    let status = fs::read_to_string(format!("/proc/{who}/status"));
                    let status = status.unwrap_or_default();
                    kilobytes(&status, "VmRSS:") + kilobytes(&status, "VmSwap:")
                })
                .sum(),
            all_memory: kilobytes(
                &fs::read_to_string("/proc/meminfo").unwrap_or_default(),
                "MemTotal:",
            ),
            graphics: both.iter().any(|who| graphics(who)),
        }
    }
}

/// Processor time of this thread and of the helper, which has one thread.
fn processor(helper: &str) -> Option<Duration> {
    let spent = |who: &str| {
        let text = fs::read_to_string(format!("/proc/{who}/schedstat")).ok()?;
        let nanos = text.split_whitespace().next()?.parse().ok()?;
        Some(Duration::from_nanos(nanos))
    };
    Some(spent("thread-self")? + spent(helper)?)
}

/// What answering has cost since the server started.
#[derive(Clone, Copy, Default, Debug)]
pub struct Tally {
    /// Replies measured.
    pub replies: u32,
    /// Processor time they took together.
    pub processor: Duration,
    /// Time on the clock they took together.
    pub took: Duration,
}

impl Tally {
    /// Count one more reply. One whose processor time is unknown is left out.
    pub fn add(&mut self, used: &Usage) {
        if let Some(processor) = used.processor {
            self.replies += 1;
            self.processor += processor;
            self.took += used.took;
        }
    }

    /// Processor time and clock time of a usual reply.
    pub fn mean(&self) -> Option<(Duration, Duration)> {
        (self.replies > 0).then(|| (self.processor / self.replies, self.took / self.replies))
    }
}

/// Processor time this process and `helper` have used in all, waiting
/// included, and how long this process has been running.
pub fn since_start(helper: u32) -> Option<(Duration, Duration)> {
    let stat = |who: &str| ticks(&fs::read_to_string(format!("/proc/{who}/stat")).ok()?);
    let (mine, began) = stat("self")?;
    let (its, _) = stat(&helper.to_string())?;
    let up = fs::read_to_string("/proc/uptime").ok()?;
    let up = Duration::from_secs_f64(up.split_whitespace().next()?.parse().ok()?);
    Some((mine + its, up.saturating_sub(began)))
}

/// Processor time used and time of starting, from a `/proc/<id>/stat` line.
/// The name in it may hold anything, so fields are counted from its end.
fn ticks(stat: &str) -> Option<(Duration, Duration)> {
    let fields: Vec<&str> = stat.rsplit_once(')')?.1.split_whitespace().collect();
    // Linux counts these in hundredths of a second.
    let at = |k: usize| {
        Some(Duration::from_millis(
            fields.get(k)?.parse::<u64>().ok()? * 10,
        ))
    };
    Some((at(11)? + at(12)?, at(19)?))
}

/// Cores in the whole computer, however few this process may use.
fn cores(cpuinfo: &str) -> usize {
    let lines = cpuinfo.lines().filter(|l| l.starts_with("processor"));
    lines.count().max(1)
}

/// The value of a `Name:   123 kB` line, in bytes.
fn kilobytes(text: &str, name: &str) -> u64 {
    text.lines()
        .find_map(|l| {
            l.strip_prefix(name)?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .map_or(0, |n: u64| n * 1024)
}

/// Every way to use a graphics processor on Linux goes through one of these.
fn graphics(who: &str) -> bool {
    let Ok(open) = fs::read_dir(format!("/proc/{who}/fd")) else {
        return false;
    };
    open.flatten()
        .filter_map(|f| fs::read_link(f.path()).ok())
        .any(|to| {
            ["/dev/dri", "/dev/nvidia", "/dev/kfd"]
                .iter()
                .any(|gpu| to.to_string_lossy().starts_with(gpu))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_is_counted_and_waiting_is_not() {
        let me = std::process::id();
        for _ in 0..5 {
            let meter = Meter::start(me);
            std::thread::sleep(Duration::from_millis(60));
            let idle = meter.read();
            assert!(idle.processor.unwrap() < Duration::from_millis(30));
            assert!(idle.took >= Duration::from_millis(60));

            let meter = Meter::start(me);
            let (mut n, start) = (1u64, Instant::now());
            while start.elapsed() < Duration::from_millis(60) {
                n = std::hint::black_box(n.wrapping_mul(31) + 1);
            }
            let busy = meter.read();
            assert!(busy.processor.unwrap() > idle.processor.unwrap());
            assert!(busy.memory > 0 && busy.memory < busy.all_memory);
            assert!(!busy.graphics);
        }
    }

    #[test]
    fn a_usual_reply_is_the_average_of_them() {
        let mut tally = Tally::default();
        assert_eq!(tally.mean(), None);
        let mut one = Meter::start(std::process::id()).read();
        for n in 1..=1_000u64 {
            one.processor = Some(Duration::from_millis(n));
            one.took = Duration::from_millis(2 * n);
            tally.add(&one);
            one.processor = None;
            tally.add(&one);
            let mean = Duration::from_micros(500 * (n + 1));
            assert_eq!(tally.mean(), Some((mean, 2 * mean)), "{n}");
        }
    }

    #[test]
    fn a_process_may_be_called_anything() {
        for n in 0..5_000u64 {
            for name in ["mind", "a b", "9) (S 1", ")))"] {
                let line = format!(
                    "7 ({name}) S 1 1 1 0 -1 0 0 0 0 0 {n} {} 5 5 20 0 1 0 {} 0",
                    n * 2,
                    n * 3
                );
                let time = |x: u64| Duration::from_millis(x * 10);
                assert_eq!(ticks(&line), Some((time(n * 3), time(n * 3))));
            }
        }
        assert_eq!(ticks("7 (mind) S"), None);
        let (used, up) = since_start(std::process::id()).unwrap();
        assert!(up < Duration::from_secs(3600) && used < Duration::from_secs(36_000));
    }

    #[test]
    fn it_counts_every_core() {
        for n in 1..500 {
            let text: String = (0..n)
                .map(|k| format!("processor\t: {k}\nmodel name\t: a processor\n\n"))
                .collect();
            assert_eq!(cores(&text), n);
        }
        assert_eq!(cores(""), 1);
    }

    #[test]
    fn it_reads_the_line_it_is_asked_for() {
        for n in 0..10_000u64 {
            let text = format!("VmSize:\t 7 kB\nVmRSS:\t   {n} kB\nVmSwap: {} kB\n", n * 3);
            assert_eq!(kilobytes(&text, "VmRSS:"), n * 1024);
            assert_eq!(kilobytes(&text, "VmSwap:"), n * 3 * 1024);
            assert_eq!(kilobytes(&text, "VmData:"), 0);
        }
    }
}
