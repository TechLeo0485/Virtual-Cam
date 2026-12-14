//! `[vcam] ...` messages. They go to stdout and, when [`init_file_log`] was called (the
//! windowed GUI has no console), also to `%LOCALAPPDATA%\vcam\vcam.log`, each line with
//! the local date and time.
//!
//! The log is kept to a few MB: the previous one is moved to `vcam.log.1` (not wiped),
//! so the lines before a crash survive the restart that follows it.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

/// Start a new file (the old one becomes `vcam.log.1`) past this size.
const MAX_LOG_BYTES: u64 = 2_000_000;

struct LogFile {
    file: File,
    path: PathBuf,
    written: u64,
}

static LOG_FILE: Mutex<Option<LogFile>> = Mutex::new(None);

fn open_log(path: &PathBuf) -> Option<LogFile> {
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if size > MAX_LOG_BYTES {
        rotate(path);
    }
    let file = OpenOptions::new().create(true).append(true).open(path).ok()?;
    let written = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Some(LogFile { file, path: path.clone(), written })
}

fn rotate(path: &PathBuf) {
    let old = path.with_extension("log.1");
    let _ = std::fs::remove_file(&old);
    let _ = std::fs::rename(path, &old);
}

/// Keep every message in `%LOCALAPPDATA%\vcam\vcam.log` so errors can be read after
/// the fact.
pub fn init_file_log() {
    let dir = crate::util::app_data_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let path = dir.join("vcam.log");
    if let Some(log) = open_log(&path) {
        let mut guard = LOG_FILE.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(log);
    }
}

/// The log file, when there is one.
pub fn log_path() -> PathBuf {
    crate::util::app_data_dir().join("vcam.log")
}

#[repr(C)]
#[derive(Default)]
struct SystemTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    millis: u16,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetLocalTime(st: *mut SystemTime);
}

/// `2026-12-13 10:08:57.123` (local time).
pub fn timestamp() -> String {
    let mut t = SystemTime::default();
    #[cfg(windows)]
    unsafe {
        GetLocalTime(&mut t);
    }
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        t.year, t.month, t.day, t.hour, t.minute, t.second, t.millis
    )
}

fn append(guard: &mut Option<LogFile>, line: &str) {
    let Some(log) = guard.as_mut() else {
        return;
    };
    let text = format!("{} {}\n", timestamp(), line);
    if log.file.write_all(text.as_bytes()).is_ok() {
        log.written += text.len() as u64;
    }
    if log.written > MAX_LOG_BYTES {
        let path = log.path.clone();
        *guard = None; // close the file before renaming it
        rotate(&path);
        *guard = open_log(&path);
    }
}

pub fn write_line(args: std::fmt::Arguments<'_>) {
    let line = format!("{}", args);
    // Never `println!`: it panics when stdout is a pipe that was closed.
    let _ = writeln!(std::io::stdout().lock(), "{}", line);
    let mut guard = LOG_FILE.lock().unwrap_or_else(|e| e.into_inner());
    append(&mut guard, &line);
}

/// For the panic hook: never waits on the log lock (the panicking thread may hold it).
pub fn write_line_nonblocking(line: &str) {
    let _ = writeln!(std::io::stderr().lock(), "{}", line);
    match LOG_FILE.try_lock() {
        Ok(mut guard) => append(&mut guard, line),
        Err(std::sync::TryLockError::Poisoned(e)) => append(&mut e.into_inner(), line),
        Err(std::sync::TryLockError::WouldBlock) => {}
    }
}

/// `vlog!("[vcam] ...")` — like `println!`, plus the log file.
#[macro_export]
macro_rules! vlog {
    ($($arg:tt)*) => {
        $crate::logging::write_line(format_args!($($arg)*))
    };
}
