//! Every shader of the title's shader archive translated ahead of its first
//! use: once the title has its input ([`start`], at the end of the menu's
//! hold), threads below every other read the SGD5 records of `shaders.rpf`
//! and translate each one the cache lacks (`shader_cache`), and for each
//! pixel program no earlier run created the variant that takes the quad
//! mask.
//!
//! The title creates most of its pipelines while it loads, and the list of
//! earlier runs (`pipeline::created`) names those: 19,061 distinct
//! containers in one player's list, all but 4 byte for byte records of
//! `shaders.rpf`, which holds 25,889. The rest it creates in play as areas
//! stream in, and their first translation held a draw for up to 20 s; a
//! pipeline made of shaders already translated did not hitch. Pipelines
//! themselves are not here: their state is only known when the title
//! creates them.
//!
//! The archive's table of contents is encrypted, its payloads are not: the
//! shader database lies in it as is, and its records are found by their
//! marker (`larp_game::sgd5`). The file is mapped, not read, so only the
//! records being translated are resident. Heaviest first: the largest
//! programs are those whose translation takes seconds.
//!
//! A pass that finished leaves a mark named by all a translation depends
//! on (the translator's sources and settings, the host's limits, this
//! executable and the archive): the runs after it, with nothing changed,
//! do not read the archive again. `LARP_SHADER_WARM=0` turns it off; a
//! number sets its threads.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use larp_game::sgd5;
use larp_shader::HwStage;

/// The archive and the folder of the mark ([`use_archive`]).
static ARCHIVE: OnceLock<(PathBuf, PathBuf)> = OnceLock::new();

/// From the start on: the shaders of `archive` are translated once the
/// title has its input, the mark of a finished pass kept in `marks`.
pub fn use_archive(archive: PathBuf, marks: PathBuf) {
    let _ = ARCHIVE.set((archive, marks));
}

/// `LARP_SHADER_WARM`: `0` or `off` for none; a number of threads; unset,
/// a quarter of the logical processors, 1 to 4.
fn threads() -> usize {
    threads_from(std::env::var("LARP_SHADER_WARM").ok().as_deref(), default_threads())
}

/// [`threads`] for the variable's value, `default` when unset or unread.
fn threads_from(value: Option<&str>, default: usize) -> usize {
    match value.map(str::trim) {
        Some("0" | "off") => 0,
        Some(v) => v.parse().unwrap_or(default),
        None => default,
    }
}

fn default_threads() -> usize {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    (logical / 4).clamp(1, 4)
}

/// Starts the pass on a thread of its own, once.
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let Some((archive, marks)) = ARCHIVE.get() else {
            return;
        };
        let threads = threads();
        if threads == 0 {
            tracing::info!("shader warm: off (LARP_SHADER_WARM)");
            return;
        }
        let spawned = std::thread::Builder::new()
            .name("larp-shader-warm".into())
            .spawn(move || run(archive, marks, threads));
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "shader warm: no thread");
        }
    });
}

fn lowest_priority() {
    // SAFETY: a plain call on our own thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
    }
}

fn run(archive: &Path, marks: &Path, threads: usize) {
    lowest_priority();
    let began = Instant::now();
    // The translation reads these (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let mark = marks.join(format!("warm-{}.done", identity(archive).to_hex()));
    if mark.is_file() {
        tracing::info!("shader warm: done by an earlier run with this translator and archive");
        return;
    }
    let map = match Mapped::open(archive) {
        Ok(map) => map,
        Err(e) => {
            tracing::warn!(archive = %archive.display(), error = %e, "shader warm: the archive does not open");
            return;
        }
    };
    let mut records: Vec<sgd5::Record<'_>> = sgd5::records(map.bytes()).collect();
    // Heaviest first: the packed size stands for the program's.
    records.sort_by_key(|r| std::cmp::Reverse(r.packed_len()));
    // The containers of the list's creations: their quad mask variants
    // are made at the start when a draw asked for one.
    let listed = crate::pipeline::listed_containers();
    let next = AtomicUsize::new(0);
    let counts = Counts::default();
    let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for i in 0..threads.min(records.len()) {
            let spawned = std::thread::Builder::new()
                .name(format!("larp-shader-warm-{i}"))
                .spawn_scoped(s, || {
                    lowest_priority();
                    while let Some(r) = records.get(next.fetch_add(1, Ordering::Relaxed)) {
                        warm(r, &listed, &counts, &failures);
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "shader warm: a thread not started");
            }
        }
    });
    let get = |n: &AtomicUsize| n.load(Ordering::Relaxed);
    let retry = get(&counts.retry);
    tracing::info!(
        records = records.len(),
        translated = get(&counts.translated),
        already_cached = get(&counts.cached),
        unsupported = get(&counts.unsupported),
        quad_mask_variants = get(&counts.quads),
        quad_mask_unsupported = get(&counts.quads_unsupported),
        retry,
        threads,
        s = began.elapsed().as_secs(),
        "shader warm: every shader of the archive is translated"
    );
    for f in lock(&failures).iter().take(20) {
        tracing::debug!("shader warm: {f}");
    }
    if !mark_due(retry) {
        // A failure of the cache (a write, a full disk), not of the
        // translator: without a mark, the next run tries those again.
        tracing::warn!(retry, "shader warm: some translations were not cached, the next run tries them again");
        return;
    }
    if let Err(e) = std::fs::create_dir_all(marks).and_then(|()| std::fs::write(&mark, b"")) {
        tracing::warn!(error = %e, "shader warm: the mark of a finished pass is not written");
    }
}

/// What a pass counted. `unsupported`: the translator's own refusals, which
/// the title's use of the shader meets the same way. `retry`: failures of
/// the cache around a translation that works ([`Failure::Retry`]).
#[derive(Default)]
struct Counts {
    translated: AtomicUsize,
    cached: AtomicUsize,
    unsupported: AtomicUsize,
    quads: AtomicUsize,
    quads_unsupported: AtomicUsize,
    retry: AtomicUsize,
}

/// Why a translation through the cache failed. The cache's error is text,
/// the same for the translator's refusal and its own I/O, so the
/// translator is asked again without the cache: a refusal again is the
/// shader's, a translation is the cache's failure.
#[derive(Debug, PartialEq, Eq)]
enum Failure {
    /// The translator refuses the shader: deterministic, not retried.
    Unsupported,
    /// The translator makes it, the cache did not keep it: retried by a
    /// later pass.
    Retry,
}

fn classify<T, E>(direct: &Result<T, E>) -> Failure {
    if direct.is_ok() { Failure::Retry } else { Failure::Unsupported }
}

/// Whether a finished pass leaves its mark: only when nothing is to be
/// retried.
fn mark_due(retry: usize) -> bool {
    retry == 0
}

/// Translates one record unless the cache has it (the cache reads a hit
/// back, which costs little beside a translation), and the quad mask
/// variant of a pixel program the list does not name.
fn warm(
    r: &sgd5::Record<'_>,
    listed: &HashSet<blake3::Hash>,
    counts: &Counts,
    failures: &Mutex<Vec<String>>,
) {
    let label = || format!("{} @{:#x}", r.name.unwrap_or("?"), r.offset);
    let Some(container) = r.unpack() else {
        // The archive's bytes: the same on every run.
        counts.unsupported.fetch_add(1, Ordering::Relaxed);
        lock(failures).push(format!("{}: corrupt record", label()));
        return;
    };
    let (_, before) = crate::shader_cache::counts();
    let stage = match crate::shader_cache::host_shader(&container) {
        Ok(shader) => {
            // A translation counted meanwhile may be another thread's: only
            // a statistic.
            let (_, after) = crate::shader_cache::counts();
            let n = if after <= before { &counts.cached } else { &counts.translated };
            n.fetch_add(1, Ordering::Relaxed);
            shader.stage
        }
        Err(e) => {
            let direct = larp_shader::emit::translate(&container);
            match classify(&direct) {
                Failure::Unsupported => counts.unsupported.fetch_add(1, Ordering::Relaxed),
                Failure::Retry => counts.retry.fetch_add(1, Ordering::Relaxed),
            };
            lock(failures).push(format!("{}: {e}", label()));
            match direct {
                Ok(shader) => shader.stage,
                Err(_) => return,
            }
        }
    };
    // Only for a pixel program the list does not name: those it names have
    // their variants made at the start when a draw asked for one
    // (`pipeline::created` quads), and 12,101 pixel programs would double
    // the pass for the few hundred variants draws ask for. The stage is the
    // translation's: the container's DXIL part holds no program header to
    // read it from.
    if stage != HwStage::Ps || listed.contains(&blake3::hash(&container)) {
        return;
    }
    match crate::shader_cache::host_shader_quad_masked(&container) {
        Ok(_) => {
            counts.quads.fetch_add(1, Ordering::Relaxed);
        }
        Err(e) => {
            match classify(&larp_shader::emit::translate_quad_masked(&container)) {
                Failure::Unsupported => counts.quads_unsupported.fetch_add(1, Ordering::Relaxed),
                Failure::Retry => counts.retry.fetch_add(1, Ordering::Relaxed),
            };
            lock(failures).push(format!("{} (quad mask): {e}", label()));
        }
    }
}

/// What a finished pass depends on: what the shader cache keys its
/// translations on (`shader_cache::build`, its sources included, and the
/// rules by hash, compiled into this executable), and the archive.
fn identity(archive: &Path) -> blake3::Hash {
    let mut hash = blake3::Hasher::new();
    let mut text = |s: &str| {
        hash.update(&(s.len() as u64).to_le_bytes());
        hash.update(s.as_bytes());
    };
    for source in larp_shader::sources().iter().copied() {
        text(source);
    }
    text(include_str!("shader_cache.rs"));
    text(include_str!("shader_warm.rs"));
    text(env!("CARGO_PKG_VERSION"));
    text(if cfg!(feature = "diagnostics") { "diagnostics" } else { "release" });
    for name in larp_shader::SWITCHES {
        text(name);
        text(&std::env::var(name).unwrap_or_default());
    }
    for v in [
        larp_shader::emit::loop_limit(),
        larp_shader::emit::view_heap_limit(),
        larp_shader::emit::view_title_limit(),
        larp_shader::emit::shader_opt(),
        u32::from(larp_shader::emit::host_uses_wave32()),
    ] {
        hash.update(&v.to_le_bytes());
    }
    let stamp = |hash: &mut blake3::Hasher, path: Option<PathBuf>| {
        let meta = path.and_then(|p| std::fs::metadata(p).ok());
        hash.update(&meta.as_ref().map_or(0, |m| m.len()).to_le_bytes());
        let modified = meta.and_then(|m| m.modified().ok());
        let since = modified.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
        hash.update(&since.map_or(0, |d| d.as_nanos()).to_le_bytes());
    };
    stamp(&mut hash, std::env::current_exe().ok());
    stamp(&mut hash, Some(archive.to_path_buf()));
    hash.finalize()
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A file mapped read-only.
struct Mapped {
    view: *const u8,
    len: usize,
}

impl Mapped {
    fn open(path: &Path) -> std::io::Result<Mapped> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY};
        let file = std::fs::File::open(path)?;
        let len = usize::try_from(file.metadata()?.len()).map_err(std::io::Error::other)?;
        if len == 0 {
            return Err(std::io::Error::other("empty"));
        }
        // SAFETY: a read-only section of a file we hold open; the view keeps
        // the section alive once its handle is closed.
        unsafe {
            let section = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if section.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let view = MapViewOfFile(section, FILE_MAP_READ, 0, 0, 0);
            CloseHandle(section);
            if view.Value.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Mapped { view: view.Value.cast(), len })
        }
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: a view of `len` readable bytes, alive until drop. The
        // title opens its archives for reading only.
        unsafe { std::slice::from_raw_parts(self.view, self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        // SAFETY: the view we mapped.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.view.cast_mut().cast() });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_from_reads_off_counts_and_falls_back() {
        assert_eq!(threads_from(None, 3), 3);
        assert_eq!(threads_from(Some("0"), 3), 0);
        assert_eq!(threads_from(Some(" off "), 3), 0);
        assert_eq!(threads_from(Some("6"), 3), 6);
        assert_eq!(threads_from(Some("lots"), 3), 3);
        assert_eq!(threads_from(Some(""), 3), 3);
    }

    #[test]
    fn default_threads_is_one_to_four() {
        assert!((1..=4).contains(&default_threads()));
    }

    #[test]
    fn a_failure_the_translator_repeats_is_unsupported_otherwise_retried() {
        assert_eq!(classify::<(), &str>(&Err("unsupported opcode")), Failure::Unsupported);
        assert_eq!(classify::<(), &str>(&Ok(())), Failure::Retry);
    }

    #[test]
    fn the_mark_waits_for_every_retry() {
        assert!(mark_due(0));
        assert!(!mark_due(1));
    }

    #[test]
    fn start_without_an_archive_does_nothing() {
        // No `use_archive` in tests: the pass must not spawn or panic.
        start();
        start();
    }
}
