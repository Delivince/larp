//! One thread, `larp-gpu-ahead`, that makes GPU memory before a thread that
//! must not wait needs it, lets go of memory whose release waits in the
//! driver, and samples figures whose reading takes locks the presenting
//! thread must not wait on.
//!
//! A caller only asks ([`want`]): it notes the time of its ask and unparks
//! the thread. No lock is taken and no thread is spawned, so it may ask under
//! any lock of the layer's. An ask is never lost: one made while its job
//! waits out a back-off is run once the back-off ends.
//!
//! Moving a driver call here does not make it free: it still takes the
//! driver's lock, and a recorder entering the driver meanwhile waits behind
//! it. The jobs exist to make fewer such calls on the threads that wait
//! (memory made once, ahead, and kept), not to move them.
//!
//! The thread runs in every run (its make-ahead jobs only under their
//! switches), so that runs with the switches off and on take the same
//! samples. The counters of what was made ahead, inline and committed are
//! said in one line every few seconds ([`line`]), switches on or off.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed}};
use std::time::{Duration, Instant};

/// The jobs, in priority order (their numbers are their places in [`JOBS`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum Job {
    /// The next heap for copies of title memory (`crate::ownedslab`): title threads wait for it.
    CopiesHeap = 0,
    /// The next upload arena of `crate::texevents`, placed in an upload heap there is.
    Arena = 1,
    /// A heap of upload memory of `crate::heaps`, made ahead.
    UploadHeap = 2,
    /// An emptied upload heap released (`crate::heaps`), one a pass.
    Release = 3,
    /// Sample the figures for the reports and the host's RAM state.
    Stats = 4,
    /// Trim retained empty upload heaps when RAM falls below its floor.
    TrimUpload = 5,
}

/// What a job did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Step {
    /// All done.
    Done,
    /// More to do: asked again.
    More,
    /// Not allowed now (a budget refusal): run again after [`LATER`].
    Later,
    /// Retry a retained-heap pressure check at a low rate.
    RecheckPressure,
    /// A driver call failed (or the job panicked): run again after
    /// [`BACK_OFF`].
    Failed,
}

/// How long a job waits after `Step::Later`.
const LATER: Duration = Duration::from_millis(100);
const PRESSURE_INTERVAL: Duration = Duration::from_secs(5);
/// How long a job waits after `Step::Failed`.
const BACK_OFF: Duration = Duration::from_secs(1);
/// An ask older than this goes before the priority order (the oldest
/// first), so that no job waits for good behind others asked again and again.
const OVERDUE_MS: u64 = 250;

/// The jobs and what runs them, in priority order: copies first (title
/// threads wait for them), then the storage workers' upload memory, then
/// releases and figures.
const JOBS: [(Job, fn() -> Step); 6] = [
    (Job::CopiesHeap, crate::ownedslab::make_ahead),
    (Job::Arena, crate::texevents::make_ahead),
    (Job::UploadHeap, crate::heaps::make_upload_ahead),
    (Job::Release, crate::heaps::release_one),
    (Job::Stats, sample),
    (Job::TrimUpload, crate::heaps::trim_upload),
];
const N: usize = JOBS.len();

/// Per job, the only "asked" mark: the ms since the start ([`now_ms`]) of
/// its first ask not yet taken up (0: not asked). [`want`] sets it from 0;
/// the thread takes it up with a swap to 0 and measures the wait from it.
static PENDING: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
/// Jobs asked by a caller that must not wait out a `Later` back-off (bit
/// per job); never a `Failed` one.
static URGENT: AtomicU32 = AtomicU32::new(0);
static WORKER: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
static START: OnceLock<Instant> = OnceLock::new();

fn now_ms() -> u64 {
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// Whether the thread runs (it may have failed to start).
pub(crate) fn running() -> bool {
    matches!(WORKER.get(), Some(Some(_)))
}

/// Asks for `job`. `false` without the thread: the caller then does what it
/// did before it.
pub(crate) fn want(job: Job) -> bool {
    let Some(Some(t)) = WORKER.get() else { return false };
    if PENDING[job as usize].compare_exchange(0, now_ms(), AcqRel, Relaxed).is_ok() {
        t.unpark();
    }
    true
}

/// [`want`], for an ask that may skip a `Later` back-off of the job (it
/// always unparks: the job may be asked already).
pub(crate) fn want_now(job: Job) -> bool {
    let Some(Some(t)) = WORKER.get() else { return false };
    URGENT.fetch_or(1 << job as usize, AcqRel);
    let _ = PENDING[job as usize].compare_exchange(0, now_ms(), AcqRel, Relaxed);
    t.unpark();
    true
}

/// [`start`], once: called by `crate::host::host` on every call after the host is published (one
/// check after the first); other callers wait for the first. A panic in it is caught inside the
/// `Once`, which so is never poisoned; without the thread, `running()` is false and the callers
/// do as before.
pub(crate) fn start_once() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = catch_unwind(start);
    });
}

/// Starts the thread (once, [`start_once`]).
fn start() {
    // Each switch says itself here, outside any lock.
    let _ = (
        crate::perf_flags::upload_singleflight(),
        crate::perf_flags::upload_ahead(),
        crate::perf_flags::copies_placed(),
    );
    let _ = now_ms();
    WORKER.get_or_init(|| match std::thread::Builder::new().name("larp-gpu-ahead".into()).spawn(run) {
        Ok(h) => Some(h.thread().clone()),
        Err(e) => {
            tracing::warn!("memory made ahead: no thread for it ({e}): memory is made where it is needed, as before");
            None
        }
    });
    want(Job::Stats);
    // The first heap for copies, before the first burst of them.
    if crate::perf_flags::copies_placed() {
        want(Job::CopiesHeap);
    }
}

/// What runs next.
#[derive(Debug, PartialEq, Eq)]
enum Pick {
    Run(usize),
    SleepUntil(Instant),
    Sleep,
}

/// Which job runs: among the jobs asked whose `Failed` back-off is over and
/// whose `Later` back-off is over (or that are urgent), an overdue one (the
/// oldest ask first, then by priority), else the first by priority. With
/// none ready, sleep until the earliest of the asked jobs is, or until an
/// ask.
fn next_job(
    asked: &[u64; N],
    urgent: u32,
    later_until: &[Option<Instant>; N],
    failed_until: &[Option<Instant>; N],
    now: Instant,
    now_ms: u64,
) -> Pick {
    let ready = |i: usize| {
        asked[i] != 0
            && failed_until[i].is_none_or(|t| now >= t)
            && (later_until[i].is_none_or(|t| now >= t) || urgent & (1 << i) != 0)
    };
    let overdue = (0..N)
        .filter(|&i| ready(i) && now_ms.saturating_sub(asked[i]) >= OVERDUE_MS)
        .min_by_key(|&i| (asked[i], i));
    if let Some(i) = overdue.or_else(|| (0..N).find(|&i| ready(i))) {
        return Pick::Run(i);
    }
    // When each asked job is ready: its `Failed` back-off, and its `Later`
    // one unless urgent, whichever ends last.
    let ready_at = |i: usize| {
        let later = if urgent & (1 << i) != 0 { None } else { later_until[i] };
        match (failed_until[i], later) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    };
    match (0..N).filter(|&i| asked[i] != 0).filter_map(ready_at).min() {
        Some(t) => Pick::SleepUntil(t),
        None => Pick::Sleep,
    }
}

/// Puts a job of the thread's own back as asked (no unpark: it is this
/// thread).
fn rearm(i: usize) {
    let _ = PENDING[i].compare_exchange(0, now_ms(), AcqRel, Relaxed);
}

fn run() {
    let mut later_until = [None::<Instant>; N];
    let mut failed_until = [None::<Instant>; N];
    let mut failures = [0u32; N];
    loop {
        let now = Instant::now();
        let asked: [u64; N] = std::array::from_fn(|i| PENDING[i].load(Acquire));
        let i = match next_job(&asked, URGENT.load(Acquire), &later_until, &failed_until, now, now_ms()) {
            Pick::Run(i) => i,
            Pick::SleepUntil(t) => {
                std::thread::park_timeout(t.saturating_duration_since(now));
                continue;
            }
            Pick::Sleep => {
                std::thread::park();
                continue;
            }
        };
        let asked_at = PENDING[i].swap(0, AcqRel);
        URGENT.fetch_and(!(1 << i), AcqRel);
        let step = catch_unwind(AssertUnwindSafe(JOBS[i].1)).unwrap_or_else(|_| {
            static SAID: [std::sync::Once; N] = [const { std::sync::Once::new() }; N];
            SAID[i].call_once(|| tracing::warn!(job = ?JOBS[i].0, "memory made ahead: a job panicked: retried later (said once)"));
            Step::Failed
        });
        note(i, asked_at, step);
        match step {
            Step::Done => {
                (later_until[i], failed_until[i]) = (None, None);
                failures[i] = 0;
            }
            Step::More => {
                later_until[i] = None;
                failures[i] = 0;
                rearm(i);
            }
            Step::Later => {
                later_until[i] = Some(Instant::now() + LATER);
                rearm(i);
            }
            Step::RecheckPressure => {
                later_until[i] = Some(Instant::now() + PRESSURE_INTERVAL);
                rearm(i);
            }
            Step::Failed => {
                failed_until[i] = Some(Instant::now() + BACK_OFF);
                // Tried again after the back-off, a few times; then only a new ask tries again.
                failures[i] += 1;
                if failures[i] < RETRIES {
                    rearm(i);
                }
            }
        }
    }
}

/// How many times in a row a failed job is tried again with no new ask.
const RETRIES: u32 = 3;

/// Per job: runs, the sum and the most of the ms from an ask to its run's
/// end, and failures.
static RUNS: [[AtomicU64; 4]; N] = [const { [const { AtomicU64::new(0) }; 4] }; N];

fn note(i: usize, asked_at: u64, step: Step) {
    let r = &RUNS[i];
    r[0].fetch_add(1, Relaxed);
    // 0: no time (an ask landed between a look and the claim).
    if asked_at != 0 {
        let ms = now_ms().saturating_sub(asked_at);
        r[1].fetch_add(ms, Relaxed);
        r[2].fetch_max(ms, Relaxed);
    }
    if step == Step::Failed {
        r[3].fetch_add(1, Relaxed);
    }
}

// ---- The host's RAM, sampled off the lock-holding threads.

/// Whether the host's free RAM is above its floor (`crate::host::host_ram_ok`)
/// at the last sample: no until the first.
static RAM_OK: AtomicBool = AtomicBool::new(false);

/// [`RAM_OK`]: for decisions made under a lock, where the system call is
/// not made.
pub(crate) fn ram_ok() -> bool {
    RAM_OK.load(Relaxed)
}

/// Worker only. Refresh the cached retention decision even when the new
/// heap itself would cross the floor. No pool or queue lock spans the query.
pub(crate) fn refresh_ram(headroom: u64) -> bool {
    let (keep, allocate) = crate::host::upload_ram_status(headroom);
    if !RAM_OK.swap(keep, Relaxed) && keep && headroom == 0 && crate::texevents::arena_waiting() {
        want(Job::UploadHeap);
    }
    allocate
}

// ---- Counters, said in one line.

/// Counted where it happens, read by [`line`]; cumulative from the start.
pub(crate) mod counter {
    /// Upload arenas made ahead and put in `NEXT`, taken from there by a cut,
    /// dropped as surplus; an arena job that found no room and asked for a heap.
    pub(crate) const ARENA_AHEAD: usize = 0;
    pub(crate) const ARENA_TAKEN: usize = 1;
    pub(crate) const ARENA_SURPLUS: usize = 2;
    pub(crate) const ARENA_WAITED: usize = 3;
    /// Upload arenas made by a storage thread itself, and upload buffers of
    /// their own (over 8 MiB).
    pub(crate) const ARENA_INLINE: usize = 4;
    pub(crate) const OWN_UPLOAD: usize = 5;
    /// Heaps of upload memory made ahead and installed, made by a take that
    /// found no room, kept empty, released (by the worker), trimmed for RAM.
    pub(crate) const UPLOAD_HEAP_AHEAD: usize = 6;
    pub(crate) const UPLOAD_HEAP_INLINE: usize = 7;
    pub(crate) const UPLOAD_KEPT: usize = 8;
    pub(crate) const UPLOAD_RELEASED: usize = 9;
    pub(crate) const UPLOAD_RELEASED_AHEAD: usize = 10;
    pub(crate) const UPLOAD_TRIMMED: usize = 11;
    /// Copies of buffer objects placed with other copies, committed, and of
    /// the committed: those that could have been placed under the switch
    /// (no room ahead, no thread, a placement refused), and those larger
    /// than a placed copy.
    pub(crate) const BO_PLACED: usize = 12;
    pub(crate) const BO_COMMITTED: usize = 13;
    pub(crate) const BO_FALLBACK: usize = 14;
    pub(crate) const BO_LARGE: usize = 15;
    /// Copies of memory the GPU owns placed with other copies, committed.
    pub(crate) const OWNED_PLACED: usize = 16;
    pub(crate) const OWNED_COMMITTED: usize = 17;
    /// Heaps for copies made ahead, by why: at the start, early (the one
    /// placed in three quarters used), after a buffer object's copy missed,
    /// after an owned copy missed; made inline (by a caller); refused by the
    /// card's budget (times, and retries); not made for want of figures;
    /// reservations given back; made but not wanted any more.
    pub(crate) const COPY_HEAP_PREWARM: usize = 18;
    pub(crate) const COPY_HEAP_EARLY: usize = 19;
    pub(crate) const COPY_HEAP_UPLOADED_MISS: usize = 20;
    pub(crate) const COPY_HEAP_OWNED_MISS: usize = 21;
    pub(crate) const COPY_HEAP_INLINE: usize = 22;
    pub(crate) const COPY_REFUSED: usize = 23;
    pub(crate) const COPY_REFUSED_RETRIES: usize = 24;
    pub(crate) const COPY_NO_FIGURES: usize = 25;
    pub(crate) const COPY_CANCELLED: usize = 26;
    pub(crate) const COPY_HEAP_SURPLUS: usize = 27;
    /// Copies of title buffers in the card's memory (`shadow::card_for`),
    /// committed.
    pub(crate) const CARD_COPY: usize = 28;
    /// Streamed textures placed in a heap made past the card's target, and
    /// textures given a heap of their own (`crate::texheap`).
    pub(crate) const TEX_PAST_TARGET: usize = 29;
    pub(crate) const TEX_OWN_HEAP: usize = 30;
    pub(crate) const COUNT: usize = 31;
}

static COUNTS: [AtomicU64; counter::COUNT] = [const { AtomicU64::new(0) }; counter::COUNT];

/// Counts one of [`counter`].
pub(crate) fn count(what: usize) {
    COUNTS[what].fetch_add(1, Relaxed);
}

/// Pool statistics for both reports, published together after the entire driver query.
static POOL_BLOCKS: std::sync::Mutex<Option<crate::texheap::PoolBlocks>> =
    std::sync::Mutex::new(None);

/// Reporting can skip an unavailable sample without waiting for the worker.
pub(crate) fn sampled_pool_blocks() -> Option<crate::texheap::PoolBlocks> {
    *POOL_BLOCKS.try_lock().ok()?
}

static SAMPLED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const CARD_USED_MB: usize = 0;
const CARD_TARGET_MB: usize = 1;
const PENDING_RELEASE_MB: usize = 2;

/// `Job::Stats`: the figures whose reading takes locks (D3D12 Memory
/// Allocator's pools, the card's budget), taken here so that the presenting
/// thread's line only reads them.
fn sample() -> Step {
    refresh_ram(0);
    SAMPLED[PENDING_RELEASE_MB].store(crate::heaps::handed_bytes() >> 20, Relaxed);
    let pools = crate::texheap::pool_blocks();
    *POOL_BLOCKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = pools;
    if let Some(f) = crate::cardmem::figures() {
        SAMPLED[CARD_USED_MB].store(f.used >> 20, Relaxed);
        SAMPLED[CARD_TARGET_MB].store(f.target() >> 20, Relaxed);
    }
    Step::Done
}

/// The line of what was made ahead, inline and committed, said by the
/// presenting thread's line of times between presents (every few seconds).
/// It reads the published counters and asks the thread for the next sample.
pub(crate) fn line() {
    want(Job::Stats);
    let c = |i: usize| COUNTS[i].load(Relaxed);
    let s = |i: usize| SAMPLED[i].load(Relaxed);
    let sample = sampled_pool_blocks();
    let [[n0, b0], [n1, b1], [n2, b2], [n3, b3]] = sample.unwrap_or_default().pools;
    use counter::*;
    let jobs = (0..N)
        .map(|i| {
            let r = &RUNS[i];
            let runs = r[0].load(Relaxed);
            let mean = r[1].load(Relaxed).checked_div(runs).unwrap_or(0);
            format!("{:?} {runs}/{mean}/{} ms, {} failed", JOBS[i].0, r[2].load(Relaxed), r[3].load(Relaxed))
        })
        .collect::<Vec<_>>()
        .join("; ");
    tracing::info!(
        "memory made ahead (since the start; worker {}): upload arenas ahead {} (taken {}, surplus {}, waited for a heap \
         {}) inline {} own buffers {}; upload heaps ahead {} inline {} kept empty {} released {} (by the worker {}, \
         pending {} MB, trimmed {}); buffer-object copies placed {} committed {} (of them fallbacks {}, over 1 MiB {}); owned \
         copies placed {} committed {}; copy heaps made ahead: at the start {}, early {}, after a buffer object's miss \
         {}, after an owned miss {}; inline {}, refused by the budget {} times ({} retries), not made for want of \
         figures {}, reservations given back {}, surplus {}; card copies committed {}; texture heaps per pool {}/{}/{}/{} \
         ({}/{}/{}/{} MB){}, made past the target {}, of their own {}; the card's use {} MB of a target of {} MB; RAM {}; \
         jobs (runs/mean/most from ask to done): {jobs}",
        if running() { "running" } else { "none" },
        c(ARENA_AHEAD), c(ARENA_TAKEN), c(ARENA_SURPLUS), c(ARENA_WAITED), c(ARENA_INLINE), c(OWN_UPLOAD),
        c(UPLOAD_HEAP_AHEAD), c(UPLOAD_HEAP_INLINE), c(UPLOAD_KEPT), c(UPLOAD_RELEASED), c(UPLOAD_RELEASED_AHEAD),
        s(PENDING_RELEASE_MB), c(UPLOAD_TRIMMED),
        c(BO_PLACED),
        c(BO_COMMITTED),
        c(BO_FALLBACK),
        c(BO_LARGE),
        c(OWNED_PLACED),
        c(OWNED_COMMITTED),
        c(COPY_HEAP_PREWARM),
        c(COPY_HEAP_EARLY),
        c(COPY_HEAP_UPLOADED_MISS),
        c(COPY_HEAP_OWNED_MISS),
        c(COPY_HEAP_INLINE),
        c(COPY_REFUSED),
        c(COPY_REFUSED_RETRIES),
        c(COPY_NO_FIGURES),
        c(COPY_CANCELLED),
        c(COPY_HEAP_SURPLUS),
        c(CARD_COPY),
        n0,
        n1,
        n2,
        n3,
        b0 >> 20,
        b1 >> 20,
        b2 >> 20,
        b3 >> 20,
        if sample.is_none() {
            " (pool sample unavailable)"
        } else {
            ""
        },
        c(TEX_PAST_TARGET),
        c(TEX_OWN_HEAP),
        s(CARD_USED_MB),
        s(CARD_TARGET_MB),
        if RAM_OK.load(Relaxed) {
            "above its floor"
        } else {
            "below its floor"
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_are_in_their_numbers_places() {
        for (i, (job, _)) in JOBS.iter().enumerate() {
            assert_eq!(*job as usize, i);
        }
    }

    fn at(base: Instant, ms: u64) -> Option<Instant> {
        Some(base + Duration::from_millis(ms))
    }

    #[test]
    fn nothing_asked_sleeps() {
        let now = Instant::now();
        assert_eq!(next_job(&[0; N], 0, &[None; N], &[None; N], now, 1000), Pick::Sleep);
    }

    #[test]
    fn an_asked_job_runs() {
        let now = Instant::now();
        assert_eq!(next_job(&[900; N], 0, &[None; N], &[None; N], now, 1000), Pick::Run(0));
    }

    #[test]
    fn a_job_backing_off_keeps_its_ask_and_wakes_when_it_ends() {
        let now = Instant::now();
        let failed = [at(now, 500); N];
        assert_eq!(next_job(&[900; N], 0, &[None; N], &failed, now, 1000), Pick::SleepUntil(now + Duration::from_millis(500)));
        let later = [at(now, 100); N];
        assert_eq!(next_job(&[900; N], 0, &later, &[None; N], now, 1000), Pick::SleepUntil(now + Duration::from_millis(100)));
        // Once over, it runs.
        let past = now + Duration::from_millis(600);
        assert_eq!(next_job(&[900; N], 0, &later, &failed, past, 1600), Pick::Run(0));
    }

    #[test]
    fn jobs_run_by_priority() {
        let now = Instant::now();
        let mut asked = [0; N];
        asked[1] = 990;
        asked[N - 1] = 995;
        assert_eq!(next_job(&asked, 0, &[None; N], &[None; N], now, 1000), Pick::Run(1));
    }

    /// Two jobs asked again and again cannot keep a later one waiting: past `OVERDUE_MS` the oldest
    /// ask goes first.
    #[test]
    fn an_overdue_ask_goes_first_the_oldest_first() {
        let now = Instant::now();
        let mut asked = [0; N];
        asked[0] = 1990; // fresh, first by priority
        asked[N - 2] = 1500; // overdue
        asked[N - 1] = 1200; // overdue, older
        assert_eq!(next_job(&asked, 0, &[None; N], &[None; N], now, 2000), Pick::Run(N - 1));
    }

    #[test]
    fn retained_upload_pressure_checks_back_off_for_five_seconds() {
        let now = Instant::now();
        let mut asked = [0; N];
        asked[Job::TrimUpload as usize] = 900;
        let mut later = [None; N];
        later[Job::TrimUpload as usize] = at(now, PRESSURE_INTERVAL.as_millis() as u64);
        assert_eq!(
            next_job(&asked, 0, &later, &[None; N], now, 1000),
            Pick::SleepUntil(now + PRESSURE_INTERVAL)
        );
        assert_eq!(
            next_job(&asked, 0, &later, &[None; N], now + PRESSURE_INTERVAL, 6000),
            Pick::Run(Job::TrimUpload as usize)
        );
    }

    #[test]
    fn an_urgent_ask_skips_a_later_back_off_but_not_a_failed_one() {
        let now = Instant::now();
        let later = [at(now, 100); N];
        assert_eq!(next_job(&[900; N], 1, &later, &[None; N], now, 1000), Pick::Run(0));
        let failed = [at(now, 500); N];
        assert_eq!(
            next_job(&[900; N], 1, &later, &failed, now, 1000),
            Pick::SleepUntil(now + Duration::from_millis(500))
        );
    }
}
