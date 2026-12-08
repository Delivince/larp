//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);
/// Uncapped tick period (1000 Hz, matching the title's own `frameRateLimit == 0` -> 1000 us).
const UNCAPPED: Duration = Duration::from_micros(1_000);
/// Sentinel meaning no high-refresh override is active (follow the title's `SetFrameIntervalX`).
const NO_OVERRIDE: u32 = u32::MAX;

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);
/// Last raw interval in microseconds requested by the title via `SetFrameIntervalX`.
static TITLE_INTERVAL_US: AtomicU32 = AtomicU32::new(0);
/// Optional >60 FPS / uncapped (0) override from `frame_rate` / `LARP_FRAME_RATE`.
static OVERRIDE_FPS: AtomicU32 = AtomicU32::new(NO_OVERRIDE);

fn effective_interval(title_us: u32, override_fps: u32) -> Duration {
    match override_fps {
        0 => UNCAPPED,
        fps if fps != NO_OVERRIDE && fps > 60 => {
            Duration::from_nanos(1_000_000_000 / u64::from(fps.min(1000)))
        }
        _ => match title_us {
            0 => SIXTIETH,
            us => Duration::from_micros(u64::from(us)),
        },
    }
}

/// Overrides the console's 60 Hz frame-interval table when the user selects
/// a rate above 60 FPS (`Some(90..=1000)`) or uncapped (`Some(0)`). Passing
/// `None` or `Some(1..=60)` restores the title's own `SetFrameIntervalX` rate.
pub fn set_rate_override(fps: Option<u32>) {
    let encoded = match fps {
        Some(0) => 0,
        Some(n) if n > 60 => n.min(1000),
        _ => NO_OVERRIDE,
    };
    OVERRIDE_FPS.store(encoded, Ordering::Relaxed);
    let title_us = TITLE_INTERVAL_US.load(Ordering::Relaxed);
    let interval = effective_interval(title_us, encoded);
    let mut guard = clock();
    if guard.is_some() {
        let first = LAST.iter().map(|t| t.load(Ordering::Relaxed)).max().unwrap_or(0);
        *guard = Some(Clock { start: Instant::now(), interval, first });
    }
    tracing::info!(?interval, override_fps = ?fps, "frame interval: rate override updated");
}

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    TITLE_INTERVAL_US.store(length, Ordering::Relaxed);
    let override_fps = OVERRIDE_FPS.load(Ordering::Relaxed);
    let interval = effective_interval(length, override_fps);
    tracing::info!(?interval, title_us = length, override_fps, "frame interval: asked by the title");
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
    });
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), and how long until it.
fn next_tick(kind: u32) -> (u64, Duration, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: SIXTIETH,
        first: 0,
    });
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval;
    let interval_ns = interval.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval_ns + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval_ns;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        interval,
    )
}
/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    larp_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let (mut tick, mut wait, interval) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A poll: its time is up before the clock's next tick can come.
    let _timed = crate::framewaits::call(if limit < interval {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (one run: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    if limit >= wait && tick > last(kind).load(Ordering::Relaxed) + 1 {
        tick -= 1;
        wait = Duration::ZERO;
    }
    crate::framewaits::slept(wait.min(limit).as_micros() as u64);
    let hr = if wait > limit {
        std::thread::sleep(limit);
        TIMEOUT
    } else {
        std::thread::sleep(wait);
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_and_console_rates_use_title_interval() {
        assert_eq!(effective_interval(16_667, NO_OVERRIDE), Duration::from_micros(16_667));
        assert_eq!(effective_interval(33_333, NO_OVERRIDE), Duration::from_micros(33_333));
        assert_eq!(effective_interval(16_667, 60), Duration::from_micros(16_667));
        assert_eq!(effective_interval(33_333, 30), Duration::from_micros(33_333));
        assert_eq!(effective_interval(0, NO_OVERRIDE), SIXTIETH);
    }

    #[test]
    fn high_refresh_and_uncapped_override_60hz_title_table() {
        assert_eq!(effective_interval(16_667, 90), Duration::from_nanos(11_111_111));
        assert_eq!(effective_interval(16_667, 120), Duration::from_nanos(8_333_333));
        assert_eq!(effective_interval(16_667, 144), Duration::from_nanos(6_944_444));
        assert_eq!(effective_interval(16_667, 240), Duration::from_nanos(4_166_666));
        assert_eq!(effective_interval(16_667, 0), Duration::from_micros(1_000));
        assert_eq!(effective_interval(16_667, 5000), Duration::from_micros(1_000));
    }

    #[test]
    fn live_rate_override_updates_clock_and_restores_title_interval() {
        set_rate_override(None);
        set_interval(std::ptr::null(), std::ptr::null(), 16_667, 3, 0);
        assert_eq!(clock().as_ref().unwrap().interval, Duration::from_micros(16_667));
        set_rate_override(Some(240));
        assert_eq!(clock().as_ref().unwrap().interval, Duration::from_nanos(4_166_666));
        // A later 60 Hz SetFrameIntervalX from the title keeps our 240 Hz override.
        set_interval(std::ptr::null(), std::ptr::null(), 16_667, 3, 0);
        assert_eq!(clock().as_ref().unwrap().interval, Duration::from_nanos(4_166_666));
        set_rate_override(Some(0));
        assert_eq!(clock().as_ref().unwrap().interval, UNCAPPED);
        // Restoring to 60/None returns immediately to the title's 16_667 us interval.
        set_rate_override(Some(60));
        assert_eq!(clock().as_ref().unwrap().interval, Duration::from_micros(16_667));
        set_rate_override(None);
    }
}
