//! Wave-4 GPU flush counters: what drains the graphics pipeline per
//! frame, counted only while `LARP_CARD_TIMES` is on (the same switch
//! the card-time sums read). Always compiled (the release build has
//! no `diagnostics` feature and no `copystat`); [`bump`] is a
//! relaxed atomic behind one `times()` test, so a build without
//! `LARP_CARD_TIMES=1` pays nothing. [`report`] logs one line with
//! the host's five-second line, beside `cardzones::report`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Descriptor-heap sets in `draw::State::bind` vs. binds needing none.
pub(crate) const HEAPS_SET: usize = 0;
pub(crate) const HEAPS_SAME: usize = 1;
/// Root-signature sets (`bind_root_if_changed`).
pub(crate) const ROOTS_SET: usize = 2;
/// Pipeline-state sets in `bind`.
pub(crate) const PSO_SET: usize = 3;
/// Cut-part replays (`State::replay`) and their OMSet replays (`set_again`).
pub(crate) const REPLAY: usize = 4;
pub(crate) const OMSET_REPLAY: usize = 5;
/// Title FULL syncs (`barriers::sync_wait`/`sync_on`) and the ones the
/// dedupe skipped as back-to-back duplicates.
pub(crate) const SYNC_WAIT_TOTAL: usize = 6;
pub(crate) const SYNC_WAIT_DEDUPED: usize = 7;
/// Legacy global UAV barriers from `list::barrier` vs targeted ones.
pub(crate) const UAV_GLOBAL_LEGACY: usize = 8;
pub(crate) const UAV_TARGETED: usize = 9;
/// Title-transition sides: full (`SYNC_ALL`) vs narrowed.
pub(crate) const TITLE_TRANS_ALL: usize = 10;
pub(crate) const TITLE_TRANS_NARROW: usize = 11;
/// `barriers::around` non-copy sides: full vs narrowed.
pub(crate) const AROUND_ALL_SIDE: usize = 12;
pub(crate) const AROUND_NARROW_SIDE: usize = 13;
/// Lists sent by sort in a submission's batch.
pub(crate) const LISTS_SYNC: usize = 14;
pub(crate) const LISTS_PRELUDE: usize = 15;
pub(crate) const LISTS_TITLE: usize = 16;
pub(crate) const LISTS_BEHIND: usize = 17;
pub(crate) const LISTS_CHECK: usize = 18;
pub(crate) const LISTS_HELPER: usize = 19;
/// Barrier entries sent to D3D12 (`record`), and those carrying `SYNC_ALL`.
pub(crate) const BARRIERS_TOTAL: usize = 20;
pub(crate) const BARRIERS_SYNC_ALL: usize = 21;
const COUNTERS: usize = 22;

static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// Counts `n` of counter `c`, only while card times are read.
#[inline]
pub(crate) fn bump(c: usize, n: u64) {
    if crate::cardzones::times() {
        COUNT[c].fetch_add(n, Relaxed);
    }
}

/// The `gpu flushes per frame (W4)` line, beside `cardzones::report`
/// on the host's five-second line; nothing without `LARP_CARD_TIMES`.
pub(crate) fn report(frames: f64) {
    if !crate::cardzones::times() {
        return;
    }
    let frames = frames.max(1.0);
    let v: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
    tracing::debug!(
        "  gpu flushes per frame (W4): heaps set {:.1}/same {:.1}, roots {:.1}, pso {:.1}, replay {:.1} (omset {:.1}); sync_wait {:.1} deduped {:.1}; uav global-legacy {:.1} targeted {:.1}; title transitions all {:.1} narrow {:.1}; around all-side {:.1} narrow {:.1}; lists sync {:.0} prelude {:.0} title {:.0} behind {:.0} check {:.0} helper {:.0}; barriers total {:.0} sync_all {:.0}",
        v[HEAPS_SET], v[HEAPS_SAME], v[ROOTS_SET], v[PSO_SET], v[REPLAY], v[OMSET_REPLAY],
        v[SYNC_WAIT_TOTAL], v[SYNC_WAIT_DEDUPED], v[UAV_GLOBAL_LEGACY], v[UAV_TARGETED],
        v[TITLE_TRANS_ALL], v[TITLE_TRANS_NARROW], v[AROUND_ALL_SIDE], v[AROUND_NARROW_SIDE],
        v[LISTS_SYNC], v[LISTS_PRELUDE], v[LISTS_TITLE], v[LISTS_BEHIND], v[LISTS_CHECK], v[LISTS_HELPER],
        v[BARRIERS_TOTAL], v[BARRIERS_SYNC_ALL],
    );
}