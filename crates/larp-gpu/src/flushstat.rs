//! Wave-4/5 GPU flush counters: what drains the graphics pipeline per
//! frame, counted only while `LARP_CARD_TIMES` is on (the same switch
//! the card-time sums read). Always compiled (the release build has
//! no `diagnostics` feature and no `copystat`); [`bump`] is a
//! relaxed atomic behind one `times()` test, so a build without
//! `LARP_CARD_TIMES=1` pays nothing. [`report`] logs at `info` with
//! the host's five-second line, beside `cardzones::report`, so the
//! line reaches `play.log.err` (the binary's default filter drops
//! `debug`; Wave 4 shipped it as `debug` and it never showed).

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
/// Enhanced-barrier buffer origins (`title_groups`): a kept buffer
/// entry with `SYNC_ALL` on either side (recorded as a global barrier).
pub(crate) const TITLE_BUF_SYNC_ALL: usize = 22;
/// Enhanced-barrier buffer origins: a kept buffer entry without
/// `SYNC_ALL` (still recorded as a global barrier on this patch stack;
/// patch 02 targets the known ones).
pub(crate) const TITLE_BUF_NARROW_SYNC: usize = 23;
/// Enhanced targeted buffer barriers recorded (`title_groups`, patch 02).
pub(crate) const TITLE_BUF_TARGETED: usize = 24;
/// Enhanced buffer entries that fell back to a global barrier (patch 02:
/// switch off, buffer unmapped, or refused by the safety rules).
pub(crate) const TITLE_BUF_FALLBACK: usize = 25;
/// `Barrier()` calls actually issued (Wave 16A): `record` +
/// `record_mixed` + `record_buffers` + `wait_buffers`, one per call.
/// `BARRIERS_TOTAL` counts entries, this counts calls, so
/// entries-per-call is visible (the pipeline drain is per call).
pub(crate) const BARRIER_CALLS: usize = 26;
/// Targeted buffer entries recorded (Wave 16A): `record_buffers` +
/// `record_mixed` buffer groups + `wait_buffers` entries. Previously
/// these rode no counter, so `BARRIERS_TOTAL` understated them.
pub(crate) const BUFFER_ENTRIES_RECORDED: usize = 27;
/// Texture read-after-read no-ops elided in `Read::texture` (Wave 16A):
/// same layout, pure-read accesses both sides, no discard.
pub(crate) const READONLY_ELIDED: usize = 28;
/// Buffer read-after-read candidates counted in `Read::buffer_entry`
/// (Wave 16A): provably read-only, but still recorded (global ordering
/// may matter; targeted elision awaits a hardware probe). Sizes the
/// future saving.
pub(crate) const READONLY_CANDIDATE: usize = 29;
/// Title calls whose globals+textures+buffers now ride one `Barrier()`
/// call (Wave 16A `record_mixed` merge): calls avoided by coalescing
/// the former two back-to-back calls into one.
pub(crate) const CALLS_COALESCED: usize = 30;
const COUNTERS: usize = 31;

static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// Pipeline-sync `(flags, control)` pairs seen at `sync_wait` (vt+0x420):
/// only the pair's hash picks one of sixteen lock-free cells, so the
/// histogram is approximate in its tail and exact in its head; the
/// report drains the cells, groups equal pairs, sorts by count and
/// prints the top eight. Counted only while card times are read, like
/// [`COUNT`]. A separate counter sees whether any call named a range
/// (`_address != 0`).
const SYNC_SLOTS: usize = 16;
static SYNC_PAIR: [AtomicU64; SYNC_SLOTS] = [const { AtomicU64::new(0) }; SYNC_SLOTS];
static SYNC_OTHER: [AtomicU64; SYNC_SLOTS] = [const { AtomicU64::new(0) }; SYNC_SLOTS];
static SYNC_RANGE: AtomicU64 = AtomicU64::new(0);

/// The slot a `(flags, control)` pair hashes to.
fn sync_slot(flags: u32, control: u32) -> usize {
    ((flags as u64) ^ ((control as u64) << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize % SYNC_SLOTS
}

/// Counts one `sync_wait` call's `(flags, control)`, only while card
/// times are read (no lock, no allocation).
#[inline]
pub(crate) fn note_sync(flags: u32, control: u32, ranged: bool) {
    if crate::cardzones::times() {
        let slot = sync_slot(flags, control);
        SYNC_PAIR[slot].fetch_add(1, Relaxed);
        SYNC_OTHER[slot].fetch_add(((flags as u64) << 32) | control as u64, Relaxed);
        if ranged {
            SYNC_RANGE.fetch_add(1, Relaxed);
        }
    }
}

/// One drained histogram cell, as the report prints it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SyncSeen {
    pub flags: u32,
    pub control: u32,
    pub count: u64,
}

/// Drains the sync histogram into `(pair, count)` ordered by count
/// (most first), grouped over cells holding the same pair. Pure over
/// its inputs so the grouping needs no card-times switch to test, and
/// the report's top-eight cut is a slice of this.
pub(crate) fn sync_top(pairs: &[(u32, u32, u64)]) -> Vec<SyncSeen> {
    let mut grouped: Vec<SyncSeen> = Vec::new();
    for &(flags, control, count) in pairs {
        if count == 0 {
            continue;
        }
        match grouped.iter_mut().find(|s| s.flags == flags && s.control == control) {
            Some(seen) => seen.count += count,
            None => grouped.push(SyncSeen { flags, control, count }),
        }
    }
    grouped.sort_by_key(|s| std::cmp::Reverse(s.count));
    grouped
}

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
    tracing::info!(
        "  gpu flushes per frame (W4): heaps set {:.1}/same {:.1}, roots {:.1}, pso {:.1}, replay {:.1} (omset {:.1}); sync_wait {:.1} deduped {:.1}; uav global-legacy {:.1} targeted {:.1}; title transitions all {:.1} narrow {:.1}; around all-side {:.1} narrow {:.1}; lists sync {:.0} prelude {:.0} title {:.0} behind {:.0} check {:.0} helper {:.0}; barriers total {:.0} sync_all {:.0}",
        v[HEAPS_SET], v[HEAPS_SAME], v[ROOTS_SET], v[PSO_SET], v[REPLAY], v[OMSET_REPLAY],
        v[SYNC_WAIT_TOTAL], v[SYNC_WAIT_DEDUPED], v[UAV_GLOBAL_LEGACY], v[UAV_TARGETED],
        v[TITLE_TRANS_ALL], v[TITLE_TRANS_NARROW], v[AROUND_ALL_SIDE], v[AROUND_NARROW_SIDE],
        v[LISTS_SYNC], v[LISTS_PRELUDE], v[LISTS_TITLE], v[LISTS_BEHIND], v[LISTS_CHECK], v[LISTS_HELPER],
        v[BARRIERS_TOTAL], v[BARRIERS_SYNC_ALL],
    );
    // Wave 5B: the enhanced-buffer trim and the (flags, control) faces
    // of the 0x420 pipeline syncs, so a CARD_TIMES run says whether the
    // title ever asks for a narrower Xbox flush than the FULL we record.
    // Cells are drained here (5 s cadence); the packed other-cell is a
    // sum of pairs, so a crowded cell's pair below is that sum, exact
    // only while one pair owns its cell -- the head of the histogram.
    let mut cells: Vec<(u32, u32, u64)> = Vec::with_capacity(SYNC_SLOTS);
    for slot in 0..SYNC_SLOTS {
        let n = SYNC_PAIR[slot].swap(0, Relaxed);
        let packed = SYNC_OTHER[slot].swap(0, Relaxed);
        if n > 0 {
            cells.push(((packed >> 32) as u32, packed as u32, n));
        }
    }
    let range = SYNC_RANGE.swap(0, Relaxed);
    let top: Vec<String> = sync_top(&cells)
        .iter()
        .take(8)
        .map(|s| format!("{:#x}/{:#x} {:.1}", s.flags, s.control, s.count as f64 / frames))
        .collect();
    tracing::info!(
        "  gpu flushes per frame (W5): enhanced buffers sync_all {:.1} narrow-sync {:.1} targeted {:.1} fallback-global {:.1}; sync_wait args per frame, top pairs (flags/control, busiest first): {}; with a range {:.1}",
        v[TITLE_BUF_SYNC_ALL], v[TITLE_BUF_NARROW_SYNC], v[TITLE_BUF_TARGETED], v[TITLE_BUF_FALLBACK],
        if top.is_empty() { "none".to_owned() } else { top.join(", ") },
        range as f64 / frames,
    );
    // Wave 16A (W6): Barrier() calls vs entries, and read-only elisions.
    // `barriers total` above counts only record()'s global+texture
    // entries; `buffer entries` adds the targeted/wait_buffers entries
    // it never counted, and `calls` is the drain count (one pipeline
    // flush per call, not per entry).
    tracing::info!(
        "  gpu flushes per frame (W6): barrier calls {:.1} (coalesced {:.1}), buffer entries {:.1}; readonly elided {:.1} candidate {:.1}",
        v[BARRIER_CALLS],
        v[CALLS_COALESCED],
        v[BUFFER_ENTRIES_RECORDED],
        v[READONLY_ELIDED],
        v[READONLY_CANDIDATE],
    );
}

#[cfg(test)]
mod tests {
    use super::{sync_slot, sync_top, SyncSeen};

    #[test]
    fn sync_pairs_group_and_sort_by_count() {
        let seen = sync_top(&[(1, 2, 3), (1, 2, 4), (9, 0, 10), (5, 5, 0), (2, 1, 7)]);
        assert_eq!(
            seen,
            vec![
                SyncSeen { flags: 9, control: 0, count: 10 },
                SyncSeen { flags: 1, control: 2, count: 7 },
                SyncSeen { flags: 2, control: 1, count: 7 },
            ]
        );
        assert!(sync_top(&[]).is_empty());
        assert!(sync_top(&[(3, 4, 0)]).is_empty());
    }

    #[test]
    fn sync_slot_is_stable_and_bounded() {
        for &(flags, control) in &[(0u32, 0u32), (1, 0), (0, 1), (0xffff_ffff, 0x8000_0000)] {
            let slot = sync_slot(flags, control);
            assert!(slot < 16);
            assert_eq!(slot, sync_slot(flags, control));
        }
        // Distinct common pairs must not all collide in one cell.
        let slots: std::collections::HashSet<usize> =
            [(0u32, 0u32), (1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (4, 0), (8, 0)].iter().map(|&(f, c)| sync_slot(f, c)).collect();
        assert!(slots.len() > 1, "pairs all hashed to one cell: {slots:?}");
    }
}