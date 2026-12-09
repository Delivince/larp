//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy is placed at the next free offset of the heap made last, and a
//! range is never placed twice: a heap is zeroed when it is made (and
//! `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED` is never set), so a copy
//! starts with zeroed bytes, as a committed buffer did. A free list such as
//! PR #3462 would need to clear a used range before handing it to a buffer
//! object. When a copy does not fit, the last heap is let go here: each placed copy
//! holds its heap (`crate::poolheap::hold`), so a heap goes with the last
//! copy in it, after the card is done with that copy. A copy larger than
//! [`LARGEST`] is committed as before, and so is one whose heap or placement
//! the host refuses.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heap being filled; a committed buffer each kept the bytes alive.
//!
//! With `LARP_COPIES_PLACED`, buffer-object copies share these slabs. A worker
//! prepares a spare on startup, at three-quarters occupancy and on a miss.
//! A buffer-object copy commits if the spare is late. An owned copy may make
//! one slab inline under the same growth bound as the original owned path.
//! Speculative slabs reserve card budget. Only a pending owned miss after
//! an unsuccessful inline make can justify an unbudgeted worker refill.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap,
};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(HEAP, Relaxed);
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= HEAP).then_some((at, end))
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64) -> bool {
    kept.saturating_add(HEAP)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// The heap placed in now, and its next free offset.
struct Now<H> {
    heap: H,
    next: u64,
    book: Arc<Book>,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    now: Option<Now<H>>,
    /// `LARP_COPIES_PLACED`: the heap made ahead (`crate::ahead`), counted in
    /// `kept` from its install by its book.
    next: Option<(H, Arc<Book>)>,
    /// The early ask (the heap placed in three quarters used) was made for
    /// this `now`.
    early_asked: bool,
    /// A copy of each kind did not fit and nothing was ahead, since the last
    /// heap made ahead was installed.
    missed_owned: bool,
    missed_uploaded: bool,
}

/// Whose copy is placed: of memory the GPU owns (`Shadow::owned_copy`), or
/// of a buffer object (`Shadow::uploaded_copy`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CopyKind {
    Owned,
    Uploaded,
}

/// Whether a placement asks for a heap made ahead, and how: an owned copy's
/// miss may skip a back-off for a refused budget (`ahead::want_now`): its heap
/// takes no budget, as when it was made on the placing thread.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ask {
    No,
    Plain,
    Now,
}

/// What a placement gave: the heap, the offset and the place to keep with
/// the copy (`None`: commit it on its own); the heap placed in before, if it
/// was let go, to drop once the lock is let go (it may be the last reference
/// to the heap, and its release waits in the driver); and the ask for a heap
/// made ahead.
struct Placing<H> {
    placed: Option<(H, u64, Placed)>,
    gone: Option<H>,
    ask: Ask,
}

impl<H: Clone> Slabs<H> {
    const EMPTY: Self = Slabs {
        counts: &COUNTS,
        now: None,
        next: None,
        early_asked: false,
        missed_owned: false,
        missed_uploaded: false,
    };

    /// Whether a heap may be made, by the copies alive and the heaps kept.
    fn may_grow(&self) -> bool {
        may_grow(self.counts.live.load(Relaxed), self.counts.kept.load(Relaxed), ALIGN)
    }

    /// The early ask: once per `now`, when it is three quarters used and
    /// nothing is ahead.
    fn early_ask(&mut self) -> Ask {
        let late = self.now.as_ref().is_some_and(|n| n.next * 4 > HEAP * 3);
        if !self.early_asked && self.next.is_none() && late && self.may_grow() {
            self.early_asked = true;
            Ask::Plain
        } else {
            Ask::No
        }
    }

    /// A heap and an offset in it, never placed before, for a buffer of
    /// `size` bytes of `kind`; no placement for a copy to commit on its own.
    ///
    /// Owned copies may make one heap on a miss. With the worker enabled,
    /// buffer-object copies consume a ready spare or ask for one.
    fn place(&mut self, size: u64, kind: CopyKind, make: impl FnOnce() -> Option<H>, ahead: bool) -> Placing<H> {
        let mut out = Placing { placed: None, gone: None, ask: Ask::No };
        if size == 0 || size > LARGEST {
            return out;
        }
        let bytes = size.next_multiple_of(ALIGN);
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit(n.next, bytes)
        {
            n.next = end;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: n.book.clone(),
                bytes,
            };
            out.placed = Some((n.heap.clone(), at, placed));
            if ahead {
                out.ask = self.early_ask();
            }
            return out;
        }
        if ahead && kind == CopyKind::Uploaded && self.next.is_none() {
            if self.may_grow() {
                self.missed_uploaded = true;
                out.ask = Ask::Plain;
            } else {
                (self.missed_owned, self.missed_uploaded) = (false, false);
            }
            // Smaller copies can still fit the tail of the current heap.
            return out;
        }

        // Release the old book before the growth check, as on the original owned
        // path. The caller drops the heap itself after releasing the slab lock.
        out.gone = self.now.take().map(|n| n.heap);
        let (heap, book) = if let Some(spare) = self.next.take() {
            spare
        } else {
            if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes) {
                (self.missed_owned, self.missed_uploaded) = (false, false);
                return out;
            }
            let Some(heap) = make() else {
                if ahead {
                    self.missed_owned = true;
                    out.ask = Ask::Now;
                }
                return out;
            };
            counts.kept.fetch_add(HEAP, Relaxed);
            (heap, Arc::new(Book { counts }))
        };

        // This fresh slab answers the misses pending under this lock.
        (self.missed_owned, self.missed_uploaded) = (false, false);
        self.early_asked = false;
        counts.live.fetch_add(bytes, Relaxed);
        self.now = Some(Now {
            heap: heap.clone(),
            next: bytes,
            book: book.clone(),
        });
        out.placed = Some((heap, 0, Placed { book, bytes }));
        out
    }
}

static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs::EMPTY);

fn slabs() -> std::sync::MutexGuard<'static, Slabs<ID3D12Heap>> {
    SLABS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A heap and an offset in it, never placed before, for a buffer of
/// `size` bytes of `kind`, and the place to keep with the copy; `None` for a
/// copy to commit on its own.
pub(crate) fn place(size: u64, kind: CopyKind) -> Option<(ID3D12Heap, u64, Placed)> {
    let ahead = crate::perf_flags::copies_placed() && crate::ahead::running();
    let p = slabs().place(size, kind, make_inline, ahead);
    // After the lock: asking takes no lock, and the heap let go may be
    // released here.
    match p.ask {
        Ask::Now => {
            crate::ahead::want_now(crate::ahead::Job::CopiesHeap);
        }
        Ask::Plain => {
            crate::ahead::want(crate::ahead::Job::CopiesHeap);
        }
        Ask::No => {}
    }
    drop(p.gone);
    p.placed
}

/// Why a heap is made ahead, and so whether it is held against the card's
/// budget: a heap after an owned copy's miss is not (it was made on the
/// placing thread with no budget before; a committed copy would take the
/// same bytes); the others are, whole, while being made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reason {
    OwnedMiss,
    UploadedMiss,
    Prewarm,
    Early,
}

impl<H: Clone> Slabs<H> {
    /// Why a heap is to be made ahead now, if one is: none while one is
    /// ahead; none past the bound of the heaps kept (the miss flags then
    /// cleared: no miss is left to exempt a heap later); none for an ask
    /// already answered (a heap installed and taken up since, the heap placed
    /// in not yet three quarters used).
    fn wanted(&mut self) -> Option<Reason> {
        if self.next.is_some() {
            return None;
        }
        if !self.may_grow() {
            (self.missed_owned, self.missed_uploaded) = (false, false);
            return None;
        }
        match &self.now {
            _ if self.missed_owned => Some(Reason::OwnedMiss),
            _ if self.missed_uploaded => Some(Reason::UploadedMiss),
            None => Some(Reason::Prewarm),
            Some(n) if n.next * 4 > HEAP * 3 => Some(Reason::Early),
            Some(_) => None,
        }
    }
}

impl Reason {
    fn counter(self) -> usize {
        use crate::ahead::counter::*;
        match self {
            Reason::OwnedMiss => COPY_HEAP_OWNED_MISS,
            Reason::UploadedMiss => COPY_HEAP_UPLOADED_MISS,
            Reason::Prewarm => COPY_HEAP_PREWARM,
            Reason::Early => COPY_HEAP_EARLY,
        }
    }
}

/// Set while the budget refuses heaps made ahead, so that a refusal is
/// counted once (its retries apart).
static REFUSING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `crate::ahead`'s job: the next heap for copies, made ahead and installed
/// as `next`, if one is still wanted and may be made.
///
/// After a buffer object's copy missed, early, and at the start, a heap is
/// held against the card's budget while it is made
/// (`crate::cardmem::reserve`); a refusal waits but at the start, where the
/// ask is let go. After an owned copy's miss, only the bound of the heaps
/// kept applies, as before.
pub(crate) fn make_ahead() -> crate::ahead::Step {
    use crate::ahead::Step;
    use crate::cardmem::Reserve;
    let Some(reason) = slabs().wanted() else { return Step::Done };
    let reservation = if reason == Reason::OwnedMiss {
        None
    } else {
        // A refusal waits (the ask kept) after a miss and early on (`wanted` says early only
        // while the heap placed in is past three quarters, so the retries end with an install, a
        // miss or the bound); at the start it is let go. Without figures nothing is waited for:
        // the copies are committed as before, and the next miss asks again.
        let wait = if reason == Reason::Prewarm { Step::Done } else { Step::Later };
        match crate::cardmem::reserve(HEAP) {
            Reserve::Granted(r) => Some(r),
            Reserve::NoFigures => {
                crate::ahead::count(crate::ahead::counter::COPY_NO_FIGURES);
                return Step::Done;
            }
            Reserve::Refused => {
                crate::ahead::count(if REFUSING.swap(true, Relaxed) {
                    crate::ahead::counter::COPY_REFUSED_RETRIES
                } else {
                    crate::ahead::counter::COPY_REFUSED
                });
                return wait;
            }
        }
    };
    // (`reservation` is given back if this returns or unwinds before the commit.)
    let Some(heap) = make() else { return Step::Failed };
    let surplus = {
        let mut s = slabs();
        install_if_wanted(&mut s, heap, reason)
    };
    match surplus {
        None => {
            if let Some(r) = reservation {
                r.commit();
            }
            REFUSING.store(false, Relaxed);
            crate::ahead::count(reason.counter());
        }
        Some(heap) => {
            drop(reservation);
            drop(heap);
            crate::ahead::count(crate::ahead::counter::COPY_HEAP_SURPLUS);
        }
    }
    Step::Done
}

/// Install a worker's heap only while a refill with its budget is wanted. The
/// returned surplus is dropped by the caller after releasing `SLABS`.
fn install_if_wanted<H: Clone>(s: &mut Slabs<H>, heap: H, reason: Reason) -> Option<H> {
    // A reserved heap can satisfy any pending refill. An unbudgeted one may
    // only satisfy an owned miss that is still outstanding at installation.
    let wanted = s.wanted();
    if wanted.is_none() || (reason == Reason::OwnedMiss && wanted != Some(Reason::OwnedMiss)) {
        return Some(heap);
    }
    s.counts.kept.fetch_add(HEAP, Relaxed);
    s.next = Some((heap, Arc::new(Book { counts: s.counts })));
    (s.missed_owned, s.missed_uploaded) = (false, false);
    None
}

/// Count heap makes on the placing thread, including the owned-copy fallback.
fn make_inline() -> Option<ID3D12Heap> {
    crate::ahead::count(crate::ahead::counter::COPY_HEAP_INLINE);
    make()
}

fn heap_desc() -> D3D12_HEAP_DESC {
    D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    }
}

fn make() -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let desc = heap_desc();
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Elevated);
    crate::host::name(&heap, || "host copies of title memory".to_owned());
    tracing::debug!(
        live_mb = COUNTS.live.load(Relaxed) >> 20,
        kept_mb = (COUNTS.kept.load(Relaxed) + HEAP) >> 20,
        "host copies: a heap made for copies of title memory"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn owned_burst_with_worker_withheld_counts_committed_fallbacks() {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            ..Slabs::EMPTY
        };
        let mut made = 0;
        let mut committed = 0;
        let mut alive = Vec::new();
        // Keep the worker pending for the entire burst. Each None takes the
        // committed branch in Shadow::owned_copy. No timing or GPU is involved.
        for _ in 0..35 {
            let allocation = slabs.place(
                LARGEST,
                CopyKind::Owned,
                || {
                    made += 1;
                    Some(made)
                },
                true,
            );
            match allocation.placed {
                Some((_, _, placed)) => alive.push(placed),
                None => committed += 1,
            }
        }
        assert_eq!((alive.len(), committed, made), (35, 0, 3));
        assert_eq!(c.kept.load(Relaxed), 3 * HEAP);
    }

    #[test]
    fn uploaded_copies_have_zeroed_never_reused_ranges_even_after_drop() {
        use windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        let desc = heap_desc();
        assert_eq!(desc.Flags, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS);
        assert_eq!(desc.Flags.0 & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.0, 0);
        // D3D12 supplies zeroes on first use of each page in these heaps.
        // Mark every page an uploaded copy dirties, then drop that copy.
        let mut dirty = [[false; (HEAP / ALIGN) as usize]; 2];
        let mut slabs = Slabs::<u32> {
            counts: counts(),
            ..Slabs::EMPTY
        };
        install(&mut slabs, 0);
        for _ in 0..(HEAP / LARGEST + 1) {
            let p = slabs.place(LARGEST - 1, CopyKind::Uploaded, || unreachable!(), true);
            let (heap, offset, placed) = p.placed.unwrap();
            assert_eq!(offset % ALIGN, 0);
            let pages = &mut dirty[heap as usize]
                [(offset / ALIGN) as usize..((offset + placed.bytes) / ALIGN) as usize];
            assert!(pages.iter().all(|&written| !written));
            pages.fill(true);
            drop(placed);
            if p.ask == Ask::Plain {
                install(&mut slabs, 1);
            }
        }
        assert!(dirty[1][0], "the burst must reach a second heap");
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
        assert_eq!(fit(HEAP, 1), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        let a = slabs.place(1, CopyKind::Owned, || Some(1), false).placed.unwrap();
        let b = slabs.place(ALIGN + 1, CopyKind::Owned, || unreachable!(), false).placed.unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(slabs.place(LARGEST + 1, CopyKind::Owned, || unreachable!(), false).placed.is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // The heap placed in now is still kept.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    /// Installs a heap made ahead, as `make_ahead` does.
    fn install(slabs: &mut Slabs<u32>, heap: u32) {
        let reason = slabs.wanted().expect("a refill was requested");
        assert!(install_if_wanted(slabs, heap, reason).is_none());
    }

    /// Ahead, an uploaded miss asks and commits; an owned miss uses the inline
    /// fallback and the new heap remains available for smaller copies.
    #[test]
    fn ahead_owned_miss_falls_back_while_uploaded_miss_asks() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        let first = slabs.place(1, CopyKind::Uploaded, || unreachable!(), true);
        assert!(first.placed.is_none());
        assert_eq!(first.ask, Ask::Plain);
        assert!(slabs.missed_uploaded && !slabs.missed_owned);
        let owned = slabs.place(1, CopyKind::Owned, || Some(7), true);
        assert_eq!(owned.ask, Ask::No);
        assert!(!slabs.missed_owned);
        assert_eq!(owned.placed.as_ref().map(|p| (p.0, p.1)), Some((7, 0)));
        // The inline fallback answered the miss.
        let p = slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true);
        assert_eq!(p.placed.as_ref().map(|p| (p.0, p.1)), Some((7, ALIGN)));
        assert!(p.gone.is_none());
        assert!(!slabs.missed_owned && !slabs.missed_uploaded);
        // Fill most of it: a large copy misses, and a small one still fits the heap kept.
        let mut alive = vec![p.placed.unwrap().2];
        for _ in 0..14 {
            alive.push(slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true).placed.unwrap().2);
        }
        // 64 KiB left.
        alive.push(
            slabs
                .place(
                    LARGEST - 2 * ALIGN,
                    CopyKind::Uploaded,
                    || unreachable!(),
                    true,
                )
                .placed
                .unwrap()
                .2,
        );
        let miss = slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true);
        assert!(miss.placed.is_none());
        let small = slabs.place(ALIGN, CopyKind::Uploaded, || unreachable!(), true);
        assert_eq!(small.placed.as_ref().map(|p| p.0), Some(7));
    }

    /// The early ask is made once per heap placed in, three quarters on, and again for the next.
    #[test]
    fn ahead_the_early_ask_is_once_per_heap() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        install(&mut slabs, 1);
        let mut asks = 0;
        let mut alive = Vec::new();
        for _ in 0..16 {
            let p = slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true);
            asks += (p.ask == Ask::Plain) as u32;
            alive.push(p.placed.unwrap().2);
        }
        assert_eq!(asks, 1);
        // The next heap: its first copy displaces heap 1 (handed back) and the ask is armed again.
        install(&mut slabs, 2);
        let p = slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true);
        assert_eq!(p.gone, Some(1));
        assert!(!slabs.early_asked);
    }

    /// A worker sampled prewarm before the owned miss was placed inline. Its
    /// completion is discarded, while a future early ask remains available.
    #[test]
    fn inline_fallback_satisfies_inflight_worker_without_losing_future_ask() {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            ..Slabs::EMPTY
        };
        let sampled = slabs.wanted().unwrap();
        assert_eq!(sampled, Reason::Prewarm);
        let first = slabs.place(LARGEST, CopyKind::Owned, || Some(1), true);
        let mut alive = vec![first.placed.unwrap().2];
        assert!(install_if_wanted(&mut slabs, 99, sampled).is_some());
        assert!(slabs.next.is_none());
        // Fill to the early-ask threshold; the future request still fires.
        for _ in 1..12 {
            let p = slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true);
            alive.push(p.placed.unwrap().2);
        }
        let ask = slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true);
        assert_eq!(ask.ask, Ask::Plain);
    }

    #[test]
    fn an_unbudgeted_worker_heap_cannot_answer_a_later_buffer_object_ask() {
        let mut slabs = Slabs::<u32> {
            counts: counts(),
            ..Slabs::EMPTY
        };
        assert_eq!(
            slabs.place(ALIGN, CopyKind::Owned, || None, true).ask,
            Ask::Now
        );
        let inflight = slabs.wanted().unwrap();
        assert_eq!(inflight, Reason::OwnedMiss);
        // The next owned copy gets a slab inline and consumes the original ask.
        assert!(
            slabs
                .place(LARGEST, CopyKind::Owned, || Some(1), true)
                .placed
                .is_some()
        );
        for _ in 1..16 {
            assert!(
                slabs
                    .place(LARGEST, CopyKind::Uploaded, || unreachable!(), true)
                    .placed
                    .is_some()
            );
        }
        assert_eq!(
            slabs
                .place(ALIGN, CopyKind::Uploaded, || unreachable!(), true)
                .ask,
            Ask::Plain
        );
        assert_eq!(install_if_wanted(&mut slabs, 2, inflight), Some(2));
        assert_eq!(slabs.wanted(), Some(Reason::UploadedMiss));
        assert!(install_if_wanted(&mut slabs, 3, Reason::UploadedMiss).is_none());
        assert_eq!(slabs.next.as_ref().map(|p| p.0), Some(3));
    }

    /// A miss after a refused or failed refill asks again: no latch stops it.
    #[test]
    fn ahead_a_miss_asks_again_after_a_refusal() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        assert_eq!(slabs.place(1, CopyKind::Uploaded, || unreachable!(), true).ask, Ask::Plain);
        // (The worker was refused: nothing installed.)
        assert_eq!(slabs.place(1, CopyKind::Uploaded, || unreachable!(), true).ask, Ask::Plain);
        // Past the bound of the heaps kept, nothing is asked.
        c.kept.store(4 * HEAP + SLACK, Relaxed);
        assert_eq!(slabs.place(1, CopyKind::Uploaded, || unreachable!(), true).ask, Ask::No);
        c.kept.store(0, Relaxed);
    }

    /// Which reason a heap is made for, if one is.
    #[test]
    fn the_reason_of_a_heap() {
        let mut slabs = Slabs::<u32> { counts: counts(), ..Slabs::EMPTY };
        assert_eq!(slabs.wanted(), Some(Reason::Prewarm));
        slabs.missed_uploaded = true;
        assert_eq!(slabs.wanted(), Some(Reason::UploadedMiss));
        slabs.missed_owned = true;
        assert_eq!(slabs.wanted(), Some(Reason::OwnedMiss));
        (slabs.missed_owned, slabs.missed_uploaded) = (false, false);
        // One ahead: none.
        install(&mut slabs, 1);
        assert_eq!(slabs.wanted(), None);
        // Taken up: an ask queued meanwhile finds the heap barely used, and makes none.
        let mut alive = vec![slabs.place(ALIGN, CopyKind::Owned, || unreachable!(), true).placed.unwrap().2];
        assert_eq!(slabs.wanted(), None);
        // Three quarters on: early.
        while slabs.now.as_ref().is_some_and(|n| n.next * 4 <= HEAP * 3) {
            alive.push(slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), true).placed.unwrap().2);
        }
        assert_eq!(slabs.wanted(), Some(Reason::Early));
    }

    /// A miss past the bound of the heaps kept notes nothing: a later miss of the other kind gets
    /// its own reason (and gate), not the first one's.
    #[test]
    fn a_miss_past_the_bound_leaves_no_stale_reason() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        c.kept.store(4 * HEAP + SLACK, Relaxed);
        let owned = slabs.place(1, CopyKind::Owned, || unreachable!(), true);
        assert_eq!(owned.ask, Ask::No);
        assert!(!slabs.missed_owned);
        c.kept.store(0, Relaxed);
        let uploaded = slabs.place(1, CopyKind::Uploaded, || unreachable!(), true);
        assert_eq!(uploaded.ask, Ask::Plain);
        assert_eq!(slabs.wanted(), Some(Reason::UploadedMiss));
        // And the worker, finding the bound reached, clears the misses noted.
        slabs.missed_owned = true;
        c.kept.store(4 * HEAP + SLACK, Relaxed);
        assert_eq!(slabs.wanted(), None);
        assert!(!slabs.missed_owned && !slabs.missed_uploaded);
        c.kept.store(0, Relaxed);
    }

    /// The heap let go for a new one comes back to the caller (to be
    /// dropped after the lock), also when no new heap may be made; its
    /// share of the heaps kept goes at once.
    #[test]
    fn the_heap_let_go_is_handed_back() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        let first = slabs.place(LARGEST, CopyKind::Owned, || Some(1), false);
        assert!(first.gone.is_none());
        let (_, _, keep) = first.placed.unwrap();
        // Fill heap 1, then one more: heap 2 is made and heap 1 handed back.
        let mut alive = vec![keep];
        while slabs.now.as_ref().is_some_and(|n| fit(n.next, LARGEST).is_some()) {
            alive.push(slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), false).placed.unwrap().2);
        }
        let second = slabs.place(LARGEST, CopyKind::Owned, || Some(2), false);
        assert_eq!(second.gone, Some(1));
        assert_eq!(second.placed.as_ref().map(|p| (p.0, p.1)), Some((2, 0)));
        drop(alive);
        drop(second);
        // No new heap may be made (nothing alive, the bound reached): the
        // heap let go still comes back.
        c.kept.store(4 * HEAP + SLACK, Relaxed);
        while slabs.now.as_ref().is_some_and(|n| fit(n.next, LARGEST).is_some()) {
            drop(slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), false));
        }
        let refused = slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), false);
        assert!(refused.placed.is_none());
        assert_eq!(refused.gone, Some(2));
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. Returns the copies placed, those left to commit,
    /// and the bytes of copies alive and of heaps kept at the end. With
    /// `ahead`, owned misses use the inline fallback; remaining asks are
    /// answered at once where `wanted` says so.
    fn churn(life: impl Fn(u32) -> Option<u32>, ahead: bool) -> (u32, u32, u64, u64) {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            let p = slabs.place(ALIGN, CopyKind::Owned, || Some(n), ahead);
            if p.ask != Ask::No && slabs.wanted().is_some() {
                install(&mut slabs, n);
            }
            match p.placed {
                Some((_, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300), false);
        assert_eq!((placed, committed), (200_000, 0));
        // The copies of about two heaps alive at the end.
        assert!(kept <= 3 * HEAP, "kept {kept}");
        // Ahead: owned misses fall back inline, so all copies are placed.
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300), true);
        assert_eq!((placed, committed), (200_000, 0));
        assert!(kept <= 4 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        for ahead in [false, true] {
            let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000), ahead);
            assert_eq!(placed + committed, 200_000);
        }
    }

    /// One copy in seven kept for good pins every heap: past the bound the
    /// rest are committed on their own, and the heaps kept stay within it.
    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers() {
        for ahead in [false, true] {
            let (placed, committed, _, _) = churn(|n| (n % 7 != 0).then_some(300), ahead);
            assert!(
                placed > 0 && committed > 0,
                "placed {placed} committed {committed} ahead {ahead}"
            );
        }
    }
    /// Hardware (RTX 5090, Wave 9C): placing copies with `LARP_COPIES_PLACED`
    /// (inline heap make, then a worker spare) and a placed retained upload
    /// buffer leave the device healthy. Run explicitly:
    /// `cargo test -p larp-gpu --lib hardware_5090 -- --ignored --nocapture`
    /// with `LARP_COPIES_PLACED=1 LARP_UPLOAD_AHEAD=1 LARP_UPLOAD_SINGLEFLIGHT=1`
    /// set so the worker paths are the ones under test.
    #[test]
    #[ignore = "needs a D3D12 device (run on the RTX 5090 host)"]
    fn hardware_5090_placed_copies_and_retained_upload_keep_device_ok() {
        use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, ID3D12Resource};
        let mut placed_copies: Vec<(Option<ID3D12Resource>, super::Placed)> = Vec::new();
        let Some(host) = crate::host::host() else {
            eprintln!("no host device (expected on a non-GPU machine); nothing checked");
            return;
        };
        let device = &host.device;
        // An owned copy placed in a heap: with the flags above its heap may be
        // made inline (`make_inline`) or taken from a worker spare; either way
        // the copy is a placed resource that holds its heap.
        for _ in 0..4 {
            if let Some((heap, offset, book)) = super::place(ALIGN, super::CopyKind::Owned) {
                let buffer = host.owned_title_buffer(ALIGN, Some((&heap, offset))).filter(|b| crate::poolheap::hold(b, &heap));
                assert!(buffer.is_some(), "owned copy buffer was not placed in its heap");
                placed_copies.push((buffer, book));
            }
        }
        // A retained upload buffer: placed in an upload heap that is already
        // there (`buffer_existing` makes none), the path the worker's spare
        // arenas use.
        let mut upload_buffers = Vec::new();
        for _ in 0..2 {
            if let crate::heaps::Existing::Placed(buffer) = crate::heaps::buffer_existing(device, crate::heaps::Kind::Upload, crate::hostmem::Pool::Upload, HEAP, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE) {
                upload_buffers.push(buffer);
            }
        }
        drop(upload_buffers);
        drop(placed_copies);
        assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
    }
}
