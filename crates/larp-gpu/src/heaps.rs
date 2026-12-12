//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), a list's indirect arguments, and buffer objects'
//! uploaded copies, whose every byte of the object goes up before their
//! first use (`crate::shadow`'s `Shadow::uploaded_copy`). Other host copies
//! of title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;
/// Grace period before releasing an extra empty system-memory heap (`Upload`,
/// `ReadBack`, `Shared`). Stops bursty streaming frames from rapidly creating
/// and destroying 128 MiB heaps (and triggering OS page-zeroing stutters),
/// while still returning truly idle heaps on memory-constrained hosts.
/// `Kind::Card` (VRAM) keeps immediate release.
const PC_EMPTY_HOLD: std::time::Duration = std::time::Duration::from_secs(60);

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }
}

struct Heap<H = ID3D12Heap> {
    heap: H,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
    /// When this heap last became completely empty (`free_bytes == HEAP`), if so.
    empty_since: Option<std::time::Instant>,
}

impl<H> Heap<H> {
    fn empty(&self) -> bool {
        self.free_bytes == HEAP
    }
}

struct Pool<H = ID3D12Heap> {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap<H>>>,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
}

impl<H> Default for Pool<H> {
    fn default() -> Self {
        Self { heaps: Vec::new(), refused: false }
    }
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool<ID3D12Heap> {}

static POOLS: Mutex<[Pool; 4]> = Mutex::new([
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
]);

/// Serializes slow-path `CreateHeap(128 MiB)` per heap kind so concurrent
/// callers that miss the fast path wait and re-check the newly installed
/// 128 MiB heap instead of stampeding into duplicate 128 MiB creations.
/// Lock ordering is strictly `MAKE_LOCK` -> `POOLS`; `POOLS` is never held
/// across `CreateHeap` so `put_back` and fast-path `take` stay unblocked.
static MAKE_LOCK: [Mutex<()>; 4] = [Mutex::new(()), Mutex::new(()), Mutex::new(()), Mutex::new(())];

fn try_take_locked<H: Clone>(pool: &mut Pool<H>, len: u64) -> Option<(H, usize, u64)> {
    let fullest = pool
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            let h = h.as_ref()?;
            let (&at, &n) = h.free.iter().find(|&(_, &n)| n >= len)?;
            Some((h.free_bytes, i, at, n))
        })
        .min_by_key(|&(free, ..)| free);
    let (_, i, at, n) = fullest?;
    let h = pool.heaps[i].as_mut()?;
    h.free.remove(&at);
    if n > len {
        h.free.insert(at + len, n - len);
    }
    h.free_bytes -= len;
    h.empty_since = None;
    Some((h.heap.clone(), i, at))
}

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; 4]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A heap of `kind` made: the driver call, counted and noted; `None` where the host refuses. With
/// `latch`, the kind is committed from then on ([`refuse`]); a heap made ahead does not latch: its
/// failure stops nothing but itself.
fn create(device: &ID3D12Device, kind: Kind, latch: bool) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.ok().and(heap) else {
        refuse(&mut pools()[kind as usize], kind, latch);
        return None;
    };
    crate::made::at("heap of placed buffers", HEAP);
    crate::hostmem::heap_of_pieces(kind.place(), HEAP);
    crate::residency::set_heap(
        device,
        &heap,
        if kind == Kind::Card { crate::residency::Priority::Critical } else { crate::residency::Priority::Low },
    );
    crate::host::name(&heap, || "a heap of placed buffers".into());
    Some(heap)
}

/// A heap of `kind` the host refused to make: with `latch`, the kind is committed from then on
/// (said once); without, said once and nothing else.
fn refuse(pool: &mut Pool, kind: Kind, latch: bool) {
    if latch {
        if !pool.refused {
            pool.refused = true;
            tracing::warn!(kind = kind as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
        }
    } else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(kind = kind as usize, "a heap made ahead could not be made: the next is made when needed (said once)")
        });
    }
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room, if `may_make` (else `None`).
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Two takes short of room at once make a heap each; one
/// that empties goes by the rule for empty heaps, as any other.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64, may_make: bool) -> Option<(ID3D12Heap, usize, u64)> {
    {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if let Some(hit) = try_take_locked(pool, len) {
            let found = (hit.0, hit.1, hit.2);
            reserve_ahead(kind, pool);
            return Some(found);
        }
        if pool.refused {
            return None;
        }
    }
    if !may_make {
        return None;
    }
    let _making = MAKE_LOCK[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
    {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if let Some(hit) = try_take_locked(pool, len) {
            let found = (hit.0, hit.1, hit.2);
            reserve_ahead(kind, pool);
            return Some(found);
        }
        if pool.refused {
            return None;
        }
    }
    // Held by `MAKE_LOCK` (above), so concurrent misses re-check before making (the #3571
    // serialization, kept); `create` never holds `POOLS` across the driver call.
    let heap = create(device, kind, true)?;
    if kind == Kind::Upload {
        crate::ahead::count(crate::ahead::counter::UPLOAD_HEAP_INLINE);
    }
    let mut free = BTreeMap::new();
    if HEAP > len {
        free.insert(len, HEAP - len);
    }
    let made = Heap { heap: heap.clone(), free, free_bytes: HEAP - len, empty_since: None };
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    reserve_ahead(kind, pool);
    Some((heap, number, 0))
}

/// Puts a made, empty heap of upload memory in the pool, in the first free number.
fn put_in(pool: &mut Pool, made: Heap) {
    match pool.heaps.iter().position(Option::is_none) {
        Some(i) => pool.heaps[i] = Some(made),
        None => pool.heaps.push(Some(made)),
    }
}

/// At most this many heaps of upload memory (2 GiB of the PC's memory) are made ahead.
const AHEAD_MOST: usize = 16;

/// Number of `MOST`-sized (16 MiB) free arena slots kept ahead in upload heaps
/// so a fast streaming burst never drains the last slot while `CreateHeap`
/// (~90–183 ms) is still running on the background worker.
const AHEAD_SLOTS: u64 = 2;

/// Count of `MOST`-sized free pieces across `free_sizes`, saturated at `AHEAD_SLOTS`.
fn has_ahead_slots(free_sizes: impl IntoIterator<Item = u64>) -> bool {
    let mut slots = 0u64;
    for n in free_sizes {
        slots += n / MOST;
        if slots >= AHEAD_SLOTS {
            return true;
        }
    }
    false
}

/// Whether `pool` has at least [`AHEAD_SLOTS`] free pieces of `MOST` bytes
/// (upload arenas) across its heaps.
fn has_room(pool: &Pool) -> bool {
    has_ahead_slots(pool.heaps.iter().flatten().flat_map(|h| h.free.values().copied()))
}

/// `LARP_UPLOAD_AHEAD`: where no heap of upload memory has a piece of `MOST` bytes free, the
/// thread of memory made ahead is asked for one ([`make_upload_ahead`]), so that the next buffer
/// finds it (`take` would make it, 16 to 74 ms, in the title's or a storage thread). The caller
/// holds `POOLS`; asking takes no lock.
fn reserve_ahead(kind: Kind, pool: &Pool) {
    if kind != Kind::Upload || !crate::perf_flags::upload_ahead() || pool.refused || has_room(pool) {
        return;
    }
    if pool.heaps.iter().flatten().count() < AHEAD_MOST {
        crate::ahead::want(crate::ahead::Job::UploadHeap);
    }
}

/// The upload heap job ([`reserve_ahead`]): what it finds, under the lock.
enum UploadNeed {
    /// A heap has an arena's room already (one was given back meanwhile).
    Room,
    /// At [`AHEAD_MOST`], or the kind refused: none is made ahead.
    None,
    /// One is to be made.
    Make,
}

/// `crate::ahead`'s job: a heap of upload memory made ahead and installed empty, if still needed.
/// Room wakes a waiting arena. A RAM refusal lets it go so the next cut can ask again.
/// A failed driver allocation backs off without latching the kind.
pub(crate) fn make_upload_ahead() -> crate::ahead::Step {
    use crate::ahead::Step;
    let need = {
        let pools = pools();
        let pool = &pools[Kind::Upload as usize];
        if has_room(pool) {
            UploadNeed::Room
        } else if pool.refused || pool.heaps.iter().flatten().count() >= AHEAD_MOST {
            UploadNeed::None
        } else {
            UploadNeed::Make
        }
    };
    match need {
        UploadNeed::Room => {
            crate::texevents::upload_room();
            return Step::Done;
        }
        UploadNeed::None => {
            crate::texevents::upload_room_dropped();
            return Step::Done;
        }
        UploadNeed::Make => {}
    }
    let heap = match make_speculative_upload(crate::ahead::refresh_ram, || {
        crate::host::host().and_then(|host| create(&host.device, Kind::Upload, false))
    }) {
        Ok(heap) => heap,
        Err(step) => {
            crate::texevents::upload_room_dropped();
            return step;
        }
    };
    let surplus = {
        let mut pools = pools();
        let pool = &mut pools[Kind::Upload as usize];
        let room = has_room(pool);
        if room || pool.refused || pool.heaps.iter().flatten().count() >= AHEAD_MOST {
            // A take can return room or reach the cap while the driver is allocating.
            Some((heap, room))
        } else {
            put_in(pool, Heap { heap, free: BTreeMap::from([(0, HEAP)]), free_bytes: HEAP, empty_since: None });
            None
        }
    };
    match surplus {
        // After the lock: `create` counted it, so its release is counted as any other.
        Some((heap, room)) => {
            release(heap, Kind::Upload as usize);
            crate::ahead::count(crate::ahead::counter::UPLOAD_RELEASED_AHEAD);
            if room {
                crate::texevents::upload_room();
            } else {
                crate::texevents::upload_room_dropped();
            }
        }
        None => {
            crate::ahead::count(crate::ahead::counter::UPLOAD_HEAP_AHEAD);
            crate::texevents::upload_room();
        }
    }
    Step::Done
}

/// The worker checks the cost of this heap immediately before creating it.
fn make_speculative_upload<H>(
    fresh_ram: impl FnOnce(u64) -> bool,
    create: impl FnOnce() -> Option<H>,
) -> Result<H, crate::ahead::Step> {
    use crate::ahead::Step;
    if !fresh_ram(HEAP) {
        return Err(Step::Done);
    }
    create().ok_or(Step::Failed)
}

/// Upload heaps kept, empty, with `LARP_UPLOAD_AHEAD`: the uploads that wait for a submission
/// (`texevents`' `BOUND`, 256 MiB) fill two; the arenas in use, waiting and retiring, and the
/// upload buffers of their own one more; the other users of upload memory and slack three. That is
/// 768 MiB of the PC's memory at most.
const UPLOAD_KEEP: usize = 6;

/// Whether an emptied heap of `kind` stays, with `heaps` heaps of the kind (it included), with
/// `ahead` (`LARP_UPLOAD_AHEAD` and its thread) and the host's RAM above its floor.
fn keeps_empty(kind: usize, ahead: bool, heaps: usize, ram_ok: bool) -> bool {
    kind == Kind::Upload as usize && ahead && ram_ok && heaps <= UPLOAD_KEEP
}

/// A heap of ours let go (out of `POOLS`, every piece free): dropped here, then counted.
fn release(heap: ID3D12Heap, kind: usize) {
    drop(heap);
    let place = if kind == Kind::Card as usize { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
    crate::hostmem::heap_of_pieces_gone(place, HEAP);
    COUNT[3].fetch_add(1, Ordering::Relaxed);
    if kind == Kind::Upload as usize {
        crate::ahead::count(crate::ahead::counter::UPLOAD_RELEASED);
    }
}

/// Upload heaps handed to the thread of memory made ahead for their release, and those it is
/// releasing now. A leaf lock.
struct Handed {
    queue: Vec<ID3D12Heap>,
    releasing: usize,
}

static HANDED: Mutex<Handed> = Mutex::new(Handed { queue: Vec::new(), releasing: 0 });

/// At most this many upload heaps wait for their release or are being released (512 MiB).
const HANDED_MOST: usize = 4;

fn handed() -> std::sync::MutexGuard<'static, Handed> {
    HANDED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether one more heap may be handed over.
fn has_slot(h: &Handed) -> bool {
    h.queue.len() + h.releasing < HANDED_MOST
}

/// An emptied upload heap, out of `POOLS` (the caller let the lock go): to the thread of memory
/// made ahead if it runs and has a slot, released here otherwise (as before).
fn hand_or_release(heap: ID3D12Heap) {
    let left = if crate::perf_flags::upload_ahead() && crate::ahead::running() {
        let mut h = handed();
        if has_slot(&h) {
            h.queue.push(heap);
            None
        } else {
            Some(heap)
        }
    } else {
        Some(heap)
    };
    match left {
        None => {
            crate::ahead::want(crate::ahead::Job::Release);
        }
        Some(heap) => release(heap, Kind::Upload as usize),
    }
}

/// Gives a heap's slot back when its release is over (an unwind included).
struct Slot;

impl Drop for Slot {
    fn drop(&mut self) {
        handed().releasing -= 1;
    }
}

/// `crate::ahead`'s job: one upload heap handed over is released; more to do while others wait.
pub(crate) fn release_one() -> crate::ahead::Step {
    let heap = {
        let mut h = handed();
        let Some(heap) = h.queue.pop() else { return crate::ahead::Step::Done };
        h.releasing += 1;
        heap
    };
    let _slot = Slot;
    release(heap, Kind::Upload as usize);
    crate::ahead::count(crate::ahead::counter::UPLOAD_RELEASED_AHEAD);
    if handed().queue.is_empty() { crate::ahead::Step::Done } else { crate::ahead::Step::More }
}

/// The bytes of upload heaps waiting for their release or being released.
pub(crate) fn handed_bytes() -> u64 {
    let h = handed();
    (h.queue.len() + h.releasing) as u64 * HEAP
}

/// Worker only. Recheck pressure until the pool has at most its usual spare.
pub(crate) fn trim_upload() -> crate::ahead::Step {
    let ram_ok = crate::ahead::refresh_ram(0);
    let (next, released) = {
        let mut pools = pools();
        trim_empty(&mut pools[Kind::Upload as usize].heaps, ram_ok, Heap::empty)
    };
    for h in released {
        release(h.heap, Kind::Upload as usize);
        crate::ahead::count(crate::ahead::counter::UPLOAD_TRIMMED);
        crate::ahead::count(crate::ahead::counter::UPLOAD_RELEASED_AHEAD);
    }
    next
}

fn trim_empty<H>(
    heaps: &mut [Option<H>],
    ram_ok: bool,
    empty: impl Fn(&H) -> bool,
) -> (crate::ahead::Step, Vec<H>) {
    use crate::ahead::Step;
    let mut excess = heaps
        .iter_mut()
        .filter(|h| h.as_ref().is_some_and(&empty))
        .skip(1);
    if ram_ok {
        let next = if excess.next().is_some() {
            Step::RecheckPressure
        } else {
            Step::Done
        };
        (next, Vec::new())
    } else {
        (Step::Done, excess.filter_map(Option::take).collect())
    }
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// Indices of extra empty system-memory heaps whose idle hold has expired,
/// releasing the oldest first while always preserving at least one empty spare.
fn expired_extra_empty(
    empty_since: impl IntoIterator<Item = (usize, Option<std::time::Instant>)>,
    now: std::time::Instant,
    hold: std::time::Duration,
) -> Vec<usize> {
    let mut empty: Vec<(usize, std::time::Instant)> = empty_since
        .into_iter()
        .filter_map(|(i, t)| t.map(|since| (i, since)))
        .collect();
    if empty.len() <= 1 {
        return Vec::new();
    }
    empty.sort_by_key(|&(_, since)| since);
    let max_release = empty.len() - 1;
    empty
        .into_iter()
        .take(max_release)
        .filter(|&(_, since)| now.saturating_duration_since(since) >= hold)
        .map(|(i, _)| i)
        .collect()
}

fn take_expired_extra_empty<H>(
    pool: &mut Pool<H>,
    now: std::time::Instant,
    hold: std::time::Duration,
) -> Vec<Heap<H>> {
    let empty_count = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(Heap::empty)).count();
    if empty_count <= 1 {
        return Vec::new();
    }
    let to_drop = expired_extra_empty(
        pool.heaps.iter().enumerate().map(|(i, slot)| {
            (i, slot.as_ref().filter(|h| h.empty()).and_then(|h| h.empty_since))
        }),
        now,
        hold,
    );
    let mut out = Vec::with_capacity(to_drop.len());
    for idx in to_drop {
        if let Some(h) = pool.heaps[idx].take() {
            out.push(h);
        }
    }
    out
}

fn put_back_locked<H>(
    pool: &mut Pool<H>,
    is_card: bool,
    heap: usize,
    mut at: u64,
    mut len: u64,
    now: impl FnOnce() -> std::time::Instant,
) -> Vec<Heap<H>> {
    let Some(Some(h)) = pool.heaps.get_mut(heap) else { return Vec::new() };
    h.free_bytes += len;
    if let Some((&before, &n)) = h.free.range(..at).next_back()
        && before + n == at
    {
        h.free.remove(&before);
        at = before;
        len += n;
    }
    if let Some(&n) = h.free.get(&(at + len)) {
        h.free.remove(&(at + len));
        len += n;
    }
    h.free.insert(at, len);
    let became_empty = h.empty();
    let mut now_fn = Some(now);
    let mut cached_now = None;
    let mut now = || *cached_now.get_or_insert_with(|| (now_fn.take().expect("evaluated at most once"))());
    if became_empty {
        h.empty_since.get_or_insert_with(&mut now);
    }
    if is_card {
        let mut out = Vec::new();
        if became_empty
            && pool.heaps.iter().enumerate().any(|(i, h)| i != heap && h.as_ref().is_some_and(Heap::empty))
            && let Some(h) = pool.heaps[heap].take()
        {
            out.push(h);
        }
        out
    } else if !is_card && became_empty && crate::perf_flags::upload_ahead() && crate::ahead::running() {
        // `LARP_UPLOAD_AHEAD`: an upload heap stays while the kind has few (the count, on this
        // rare branch only; the RAM state as last sampled, no system call under the lock). The
        // worker rechecks pressure (`Job::TrimUpload`) so a fall below the floor still trims.
        let heaps = pool.heaps.iter().flatten().count();
        if keeps_empty(Kind::Upload as usize, true, heaps, crate::ahead::ram_ok()) {
            crate::ahead::count(crate::ahead::counter::UPLOAD_KEPT);
            // Coalesces with any pending recheck, preserving its deadline.
            crate::ahead::want(crate::ahead::Job::TrimUpload);
            Vec::new()
        } else {
            let empty_count = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(Heap::empty)).count();
            if empty_count > 1 {
                take_expired_extra_empty(pool, now(), PC_EMPTY_HOLD)
            } else {
                Vec::new()
            }
        }
    } else {
        let empty_count = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(Heap::empty)).count();
        if empty_count > 1 {
            take_expired_extra_empty(pool, now(), PC_EMPTY_HOLD)
        } else {
            Vec::new()
        }
    }
}

/// Releases any extra empty system-memory heaps whose [`PC_EMPTY_HOLD`] grace
/// period has expired, called periodically from `host::sweep` so idle systems
/// reclaim extra 128 MiB heaps even when no further buffers are returned.
/// Skips immediately if `POOLS` is contended.
pub(crate) fn trim_idle() {
    let released = {
        let Ok(mut pools) = POOLS.try_lock() else { return };
        let has_extra = pools[1..]
            .iter()
            .any(|p| p.heaps.iter().filter(|h| h.as_ref().is_some_and(Heap::empty)).count() > 1);
        if !has_extra {
            return;
        }
        let now = std::time::Instant::now();
        let mut out = Vec::new();
        for pool in &mut pools[1..] {
            out.extend(take_expired_extra_empty(pool, now, PC_EMPTY_HOLD));
        }
        out
    };
    for h in released {
        crate::hostmem::heap_of_pieces_gone(crate::hostmem::Place::Pc, HEAP);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// A piece free again: joined with the free pieces beside it. A `Kind::Card`
/// heap it leaves empty is released immediately unless it is its kind's spare;
/// an extra empty system-memory heap is released once it has remained empty for
/// [`PC_EMPTY_HOLD`] (by `put_back` or periodic [`trim_idle`]).
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    let is_card = kind == Kind::Card as usize;
    let released = {
        let mut pools = pools();
        put_back_locked(&mut pools[kind], is_card, heap, at, len, std::time::Instant::now)
    };
    // Released outside the lock (the host's release of the heap waits in the driver): an upload
    // heap by the thread of memory made ahead where it runs; the rest as before (counted, then
    // dropped, exactly as `release` does).
    for h in released {
        if kind == Kind::Upload as usize {
            hand_or_release(h.heap);
        } else {
            release(h.heap, kind);
        }
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    match place(device, kind, pool, size, state, flags, true) {
        Existing::Placed(buffer) => Some(buffer),
        Existing::NoRoom | Existing::Failed => None,
    }
}

/// What [`buffer_existing`] found.
pub(crate) enum Existing<T> {
    /// Placed in a heap there was.
    Placed(T),
    /// No heap had the piece (or it is too large for one); none is made.
    NoRoom,
    /// The host refused the placement (its piece is given back).
    Failed,
}

/// [`buffer`], in the heaps there are only: no heap is made for it, and the caller commits
/// nothing (memory made ahead, `crate::texevents`).
#[track_caller]
pub(crate) fn buffer_existing(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Existing<ID3D12Resource> {
    place(device, kind, pool, size, state, flags, false)
}

#[track_caller]
fn place(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    may_make: bool,
) -> Existing<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST {
        return Existing::NoRoom;
    }
    let Some((heap, number, at)) = take(device, kind, len, may_make) else { return Existing::NoRoom };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return Existing::Failed;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Existing::Placed(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len, true)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// A buffer object's uploaded copy (`crate::shadow`'s
    /// `Shadow::uploaded_copy`) as it asks for it: a card-heap piece in the
    /// copies' pool with unordered access, of the asked width, given back
    /// when the host destroys it and then taken by the next one; a copy past
    /// the largest piece is left to the caller, which commits it. Skipped
    /// without a D3D12 device.
    #[test]
    fn uploaded_copies_are_card_heap_pieces_up_to_the_largest() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, D3D12CreateDevice,
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device: skipped");
            return;
        }
        let device = device.expect("a device");
        let copy = |size| {
            buffer(
                &device,
                Kind::Card,
                crate::hostmem::Pool::Copies,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        };
        for size in [STEP, 3 * STEP, MOST] {
            let placed = copy(size).expect("placed in a card heap");
            // SAFETY: a live buffer.
            let desc = unsafe { placed.GetDesc() };
            assert_eq!(desc.Width, size);
            assert!(desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
            // SAFETY: as above.
            let at = unsafe { placed.GetGPUVirtualAddress() };
            drop(placed);
            let again = copy(size).expect("placed again");
            // SAFETY: as above.
            assert_eq!(unsafe { again.GetGPUVirtualAddress() }, at, "the piece given back is taken again");
        }
        assert!(copy(MOST + STEP).is_none(), "past the largest piece: committed by the caller");
    }

    #[test]
    fn expired_extra_empty_keeps_spare_and_honors_hold() {
        let hold = Duration::from_secs(60);
        let base = Instant::now();
        let now = base + Duration::from_secs(90);

        // Single empty heap is always kept as the spare even if expired.
        assert!(expired_extra_empty([(0, None), (1, Some(base))], now, hold).is_empty());

        // Two empty heaps, neither expired yet -> keep both during bursts.
        let fresh_a = now - Duration::from_secs(15);
        let fresh_b = now - Duration::from_secs(1);
        assert!(expired_extra_empty([(0, Some(fresh_a)), (1, Some(fresh_b))], now, hold).is_empty());

        // Two empty heaps, oldest expired -> drop oldest, keep newest as spare.
        let expired_a = now - Duration::from_secs(61);
        assert_eq!(expired_extra_empty([(0, Some(fresh_b)), (2, Some(expired_a))], now, hold), vec![2]);

        // Three empty heaps, all expired -> drop the two oldest, preserve the newest spare.
        let t0 = now - Duration::from_secs(90);
        let t1 = now - Duration::from_secs(75);
        let t2 = now - Duration::from_secs(60);
        assert_eq!(expired_extra_empty([(0, Some(t1)), (1, Some(t2)), (2, Some(t0))], now, hold), vec![2, 0]);
    }

    #[test]
    fn idle_trim_reclaims_extra_empty_heaps_without_further_put_back() {
        let base = Instant::now();
        let piece = 16 << 20;
        let make_heap = |id: u32| {
            let mut free = BTreeMap::new();
            free.insert(piece, HEAP - piece);
            Heap { heap: id, free, free_bytes: HEAP - piece, empty_since: None }
        };
        let mut pool: Pool<u32> = Pool::default();
        pool.heaps.push(Some(make_heap(1)));
        pool.heaps.push(Some(make_heap(2)));

        // Return the last piece of both heaps at t=0 and t=1: both become empty
        // and stay retained during the 60s burst grace period.
        assert!(put_back_locked(&mut pool, false, 0, 0, piece, || base).is_empty());
        assert!(put_back_locked(&mut pool, false, 1, 0, piece, || base + Duration::from_secs(1)).is_empty());
        assert_eq!(pool.heaps.iter().flatten().count(), 2);

        // Before 60s, idle trim retains both heaps.
        assert!(take_expired_extra_empty(&mut pool, base + Duration::from_secs(59), PC_EMPTY_HOLD).is_empty());
        assert_eq!(pool.heaps.iter().flatten().count(), 2);

        // At 60s with NO further put_back(), periodic trim reclaims the oldest
        // empty heap (id=1) while keeping the newest empty heap (id=2) as spare.
        let dropped = take_expired_extra_empty(&mut pool, base + Duration::from_secs(60), PC_EMPTY_HOLD);
        assert_eq!(dropped.len(), 1);
        assert_eq!(dropped[0].heap, 1);
        assert!(pool.heaps[0].is_none());
        assert!(pool.heaps[1].as_ref().is_some_and(|h| h.heap == 2 && h.empty()));

        // Reusing a retained empty heap clears its empty_since timestamp so a
        // later idle trim cannot drop it while in use.
        let (id, slot, at) = try_take_locked(&mut pool, piece).expect("reuse spare");
        assert_eq!((id, slot, at), (2, 1, 0));
        assert!(pool.heaps[1].as_ref().unwrap().empty_since.is_none());
        assert!(take_expired_extra_empty(&mut pool, base + Duration::from_secs(120), PC_EMPTY_HOLD).is_empty());

        // Kind::Card keeps immediate release of extra empty heaps on put_back.
        let mut card_pool: Pool<u32> = Pool::default();
        card_pool.heaps.push(Some(make_heap(10)));
        card_pool.heaps.push(Some(make_heap(11)));
        assert!(put_back_locked(&mut card_pool, true, 0, 0, piece, || base).is_empty());
        let card_dropped = put_back_locked(&mut card_pool, true, 1, 0, piece, || base);
        assert_eq!(card_dropped.len(), 1);
        assert_eq!(card_dropped[0].heap, 11);
    }

    /// Upload heaps only, with the switch and its thread, above the RAM floor, up to the cap.
    #[test]
    fn empty_upload_heaps_are_kept_up_to_the_cap() {
        let up = Kind::Upload as usize;
        assert!(keeps_empty(up, true, UPLOAD_KEEP, true));
        assert!(!keeps_empty(up, true, UPLOAD_KEEP + 1, true));
        assert!(!keeps_empty(up, false, 1, true));
        assert!(!keeps_empty(up, true, 1, false));
        for kind in [Kind::Card, Kind::ReadBack, Kind::Shared] {
            assert!(!keeps_empty(kind as usize, true, 1, true));
        }
    }

    /// A heap made ahead that fails does not stop placed buffers of its kind; a take's does.
    #[test]
    fn only_a_latching_refusal_commits_the_kind() {
        let mut pool = Pool::default();
        refuse(&mut pool, Kind::Upload, false);
        assert!(!pool.refused);
        refuse(&mut pool, Kind::Upload, true);
        assert!(pool.refused);
    }

    /// The slots count the heaps being released as well as those waiting.
    #[test]
    fn handed_heaps_are_bounded_with_those_being_released() {
        let mut h = Handed { queue: Vec::new(), releasing: HANDED_MOST - 1 };
        assert!(has_slot(&h));
        h.releasing = HANDED_MOST;
        assert!(!has_slot(&h));
    }

    #[test]
    fn speculative_upload_samples_again_before_each_driver_allocation() {
        use crate::ahead::Step;
        let mut samples = [true, false, true].into_iter();
        let mut allocations = 0;
        let mut run = || {
            make_speculative_upload(
                |cost| {
                    assert_eq!(cost, HEAP);
                    samples.next().unwrap()
                },
                || {
                    allocations += 1;
                    (allocations == 1).then_some(())
                },
            )
        };
        assert_eq!(run(), Ok(()));
        assert_eq!(run(), Err(Step::Done)); // Pressure after an earlier positive sample.
        assert_eq!(run(), Err(Step::Failed)); // Room returned, but the driver refused.
        assert_eq!(allocations, 2);
    }

    #[test]
    fn pressure_trims_retained_heaps_without_a_present() {
        use crate::ahead::Step;
        // An active heap, a hole, and three empty heaps. Only the worker runs
        // between the two RAM samples; there is no allocation, release or present.
        let mut heaps = [Some(1u8), None, Some(0), Some(0), Some(0)];
        let empty = |used: &u8| *used == 0;
        assert_eq!(
            trim_empty(&mut heaps, true, empty),
            (Step::RecheckPressure, vec![])
        );
        assert_eq!(
            trim_empty(&mut heaps, false, empty),
            (Step::Done, vec![0, 0])
        );
        assert_eq!(heaps, [Some(1), None, Some(0), None, None]);
        assert_eq!(trim_empty(&mut heaps, true, empty), (Step::Done, vec![]));
    }

    #[test]
    fn upload_ahead_requires_two_arena_slots_of_headroom() {
        assert!(!has_ahead_slots([]));
        assert!(!has_ahead_slots([MOST - 1]));
        // One 16 MiB slot left triggers early background UploadHeap creation.
        assert!(!has_ahead_slots([MOST]));
        assert!(!has_ahead_slots([MOST, MOST - 1]));
        // Two 16 MiB slots (in one piece or split across heaps) satisfies headroom.
        assert!(has_ahead_slots([MOST * 2]));
        assert!(has_ahead_slots([MOST, MOST]));
    }
}
