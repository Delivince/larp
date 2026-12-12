//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps sized by
//! [`choose_block_sizes`] in four lifetime-segregated pools of the layer's
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_DATA_ARCHITECTURE, D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(
        device: *mut c_void,
        adapter: *mut c_void,
        perm_block: u64,
        transient_block: u64,
        residency_priority: i32,
        heaps: *mut *mut c_void,
    ) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        transient: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut [u64; 4], bytes: *mut [u64; 4]);
}

/// Pool block sizes on VRAM-constrained discrete cards (<= 10 GiB) or when
/// `--card-budget <= 10 GiB` is explicitly requested: 32 MiB for permanent/RT
/// pools, 16 MiB for transient streamed mip and 4 KiB pools so empty blocks
/// return to the OS at finer granularity.
const SMALL_VRAM_PERM_BLOCK: u64 = 32 << 20;
const SMALL_VRAM_TRANSIENT_BLOCK: u64 = 16 << 20;
/// Pool block size on larger discrete cards (> 10 GiB) and UMA adapters:
/// preserves the original 64 MiB block size across all four pools (zero extra
/// dedicated heaps or heap-count growth) while retaining 4-pool lifetime
/// segregation.
const LARGE_VRAM_BLOCK: u64 = 64 << 20;
/// Discrete cards at or below this dedicated VRAM / `--card-budget` threshold
/// use the smaller block sizes for finer heap reclamation.
const SMALL_VRAM_THRESHOLD: u64 = 10 << 30;

/// Whether D3D12 reports the host adapter as unified-memory architecture (UMA).
fn adapter_is_uma(host: &crate::host::Host) -> bool {
    let mut architecture = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    // SAFETY: CheckFeatureSupport fills the correctly sized architecture
    // structure for node zero on this live device.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_ARCHITECTURE,
            (&raw mut architecture).cast(),
            size_of_val(&architecture) as u32,
        )
    }
    .is_ok()
        && architecture.UMA.0 != 0
}

/// Selects `(perm_block, transient_block)` from the adapter's memory model,
/// dedicated VRAM, and optional `--card-budget` override.
///
/// On UMA adapters, `DXGI_ADAPTER_DESC::DedicatedVideoMemory` is often only a
/// small preallocated reservation (e.g. 128 MiB) rather than total usable GPU
/// memory (#3722). Avoid treating that reservation as total capacity: preserve
/// upstream's 64 MiB blocks on UMA unless `--card-budget` explicitly requests
/// a `<= 10 GiB` tier.
pub(crate) fn choose_block_sizes(dedicated_vram: Option<u64>, card_budget: Option<u64>, uma: bool) -> (u64, u64) {
    let effective = if uma {
        match card_budget {
            Some(b) => b,
            None => return (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK),
        }
    } else {
        let dedicated = dedicated_vram.filter(|&v| v > 0);
        match (dedicated, card_budget) {
            (Some(v), Some(b)) => v.min(b),
            (Some(v), None) => v,
            (None, Some(b)) => b,
            (None, None) => return (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK),
        }
    };
    if effective <= SMALL_VRAM_THRESHOLD {
        (SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK)
    } else {
        (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK)
    }
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator {
    ptr: *mut c_void,
    perm_block: u64,
    transient_block: u64,
}
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Option<Allocator>> = OnceLock::new();

/// The active transient pool block size chosen for the adapter.
pub(crate) fn base_block() -> u64 {
    ALLOCATOR.get().and_then(|a| a.as_ref()).map_or(LARGE_VRAM_BLOCK, |a| a.transient_block)
}

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR
        .get_or_init(|| {
            let uma = adapter_is_uma(host);
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<(Allocator, Option<u64>)> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let dedicated = adapter.GetDesc().ok().map(|d| d.DedicatedVideoMemory as u64);
                    let (perm_block, transient_block) = choose_block_sizes(dedicated, crate::cardmem::asked(), uma);
                    let residency_priority = i32::from(crate::residency::enabled());
                    let mut ptr = std::ptr::null_mut();
                    larp_d3d12ma_create(
                        host.device.as_raw(),
                        adapter.as_raw(),
                        perm_block,
                        transient_block,
                        residency_priority,
                        &mut ptr,
                    )
                    .ok()?;
                    Ok((Allocator { ptr, perm_block, transient_block }, dedicated))
                })()
            };
            match made {
                Ok((allocator, dedicated)) => {
                    tracing::info!(
                        uma,
                        dedicated_mb = dedicated.map_or(0, |v| v >> 20),
                        "placed textures: 4-pool tiered D3D12MA ({} MB permanent/RT, {} MB transient mip & 4 KiB), a \
                         heap made while the card's budget allows",
                        allocator.perm_block >> 20,
                        allocator.transient_block >> 20
                    );
                    Some(allocator)
                }
                Err(e) => {
                    tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
                    None
                }
            }
        })
        .as_ref()
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `transient`: true for streamed mip handles (placed in
/// separate transient heaps so leaving a scene lets blocks empty cleanly).
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    transient: bool,
) -> Option<ID3D12Resource> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let grow = crate::cardmem::may_grow(if transient { allocator.transient_block } else { allocator.perm_block });
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_texture(
            allocator.ptr,
            host.device.as_raw(),
            desc,
            state.0,
            grow.into(),
            i32::from(transient),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => {
            crate::cardmem::add(crate::cardmem::PAST_TARGET, 1);
            crate::ahead::count(crate::ahead::counter::TEX_PAST_TARGET);
        }
        2 => {
            crate::cardmem::add(crate::cardmem::OWN_HEAP, 1);
            crate::ahead::count(crate::ahead::counter::TEX_OWN_HEAP);
        }
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some(unsafe { ID3D12Resource::from_raw(texture) })
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.ptr, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// Same pass as [`bytes`], with the pooled block count and bytes included
/// (skuza-oss/vodka `88d765f`'s `block_usage`): `[blocks, pooled bytes, all
/// heap bytes, taken bytes]`; `None` before the first texture.
pub(crate) fn block_usage() -> Option<[u64; 4]> {
    ALLOCATOR.get()?.as_ref()?;
    let pooled = pool_blocks()?;
    let taken = self::bytes()?;
    Some([pooled.count(), pooled.pools.iter().map(|p| p[1]).sum(), taken[0], taken[1]])
}

/// One worker sample of the four D3D12MA pools and the single-texture heaps.
#[derive(Clone, Copy, Default)]
pub(crate) struct PoolBlocks {
    pub(crate) pools: [[u64; 2]; 4],
    pub(crate) single_texture_bytes: u64,
}

impl PoolBlocks {
    fn new(pools: [[u64; 2]; 4], all_bytes: u64) -> Self {
        let pooled = pools.iter().map(|p| p[1]).sum();
        Self {
            pools,
            // The allocator can change between the pool walk and the budget query.
            single_texture_bytes: all_bytes.saturating_sub(pooled),
        }
    }

    pub(crate) fn count(&self) -> u64 {
        self.pools.iter().map(|p| p[0]).sum()
    }
}

/// Per pool (textures that are no targets, targets, textures on 4 KiB, and
/// transient streamed textures): its heaps and their bytes; `None` before
/// the first texture (the allocator is never made for this). A pass over
/// each pool's heaps under its lock: for a sample off the threads that
/// place textures (`crate::ahead`), not for a frame.
pub(crate) fn pool_blocks() -> Option<PoolBlocks> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut count, mut bytes) = ([0u64; 4], [0u64; 4]);
    // SAFETY: the allocator is live for the run; the out arrays are ours,
    // four each, as the shim writes.
    unsafe { larp_d3d12ma_blocks(allocator.ptr, &mut count, &mut bytes) };
    let pools = std::array::from_fn(|i| [count[i], bytes[i]]);
    Some(PoolBlocks::new(pools, self::bytes()?[0]))
}

#[cfg(test)]
mod tests {
    use super::PoolBlocks;

    #[test]
    fn both_reports_use_the_same_pool_sample() {
        let pools = [[2, 32 << 20], [3, 48 << 20], [1, 16 << 20], [4, 64 << 20]];
        let sample = PoolBlocks::new(pools, 200 << 20);
        assert_eq!(sample.pools, pools);
        assert_eq!(sample.count(), 10);
        assert_eq!(sample.single_texture_bytes, 40 << 20);
        assert_eq!(PoolBlocks::new(pools, 80 << 20).single_texture_bytes, 0);
    }
}

#[cfg(test)]
mod block_size_tests {
    use super::{LARGE_VRAM_BLOCK, SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK, choose_block_sizes};

    #[test]
    fn discrete_selects_smaller_blocks_at_or_below_10g_and_preserves_64m_above_10g() {
        let small = (SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK);
        let large = (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK);
        assert_eq!(choose_block_sizes(Some(8 << 30), None, false), small);
        assert_eq!(choose_block_sizes(Some(10 << 30), None, false), small);
        assert_eq!(choose_block_sizes(Some(12 << 30), None, false), large);
        assert_eq!(choose_block_sizes(Some(24 << 30), None, false), large);
        // `--card-budget` simulating an 8 GiB card on a 24 GiB discrete GPU uses the smaller blocks.
        assert_eq!(choose_block_sizes(Some(24 << 30), Some(8 << 30), false), small);
        // `--card-budget` higher than dedicated VRAM does not raise an 8 GiB discrete card out of the small tier.
        assert_eq!(choose_block_sizes(Some(8 << 30), Some(12 << 30), false), small);
    }

    #[test]
    fn uma_ignores_small_dedicated_reservation_and_preserves_64m_without_override() {
        let small = (SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK);
        let large = (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK);
        // A UMA adapter reporting a small preallocated reservation (e.g. 128 MiB or 512 MiB)
        // must not be forced into the <= 10 GiB discrete block tier (#3722).
        assert_eq!(choose_block_sizes(Some(128 << 20), None, true), large);
        assert_eq!(choose_block_sizes(Some(512 << 20), None, true), large);
        assert_eq!(choose_block_sizes(Some(0), None, true), large);
        assert_eq!(choose_block_sizes(None, None, true), large);
        // Explicit `--card-budget` override still selects the matching tier on UMA.
        assert_eq!(choose_block_sizes(Some(128 << 20), Some(8 << 30), true), small);
        assert_eq!(choose_block_sizes(Some(128 << 20), Some(16 << 30), true), large);
    }

    #[test]
    fn unknown_discrete_adapter_preserves_64m_default_unless_card_budget_set() {
        let small = (SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK);
        let large = (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK);
        assert_eq!(choose_block_sizes(None, None, false), large);
        assert_eq!(choose_block_sizes(Some(0), None, false), large);
        assert_eq!(choose_block_sizes(None, Some(8 << 30), false), small);
        assert_eq!(choose_block_sizes(None, Some(12 << 30), false), large);
    }
}
