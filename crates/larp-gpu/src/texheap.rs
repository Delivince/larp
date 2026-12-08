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

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(
        device: *mut c_void,
        adapter: *mut c_void,
        perm_block: u64,
        transient_block: u64,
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
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
}

/// Pool block sizes on VRAM-constrained cards (<= 10 GiB): 32 MiB for permanent/RT
/// pools, 16 MiB for transient streamed mip and 4 KiB pools so empty blocks return
/// to the OS at finer granularity.
const SMALL_VRAM_PERM_BLOCK: u64 = 32 << 20;
const SMALL_VRAM_TRANSIENT_BLOCK: u64 = 16 << 20;
/// Pool block size on larger cards (> 10 GiB): preserves the original 64 MiB block
/// size across all four pools (zero extra dedicated heaps or heap-count growth)
/// while retaining 4-pool lifetime segregation.
const LARGE_VRAM_BLOCK: u64 = 64 << 20;
/// Cards at or below this dedicated VRAM / `--card-budget` threshold use the
/// smaller block sizes for finer heap reclamation.
const SMALL_VRAM_THRESHOLD: u64 = 10 << 30;

/// Selects `(perm_block, transient_block)` from the adapter's dedicated VRAM
/// and optional `--card-budget` override (taking the lower when both are known).
pub(crate) fn choose_block_sizes(dedicated_vram: Option<u64>, card_budget: Option<u64>) -> (u64, u64) {
    let effective = match (dedicated_vram, card_budget) {
        (Some(v), Some(b)) => v.min(b),
        (Some(v), None) => v,
        (None, Some(b)) => b,
        (None, None) => return (SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK),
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
    ALLOCATOR.get().and_then(|a| a.as_ref()).map_or(SMALL_VRAM_TRANSIENT_BLOCK, |a| a.transient_block)
}

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR
        .get_or_init(|| {
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<Allocator> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let dedicated = adapter.GetDesc().ok().map(|d| d.DedicatedVideoMemory as u64);
                    let (perm_block, transient_block) = choose_block_sizes(dedicated, crate::cardmem::asked());
                    let mut ptr = std::ptr::null_mut();
                    larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), perm_block, transient_block, &mut ptr)
                        .ok()?;
                    Ok(Allocator { ptr, perm_block, transient_block })
                })()
            };
            match made {
                Ok(allocator) => {
                    tracing::info!(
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
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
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

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.ptr, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.ptr, &mut all, &mut taken);
    }
    Some([count, pooled, all])
}

#[cfg(test)]
mod block_size_tests {
    use super::{LARGE_VRAM_BLOCK, SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK, choose_block_sizes};

    #[test]
    fn selects_smaller_blocks_on_constrained_vram_and_preserves_64m_above_10g() {
        let small = (SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK);
        let large = (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK);
        assert_eq!(choose_block_sizes(Some(8 << 30), None), small);
        assert_eq!(choose_block_sizes(Some(10 << 30), None), small);
        assert_eq!(choose_block_sizes(Some(12 << 30), None), large);
        assert_eq!(choose_block_sizes(Some(24 << 30), None), large);
        // `--card-budget` simulating an 8 GiB card on a 24 GiB GPU uses the smaller blocks.
        assert_eq!(choose_block_sizes(Some(24 << 30), Some(8 << 30)), small);
        // Unknown adapter falls back conservatively to the smaller blocks.
        assert_eq!(choose_block_sizes(None, None), small);
    }
}
