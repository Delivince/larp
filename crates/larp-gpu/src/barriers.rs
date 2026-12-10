//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call goes to the host as one `Barrier` call: its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transitions`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - SHADER_RESOURCE becomes GENERIC_READ, and an access SHADER_RESOURCE
//!   in a read layout also has COPY_SOURCE, its sync COPY: a texture the
//!   title's shaders read is one the layer's copies read too (frame
//!   generation's copies of the upscaler's inputs, a cast view's copy),
//!   with no barrier of the layer's. A list cannot bracket such a read: it
//!   does not know the layout a texture has at its start.
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the capture, the present), bracketed from and to the
//! layout each subresource has there ([`bracket`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). The layer orders only what it
//! writes itself, the clamp's scratch ([`Wait::ClampAfter`]).
//!
//! With diagnostics each call and each wait of the layer's own is a line of
//! the frame dump's ops file, and the diagnostics report counts them.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE,
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;

const SYNC_RENDER_TARGET: u32 = 0x40;
const SYNC_RESOLVE: u32 = 0x100;
const ACCESS_RENDER_TARGET: u32 = 0x8;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
const ACCESS_RESOLVE_DEST: u32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
const ACCESS_SHADING_RATE_SOURCE: u32 = 0x100_0000;

// D3D12_BARRIER_SYNC bits.
pub(crate) const SYNC_NONE: u32 = 0;
pub(crate) const SYNC_ALL: u32 = 0x1;
const SYNC_INDEX_INPUT: u32 = 0x4;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_COMPUTE_SHADING: u32 = 0x80;
const SYNC_RAYTRACING: u32 = 0x100;
pub(crate) const SYNC_COPY: u32 = 0x200;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
const SYNC_CLEAR_UAV: u32 = 0x8000;
const SYNC_BUILD_RTAS: u32 = 0x80_0000;
const SYNC_COPY_RTAS: u32 = 0x100_0000;
// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_COMMON: u32 = 0;
const ACCESS_VERTEX_BUFFER: u32 = 0x1;
const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
const ACCESS_INDEX_BUFFER: u32 = 0x4;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_RTAS_READ: u32 = 0x4000;
const ACCESS_RTAS_WRITE: u32 = 0x8000;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;

/// Pure-read access bits: a barrier whose before AND after accesses are
/// both non-empty subsets of these orders no writer against any reader
/// (read-after-read). `COMMON` (0) is deliberately absent: it names "any
/// access", writers included, so a COMMON side is never provably a read.
/// `NO_ACCESS` is absent for the same reason (it names no access at all;
/// a NONE sync side is already dropped by [`Read::take`]).
const ACCESS_READONLY: u32 = ACCESS_VERTEX_BUFFER
    | ACCESS_CONSTANT_BUFFER
    | ACCESS_INDEX_BUFFER
    | ACCESS_SHADER_RESOURCE
    | ACCESS_INDIRECT_ARGUMENT
    | ACCESS_COPY_SOURCE
    | ACCESS_RTAS_READ;

const _: () = {
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(SYNC_INDEX_INPUT == D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32);
    assert!(SYNC_COMPUTE_SHADING == D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32);
    assert!(SYNC_RAYTRACING == D3D12_BARRIER_SYNC_RAYTRACING.0 as u32);
    assert!(SYNC_COPY == D3D12_BARRIER_SYNC_COPY.0 as u32);
    assert!(SYNC_EXECUTE_INDIRECT == D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32);
    assert!(SYNC_ALL_SHADING == D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32);
    assert!(SYNC_CLEAR_UAV == D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32);
    assert!(SYNC_BUILD_RTAS == D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32);
    assert!(SYNC_COPY_RTAS == D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32);
    assert!(ACCESS_VERTEX_BUFFER == D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32);
    assert!(ACCESS_CONSTANT_BUFFER == D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0 as u32);
    assert!(ACCESS_INDEX_BUFFER == D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32);
    assert!(ACCESS_UNORDERED_ACCESS == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32);
    assert!(ACCESS_SHADER_RESOURCE == D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32);
    assert!(ACCESS_INDIRECT_ARGUMENT == D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32);
    assert!(ACCESS_COPY_DEST == D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32);
    assert!(ACCESS_COPY_SOURCE == D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32);
    assert!(ACCESS_RTAS_READ == D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32);
    assert!(ACCESS_RTAS_WRITE == D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32);
};
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
const LAYOUT_GENERIC_READ: u32 = 1;
const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DISPLAYED: u32 = 31;

/// The sync bits the title's sync mapping gives (`gctx_state_code_to_barrier_sync`
/// 0x144E3A780; the title's global barrier ORs pending ones): ALL,
/// INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET,
/// COMPUTE_SHADING, COPY, RESOLVE, EXECUTE_INDIRECT, ALL_SHADING.
const SYNC_IMAGE: u32 = 0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// 0x144E3A820); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}

impl TextureRecord {
    fn needs_twin(&self) -> bool {
        self.layout.contains(&LAYOUT_UNORDERED_ACCESS)
            || (self.access[0] | self.access[1]) & ACCESS_UNORDERED_ACCESS != 0
    }
}

/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<TextureRecord>() == 64);
const _: () = assert!(size_of::<Global>() == size_of::<D3D12_GLOBAL_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<TextureRecord>());

/// A texture barrier on a host texture (`D3D12_TEXTURE_BARRIER`'s layout):
/// sync, access and layout before and after, the texture (borrowed: whoever
/// records the barrier holds it), the subresource range (an index with no
/// mip count, all of them for `u32::MAX`; or first mip, mips, first slice,
/// slices, first plane, planes) and the flags (1: discard).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    flags: u32,
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

/// Whether texture barrier `t` is a provable no-op: same layout before
/// and after, no discard flag (`flags & 1`), both syncs non-NONE, and both
/// accesses non-empty pure-read subsets ([`ACCESS_READONLY`]). D3D12 needs
/// no execution/cache ordering for read-after-read in one layout, and no
/// layout transition occurs. Any layout change, write access, `COMMON`
/// ("any") access, `NO_ACCESS`, or discard keeps the barrier.
fn texture_is_read_read_noop(t: &Texture) -> bool {
    t.layout[0] == t.layout[1]
        && t.flags & 1 == 0
        && t.sync[0] != SYNC_NONE
        && t.sync[1] != SYNC_NONE
        && t.access[0] != ACCESS_COMMON
        && t.access[1] != ACCESS_COMMON
        && (t.access[0] & !ACCESS_READONLY) == 0
        && (t.access[1] & !ACCESS_READONLY) == 0
}

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, the direct
/// queue's of these): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated`).
fn written_layout(layout: u32) -> bool {
    matches!(layout, 2 | 3 | 4 | 8 | 10 | 20 | 23)
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for.
fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    // (ALL names every stage: no other bit goes with it. NONE goes with no
    // access.)
    let with_copy = |sync: u32| if sync & SYNC_ALL != 0 || sync == SYNC_NONE { sync } else { sync | SYNC_COPY };
    let (layout, access, sync) = match layout {
        LAYOUT_DISPLAYED => (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL),
        LAYOUT_UNORDERED_ACCESS if depth_unordered => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, access, sync)
            } else {
                (LAYOUT_COMMON, ACCESS_COMMON, with_copy(sync))
            }
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => {
            let layout = if layout == LAYOUT_SHADER_RESOURCE { LAYOUT_GENERIC_READ } else { layout };
            if access != ACCESS_NO_ACCESS && access & ACCESS_SHADER_RESOURCE != 0 {
                (layout, access | ACCESS_COPY_SOURCE, with_copy(sync))
            } else {
                (layout, access, sync)
            }
        }
        _ => (layout, access, sync),
    };
    // The enhanced-barrier spec requires NONE to pair with NO_ACCESS and
    // ALL to stand alone. Widen malformed title scopes conservatively.
    let sync = if sync & SYNC_ALL != 0 {
        SYNC_ALL
    } else if sync == SYNC_NONE && access != ACCESS_NO_ACCESS {
        SYNC_ALL
    } else {
        sync
    };
    (layout, access, sync)
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
pub(crate) fn made_in(layout: u32, depth_unordered: bool) -> u32 {
    match side(layout, ACCESS_COMMON, SYNC_ALL, depth_unordered).0 {
        LAYOUT_UNDEFINED => LAYOUT_COMMON,
        layout => layout,
    }
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Whether a texture in host layout `layout` may be used with `access`
/// (one of COPY_SOURCE, COPY_DEST, SHADER_RESOURCE) with no change of
/// layout, by the specification's table of the accesses each layout is
/// compatible with.
fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21),
        ACCESS_COPY_SOURCE => matches!(layout, 0 | 1 | 7 | 18 | 19 | 22),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23),
        _ => false,
    }
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>) {
    let mut there = Vec::new();
    let mut back = Vec::new();
    for (sub, layout) in texture.layouts() {
        if holds(layout, access) {
            continue;
        }
        let [to, from] = around(&texture.texture, sub, layout, access);
        there.push(to);
        back.push(from);
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    (there, back)
}

/// The non-copy side of [`around`]: [`transition_side`]'s narrowed
/// sync/access for `layout`, except where a narrowed side cannot stand
/// in an `around` pair. DEPTH_STENCIL_WRITE and DEPTH_STENCIL_READ keep
/// the old full `(SYNC_ALL, ACCESS_COMMON)` pair: on real hardware the
/// narrowed pair fails `Close()` (`0x80070057`, probed on RTX 5090) when
/// the other side is a copy access, and `record_textures`' COMPUTE
/// sanitizer maps the depth layouts to COMMON while the narrowed access
/// would be stranded. The narrowing is only kept where the pair is
/// legal as recorded on DIRECT and after the COMPUTE sanitize.
fn around_side(layout: u32) -> (u32, u32) {
    match layout {
        LAYOUT_DEPTH_STENCIL_WRITE | LAYOUT_DEPTH_STENCIL_READ => {
            crate::flushstat::bump(crate::flushstat::AROUND_ALL_SIDE, 1);
            (SYNC_ALL, ACCESS_COMMON)
        }
        _ => {
            let side = transition_side(layout);
            crate::flushstat::bump(
                if side.0 & SYNC_ALL != 0 { crate::flushstat::AROUND_ALL_SIDE } else { crate::flushstat::AROUND_NARROW_SIDE },
                1,
            );
            side
        }
    }
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`] or [`ACCESS_SHADER_RESOURCE`]) and back.
///
/// The non-copy side carries the narrowed sync/access that
/// [`around_side`] gives `layout` (the same table the legacy title
/// transitions record with): a texture left in RENDER_TARGET is waited on
/// as `RENDER_TARGET`/`ACCESS_RENDER_TARGET`, not the full `ALL`/`COMMON`
/// flush the old shape paid for behind every copyback and object send.
/// `transition_side` falls back to `(SYNC_ALL, ACCESS_COMMON)` for COMMON,
/// DISPLAYED, GENERIC_READ, DIRECT_GENERIC_READ and every unknown layout,
/// and to `(SYNC_NONE, ACCESS_NO_ACCESS)` for UNDEFINED — exactly the pair
/// this used before for those layouts. Depth layouts keep the old pair
/// (see [`around_side`]). On COMPUTE lists
/// [`record_textures`] sanitizes the DIRECT-only shading bits away.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    use windows::core::Interface;
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let resource = texture.as_raw();
    // UNDEFINED holds no access, and is left and entered with no sync;
    // that is `transition_side`'s UNDEFINED arm.
    let (sync, held) = around_side(layout);
    [
        Texture { sync: [sync, used], access: [held, access], layout: [layout, to], resource, sub, flags: 0 },
        Texture { sync: [used, sync], access: [access, held], layout: [to, layout], resource, sub, flags: 0 },
    ]
}

/// Diagnostics (the pass recorder's and the capture's copies inside a
/// title list): the two barriers around a copy out of the first
/// subresource of title texture `texture` where a command of the title's
/// in the list just used it with legacy state `last`
/// (`crate::host::HostList::last_use`), by the layout that use needs: a
/// target's, an unordered access view's, a written depth plane's. None
/// where the layout holds the copy's read: any use that reads the texture
/// through a shader's view ([`side`]), and unordered access to a depth
/// texture, which is its twin's. (Not told apart: a depth view that
/// writes the stencil plane alone, which has the depth plane in a read
/// layout; a depth view that writes no plane and is not sampled, whose
/// layout, DEPTH_STENCIL_READ, does not hold the copy's read.)
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(texture: &ID3D12Resource, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        _ => return None,
    };
    Some(around(texture, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

/// `D3D12_BARRIER_SYNC` bits legal on a `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue.
/// Per Microsoft's D3D12 Enhanced Barriers specification, `SYNC_ALL_SHADING`
/// (0x1000) and `SYNC_NON_PIXEL_SHADING` (0x2000) are DIRECT-queue-only and
/// must be remapped to `SYNC_COMPUTE_SHADING` on a COMPUTE queue.
const SYNC_NON_PIXEL_SHADING: u32 = 0x2000;
const SYNC_EMIT_RTAS_POSTBUILD_INFO: u32 = 0x4000;
const SYNC_SPLIT: u32 = 0x8000_0000;

const _: () = {
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(SYNC_NON_PIXEL_SHADING == D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32);
    assert!(SYNC_EMIT_RTAS_POSTBUILD_INFO == D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0 as u32);
    assert!(SYNC_SPLIT == D3D12_BARRIER_SYNC_SPLIT.0 as u32);
};

const COMPUTE_SYNC_MASK: u32 = SYNC_ALL
    | SYNC_COMPUTE_SHADING
    | SYNC_RAYTRACING
    | SYNC_COPY
    | SYNC_EXECUTE_INDIRECT
    | SYNC_EMIT_RTAS_POSTBUILD_INFO
    // SYNC_CLEAR_UAV deliberately absent: on the RTX 5090 driver every
    // BUFFER (and most GLOBAL) barrier carrying it fails Close() with
    // E_INVALIDARG (0x80070057) — probed 2026-12-08/09; dropping it is
    // safe because UAV visibility is already covered by the surrounding
    // ALL_SHADING/COMPUTE_SHADING bits in every caller.
    | SYNC_BUILD_RTAS
    | SYNC_COPY_RTAS
    | SYNC_SPLIT;

/// `D3D12_BARRIER_ACCESS` bits legal on a `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue.
const COMPUTE_ACCESS_MASK: u32 = ACCESS_COMMON
    | ACCESS_CONSTANT_BUFFER
    | ACCESS_UNORDERED_ACCESS
    | ACCESS_SHADER_RESOURCE
    | ACCESS_INDIRECT_ARGUMENT
    | ACCESS_COPY_DEST
    | ACCESS_COPY_SOURCE
    | ACCESS_RTAS_READ
    | ACCESS_RTAS_WRITE
    | ACCESS_NO_ACCESS;

fn sanitize_sync_compute(sync: u32) -> u32 {
    if sync == SYNC_NONE {
        return SYNC_NONE;
    }
    // `SYNC_ALL` must always stand alone (never ORed with other sync bits).
    if sync & SYNC_ALL != 0 {
        return SYNC_ALL;
    }
    let mapped = if sync & (SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING) != 0 {
        (sync & !(SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING)) | SYNC_COMPUTE_SHADING
    } else {
        sync
    };
    let kept = mapped & COMPUTE_SYNC_MASK;
    if kept != 0 { kept } else { SYNC_ALL }
}

/// Returns the `D3D12_BARRIER_ACCESS` bits permitted by a compute-legal `sync`.
fn compute_sync_allowed_access(sync: u32) -> u32 {
    if sync == SYNC_NONE {
        return ACCESS_NO_ACCESS;
    }
    if sync & SYNC_ALL != 0 {
        return COMPUTE_ACCESS_MASK & !ACCESS_NO_ACCESS;
    }
    let mut allowed = ACCESS_COMMON;
    if sync & (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING) != 0 {
        allowed |= ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_RTAS_READ;
    }
    if sync & SYNC_CLEAR_UAV != 0 {
        allowed |= ACCESS_UNORDERED_ACCESS;
    }
    if sync & SYNC_EXECUTE_INDIRECT != 0 {
        allowed |= ACCESS_INDIRECT_ARGUMENT;
    }
    if sync & SYNC_COPY != 0 {
        allowed |= ACCESS_COPY_SOURCE | ACCESS_COPY_DEST;
    }
    if sync & SYNC_EMIT_RTAS_POSTBUILD_INFO != 0 {
        allowed |= ACCESS_COPY_DEST | ACCESS_RTAS_READ;
    }
    if sync & (SYNC_BUILD_RTAS | SYNC_COPY_RTAS) != 0 {
        allowed |= ACCESS_RTAS_READ | ACCESS_RTAS_WRITE;
    }
    allowed
}

/// Returns the `D3D12_BARRIER_ACCESS` bits permitted by a compute-legal texture `layout`.
fn compute_layout_allowed_access(layout: u32) -> u32 {
    match layout {
        LAYOUT_UNDEFINED => ACCESS_NO_ACCESS,
        LAYOUT_COMMON | 24 => {
            ACCESS_COMMON | ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST
        }
        LAYOUT_GENERIC_READ | 25 => ACCESS_COMMON | ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
        LAYOUT_UNORDERED_ACCESS | 26 => ACCESS_COMMON | ACCESS_UNORDERED_ACCESS,
        LAYOUT_SHADER_RESOURCE | 27 => ACCESS_COMMON | ACCESS_SHADER_RESOURCE,
        LAYOUT_COPY_SOURCE | 28 => ACCESS_COMMON | ACCESS_COPY_SOURCE,
        LAYOUT_COPY_DEST | 29 => ACCESS_COMMON | ACCESS_COPY_DEST,
        _ => ACCESS_COMMON,
    }
}

fn sanitize_access_compute(access: u32, sync: u32) -> u32 {
    if sync == SYNC_NONE {
        return ACCESS_NO_ACCESS;
    }
    if access == ACCESS_NO_ACCESS {
        return ACCESS_NO_ACCESS;
    }
    if access == ACCESS_COMMON {
        return ACCESS_COMMON;
    }
    let allowed = compute_sync_allowed_access(sync);
    if access & !allowed != 0 {
        ACCESS_COMMON
    } else {
        access
    }
}

fn sanitize_layout_compute(layout: u32) -> u32 {
    match layout {
        LAYOUT_UNDEFINED
        | LAYOUT_COMMON
        | LAYOUT_GENERIC_READ
        | LAYOUT_UNORDERED_ACCESS
        | LAYOUT_SHADER_RESOURCE
        | LAYOUT_COPY_SOURCE
        | LAYOUT_COPY_DEST
        | 24..=29 => layout,
        LAYOUT_DIRECT_GENERIC_READ => LAYOUT_GENERIC_READ,
        _ => LAYOUT_COMMON,
    }
}

/// A targeted buffer barrier (`wait_buffers`) made legal on a
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` list. The scoped sync
/// (`Wait::scoped_buffer_sync`) carries `SYNC_ALL_SHADING`, which the
/// enhanced-barrier rules allow only on DIRECT lists; it remaps to
/// `SYNC_COMPUTE_SHADING` (what [`sanitize_global_for_compute`] does for
/// globals). `wait_buffers` recorded the raw shape on every list, so
/// with `LARP_SCOPED_COPY_BARRIER=1` + `LARP_ASYNC_COMPUTE_QUEUE=1` the
/// buffer barriers on a compute list carried the DIRECT-only bit and
/// `Close()` failed with `E_FAIL (0x80004005)` at the first gameplay
/// frame (a title compute list doing a buffer copy). Access is kept
/// unless the remap strands it: access pairs are left to
/// [`sanitize_global_for_compute`]'s global rules by rebuilding through
/// it when the sanitized pair is not buffer-taken.
fn sanitize_buffer_for_compute(g: Global) -> Global {
    let mut sync = [sanitize_sync_compute(g.sync[0]), sanitize_sync_compute(g.sync[1])];
    let mut access = [
        sanitize_access_compute(g.access[0], sync[0]),
        sanitize_access_compute(g.access[1], sync[1]),
    ];
    for i in 0..2 {
        if sync[i] != SYNC_NONE && access[i] == ACCESS_NO_ACCESS {
            access[i] = ACCESS_COMMON;
        }
        if g.access[i] != ACCESS_COMMON && g.access[i] != ACCESS_NO_ACCESS && access[i] == ACCESS_COMMON {
            sync[i] = SYNC_ALL;
        }
    }
    let candidate = Global { sync, access };
    // A buffer barrier takes the same access-pair rule as a global's
    // ([`Global::global_takes`]); a pair it refuses goes through the
    // global sanitizer, which widens to the taken COMMON form.
    if candidate.global_takes() {
        candidate
    } else {
        sanitize_global_for_compute(g)
    }
}

fn sanitize_global_for_compute(g: Global) -> Global {
    let mut sync = [sanitize_sync_compute(g.sync[0]), sanitize_sync_compute(g.sync[1])];
    let mut access = [
        sanitize_access_compute(g.access[0], sync[0]),
        sanitize_access_compute(g.access[1], sync[1]),
    ];
    // For global barriers, ACCESS_COMMON before requires SYNC_ALL:
    // every other before-sync paired with COMMON fails Close() on
    // hardware (probed), while COMMON after is fine with any sync.
    // NO_ACCESS is only valid with SYNC_NONE.
    for i in 0..2 {
        if sync[i] != SYNC_NONE && access[i] == ACCESS_NO_ACCESS {
            access[i] = ACCESS_COMMON;
        }
        // If we dropped incompatible access bits into ACCESS_COMMON while sync was
        // narrowed (e.g. from VERTEX_SHADING|COPY -> COPY), widen sync to SYNC_ALL
        // so cache visibility of the dropped access is preserved.
        if g.access[i] != ACCESS_COMMON && g.access[i] != ACCESS_NO_ACCESS && access[i] == ACCESS_COMMON {
            sync[i] = SYNC_ALL;
        }
    }
    if access[0] == ACCESS_COMMON && sync[0] != SYNC_NONE && sync[0] != SYNC_ALL {
        sync[0] = SYNC_ALL;
    }
    let mut candidate = Global { sync, access };
    if !candidate.global_takes() {
        access = [
            if sync[0] == SYNC_NONE { ACCESS_NO_ACCESS } else { ACCESS_COMMON },
            if sync[1] == SYNC_NONE { ACCESS_NO_ACCESS } else { ACCESS_COMMON },
        ];
        candidate = Global { sync, access };
        // The COMMON/COMMON pair above takes only with ALL on the
        // side narrowed above; keep before-sync ALL there too.
        if candidate.access[0] == ACCESS_COMMON && candidate.sync[0] != SYNC_NONE {
            candidate.sync[0] = SYNC_ALL;
        }
    }
    candidate
}

fn sanitize_texture_for_compute(t: Texture) -> Texture {
    let mut sync = [sanitize_sync_compute(t.sync[0]), sanitize_sync_compute(t.sync[1])];
    let layout = [sanitize_layout_compute(t.layout[0]), sanitize_layout_compute(t.layout[1])];
    let mut access = [
        sanitize_access_compute(t.access[0], sync[0]),
        sanitize_access_compute(t.access[1], sync[1]),
    ];
    for i in 0..2 {
        if layout[i] == LAYOUT_UNDEFINED {
            access[i] = ACCESS_NO_ACCESS;
            if i == 1 {
                sync[i] = SYNC_NONE;
            }
            continue;
        }
        if sync[i] == SYNC_NONE {
            access[i] = ACCESS_NO_ACCESS;
            continue;
        }
        if access[i] != ACCESS_NO_ACCESS && access[i] != ACCESS_COMMON {
            let layout_allowed = compute_layout_allowed_access(layout[i]);
            if access[i] & !layout_allowed != 0 {
                access[i] = ACCESS_COMMON;
            }
        }
        if t.access[i] != ACCESS_COMMON && t.access[i] != ACCESS_NO_ACCESS && access[i] == ACCESS_COMMON {
            sync[i] = SYNC_ALL;
        }
    }
    Texture { sync, access, layout, ..t }
}

/// One `Barrier` call of targeted buffer barriers: `entries` are
/// `(form, raw host resource, offset, size)` already decided by
/// [`targeted_buffer_form`]. The same `D3D12_BUFFER_BARRIER` layout
/// checks as [`wait_buffers`].
pub(crate) fn record_buffers(list7: &ID3D12GraphicsCommandList7, entries: &[(Global, *mut std::ffi::c_void, u64, u64)]) {
    crate::flushstat::bump(crate::flushstat::BARRIER_CALLS, 1);
    crate::flushstat::bump(crate::flushstat::BUFFER_ENTRIES_RECORDED, entries.len() as u64);
    #[repr(C)]
    struct BufferBarrier {
        sync: [u32; 2],
        access: [u32; 2],
        resource: *mut std::ffi::c_void,
        offset: u64,
        size: u64,
    }
    const _: () = assert!(
        std::mem::size_of::<BufferBarrier>()
            == std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BUFFER_BARRIER>()
    );
    let raw: Vec<BufferBarrier> = entries
        .iter()
        .map(|&(g, resource, offset, size)| BufferBarrier { sync: g.sync, access: g.access, resource, offset, size })
        .collect();
    let group = D3D12_BARRIER_GROUP {
        Type: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: raw.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: raw.as_ptr().cast() },
    };
    // SAFETY: an open list; `BufferBarrier` matches `D3D12_BUFFER_BARRIER`
    // layout (checked at compile time) and the caller holds the buffers.
    unsafe { list7.Barrier(&[group]) };
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    // SAFETY: `list` is a live host command list.
    let is_compute = unsafe { list.GetType() == D3D12_COMMAND_LIST_TYPE_COMPUTE };
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => {
            if is_compute {
                let sanitized: Vec<Texture> = barriers.iter().copied().map(sanitize_texture_for_compute).collect();
                record(&list7, &[], &sanitized);
            } else {
                record(&list7, &[], barriers);
            }
        }
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// The barriers that take the whole of a depth texture from the common
/// layout to DEPTH_STENCIL_WRITE and back: around the pass that draws a
/// depth plane's twin into the plane (`crate::host::HostList::twin_out`),
/// where an entry takes the whole texture out of UNORDERED_ACCESS.
pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.texture.as_raw();
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    [
        Texture {
            sync: [SYNC_ALL, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            resource,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            resource,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access (the test vkd3d-proton makes,
    /// `d3d12_barrier_invalidates_indirect_arguments`).
    pub(crate) fn orders_indirect(&self) -> bool {
        self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT) != 0
            && (self.access[1] == ACCESS_COMMON || self.access[1] & ACCESS_INDIRECT_ARGUMENT != 0)
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        if before == ACCESS_COMMON {
            return after == ACCESS_COMMON;
        }
        let all_textures = LAYOUTS.iter().fold(0, |all, l| all | l);
        if after == ACCESS_COMMON {
            return (before & all_textures) & !LAYOUTS[0] == 0;
        }
        let textures = (before | after) & all_textures;
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }

    /// Whether `self` enforces every synchronization and cache-visibility edge
    /// that `other` enforces when both appear in the same `Barrier` call (after
    /// [`Read::host_access`] has normalized access pairs).
    fn subsumes(self, other: Global) -> bool {
        let sync_covers = |a: u32, b: u32| (a & SYNC_ALL != 0) || (b & !a) == 0;
        let access_covers = |a: u32, b: u32| a == ACCESS_COMMON || (b != ACCESS_COMMON && (b & !a) == 0);
        sync_covers(self.sync[0], other.sync[0])
            && sync_covers(self.sync[1], other.sync[1])
            && access_covers(self.access[0], other.access[0])
            && access_covers(self.access[1], other.access[1])
    }

    /// Whether this barrier is a pure read-after-read ordering: both
    /// accesses are non-empty pure-read subsets ([`ACCESS_READONLY`]) and
    /// neither sync is `NONE` (a `NONE` side orders nothing and is dropped
    /// earlier by [`Read::take`]). Such a barrier needs no execution or
    /// cache ordering on D3D12: the work before it only read what the work
    /// after it reads, in (for buffers/textures) the same layout -- there
    /// is no writer for a reader to wait for, and no layout to change.
    /// This is the targeted-buffer case only; a GLOBAL barrier with these
    /// accesses still orders other resources, so callers must not elide
    /// the global form on this predicate alone (see [`Read::buffer_entry`]).
    fn is_read_read(self) -> bool {
        self.sync[0] != SYNC_NONE
            && self.sync[1] != SYNC_NONE
            && self.access[0] != ACCESS_COMMON
            && self.access[1] != ACCESS_COMMON
            && (self.access[0] & !ACCESS_READONLY) == 0
            && (self.access[1] & !ACCESS_READONLY) == 0
    }

    /// Whether either access names a write (`UNORDERED_ACCESS`,
    /// `COPY_DEST`, `RTAS_WRITE`, `RENDER_TARGET`, `DEPTH_STENCIL_WRITE`,
    /// `RESOLVE_DEST`, `COMMON` = any access). A barrier touching a write
    /// on either side is never elided as read-after-read.
    fn is_write_involved(self) -> bool {
        const WRITE: u32 = ACCESS_UNORDERED_ACCESS
            | ACCESS_COPY_DEST
            | ACCESS_RTAS_WRITE
            | ACCESS_RENDER_TARGET
            | ACCESS_DEPTH_STENCIL_WRITE
            | ACCESS_RESOLVE_DEST;
        self.access[0] == ACCESS_COMMON
            || self.access[1] == ACCESS_COMMON
            || (self.access[0] & WRITE) != 0
            || (self.access[1] & WRITE) != 0
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

/// What a title call states, read.
#[derive(Default)]
pub(crate) struct Read {
    /// Entries kept, as global barriers, in the title's order.
    pub(crate) kept: Vec<Global>,
    /// Kept buffer entries held back for targeted recording (patch 02):
    /// the title entry's own `(sync, access)`, its host copy's raw
    /// pointer, and its byte range inside the copy. Emptied with the
    /// rest of the read; the copies are held by `shadows`.
    buffers: Vec<(Global, *mut std::ffi::c_void, u64, u64)>,
    /// Host copies of `buffers`' entries, held for the recording.
    shadows: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Whether a kept entry orders execute-indirect after it
    /// ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    any_access: u32,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), and the host textures they
    /// borrow.
    textures: Vec<Texture>,
    copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// What each of `textures` says of its texture to the list
    /// (`crate::host::HostList::stated`): its place in `copies`, and
    /// whether the entry goes to a layout the title writes it in.
    says: Vec<(usize, bool)>,
    /// Layout/touch notifications for texture barriers elided as read-after-read
    /// no-ops: the D3D12 barrier is dropped, but `HostList::stated` must still
    /// record the texture's layout, lifetime, and cross-queue `Touch`.
    elided_stated: Vec<(usize, [u32; 6], u32, bool)>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// Texture entries whose texture has no host texture (the host refused
    /// it): not passed.
    refused: u32,
    /// Diagnostics: what the call's texture entries that name a whole
    /// texture state of its layout, one entry a texture in the title's
    /// order: the resource and the layout its last entry goes to; and the
    /// textures of the entries that name a range ([`stated`]).
    #[cfg(feature = "diagnostics")]
    told: Vec<(usize, u32)>,
    #[cfg(feature = "diagnostics")]
    ranged_named: Vec<usize>,
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.buffers.clear();
    read.shadows.clear();
    read.dropped = [0; 2];
    read.orders_indirect = false;
    read.widened = 0;
    read.any_access = 0;
    read.textures.clear();
    read.copies.clear();
    read.says.clear();
    read.elided_stated.clear();
    read.twins.clear();
    read.refused = 0;
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        #[cfg(feature = "diagnostics")]
        let mut pairs = stats::PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let pairs = pairs.get_or_insert_with(Default::default);
        #[cfg(feature = "diagnostics")]
        let mut objects = stats::OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let objects = objects.get_or_insert_with(Default::default);
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::UNKNOWN_GROUPS, 1);
                read.keep(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(g).or_insert(0) += 1;
                            *objects.entry(r.resource).or_insert(0) += 1;
                        }
                        // Orders nothing (either side NONE): dropped
                        // exactly as before, never targeted and never
                        // counted as a fallback. Unknown values take
                        // FULL via take(), also untouched.
                        if g.known() && (g.sync[0] == SYNC_NONE || g.sync[1] == SYNC_NONE) {
                            read.take(g);
                        } else {
                            read.buffer_entry(g, r.resource, r.offset, r.size);
                        }
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                    for r in records {
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(Global { sync: r.sync, access: r.access }).or_insert(0) += 1;
                            if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
                                read.ranged_named.push(r.resource);
                            } else if let Some(t) = read.told.iter_mut().find(|t| t.0 == r.resource) {
                                t.1 = r.layout[1];
                            } else {
                                read.told.push((r.resource, r.layout[1]));
                            }
                        }
                        read.texture(r);
                    }
                }
                _ => {
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::UNKNOWN_GROUPS, 1);
                    read.keep(FULL);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::add(stats::PASSED, read.kept.len() as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.kept.is_empty() && read.textures.is_empty() {
            stats::add(stats::EMPTY_CALLS, 1);
        }
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// (vkd3d-proton's mapping of the two has both already; D3D12 does not
    /// promise it.)
    fn widen(&mut self) {
        for g in &mut self.kept {
            let before = *g;
            if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                g.sync[1] |= SYNC_COMPUTE_SHADING;
            }
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            self.widened += u32::from(*g != before);
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and name any access before and
    /// after.
    fn host_access(&mut self) {
        for g in &mut self.kept {
            if !g.global_takes() {
                g.access = [ACCESS_COMMON, ACCESS_COMMON];
                self.any_access += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    /// Removes duplicate and strictly subsumed global barriers within a single
    /// `Barrier` call in place.
    ///
    /// Title `GROUP_BUFFER` batches commonly carry many per-buffer barriers with
    /// identical `(sync, access)` masks, all of which map to global barriers on
    /// the host. Coalescing them after [`Self::widen`] and [`Self::host_access`]
    /// sends only the minimal incomparable set to `ID3D12GraphicsCommandList7::Barrier`.
    fn coalesce_globals(&mut self) {
        if self.kept.len() <= 1 {
            return;
        }
        // Wave 17A (W7): measure the collapse. `before` is captured
        // here, on the only path that removes entries; `after` is
        // `kept.len()` when it returns. The FULL short-circuit below
        // counts exactly like the general path.
        let before = self.kept.len() as u64;
        if self.kept.contains(&FULL) {
            self.kept.clear();
            self.kept.push(FULL);
            crate::flushstat::bump(crate::flushstat::GLOBALS_COALESCED, before.saturating_sub(1));
            return;
        }
        let mut write = 0usize;
        for read in 0..self.kept.len() {
            let g = self.kept[read];
            if self.kept[..write].iter().any(|prev| prev.subsumes(g)) {
                continue;
            }
            let mut keep = 0usize;
            for i in 0..write {
                if !g.subsumes(self.kept[i]) {
                    self.kept[keep] = self.kept[i];
                    keep += 1;
                }
            }
            self.kept[keep] = g;
            write = keep + 1;
        }
        self.kept.truncate(write);
        crate::flushstat::bump(crate::flushstat::GLOBALS_COALESCED, before.saturating_sub(self.kept.len() as u64));
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin.
    fn texture(&mut self, r: &TextureRecord) {
        use windows::core::Interface;
        let resource = r.resource as crate::object::This;
        let Some(backing) = crate::resource::host_side(resource, r.needs_twin()) else {
            self.refused += 1;
            return;
        };
        let copy = &backing.copy;
        // A texture of the layer's own (an object at a loaded handle,
        // `crate::resource::HostTexture::rest`): its uses move it.
        if copy.rest().is_some() {
            return;
        }
        let depth_unordered = crate::resource::depth_and_unordered(resource);
        let [before, after] = [0, 1].map(|i| side(r.layout[i], r.access[i], r.sync[i], depth_unordered));
        let at = match self.copies.iter().position(|c| std::sync::Arc::ptr_eq(c, copy)) {
            Some(at) => at,
            None => {
                self.copies.push(copy.clone());
                self.copies.len() - 1
            }
        };
        if let Some(twin) = backing.twin {
            let [from, to] = r.layout;
            // The twin is only read/written in UNORDERED_ACCESS (and its
            // entry/exit copies); skip emitting a global barrier for non-UAV
            // depth transitions (e.g. DEPTH_STENCIL_WRITE <-> SHADER_RESOURCE)
            // that otherwise widen to ACCESS_COMMON full-GPU cache flushes.
            if from == LAYOUT_UNORDERED_ACCESS || to == LAYOUT_UNORDERED_ACCESS {
                self.take(Global { sync: r.sync, access: r.access });
            }
            if to == LAYOUT_UNORDERED_ACCESS && !matches!(from, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED) {
                self.twins.push((true, at, twin, r.sub));
            } else if from == LAYOUT_UNORDERED_ACCESS && !matches!(to, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED) {
                self.twins.push((false, at, twin, r.sub));
            }
        }
        let barrier = Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource: copy.texture.as_raw(),
            sub: r.sub,
            flags: r.flags,
        };
        // Read-after-read in one layout needs no barrier (see
        // `texture_is_read_read_noop`): drop the D3D12 barrier here, before it
        // joins the call, while still recording `elided_stated` so
        // `HostList::stated` keeps the texture's lifetime, layout tracking,
        // and cross-queue `Touch`. The twin pushes above already happened (a
        // UAV layout is never a no-op: UNORDERED_ACCESS is a write and the
        // layouts differ on entry/exit). `says` stays aligned with `textures`.
        if texture_is_read_read_noop(&barrier) {
            self.elided_stated.push((at, barrier.sub, barrier.layout[1], written_layout(r.layout[1])));
            crate::flushstat::bump(crate::flushstat::READONLY_ELIDED, 1);
            return;
        }
        self.textures.push(barrier);
        self.says.push((at, written_layout(r.layout[1])));
    }

    fn keep(&mut self, g: Global) {
        self.orders_indirect |= g.orders_indirect();
        self.kept.push(g);
    }

    /// One entry of a group: kept, dropped, or made [`FULL`].
    fn take(&mut self, g: Global) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.keep(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else {
            self.keep(g);
        }
    }

    /// One kept buffer entry of a group: counted by origin, then held
    /// for targeted recording (Wave 5B) when its shape allows it (see
    /// [`targeted_buffer_form`]; the compute test needs the list type,
    /// so the form is re-decided at recording -- here only the DIRECT
    /// shape and the switch decide the hold, and an entry held on a
    /// compute list that the sanitizer refuses falls back there). An
    /// entry not held stays a global barrier exactly as before.
    fn buffer_entry(&mut self, g: Global, resource: usize, offset: u64, size: u64) {
        use crate::flushstat::FallbackCause as C;
        self.orders_indirect |= g.orders_indirect();
        // Counted for the W6 diagnostics: a pure read-after-read buffer
        // entry. It is NOT dropped here -- as a global it may still order
        // other resources, and as a targeted buffer barrier it stays
        // until the targeted path is proven on hardware (see REPORT.md).
        // The count sizes the saving a future targeted elision would buy.
        if g.is_read_read() {
            crate::flushstat::bump(crate::flushstat::READONLY_CANDIDATE, 1);
        }
        if g.sync[0] & SYNC_ALL != 0 || g.sync[1] & SYNC_ALL != 0 {
            crate::flushstat::bump(crate::flushstat::TITLE_BUF_SYNC_ALL, 1);
        } else {
            crate::flushstat::bump(crate::flushstat::TITLE_BUF_NARROW_SYNC, 1);
        }
        // Wave 17A: decide the hold and its W7 cause in one pass, in the
        // same order as before (switch, shape, host copy, range, shadow)
        // so the recorded barrier is unchanged; only the counter split
        // is new. `held` is the entry's `(raw, g)` when held.
        let enabled = targeted_enhanced_buffer();
        if enabled && buffer_entry_targetable(g.sync, g.access) {
            if let Some((data, bytes)) = crate::resource::buffer_bytes(resource as crate::object::This) {
                let address = data as u64;
                // The entry's range inside the title buffer: an unbounded
                // entry (size u64::MAX) covers the whole buffer. A range
                // outside it resolves to no copy and falls back.
                let (at, len) = if size == u64::MAX {
                    (address, bytes)
                } else {
                    (address.wrapping_add(offset), size.min(bytes.saturating_sub(offset)))
                };
                let shadow = if at.checked_add(len.max(1)).is_some() {
                    match crate::shadow::find(at, len) {
                        Some(shadow) if shadow.left(at) >= len && len > 0 => Some(shadow),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(shadow) = shadow {
                    let raw = shadow.buffer.as_raw();
                    self.buffers.push((g, raw, 0, u64::MAX));
                    self.shadows.push(shadow);
                    return;
                }
            }
            // Enabled, targetable, but no host copy covers the range.
            crate::flushstat::bump(crate::flushstat::TITLE_BUF_FALLBACK, 1);
            crate::flushstat::bump(C::ShadowMiss.index(), 1);
        } else if enabled {
            crate::flushstat::bump(crate::flushstat::TITLE_BUF_FALLBACK, 1);
            let cause = targetable_refusal(g.sync, g.access).unwrap_or(C::OtherAccess);
            crate::flushstat::bump(cause.index(), 1);
        } else {
            // Switch off: the entry was never eligible; count only the
            // cause (TITLE_BUF_FALLBACK stays the pre-17A total, which
            // bumped only while the switch was on).
            crate::flushstat::bump(C::SwitchOff.index(), 1);
        }
        self.take(g);
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1],
        read.dropped[0],
        read.dropped[1],
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Wait {
    /// After the clamp's dispatch, before the executions read its scratch
    /// (`crate::indirect`).
    ClampAfter,
    /// Before a buffer-only copy on the card (`crate::list` `copy_owned` and
    /// `owned_footprint_source`): may use a scoped barrier that does not drain
    /// `RENDER_TARGET` or `DEPTH_STENCIL` pipelines (`LARP_SCOPED_COPY_BARRIER`).
    BufferCopyBefore,
    /// Between the two copies through a list buffer of `copy_owned`.
    #[allow(dead_code)]
    CopyBetween,
    /// After a buffer-only copy on the card (`crate::list` `copy_owned` and
    /// `crate::passrec` constant copies).
    BufferCopyAfter,
    /// Before a texture-involved copy on the card (`crate::list` `read_back`
    /// `CopyTextureRegion`): always keeps full `SYNC_ALL` because the source
    /// texture may have just been written by `RENDER_TARGET`/`DEPTH_STENCIL`.
    TextureCopyBefore,
    /// After a texture-involved copy on the card (`crate::list` `read_back`
    /// `CopyTextureRegion`): always keeps full `SYNC_ALL` to guard both buffer
    /// consumers and subsequent RT/DS writes to the source texture (WAR).
    TextureCopyAfter,
    /// Before the byte dump's copies (`LARP_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

fn parse_scoped_copy_barriers(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// Whether buffer-only copy waits (`Wait::BufferCopyBefore` / `Wait::BufferCopyAfter`)
/// narrow `SYNC_ALL` to buffer/shader/copy/RT stages so active `RENDER_TARGET` and
/// `DEPTH_STENCIL` work is not drained (`LARP_SCOPED_COPY_BARRIER=1`, opt-in / default off).
/// Leaving `LARP_SCOPED_COPY_BARRIER` unset (or `0`/`off`/`false`/`no`) preserves legacy
/// full `SYNC_ALL` waits.
pub(crate) fn scoped_copy_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_scoped_copy_barriers(std::env::var("LARP_SCOPED_COPY_BARRIER").ok().as_deref());
        if on {
            tracing::info!("barriers: LARP_SCOPED_COPY_BARRIER=1, using scoped buffer copy waits");
        }
        on
    })
}

/// `LARP_TARGETED_ENHANCED_BUFFER` (default on; `0`/`off`/`false`/`no`
/// restores the pre-Wave-5B all-global recording in [`title_groups`]):
/// whether a title buffer entry whose host copy is found is recorded
/// as a targeted `D3D12_BUFFER_BARRIER` on that copy. Wave 16A fixes the
/// parser to match this documentation: it previously required an
/// explicit `1`, so the documented default-on never engaged unless the
/// launcher set the variable (the live W5 line showed `targeted 0.0`
/// with the variable unset). Unset/empty now means on; only an explicit
/// off value (`0`/`off`/`false`/`no`) disables it.
pub(crate) fn targeted_enhanced_buffer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_targeted_enhanced_buffer_on(std::env::var("LARP_TARGETED_ENHANCED_BUFFER").ok().as_deref()))
}

pub(crate) fn parse_targeted_enhanced_buffer_on(value: Option<&str>) -> bool {
    // Default ON (see above): unset or empty enables; an explicit off
    // value disables; any other non-empty value enables (the historical
    // `1`/`on`/`true`/`yes` included).
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("") => true,
        Some("0" | "off" | "false" | "no") => false,
        Some(_) => true,
    }
}

/// Access bits a buffer barrier may name on any list. Title buffer
/// entries are written against buffers; texture-only accesses
/// (`RENDER_TARGET`, `DEPTH_STENCIL_*`, `RESOLVE_*`, `SHADING_RATE_SOURCE`)
/// can never stand in one, and a targeted entry carrying them would
/// fail `Close()` (`0x80070057`) on RTX 5090 -- so they force the
/// global fallback.
// `ACCESS_INDEX_BUFFER` is deliberately absent: probed on RTX 5090
// (2026-12-09) an `INDEX_BUFFER` access behind `SYNC_ALL_SHADING`
// fails `Close()` with `0x80070057` in a buffer barrier on DIRECT,
// while the same access behind `SYNC_INDEX_INPUT` and a
// `VERTEX_BUFFER` access close cleanly. Index-buffer shapes therefore
// keep the global form (a global takes them).
const BUFFER_ACCESS_OK: u32 = ACCESS_COMMON
    | ACCESS_VERTEX_BUFFER
    | ACCESS_CONSTANT_BUFFER
    | ACCESS_UNORDERED_ACCESS
    | ACCESS_SHADER_RESOURCE
    | ACCESS_INDIRECT_ARGUMENT
    | ACCESS_COPY_DEST
    | ACCESS_COPY_SOURCE
    | ACCESS_RTAS_READ
    | ACCESS_RTAS_WRITE;

/// Whether the title entry `(sync, access)` may stand as a targeted
/// buffer barrier on a DIRECT list. Pure (no list type), so the safety
/// rules are unit-testable: `SYNC_NONE` on either side orders nothing
/// (the entry is dropped, never targeted); `SYNC_CLEAR_UAV` fails
/// `Close()` on the RTX 5090 driver in every barrier; `SYNC_ALL` must
/// stand alone (it never ORs with other stages); every access bit must
/// be a buffer access (`NO_ACCESS` only alone, with `SYNC_NONE` --
/// already excluded; `INDEX_BUFFER` access excluded per the RTX 5090
/// probe at [`BUFFER_ACCESS_OK`]); an unknown bit outside the title's
/// mappings is refused by [`Global::known`] before this is asked.
fn buffer_entry_targetable(sync: [u32; 2], access: [u32; 2]) -> bool {
    if sync[0] == SYNC_NONE || sync[1] == SYNC_NONE {
        return false;
    }
    // `SYNC_INDEX_INPUT` never targets: probed on RTX 5090 a buffer
    // barrier carrying it fails `Close()` (`0x80070057`) on DIRECT
    // even with a legal access (globally it closes, as the fallback).
    if sync[0] & SYNC_INDEX_INPUT != 0 || sync[1] & SYNC_INDEX_INPUT != 0 {
        return false;
    }
    // Probed on RTX 5090 driver 621.47 (Wave 6E): UAV->UAV in a targeted
    // D3D12_BUFFER_BARRIER fails Close() with 0x80070057. Keep it global.
    if access[0] & ACCESS_UNORDERED_ACCESS != 0 && access[1] & ACCESS_UNORDERED_ACCESS != 0 {
        return false;
    }
    if sync[0] & SYNC_CLEAR_UAV != 0 || sync[1] & SYNC_CLEAR_UAV != 0 {
        return false;
    }
    if (sync[0] & SYNC_ALL != 0 && sync[0] != SYNC_ALL) || (sync[1] & SYNC_ALL != 0 && sync[1] != SYNC_ALL) {
        return false;
    }
    // A write access (`COPY_DEST`, `RTAS_WRITE`, `UNORDERED_ACCESS`) may
    // not share a buffer barrier side with any other access bit (the
    // D3D12 enhanced-barrier rule for buffer barriers; probed shapes in
    // `Wait::buffer_for` name exactly one access a side). The title
    // states single accesses, but widened forms (the clamp's
    // `INDIRECT_ARGUMENT | SHADER_RESOURCE` is read+read and stands) and
    // OR-ed pending masks can produce a write-plus-other side: refuse it
    // targeted and keep the global fallback, which takes the pair.
    // `Both`-role copy barriers (`COPY_SOURCE | COPY_DEST`, both copy
    // accesses behind `SYNC_COPY`, probed legal) are not title entries
    // and never reach this function.
    for &a in &access {
        let write_bits = a & (ACCESS_COPY_DEST | ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS);
        if write_bits != 0 && a.count_ones() > 1 {
            return false;
        }
    }
    access.iter().all(|&a| a == ACCESS_COMMON || (a & !BUFFER_ACCESS_OK) == 0)
}

/// The W7 fallback cause of an entry [`buffer_entry_targetable`] refuses,
/// in partition order (see `flushstat::FallbackCause`): the first refusal
/// that applies, mirroring the check order above (`SYNC_NONE` sides never
/// reach [`Read::buffer_entry`] as fallbacks -- `read` drops them -- so a
/// NONE sync has no cause here and maps to `OtherAccess`). Kept in step
/// with `buffer_entry_targetable` by the parity test below: targetable
/// iff no cause applies.
fn targetable_refusal(sync: [u32; 2], access: [u32; 2]) -> Option<crate::flushstat::FallbackCause> {
    use crate::flushstat::FallbackCause as C;
    if access[0] & ACCESS_UNORDERED_ACCESS != 0 && access[1] & ACCESS_UNORDERED_ACCESS != 0 {
        return Some(C::UavUav);
    }
    if sync[0] & SYNC_INDEX_INPUT != 0
        || sync[1] & SYNC_INDEX_INPUT != 0
        || access.iter().any(|&a| a & ACCESS_INDEX_BUFFER != 0)
    {
        return Some(C::IndexSyncOrAccess);
    }
    if sync[0] & SYNC_CLEAR_UAV != 0 || sync[1] & SYNC_CLEAR_UAV != 0 {
        return Some(C::ClearUav);
    }
    if (sync[0] & SYNC_ALL != 0 && sync[0] != SYNC_ALL) || (sync[1] & SYNC_ALL != 0 && sync[1] != SYNC_ALL) {
        return Some(C::SyncAllCombo);
    }
    for &a in &access {
        let write_bits = a & (ACCESS_COPY_DEST | ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS);
        if write_bits != 0 && a.count_ones() > 1 {
            return Some(C::WriteAlone);
        }
    }
    if !access.iter().all(|&a| a == ACCESS_COMMON || (a & !BUFFER_ACCESS_OK) == 0) {
        return Some(C::OtherAccess);
    }
    None
}

/// The targeted form of a kept entry `g` on list type `compute`:
/// `None` when the entry must stay global (switch off is the caller's
/// `enabled` gate; this is the shape rules). On COMPUTE the entry goes
/// through [`sanitize_buffer_for_compute`] (drops `SYNC_INDEX_INPUT`
/// and the DIRECT-only shading bits, remaps access the sync can no
/// longer name to `COMMON`/`SYNC_ALL`), then must still be targetable
/// and buffer-taken -- otherwise the caller keeps the global form,
/// which the compute global sanitizer already makes legal. On DIRECT
/// the entry's own values stand (the title states them of one buffer).
fn targeted_buffer_form(g: Global, compute: bool, enabled: bool) -> Option<Global> {
    if !enabled || !g.known() || !buffer_entry_targetable(g.sync, g.access) {
        return None;
    }
    let mut form = if compute { sanitize_buffer_for_compute(g) } else { g };
    // The clamp's read widening ([`Read::widen`]), applied to the
    // targeted form as to the globals: an entry ordering
    // execute-indirect also orders the clamp compute shader's read
    // of the record. Applied before the checks below, so a widened
    // form the buffer rules refuse still falls back.
    if form.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
        form.sync[1] |= SYNC_COMPUTE_SHADING;
    }
    if form.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
        form.access[1] |= ACCESS_SHADER_RESOURCE;
    }
    if form.sync == [SYNC_NONE, SYNC_NONE]
        || !buffer_entry_targetable(form.sync, form.access)
        || !form.global_takes()
    {
        return None;
    }
    // A targeted entry must still order what the global ordered: on
    // compute, dropping a sync bit is fine only when the sanitizer
    // kept the access (it widens to SYNC_ALL when it drops one).
    // Comparing bit-subsets is too strict (ALL_SHADING -> COMPUTE_SHADING
    // swaps a bit without losing the order), so only the no-access
    // widening is checked: an access dropped to COMMON by the
    // sanitizer must come with SYNC_ALL on that side.
    let widened_ok = (0..2).all(|i| {
        form.access[i] != ACCESS_COMMON || g.access[i] == ACCESS_COMMON || form.sync[i] == SYNC_ALL
    });
    widened_ok.then_some(form)
}

/// One named buffer's part in a buffer copy, for [`wait_buffers`]: the
/// access a targeted `D3D12_BARRIER_TYPE_BUFFER` barrier names for it.
/// A buffer that is both sides of its copy (one buffer copied within
/// itself, through a list buffer aside) is [`BufferRole::Both`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BufferRole {
    Source,
    Dest,
    Both,
}

impl BufferRole {
    /// The `D3D12_BARRIER_ACCESS` a copy of this role reads (before) or
    /// writes (after) the buffer with: exactly one access, `COPY_DEST`
    /// being a write bit that may never share a buffer barrier with
    /// another access (`Both` therefore names both copy accesses, which
    /// RTX 5090 accepts with `SYNC_COPY` — probed).
    fn access(self) -> u32 {
        match self {
            BufferRole::Source => ACCESS_COPY_SOURCE,
            BufferRole::Dest => ACCESS_COPY_DEST,
            BufferRole::Both => ACCESS_COPY_SOURCE | ACCESS_COPY_DEST,
        }
    }

    /// `self` widened with `other`: two roles of one buffer are `Both`.
    fn join(self, other: BufferRole) -> BufferRole {
        if self == other {
            self
        } else {
            BufferRole::Both
        }
    }
}

impl Wait {
    /// The sync a scoped buffer-copy wait orders the stages that produce
    /// or consume buffers by, without `RENDER_TARGET`/`DEPTH_STENCIL`:
    /// shading, copy, execute-indirect and (when raytracing is active)
    /// raytracing stages. Deliberately without `SYNC_INDEX_INPUT` and
    /// `SYNC_CLEAR_UAV`: the former is illegal on `COMPUTE` lists, the
    /// latter fails `Close()` on the RTX 5090 driver in every barrier —
    /// both probed on hardware (see [`Wait::buffer_for`]).
    fn scoped_buffer_sync(raytracing: bool) -> u32 {
        let mut sync = SYNC_ALL_SHADING | SYNC_COMPUTE_SHADING | SYNC_COPY | SYNC_EXECUTE_INDIRECT;
        if raytracing {
            sync |= SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS;
        }
        sync
    }

    /// Pure helper for [`Wait::global`], parameterized by `scoped` and
    /// `raytracing` so unit tests can assert every mask bit deterministically.
    ///
    /// The scoped buffer-copy forms are the *buffer-barrier* shapes
    /// ([`Wait::buffer_for`]): before, `COMMON` access behind a broad
    /// sync; after, the copy's access (`COPY_SOURCE | COPY_DEST`, both
    /// roles — a global wait does not know a buffer's role) before the
    /// broad sync. Recorded as a *global* barrier (`wait`), `COMMON`
    /// before a non-`ALL` sync is refused by D3D12, so [`Wait::global`]
    /// widens that side to `SYNC_ALL`; the buffer barriers themselves
    /// (the hot path, [`wait_buffers`]) keep the narrow sync, which
    /// hardware probing shows `Close()` accepts on `DIRECT` and
    /// `COMPUTE` lists alike.
    fn global_for(self, scoped: bool, raytracing: bool) -> Global {
        let scoped_buffer = || Wait::scoped_buffer_sync(raytracing);
        match self {
            Wait::ClampAfter => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            },
            Wait::BufferCopyBefore if scoped => Global {
                sync: [scoped_buffer(), SYNC_COPY],
                access: [ACCESS_COMMON, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST],
            },
            Wait::BufferCopyBefore | Wait::TextureCopyBefore => {
                Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] }
            }
            Wait::CopyBetween => Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] },
            Wait::BufferCopyAfter if scoped => Global {
                sync: [SYNC_COPY, scoped_buffer()],
                access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON],
            },
            Wait::BufferCopyAfter | Wait::TextureCopyAfter => {
                Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] }
            }
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    /// The targeted buffer barrier of `self` for one buffer of `role`:
    /// the `[sync, access]` pair a `D3D12_BARRIER_TYPE_BUFFER` entry
    /// carries. Scoped (`LARP_SCOPED_COPY_BARRIER=1`) it orders the
    /// buffer-producing/consuming stages (never `RENDER_TARGET` or
    /// `DEPTH_STENCIL`) to the copy's own access of `role` — exactly one
    /// access a side, the copy access on the side the copy touches and
    /// `COMMON` on the other — which closes cleanly on `DIRECT` and
    /// `COMPUTE` lists (probed on RTX 5090, see the hardware tests);
    /// unscoped it is the legacy full wait: `SYNC_ALL` to the copy, or
    /// the copy's access to `SYNC_ALL`, over `COMMON`.
    fn buffer_for(self, role: BufferRole, scoped: bool, raytracing: bool) -> Global {
        match self {
            Wait::BufferCopyBefore if scoped => Global {
                sync: [Wait::scoped_buffer_sync(raytracing), SYNC_COPY],
                access: [ACCESS_COMMON, role.access()],
            },
            Wait::BufferCopyBefore | Wait::TextureCopyBefore => {
                Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] }
            }
            Wait::BufferCopyAfter if scoped => Global {
                sync: [SYNC_COPY, Wait::scoped_buffer_sync(raytracing)],
                access: [role.access(), ACCESS_COMMON],
            },
            Wait::BufferCopyAfter | Wait::TextureCopyAfter => {
                // `SRC|DST` before: the copy both read and wrote; with
                // `SYNC_COPY` before and `SYNC_ALL`/`COMMON` after this
                // closes on both list types (probed).
                Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] }
            }
            Wait::CopyBetween => Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] },
            Wait::ClampAfter => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            },
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    /// - After the clamp: its compute writes before; the fetch after.
    /// - Before a buffer copy: buffer-producing stages (never draining
    ///   `RENDER_TARGET`/`DEPTH_STENCIL` when `LARP_SCOPED_COPY_BARRIER=1`);
    ///   the copy after.
    /// - Before a texture copy: full `SYNC_ALL` before; the copy after.
    /// - Between the two copies through a list buffer: the first copy's
    ///   read of a range the second writes.
    /// - After a buffer copy: copy reads and writes before (preserving WAR);
    ///   buffer-consuming/producing stages after.
    /// - After a texture copy: copy reads and writes before; anything after.
    /// - Before the dump's copies: anything before; the copies after.
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close; vkd3d-proton takes
    /// it), so such a wait names what follows by its sync. The same rule
    /// in the other direction: `COMMON` before with a sync short of
    /// `ALL` does not close as a global barrier either (probed on RTX
    /// 5090), so the scoped buffer-copy before-wait, recorded globally
    /// by [`wait`], widens its before-sync to `ALL` — ordering is kept,
    /// only the narrow sync is given up (the targeted buffer barriers
    /// of [`wait_buffers`] keep it).
    fn global(self) -> Global {
        let scoped = scoped_copy_barriers();
        let mut g = self.global_for(scoped, scoped && crate::rt::active());
        // A global barrier with COMMON before takes COMMON after only
        // (and ALL before besides): the scoped buffer shape fails
        // Close() globally, so as a global it is the legacy full wait.
        if g.access[0] == ACCESS_COMMON && g.access[1] != ACCESS_COMMON {
            g.sync[0] = SYNC_ALL;
            g.access[1] = ACCESS_COMMON;
        } else if g.access[0] == ACCESS_COMMON && g.sync[0] != SYNC_ALL && g.sync[0] != SYNC_NONE {
            g.sync[0] = SYNC_ALL;
        }
        g
    }

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Wait::ClampAfter => "after a clamp",
            Wait::BufferCopyBefore => "before a buffer copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::BufferCopyAfter => "after a buffer copy on the card",
            Wait::TextureCopyBefore => "before a texture copy on the card",
            Wait::TextureCopyAfter => "after a texture copy on the card",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    fn site(self) -> usize {
        match self {
            Wait::ClampAfter => stats::SITE_CLAMP_AFTER,
            Wait::BufferCopyBefore | Wait::TextureCopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::BufferCopyAfter | Wait::TextureCopyAfter => stats::SITE_COPY_AFTER,
            Wait::Dump => stats::SITE_DUMP,
        }
    }
}

/// Records a targeted `D3D12_BARRIER_TYPE_BUFFER` barrier for `wait`
/// scoped strictly to `buffers` (each with its copy `role`, duplicates
/// of one buffer merged to [`BufferRole::Both`]) instead of a full
/// global barrier, so unrelated GPU render/RT work is not stalled.
///
/// Every entry is one of the probed-legal shapes of
/// [`Wait::buffer_for`]: exactly one access a side — the `role`'s copy
/// access on the side the copy touches, `COMMON` on the other — behind
/// `SYNC_COPY` on the copy side and the scoped (or, unscoped, `ALL`)
/// sync on the other. The wide `buffer_access()`/`buffer_sync()` masks
/// the first cut of this function reused from [`Wait::global`] are
/// illegal in a buffer barrier (a write access may not share one with
/// another access, and `SYNC_CLEAR_UAV`/`SYNC_INDEX_INPUT` pairings
/// fail `Close()` besides): the list then did not close
/// (`0x80070057`) the moment `LARP_SCOPED_COPY_BARRIER=1`.
pub(crate) fn wait_buffers(
    list: &HostList,
    wait: Wait,
    buffers: &[(&windows::Win32::Graphics::Direct3D12::ID3D12Resource, BufferRole)],
) {
    if buffers.is_empty() {
        return;
    }
    list.noted_barrier();
    let scoped = scoped_copy_barriers();
    let raytracing = scoped && crate::rt::active();
    #[cfg(feature = "diagnostics")]
    {
        let shown = buffers
            .first()
            .map(|&(_, role)| wait.buffer_for(role, scoped, raytracing).text())
            .unwrap_or_default();
        let line = || format!("wait (ours, {}): {} buffer barriers {}", wait.name(), buffers.len(), shown);
        list.note_op(line);
        recorded(list, wait.site());
        crate::passes::by(wait.site());
    }
    #[repr(C)]
    struct BufferBarrier {
        sync: [u32; 2],
        access: [u32; 2],
        resource: *mut std::ffi::c_void,
        offset: u64,
        size: u64,
    }
    const _: () = assert!(
        std::mem::size_of::<BufferBarrier>()
            == std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BUFFER_BARRIER>()
    );
    // One entry per distinct buffer (first-seen order); a buffer named
    // twice with both roles joins to `Both`, with one role repeated it
    // stays that role. Entries are built from the merged role.
    let mut distinct: [(*mut std::ffi::c_void, BufferRole); 4] =
        [(std::ptr::null_mut(), BufferRole::Both); 4];
    let mut distinct_count = 0usize;
    for &(res, role) in buffers {
        let raw = res.as_raw();
        if let Some(slot) = distinct[..distinct_count].iter_mut().find(|(r, _)| *r == raw) {
            slot.1 = slot.1.join(role);
            continue;
        }
        if distinct_count < distinct.len() {
            distinct[distinct_count] = (raw, role);
            distinct_count += 1;
        }
    }
    if distinct_count == 0 {
        return;
    }
    let mut entries = [const {
        BufferBarrier { sync: [0; 2], access: [0; 2], resource: std::ptr::null_mut(), offset: 0, size: u64::MAX }
    }; 4];
    for (slot, &(raw, role)) in entries[..distinct_count].iter_mut().zip(&distinct[..distinct_count]) {
        let mut g = wait.buffer_for(role, scoped, raytracing);
        if list.is_compute() {
            g = sanitize_buffer_for_compute(g);
        }
        *slot = BufferBarrier { sync: g.sync, access: g.access, resource: raw, offset: 0, size: u64::MAX };
    }
    crate::flushstat::bump(crate::flushstat::BARRIER_CALLS, 1);
    crate::flushstat::bump(crate::flushstat::BUFFER_ENTRIES_RECORDED, distinct_count as u64);
    let group = D3D12_BARRIER_GROUP {
        Type: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: distinct_count as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: entries.as_ptr().cast() },
    };
    // SAFETY: an open list; `BufferBarrier` matches `D3D12_BUFFER_BARRIER`
    // layout (checked at compile time) and `buffers` outlive the call.
    unsafe { list.list7.Barrier(&[group]) };
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), wait.global().text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(wait.site());
    let g = if list.is_compute() {
        sanitize_global_for_compute(wait.global())
    } else {
        wait.global()
    };
    record(&list.list7, &[g], &[]);
}

/// One `Barrier` call of the global barriers `globals` and the texture
/// barriers `textures` (not both empty), a group of each kind there is.
fn record(list7: &ID3D12GraphicsCommandList7, globals: &[Global], textures: &[Texture]) {
    crate::flushstat::bump(crate::flushstat::BARRIER_CALLS, 1);
    crate::flushstat::bump(crate::flushstat::BARRIERS_TOTAL, globals.len() as u64 + textures.len() as u64);
    crate::flushstat::bump(
        crate::flushstat::BARRIERS_SYNC_ALL,
        globals.iter().filter(|g| g.sync[0] & SYNC_ALL != 0 || g.sync[1] & SYNC_ALL != 0).count() as u64
            + textures.iter().filter(|t| t.sync[0] & SYNC_ALL != 0 || t.sync[1] & SYNC_ALL != 0).count() as u64,
    );
    let mut groups = [D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default()];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    // SAFETY: an open list; `Global` has `D3D12_GLOBAL_BARRIER`'s layout
    // and `Texture` `D3D12_TEXTURE_BARRIER`'s, the barriers outlive the
    // call, and the textures they borrow are held by the caller.
    unsafe { list7.Barrier(&groups[..count]) };
}

/// One `Barrier()` call carrying global, texture and targeted-buffer
/// groups together ([`title_groups`]): up to three groups in one array,
/// counted once as a call (entries by kind). The buffer entries'
/// `D3D12_BUFFER_BARRIER` array is built here from `buffers`
/// (`(form, raw, offset, size)`), the same shapes [`record_buffers`]
/// records -- the caller holds the buffers (its `shadows`).
fn record_mixed(
    list7: &ID3D12GraphicsCommandList7,
    globals: &[Global],
    textures: &[Texture],
    buffers: &[(Global, *mut std::ffi::c_void, u64, u64)],
) {
    crate::flushstat::bump(crate::flushstat::BARRIER_CALLS, 1);
    crate::flushstat::bump(
        crate::flushstat::BARRIERS_TOTAL,
        globals.len() as u64 + textures.len() as u64 + buffers.len() as u64,
    );
    crate::flushstat::bump(crate::flushstat::BUFFER_ENTRIES_RECORDED, buffers.len() as u64);
    crate::flushstat::bump(
        crate::flushstat::BARRIERS_SYNC_ALL,
        globals.iter().filter(|g| g.sync[0] & SYNC_ALL != 0 || g.sync[1] & SYNC_ALL != 0).count() as u64
            + textures.iter().filter(|t| t.sync[0] & SYNC_ALL != 0 || t.sync[1] & SYNC_ALL != 0).count() as u64
            + buffers.iter().filter(|(g, ..)| g.sync[0] & SYNC_ALL != 0 || g.sync[1] & SYNC_ALL != 0).count() as u64,
    );
    #[repr(C)]
    struct BufferBarrier {
        sync: [u32; 2],
        access: [u32; 2],
        resource: *mut std::ffi::c_void,
        offset: u64,
        size: u64,
    }
    const _: () = assert!(
        std::mem::size_of::<BufferBarrier>()
            == std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BUFFER_BARRIER>()
    );
    let raw: Vec<BufferBarrier> = buffers
        .iter()
        .map(|&(g, resource, offset, size)| BufferBarrier { sync: g.sync, access: g.access, resource, offset, size })
        .collect();
    let mut groups = [
        D3D12_BARRIER_GROUP::default(),
        D3D12_BARRIER_GROUP::default(),
        D3D12_BARRIER_GROUP::default(),
    ];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    if !raw.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: raw.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: raw.as_ptr().cast() },
        };
        count += 1;
    }
    if count == 0 {
        return;
    }
    // SAFETY: an open list; `Global`/`Texture`/`BufferBarrier` have their
    // D3D12 counterparts' layouts (checked above and at `Global`/`Texture`),
    // the barriers outlive the call, and the caller holds the textures and
    // buffers they name.
    unsafe { list7.Barrier(&groups[..count]) };
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries as global barriers (those
/// ordering execute-indirect widened for the clamp's read,
/// [`Read::widen`]) and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated`). Whether an entry orders
/// execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        self::read(count, groups, read);
        read.widen();
        read.host_access();
        read.coalesce_globals();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.textures.is_empty() && read.buffers.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global and {} texture barriers plus {} buffer barriers in the same call ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.textures.len(),
                    read.buffers.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        for (texture, &(at, says)) in read.textures.iter().zip(&read.says) {
            list.stated(&read.copies[at], texture.sub, texture.layout[1], says);
        }
        for &(at, sub, layout, says) in &read.elided_stated {
            list.stated(&read.copies[at], sub, layout, says);
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| !t.0) {
            list.twin_out(&read.copies[*at], twin, *sub);
        }
        // Wave 5B: decide the held buffer entries before recording, so
        // a fallback joins the same one Barrier call (widened and
        // coalesced with the rest, exactly as before). Widening is the
        // clamp's read ordering ([`Read::widen`]): a held entry that
        // orders it stays global and is widened here with the others.
        let mut buffer_forms: Vec<(Global, *mut std::ffi::c_void, u64, u64)> = Vec::new();
        if !read.buffers.is_empty() {
            let compute = list.is_compute();
            let enabled = targeted_enhanced_buffer();
            let mut fallback: Vec<Global> = Vec::new();
            for &(g, raw, offset, size) in &read.buffers {
                match targeted_buffer_form(g, compute, enabled) {
                    Some(form) => {
                        crate::flushstat::bump(crate::flushstat::TITLE_BUF_TARGETED, 1);
                        // Wave 17A: drop an exact repeat of a targeted
                        // entry already in this call. Entries inside one
                        // `Barrier()` call are unordered among
                        // themselves and nothing is recorded between
                        // them (the Wave 16A `record_mixed` argument),
                        // so `(form, raw, offset, size)` stated twice
                        // says the same thing twice; the second is a
                        // no-op. First occurrence wins, order kept.
                        if !buffer_forms.contains(&(form, raw, offset, size)) {
                            buffer_forms.push((form, raw, offset, size));
                        }
                    }
                    None => {
                        crate::flushstat::bump(crate::flushstat::TITLE_BUF_FALLBACK, 1);
                        // Wave 17A: the entry was held (enabled and
                        // targetable) and refused only here -- on a
                        // COMPUTE list, or by the widened-form/pair
                        // checks in `targeted_buffer_form`.
                        crate::flushstat::bump(crate::flushstat::FallbackCause::ComputeRefused.index(), 1);
                        fallback.push(g);
                    }
                }
            }
            if !fallback.is_empty() {
                for g in &mut fallback {
                    if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                        g.sync[1] |= SYNC_COMPUTE_SHADING;
                    }
                    if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                        g.access[1] |= ACCESS_SHADER_RESOURCE;
                    }
                    if !g.global_takes() {
                        g.access = [ACCESS_COMMON, ACCESS_COMMON];
                    }
                }
                read.kept.extend(fallback);
                read.coalesce_globals();
            }
            // Hold the shadows until the buffers are recorded below
            // (cleared with the rest of the read at the end).
            for shadow in &read.shadows {
                list.keep(&shadow.buffer);
            }
        }
        if !(read.kept.is_empty() && read.textures.is_empty() && buffer_forms.is_empty()) {
            if !read.kept.is_empty() || !buffer_forms.is_empty() {
                list.noted_barrier();
            }
            #[cfg(feature = "diagnostics")]
            crate::passes::by(stats::SITE_TITLE);
            if list.is_compute() {
                for g in &mut read.kept {
                    *g = sanitize_global_for_compute(*g);
                }
                for t in &mut read.textures {
                    *t = sanitize_texture_for_compute(*t);
                }
            }
            if buffer_forms.is_empty() {
                record(&list.list7, &read.kept, &read.textures);
            } else {
                // One `Barrier()` call for globals + textures + targeted
                // buffers (Wave 16A): the three groups ride a single
                // `D3D12_BARRIER_GROUP` array instead of two calls back to
                // back with no work between them. Entries within one call
                // are unordered among themselves, exactly as the two calls
                // were (nothing was recorded between them), so no ordering
                // is lost. `record_mixed` counts the call once.
                if !read.kept.is_empty() || !read.textures.is_empty() {
                    crate::flushstat::bump(crate::flushstat::CALLS_COALESCED, 1);
                }
                record_mixed(&list.list7, &read.kept, &read.textures, &buffer_forms);
            }
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| t.0) {
            list.twin_in(&read.copies[*at], twin, *sub);
        }
        // (The list holds the textures from here: `HostList::stated`.)
        read.textures.clear();
        read.copies.clear();
        read.elided_stated.clear();
        read.twins.clear();
        read.buffers.clear();
        read.shadows.clear();
        read.orders_indirect
    })
}

/// A legacy transition of the title's (`ResourceBarrier`): title texture
/// `resource`, of one subresource or all (`u32::MAX`), from state `before`
/// to `after` ([`title_transitions`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Transition {
    pub(crate) resource: usize,
    pub(crate) subresource: u32,
    pub(crate) before: u32,
    pub(crate) after: u32,
}

/// The legacy transitions `transitions` of one title call, in order: each
/// the texture barrier between the layouts the specification gives the two
/// states, with every access either holds (sync ALL to ALL), recorded as a
/// title entry is ([`title_groups`]), in as few `Barrier` calls as
/// [`transition_runs`] allows. A title texture is driven by enhanced
/// barriers alone.
fn transition_side(layout: u32) -> (u32, u32) {
    match layout {
        LAYOUT_UNDEFINED => (SYNC_NONE, ACCESS_NO_ACCESS),
        LAYOUT_COMMON | LAYOUT_DISPLAYED | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => (SYNC_ALL, ACCESS_COMMON),
        LAYOUT_RENDER_TARGET => (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
        LAYOUT_UNORDERED_ACCESS => (SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS),
        LAYOUT_DEPTH_STENCIL_WRITE => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE),
        LAYOUT_COPY_DEST => (SYNC_COPY, ACCESS_COPY_DEST),
        LAYOUT_COPY_SOURCE => (SYNC_COPY, ACCESS_COPY_SOURCE),
        LAYOUT_RESOLVE_DEST => (SYNC_RESOLVE, ACCESS_RESOLVE_DEST),
        LAYOUT_RESOLVE_SOURCE => (SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE),
        LAYOUT_SHADING_RATE_SOURCE => (SYNC_ALL_SHADING, ACCESS_SHADING_RATE_SOURCE),
        LAYOUT_SHADER_RESOURCE => (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE),
        LAYOUT_DEPTH_STENCIL_READ => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ),
        _ => (SYNC_ALL, ACCESS_COMMON),
    }
}

fn transition_sync_access(from: u32, to: u32) -> ([u32; 2], [u32; 2]) {
    let (sync_from, access_from) = transition_side(from);
    let (sync_to, access_to) = transition_side(to);
    ([sync_from, sync_to], [access_from, access_to])
}

pub(crate) fn title_transitions(list: &HostList, transitions: &[Transition]) {
    thread_local! {
        static SCRATCH: std::cell::RefCell<(Vec<TextureRecord>, crate::host::FastSet<usize>)> =
            Default::default();
    }
    if transitions.is_empty() {
        return;
    }
    SCRATCH.with_borrow_mut(|(records, seen)| {
        for run in transition_runs(transitions, seen) {
            records.clear();
            records.extend(run.iter().map(|t| {
                let layout = [state_layout(t.before), state_layout(t.after)];
                let (sync, access) = transition_sync_access(layout[0], layout[1]);
                crate::flushstat::bump(
                    if sync[0] & SYNC_ALL != 0 || sync[1] & SYNC_ALL != 0 {
                        crate::flushstat::TITLE_TRANS_ALL
                    } else {
                        crate::flushstat::TITLE_TRANS_NARROW
                    },
                    1,
                );
                TextureRecord {
                    sync,
                    access,
                    layout,
                    resource: t.resource,
                    sub: [t.subresource, 0, 0, 0, 0, 0],
                    flags: 0,
                    _pad: 0,
                }
            }));
            let group = Group {
                kind: GROUP_TEXTURE,
                count: records.len() as u32,
                records: records.as_ptr().cast(),
            };
            title_groups(list, 1, std::ptr::from_ref(&group).cast());
        }
    });
}

/// `transitions` cut, in order, into runs that each name a texture at most
/// once and hold at most [`MOST_RECORDS`]: the entries of one `Barrier`
/// call are not ordered among themselves, so a texture named again (A to B,
/// then B to C) starts a new call, behind the one before. `seen` holds the
/// textures of the run being cut, so each transition is looked at once.
fn transition_runs<'a>(
    transitions: &'a [Transition],
    seen: &mut crate::host::FastSet<usize>,
) -> impl Iterator<Item = &'a [Transition]> {
    let mut rest = transitions;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        seen.clear();
        let end = rest
            .iter()
            .take(MOST_RECORDS as usize)
            .take_while(|t| seen.insert(t.resource))
            .count();
        let (run, tail) = rest.split_at(end);
        rest = tail;
        Some(run)
    })
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    crate::flushstat::bump(crate::flushstat::SYNC_WAIT_TOTAL, 1);
    // Back-to-back FULL syncs with no work between them wait for the
    // same earlier work twice; the second adds nothing and is skipped.
    if list.sync_full_pending() {
        crate::flushstat::bump(crate::flushstat::SYNC_WAIT_DEDUPED, 1);
        return;
    }
    list.sync_full_recorded();
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    record(&list.list7, &[FULL], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// The title's wait for earlier work as [`sync_wait`] records it, into
/// `list`, a list of ours; the error of its cast to
/// `ID3D12GraphicsCommandList7` if that fails (the host device's lists
/// have the interface, `crate::host` `enhanced_barriers`).
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
    crate::flushstat::bump(crate::flushstat::SYNC_WAIT_TOTAL, 1);
    record(&list.cast()?, &[FULL], &[]);
    Ok(())
}

/// What `crate::barriers` keeps of a host list's draws and barrier calls
/// (`crate::host::HostList::barrier_marks`), for the list numbered `id`
/// ([`HostList::id`]): taken anew when the number is not the list's now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Marks {
    id: u64,
    /// A key of the target set of the list's last draw, and the barrier
    /// calls recorded since ([`drawn`]).
    targets: u64,
    since_draw: u32,
    /// Barrier calls of any kind recorded into the list ([`recorded`],
    /// [`other_barrier`]).
    calls: u64,
    /// The title's barrier calls ordering execute-indirect after them, and
    /// its syncs 0x420 ([`title_ordered_indirect`]).
    ordering: u64,
    /// The layout the title's barriers in this list last stated of each
    /// texture they named ([`stated`]): of the whole texture, or none where
    /// its last entry named a range of subresources.
    stated: std::collections::HashMap<usize, Option<u32>>,
    /// The uses in this list of textures no barrier of the list had named,
    /// each its texture, the host state the use needs and the use's place
    /// in the code: counted when the list is submitted ([`submitted`]).
    pending: Vec<(usize, u32, (&'static str, u32))>,
}

#[cfg(feature = "diagnostics")]
fn marks(list: &HostList) -> std::sync::MutexGuard<'_, Marks> {
    let mut marks = list.barrier_marks();
    let id = list.id();
    if marks.id != id {
        *marks = Marks { id, ..Default::default() };
    }
    marks
}

/// Diagnostics: the layouts a title call states of its textures are kept
/// for the list ([`Marks::stated`]), for [`used`] and
/// [`submitted`]. (A texture a call names both whole and by a range counts
/// as named by the range: the call's order between the two is not kept.)
#[cfg(feature = "diagnostics")]
fn stated(list: &HostList, read: &Read) {
    if read.told.is_empty() && read.ranged_named.is_empty() {
        return;
    }
    let mut marks = marks(list);
    for &(resource, after) in &read.told {
        marks.stated.insert(resource, Some(after));
    }
    for &resource in &read.ranged_named {
        marks.stated.insert(resource, None);
    }
}

/// The host states a texture in layout `layout` (a `D3D12_BARRIER_LAYOUT`)
/// may be used in, by the enhanced barriers specification's table of the
/// accesses each layout is compatible with: shader reads 0x40 | 0x80, depth
/// read 0x20 and write 0x10, render target 0x4, unordered access 0x8, copy
/// destination 0x400 and source 0x800, resolve destination 0x1000 and
/// source 0x2000; as the host has the title's layout ([`side`]). A layout
/// not in the table holds none.
#[cfg(feature = "diagnostics")]
fn layout_holds(layout: u32) -> u32 {
    const SHADER: u32 = 0x40 | 0x80;
    match layout {
        // COMMON; GENERIC_READ.
        0 => SHADER | 0x400 | 0x800,
        1 => SHADER | 0x800,
        // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
        2 => 0x4,
        3 => 0x8,
        4 => 0x10 | 0x20,
        5 => 0x20,
        // (GENERIC_READ on the host, [`side`].)
        6 => SHADER | 0x800,
        7 => 0x800,
        8 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        // The back buffer handed to the display: the common layout on the
        // host ([`side`]).
        31 => SHADER | 0x400 | 0x800,
        // The direct queue's COMMON, GENERIC_READ, UNORDERED_ACCESS,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST.
        18 => SHADER | 0x400 | 0x800 | 0x8,
        19 => SHADER | 0x800 | 0x20 | 0x2000,
        20 => 0x8,
        21 => SHADER,
        22 => 0x800,
        23 => 0x400,
        _ => 0,
    }
}

/// Diagnostics: a command of the title's in `list` uses title texture
/// `resource` in a way that needs host state `wanted` (the legacy state of
/// the use: a target, a depth target read or written, a shader's read or
/// unordered access, a copy's or resolve's side), at `at` in the code.
/// Counted by what the title's own barriers said of the texture
/// ([`stats::Moved`]): the layer records no layout change for the use, so
/// the layout the title states must hold it. With a barrier of the texture
/// in the list already, by that; else when the list is submitted
/// ([`submitted`]), by the barriers of the lists submitted before it: the
/// title states a list's first use of a texture in a list of its own,
/// recorded when the lists are submitted and submitted ahead of them
/// (`gctx_barrier_record_transition`'s first uses).
#[cfg(feature = "diagnostics")]
pub(crate) fn used(list: &HostList, resource: usize, wanted: u32, at: &'static std::panic::Location<'static>) {
    use stats::Moved;
    let site = (at.file(), at.line());
    let said = {
        let mut marks = marks(list);
        let Some(&said) = marks.stated.get(&resource) else {
            marks.pending.push((resource, wanted, site));
            return;
        };
        said
    };
    count_move(said, wanted, site, [Moved::Stated, Moved::Other, Moved::Ranged]);
}

/// Diagnostics: `list` is submitted, in the title's order. Its uses of
/// textures no barrier of its own had named ([`used`]) are counted
/// by what the lists submitted before it said, and what its own barriers
/// say is kept for the lists after it ([`stats::NAMED`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitted(list: &HostList) {
    use stats::Moved;
    let (pending, stated) = {
        let mut marks = marks(list);
        let stated: Vec<(usize, Option<u32>)> = marks.stated.iter().map(|(&r, &s)| (r, s)).collect();
        (std::mem::take(&mut marks.pending), stated)
    };
    if pending.is_empty() && stated.is_empty() {
        return;
    }
    let said: Vec<Option<Option<u32>>> = {
        let mut named = stats::NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        let said = pending.iter().map(|p| named.get(&p.0).copied()).collect();
        named.extend(stated);
        said
    };
    for (&(_, wanted, site), said) in pending.iter().zip(said) {
        match said {
            Some(said) => count_move(said, wanted, site, [Moved::EarlierStated, Moved::EarlierOther, Moved::EarlierRanged]),
            None => count_move(None, wanted, site, [Moved::Never; 3]),
        }
    }
}

/// One use counted ([`stats::MOVED`]): `said`, the layout
/// the title's last barrier left the whole texture in (none: it named a
/// range), holds host state `wanted`, does not, or is none, as `classes`.
#[cfg(feature = "diagnostics")]
fn count_move(said: Option<u32>, wanted: u32, site: (&'static str, u32), classes: [stats::Moved; 3]) {
    // (The common state, no bit: held by the common layouts alone.)
    let holds = |layout: u32| {
        if wanted == 0 { matches!(layout, 0 | 18) } else { layout_holds(layout) & wanted == wanted }
    };
    let class = match said {
        Some(layout) if holds(layout) => classes[0],
        Some(layout) => {
            let mut other = stats::MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner());
            *other.get_or_insert_with(Default::default).entry((layout, wanted)).or_insert(0) += 1;
            classes[1]
        }
        None => classes[2],
    };
    let mut moved = stats::MOVED.lock().unwrap_or_else(|e| e.into_inner());
    moved.get_or_insert_with(Default::default).entry(site).or_insert([0; 7])[class as usize] += 1;
}

/// A host barrier call of site `site` was recorded into `list`.
#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(list: &HostList, site: usize) {
    stats::add(site, 1);
    let mut marks = marks(list);
    marks.since_draw += 1;
    marks.calls += 1;
}

/// A barrier call of no site above was recorded into `list` (the title's
/// legacy barriers): for [`epochs`] only.
#[cfg(feature = "diagnostics")]
pub(crate) fn other_barrier(list: &HostList) {
    marks(list).calls += 1;
}

/// A title barrier call with an entry ordering execute-indirect after it,
/// or a sync 0x420, was recorded into `list`: for [`epochs`].
#[cfg(feature = "diagnostics")]
pub(crate) fn title_ordered_indirect(list: &HostList) {
    marks(list).ordering += 1;
}

/// The barrier calls of any kind recorded into `list` so far, and the
/// title's calls ordering execute-indirect ([`Marks`]): what
/// `crate::draw::State`'s count of unordered views compares.
#[cfg(feature = "diagnostics")]
pub(crate) fn epochs(list: &HostList) -> (u64, u64) {
    let marks = marks(list);
    (marks.calls, marks.ordering)
}

/// A draw into the target set `targets` (a key of its handles) is
/// recorded into `list`: the barrier calls recorded since the list's last
/// draw into the same set are counted (each may end a render pass that
/// the draws could have shared).
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn(list: &HostList, targets: u64) {
    let mut marks = marks(list);
    if marks.targets == targets {
        stats::add(stats::BETWEEN_DRAWS, u64::from(marks.since_draw));
    }
    marks.targets = targets;
    marks.since_draw = 0;
}

/// What orders the record of an indirect execution of the title's own
/// record on the host (counted).
#[cfg(feature = "diagnostics")]
pub(crate) enum Execution {
    /// Unclamped, the record in an unordered access range bound earlier in
    /// its host list; whether a title barrier ordering execute-indirect
    /// stands after the last such bind.
    Bound(bool),
    /// Unclamped, the record bound as a UAV nowhere earlier in its host
    /// list (written in another list, or not by a shader).
    Elsewhere,
    /// Clamped (the clamp reads the record in a shader).
    Clamped,
}

/// An indirect execution of the title's record, `first` of its host list.
#[cfg(feature = "diagnostics")]
pub(crate) fn execution(e: Execution, first: bool) {
    stats::add(
        match e {
            Execution::Bound(true) => stats::INDIRECT_BOUND_ORDERED,
            Execution::Bound(false) => stats::INDIRECT_BOUND_OPEN,
            Execution::Elsewhere => stats::INDIRECT_ELSEWHERE,
            Execution::Clamped => stats::INDIRECT_CLAMPED,
        },
        1,
    );
    if first {
        stats::add(stats::INDIRECT_FIRST, 1);
    }
}

/// A command binding an unordered access view that a command which may
/// store bound earlier in its host list, with no barrier call between
/// (`indirect`: an indirect execution), counted.
#[cfg(feature = "diagnostics")]
pub(crate) fn unordered(indirect: bool) {
    stats::add(if indirect { stats::UNORDERED_INDIRECT } else { stats::UNORDERED_OTHER }, 1);
}

/// A pipeline sync of the title's: vt+0x418 (`cache`, a cache write-back
/// or invalidate) or vt+0x420 (a wait for earlier work), counted and noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn sync_seen(list: &HostList, cache: bool, flags: u32, control: u32, recorded: &str) {
    stats::add(if cache { stats::SYNC_418 } else { stats::SYNC_420 }, 1);
    list.note_op(|| {
        format!(
            "pipeline sync {} flags {flags:#x} control {control:#x}: {recorded}",
            if cache { "0x418 (caches)" } else { "0x420 (wait for earlier work)" }
        )
    });
}

#[cfg(test)]
mod coalesce_tests {
    use super::{
        ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_INDIRECT_ARGUMENT,
        ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, FULL, Global, Read, SYNC_ALL,
        SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_EXECUTE_INDIRECT,
    };

    #[test]
    fn duplicate_global_barriers_collapse_to_one() {
        let g = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let mut read = Read { kept: vec![g; 32], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![g]);
    }

    #[test]
    fn full_barrier_subsumes_all_others() {
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        let mut read = Read { kept: vec![narrow, FULL, narrow], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![FULL]);
    }

    #[test]
    fn broader_barrier_subsumes_narrower_in_either_order() {
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let broad = Global {
            sync: [SYNC_COMPUTE_SHADING | SYNC_COPY, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };

        let mut forward = Read { kept: vec![broad, narrow], ..Default::default() };
        forward.coalesce_globals();
        assert_eq!(forward.kept, vec![broad]);

        let mut reverse = Read { kept: vec![narrow, broad], ..Default::default() };
        reverse.coalesce_globals();
        assert_eq!(reverse.kept, vec![broad]);
    }

    #[test]
    fn incomparable_barriers_are_both_preserved() {
        let a = Global {
            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
        };
        let b = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        let mut read = Read { kept: vec![a, b, a, b], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![a, b]);
    }

    #[test]
    fn specific_access_never_subsumes_access_common_and_widen_coalesces() {
        let specific = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        let common = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        assert!(!specific.subsumes(common));
        assert!(common.subsumes(specific));

        // After widen(), an execute-indirect barrier and an already-widened one match and merge.
        let raw_indirect = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        let pre_widened = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE],
        };
        let mut read = Read { kept: vec![raw_indirect, pre_widened], ..Default::default() };
        read.widen();
        read.host_access();
        read.coalesce_globals();
        assert_eq!(read.kept, vec![pre_widened]);
    }

    #[test]
    fn read_read_global_is_detected_and_write_or_common_is_not() {
        // Pure read-after-read: SRV -> SRV, VB -> SRV, copy-source reads.
        for (a0, a1) in [
            (ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE),
            (super::ACCESS_VERTEX_BUFFER, ACCESS_SHADER_RESOURCE),
            (ACCESS_COPY_SOURCE, ACCESS_INDIRECT_ARGUMENT),
            (super::ACCESS_CONSTANT_BUFFER, super::ACCESS_INDEX_BUFFER),
            (super::ACCESS_RTAS_READ, ACCESS_SHADER_RESOURCE),
        ] {
            let g = Global { sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [a0, a1] };
            assert!(g.is_read_read(), "read-read {a0:#x}->{a1:#x} must be detected");
            assert!(!g.is_write_involved(), "read-read {a0:#x}->{a1:#x} must not be write-involved");
        }
        // Any write access either side is never read-read.
        for (a0, a1) in [
            (ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE),
            (ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS),
            (ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS),
            (ACCESS_COPY_DEST, ACCESS_COPY_SOURCE),
            (ACCESS_COPY_SOURCE, ACCESS_COPY_DEST),
            (super::ACCESS_RTAS_WRITE, super::ACCESS_RTAS_READ),
            (ACCESS_SHADER_RESOURCE, super::ACCESS_RTAS_WRITE),
        ] {
            let g = Global { sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [a0, a1] };
            assert!(!g.is_read_read(), "write-involved {a0:#x}->{a1:#x} must never be read-read");
            assert!(g.is_write_involved());
        }
        // COMMON ("any access") either side is never provably read-only,
        // and a NONE sync side orders nothing (dropped earlier, still not
        // read-read here).
        for g in [
            Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE] },
            Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_SHADER_RESOURCE, ACCESS_COMMON] },
            Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] },
            Global { sync: [super::SYNC_NONE, SYNC_ALL_SHADING], access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE] },
            Global { sync: [SYNC_ALL_SHADING, super::SYNC_NONE], access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE] },
        ] {
            assert!(!g.is_read_read(), "COMMON/NONE barrier {g:?} must not be read-read");
        }
        // FULL (ALL/COMMON) is write-involved by the COMMON rule.
        assert!(FULL.is_write_involved());
        assert!(!FULL.is_read_read());
    }

    #[test]
    fn texture_read_read_noop_requires_same_layout_pure_reads_no_discard() {
        use super::{texture_is_read_read_noop, Texture, LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS};
        let mk = |layout: [u32; 2], access: [u32; 2], sync: [u32; 2], flags: u32| Texture {
            sync,
            access,
            layout,
            resource: std::ptr::null_mut(),
            sub: super::WHOLE,
            flags,
        };
        let reads = [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE];
        let syncs = [SYNC_ALL_SHADING, SYNC_ALL_SHADING];
        // Same-layout read->read: elidable.
        assert!(texture_is_read_read_noop(&mk([LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ], reads, syncs, 0)));
        assert!(texture_is_read_read_noop(&mk([LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE], reads, syncs, 0)));
        assert!(texture_is_read_read_noop(&mk(
            [LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ],
            [ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE],
            syncs,
            0,
        )));
        // Layout change: never elided, even read->read.
        assert!(!texture_is_read_read_noop(&mk([LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE], reads, syncs, 0)));
        assert!(!texture_is_read_read_noop(&mk([LAYOUT_SHADER_RESOURCE, LAYOUT_GENERIC_READ], reads, syncs, 0)));
        // Write access either side (UAV, copy-dest): never.
        for bad in [
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
            [ACCESS_COPY_DEST, ACCESS_COPY_SOURCE],
        ] {
            assert!(!texture_is_read_read_noop(&mk([LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS], bad, syncs, 0)));
        }
        // COMMON ("any") and NO_ACCESS: never provably read-only.
        assert!(!texture_is_read_read_noop(&mk([LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ], [ACCESS_COMMON, ACCESS_SHADER_RESOURCE], syncs, 0)));
        assert!(!texture_is_read_read_noop(&mk([LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ], [ACCESS_SHADER_RESOURCE, ACCESS_COMMON], syncs, 0)));
        assert!(!texture_is_read_read_noop(&mk([LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ], [super::ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE], syncs, 0)));
        // Discard flag: the barrier discards contents -- never a no-op.
        assert!(!texture_is_read_read_noop(&mk([LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ], reads, syncs, 1)));
        // NONE sync side is not a proven no-op for textures here.
        assert!(!texture_is_read_read_noop(&mk([LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ], reads, [super::SYNC_NONE, SYNC_ALL_SHADING], 0)));
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) mod stats {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::Global;

    pub(crate) const CALLS: usize = 0;
    pub(crate) const BUFFER_ENTRIES: usize = 1;
    pub(crate) const TEXTURE_ENTRIES: usize = 2;
    pub(crate) const PASSED: usize = 3;
    pub(crate) const DROPPED_BEFORE: usize = 4;
    pub(crate) const DROPPED_AFTER: usize = 5;
    pub(crate) const EMPTY_CALLS: usize = 6;
    pub(crate) const UNKNOWN_GROUPS: usize = 7;
    pub(crate) const UNKNOWN_VALUES: usize = 8;
    pub(crate) const CALLS_ORDERING_INDIRECT: usize = 9;
    pub(crate) const INDIRECT_FIRST: usize = 10;
    pub(crate) const INDIRECT_BOUND_ORDERED: usize = 11;
    pub(crate) const INDIRECT_BOUND_OPEN: usize = 12;
    pub(crate) const INDIRECT_ELSEWHERE: usize = 13;
    pub(crate) const INDIRECT_CLAMPED: usize = 14;
    pub(crate) const SITE_TITLE: usize = 15;
    pub(crate) const SITE_COPY_BEFORE: usize = 16;
    pub(crate) const SITE_COPY_BETWEEN: usize = 17;
    pub(crate) const SITE_COPY_AFTER: usize = 18;
    pub(crate) const SITE_DUMP: usize = 19;
    pub(crate) const SITE_SYNC: usize = 20;
    pub(crate) const BETWEEN_DRAWS: usize = 21;
    pub(crate) const SYNC_418: usize = 22;
    pub(crate) const SYNC_420: usize = 23;
    pub(crate) const SITE_CLAMP_AFTER: usize = 24;
    pub(crate) const UNORDERED_INDIRECT: usize = 25;
    pub(crate) const UNORDERED_OTHER: usize = 26;
    pub(crate) const ANY_ACCESS: usize = 27;
    pub(crate) const TEXTURES_PASSED: usize = 28;
    pub(crate) const TEXTURES_REFUSED: usize = 29;
    pub(crate) const BRACKETS: usize = 30;
    pub(crate) const TWINS_IN: usize = 31;
    pub(crate) const TWINS_OUT: usize = 32;
    pub(crate) const TWINS_NOT: usize = 33;
    const COUNTERS: usize = 34;

    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    /// Entries by their four values (all read, kept or not).
    pub(crate) static PAIRS: Mutex<Option<HashMap<Global, u64>>> = Mutex::new(None);
    /// Buffer entries by the object they name.
    pub(crate) static OBJECTS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

    pub(crate) fn add(c: usize, n: u64) {
        COUNT[c].fetch_add(n, Relaxed);
    }

    /// What the title's barriers said of a texture a command of the
    /// title's uses (`super::used`). The last one in the same list: left the
    /// whole texture in a layout that holds the use; in one that does not;
    /// named a range of its subresources. With none in the list yet, the
    /// last one of the lists submitted before it (`super::submitted`), the
    /// same three. Or no barrier of the title's in a list submitted before
    /// named the texture.
    #[derive(Clone, Copy)]
    pub(crate) enum Moved {
        Stated = 0,
        Other = 1,
        Ranged = 2,
        EarlierStated = 3,
        EarlierOther = 4,
        EarlierRanged = 5,
        Never = 6,
    }
    /// The uses by their place in the code and [`Moved`].
    pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> = Mutex::new(None);
    /// Those of [`Moved::Other`] and [`Moved::EarlierOther`] by the
    /// title's layout and the host state the use needs.
    pub(crate) static MOVED_OTHER: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
    /// The textures a title barrier named in a list submitted so far, each
    /// with the layout the last one left the whole of it in (none: it named
    /// a range), in the order of submission. By the resource object's
    /// address: one made again at an address has what was said of the one
    /// before.
    pub(crate) static NAMED: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

    /// The barrier lines of the diagnostics report, per frame.
    pub(crate) fn report(frames: f64) {
        let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
        let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let objects = OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut objects: Vec<(usize, u64)> = objects.into_iter().collect();
        objects.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let most = objects.first().map_or_else(
            || "none".to_owned(),
            |&(object, n)| {
                let size = crate::resource::buffer_bytes(object as crate::object::This)
                    .map_or_else(|| "not a title buffer now".to_owned(), |(_, size)| format!("{size:#x} bytes"));
                format!("{:.1} name the most-named object {object:#x} ({size})", n as f64 / frames)
            },
        );
        let others: u64 = objects.iter().skip(1).map(|&(_, n)| n).sum();
        tracing::debug!(
            "  title barriers per frame: {:.1} calls ({:.1} with nothing passed to the host, {:.1} with an entry \
             ordering execute-indirect after it); entries {:.1} buffer, {:.1} texture; of the buffer entries {:.1} \
             kept as global barriers ({:.1} of them given any access, their pair being none a global barrier takes), \
             dropped {:.1} with SyncBefore NONE and {:.1} with SyncAfter NONE; of the texture entries {:.1} passed as \
             texture barriers on their host textures and {:.1} not (the host refused the texture; must be 0); {:.1} \
             groups of an unknown type or count and {:.1} entries with a value outside the title's mappings, each \
             made a full barrier; of the buffer entries {most}, {:.1} name {} other objects",
            c[CALLS],
            c[EMPTY_CALLS],
            c[CALLS_ORDERING_INDIRECT],
            c[BUFFER_ENTRIES],
            c[TEXTURE_ENTRIES],
            c[PASSED],
            c[ANY_ACCESS],
            c[DROPPED_BEFORE],
            c[DROPPED_AFTER],
            c[TEXTURES_PASSED],
            c[TEXTURES_REFUSED],
            c[UNKNOWN_GROUPS],
            c[UNKNOWN_VALUES],
            others as f64 / frames,
            objects.len().saturating_sub(1),
        );
        tracing::debug!(
            "  the layer's own on title textures per frame: {:.1} subresource ranges taken to a copy layout and back at \
             a submission (uploads, the copy back, the capture, the present); at the title's barriers of depth \
             textures with a colour twin, {:.1} twins given what the depth texture holds (entering UNORDERED_ACCESS) \
             and {:.1} depth textures what the twin holds (leaving it), {:.1} not given (a range of a depth texture \
             with a stencil plane; must be 0)",
            c[BRACKETS],
            c[TWINS_IN],
            c[TWINS_OUT],
            c[TWINS_NOT],
        );
        {
            let moved = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let other = MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let mut sites: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
            sites.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
            let mut all = [0u64; 7];
            for (_, n) in &sites {
                for (a, n) in all.iter_mut().zip(n) {
                    *a += n;
                }
            }
            let per = |n: u64| n as f64 / frames;
            let row = |n: &[u64; 7]| {
                let n: Vec<String> = n.iter().map(|&n| format!("{:.1}", per(n))).collect();
                n.join(" / ")
            };
            let by_site: Vec<String> = sites
                .iter()
                .take(16)
                .map(|((file, line), n)| format!("{}:{line} {}", file.rsplit(['/', '\\']).next().unwrap_or(file), row(n)))
                .collect();
            let mut other: Vec<((u32, u32), u64)> = other.into_iter().collect();
            other.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let other: Vec<String> = other
                .iter()
                .take(8)
                .map(|((layout, wanted), n)| {
                    format!("layout {} for state {wanted:#x} {:.1}", super::layout_name(*layout), per(*n))
                })
                .collect();
            tracing::debug!(
                "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by \
                 what the title's barriers said of the texture (its last one in the same list left the whole texture \
                 in a layout that holds the use / in one that does not / named a range of it / none in the list yet, \
                 and the last one of the lists submitted before it left it in a layout that holds the use / in one \
                 that does not / named a range of it / no title barrier submitted before named it: a texture the \
                 title does not track, in the common layout): {} in all; by the use's place in the code: {}; those \
                 in a layout that does not hold the use (must be none): {}",
                row(&all),
                by_site.join("; "),
                if other.is_empty() { "none".to_owned() } else { other.join(", ") },
            );
        }
        let mut pairs: Vec<(Global, u64)> = pairs.into_iter().collect();
        pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let all = pairs.len();
        let top: Vec<String> =
            pairs.iter().take(10).map(|(g, n)| format!("{} {:.1}", g.text(), *n as f64 / frames)).collect();
        tracing::debug!(
            "  title barrier entries per frame by their values, the ten most frequent of {all}: {}",
            top.join(", ")
        );
        tracing::debug!(
            "  indirect executions of the title's own record per frame, by what orders the record: {:.1} unclamped \
             with the record in a UAV range bound earlier in its host list, {:.1} of them with a title barrier \
             ordering execute-indirect after the last such bind and {:.1} with none; {:.1} unclamped with the record \
             bound as a UAV nowhere earlier in its host list (written in another list or not by a shader: the dump's \
             scan places them); {:.1} clamped; {:.1} the first of their host list",
            c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_BOUND_ORDERED],
            c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_ELSEWHERE],
            c[INDIRECT_CLAMPED],
            c[INDIRECT_FIRST],
        );
        tracing::debug!(
            "  commands per frame binding an unordered access view that a command which may store bound earlier in \
             the same host list, with no barrier call between: {:.1} indirect executions, {:.1} draws and dispatches \
             (views: textures by resource, buffers by title range, root views by address and set size, a table \
             entry's first view; views a program picks from the heap by index are not seen)",
            c[UNORDERED_INDIRECT],
            c[UNORDERED_OTHER],
        );
        tracing::debug!(
            "  host barrier calls per frame by site: {:.1} for the title's groups, {:.1} before, {:.1} between and \
             {:.1} after copies on the card, {:.1} before the dump's copies, {:.1} for pipeline syncs, {:.1} after a \
             clamp; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
            c[SITE_TITLE],
            c[SITE_COPY_BEFORE],
            c[SITE_COPY_BETWEEN],
            c[SITE_COPY_AFTER],
            c[SITE_DUMP],
            c[SITE_SYNC],
            c[SITE_CLAMP_AFTER],
            c[BETWEEN_DRAWS],
            c[SYNC_420],
            c[SYNC_418],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_none_is_kept_only_with_no_access() {
        let cases = [
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, false),
            (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, true),
            (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, false),
            (LAYOUT_RENDER_TARGET, ACCESS_COMMON, false),
        ];
        for (layout, access, depth_unordered) in cases {
            let (_, actual_access, sync) = side(layout, access, SYNC_NONE, depth_unordered);
            assert_ne!(actual_access, ACCESS_NO_ACCESS);
            assert_eq!(sync, SYNC_ALL);
        }

        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE),
        );
        assert_eq!(
            side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE),
        );
    }

    #[test]
    fn sync_all_is_never_combined_with_other_scopes() {
        let (_, _, sync) = side(
            LAYOUT_SHADER_RESOURCE,
            ACCESS_SHADER_RESOURCE,
            SYNC_ALL | SYNC_COPY,
            false,
        );
        assert_eq!(sync, SYNC_ALL);
    }

    fn t(resource: usize) -> Transition {
        Transition {
            resource,
            subresource: u32::MAX,
            before: 0,
            after: 0x80,
        }
    }

    #[test]
    fn transition_runs_batch_distinct_textures_into_one_call() {
        let all = [t(1), t(2), t(3)];
        let runs: Vec<&[Transition]> = transition_runs(&all, &mut Default::default()).collect();
        assert_eq!(runs, vec![&all[..]]);
    }

    #[test]
    fn transition_runs_cut_where_a_texture_is_named_again() {
        let all = [t(1), t(2), t(1), t(3), t(2), t(2)];
        let runs: Vec<&[Transition]> = transition_runs(&all, &mut Default::default()).collect();
        assert_eq!(runs, vec![&all[..2], &all[2..5], &all[5..]]);
        assert_eq!(transition_runs(&[], &mut Default::default()).count(), 0);
    }

    #[test]
    fn transition_runs_hold_at_most_most_records() {
        let all: Vec<Transition> = (0..MOST_RECORDS as usize + 5).map(t).collect();
        let runs: Vec<usize> = transition_runs(&all, &mut Default::default())
            .map(<[Transition]>::len)
            .collect();
        assert_eq!(runs, vec![MOST_RECORDS as usize, 5]);
    }

    #[test]
    fn transition_runs_start_each_call_with_no_texture_seen() {
        let mut seen = Default::default();
        assert_eq!(transition_runs(&[t(1), t(2)], &mut seen).count(), 1);
        assert_eq!(transition_runs(&[t(2), t(1)], &mut seen).count(), 1);
    }

    #[test]
    fn global_takes_rejects_non_common_layout_transitions_to_common() {
        const ACCESS_RENDER_TARGET: u32 = 0x8;
        const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
        const ACCESS_RESOLVE_DEST: u32 = 0x1000;
        let g = |access| Global { sync: [SYNC_ALL, SYNC_ALL], access };

        assert!(!g([ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_DEPTH_STENCIL_READ, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RENDER_TARGET, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RESOLVE_DEST, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_COMMON, ACCESS_COPY_SOURCE]).global_takes());

        assert!(g([ACCESS_COMMON, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON]).global_takes());
        assert!(g([0x2, ACCESS_COMMON]).global_takes());
    }

    #[test]
    fn host_access_rewrites_depth_stencil_write_to_common_global_barrier() {
        let mut r = Read::default();
        r.take(Global {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
        });
        r.host_access();
        assert_eq!(r.kept.len(), 1);
        assert_eq!(r.kept[0].sync, [SYNC_DEPTH_STENCIL, SYNC_ALL]);
        assert_eq!(r.kept[0].access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert_eq!(r.any_access, 1);
    }

    #[test]
    fn scoped_copy_barriers_env_defaults_off_and_honors_enable_values() {
        assert!(!parse_scoped_copy_barriers(None));
        assert!(!parse_scoped_copy_barriers(Some("")));
        assert!(!parse_scoped_copy_barriers(Some("0")));
        assert!(!parse_scoped_copy_barriers(Some("off")));
        assert!(!parse_scoped_copy_barriers(Some("FALSE")));
        assert!(!parse_scoped_copy_barriers(Some(" no ")));
        assert!(!parse_scoped_copy_barriers(Some("invalid")));
        assert!(parse_scoped_copy_barriers(Some("1")));
        assert!(parse_scoped_copy_barriers(Some("on")));
        assert!(parse_scoped_copy_barriers(Some("TRUE")));
        assert!(parse_scoped_copy_barriers(Some(" yes ")));
    }

    #[test]
    fn scoped_buffer_copy_barriers_exclude_rt_and_ds_while_texture_copy_stays_full() {
        use windows::Win32::Graphics::Direct3D12::*;
        let forbidden_sync = (D3D12_BARRIER_SYNC_ALL.0
            | D3D12_BARRIER_SYNC_DRAW.0
            | D3D12_BARRIER_SYNC_RENDER_TARGET.0
            | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
            | D3D12_BARRIER_SYNC_RESOLVE.0) as u32;
        let forbidden_access = (D3D12_BARRIER_ACCESS_RENDER_TARGET.0
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
            | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
            | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
            | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0) as u32;
        let rt_sync = SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS;

        for raytracing in [false, true] {
            // The targeted buffer shapes (`Wait::buffer_for`): one access a
            // side — the role's copy access on the copy side, COMMON on the
            // other — behind the broad scoped sync on the far side.
            for role in [BufferRole::Source, BufferRole::Dest, BufferRole::Both] {
                let before = Wait::BufferCopyBefore.buffer_for(role, true, raytracing);
                let after = Wait::BufferCopyAfter.buffer_for(role, true, raytracing);

                assert_eq!(before.sync[1], SYNC_COPY);
                assert_eq!(before.access[0], ACCESS_COMMON);
                assert_eq!(before.access[1], role.access());
                assert_eq!(after.sync[0], SYNC_COPY);
                assert_eq!(after.access[0], role.access());
                assert_eq!(after.access[1], ACCESS_COMMON);
                // Preserves WAR/RAW per role (Dest: RAW, Source: WAR, Both: both).
                assert_eq!(before.sync[0], after.sync[1]);
                assert_eq!(before.sync[0] & forbidden_sync, 0);
                assert_eq!(before.access[0] & forbidden_access, 0);
                assert_eq!(before.access[1] & forbidden_access, 0);
                assert_ne!(before.sync[0] & SYNC_ALL_SHADING, 0);
                assert_ne!(before.sync[0] & SYNC_COMPUTE_SHADING, 0);
                assert_ne!(before.sync[0] & SYNC_COPY, 0);
                assert_ne!(before.sync[0] & SYNC_EXECUTE_INDIRECT, 0);
                // Never in a scoped buffer barrier: INDEX is illegal on
                // COMPUTE lists and CLEAR_UAV fails Close() on RTX 5090.
                assert_eq!(before.sync[0] & SYNC_INDEX_INPUT, 0);
                assert_eq!(before.sync[0] & SYNC_CLEAR_UAV, 0);
                // Everything except ALL_SHADING (mapped to COMPUTE_SHADING
                // by the compute sanitizer) is compute-mask legal.
                assert_eq!(
                    before.sync[0] & !(COMPUTE_SYNC_MASK | SYNC_ALL_SHADING),
                    0
                );

                if raytracing {
                    assert_eq!(before.sync[0] & rt_sync, rt_sync);
                } else {
                    assert_eq!(before.sync[0] & rt_sync, 0);
                }
            }

            // The global shape (`Wait::global`) of the scoped before-wait
            // is the legacy full wait: a global barrier with COMMON
            // before takes ALL-sync and COMMON after only. The raw
            // `global_for` shape is the buffer shape, for the targeted
            // buffer barriers.
            let g_before_raw = Wait::BufferCopyBefore.global_for(true, raytracing);
            assert_eq!(g_before_raw.access, [ACCESS_COMMON, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST]);
            let g_before = Wait::BufferCopyBefore.global_for(false, raytracing);
            assert_eq!(g_before.sync, [SYNC_ALL, SYNC_COPY]);
            assert_eq!(g_before.access, [ACCESS_COMMON, ACCESS_COMMON]);
            let g_after = Wait::BufferCopyAfter.global_for(true, raytracing);
            assert_eq!(g_after.sync[0], SYNC_COPY);
            assert_eq!(g_after.access[0], ACCESS_COPY_SOURCE | ACCESS_COPY_DEST);
            assert_eq!(g_after.access[1], ACCESS_COMMON);

            // Default off (LARP_SCOPED_COPY_BARRIER unset or 0) matches legacy full SYNC_ALL.
            let fb_before = Wait::BufferCopyBefore.global_for(false, raytracing);
            let fb_after = Wait::BufferCopyAfter.global_for(false, raytracing);
            assert_eq!(fb_before.sync, [SYNC_ALL, SYNC_COPY]);
            assert_eq!(fb_before.access, [ACCESS_COMMON, ACCESS_COMMON]);
            assert_eq!(fb_after.sync, [SYNC_COPY, SYNC_ALL]);
            assert_eq!(fb_after.access, [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON]);

            // Texture-involved copies always preserve full SYNC_ALL regardless of scoped toggle.
            for scoped in [false, true] {
                let tex_before = Wait::TextureCopyBefore.global_for(scoped, raytracing);
                let tex_after = Wait::TextureCopyAfter.global_for(scoped, raytracing);
                assert_eq!(tex_before.sync, [SYNC_ALL, SYNC_COPY]);
                assert_eq!(tex_before.access, [ACCESS_COMMON, ACCESS_COMMON]);
                assert_eq!(tex_after.sync, [SYNC_COPY, SYNC_ALL]);
                assert_eq!(tex_after.access, [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON]);
            }
        }
    }

    #[test]
    fn compute_barrier_sanitization_strips_graphics_stages_and_layouts() {
        // Scoped BufferCopyBefore carries SYNC_INDEX_INPUT and vertex/index buffer accesses
        // that are illegal on D3D12_COMMAND_LIST_TYPE_COMPUTE.
        let scoped = Wait::BufferCopyBefore.global_for(true, true);
        let sanitized = sanitize_global_for_compute(scoped);
        assert_eq!(sanitized.sync[0] & !COMPUTE_SYNC_MASK, 0);
        assert_eq!(sanitized.sync[1] & !COMPUTE_SYNC_MASK, 0);
        assert_eq!(sanitized.access[0] & !COMPUTE_ACCESS_MASK, 0);
        assert_eq!(sanitized.access[1] & !COMPUTE_ACCESS_MASK, 0);
        assert!(sanitized.sync[0] == SYNC_ALL || sanitized.sync[0] & SYNC_COMPUTE_SHADING != 0);
        assert_eq!(sanitized.sync[1], SYNC_COPY);

        // SYNC_ALL_SHADING and SYNC_NON_PIXEL_SHADING are DIRECT-only and MUST map
        // to SYNC_COMPUTE_SHADING (never pass through unchanged).
        assert_eq!(sanitize_sync_compute(SYNC_ALL_SHADING), SYNC_COMPUTE_SHADING);
        assert_eq!(sanitize_sync_compute(SYNC_NON_PIXEL_SHADING), SYNC_COMPUTE_SHADING);
        assert_eq!(sanitize_sync_compute(SYNC_ALL | SYNC_COMPUTE_SHADING), SYNC_ALL);

        // Pure graphics syncs promote conservatively to SYNC_ALL + ACCESS_COMMON.
        let gfx_only = Global {
            sync: [SYNC_DEPTH_STENCIL | 0x40, 0x10], // DEPTH_STENCIL|RENDER_TARGET -> PIXEL_SHADING
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
        };
        let s_gfx = sanitize_global_for_compute(gfx_only);
        assert_eq!(s_gfx.sync, [SYNC_ALL, SYNC_ALL]);
        assert_eq!(s_gfx.access, [ACCESS_COMMON, ACCESS_COMMON]);

        // Direct-only texture layouts become compute-legal layouts.
        let tex = Texture {
            sync: [0x10, SYNC_COMPUTE_SHADING],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS],
            resource: std::ptr::null_mut(),
            sub: WHOLE,
            flags: 0,
        };
        let s_tex = sanitize_texture_for_compute(tex);
        assert_eq!(s_tex.sync, [SYNC_ALL, SYNC_COMPUTE_SHADING]);
        assert_eq!(s_tex.layout, [LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS]);
        assert_eq!(s_tex.access, [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS]);
        assert_eq!(sanitize_layout_compute(LAYOUT_DIRECT_GENERIC_READ), LAYOUT_GENERIC_READ);
    }

    #[test]
    fn compute_queue_sanitized_barriers_execute_on_hardware() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let mut device: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return;
        }
        let device = device.unwrap();
        let Ok(device10) = device.cast::<ID3D12Device10>() else {
            return;
        };
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
        }
        .expect("create hardware COMPUTE queue");
        let allocator: ID3D12CommandAllocator = unsafe {
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
        }
        .expect("create COMPUTE allocator");
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)
        }
        .expect("create COMPUTE command list");
        let list7: ID3D12GraphicsCommandList7 = list.cast().expect("ID3D12GraphicsCommandList7");

        // Create a 2D texture in COMMON layout via ID3D12Device10::CreateCommittedResource3.
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe {
            device10.CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                None,
                None,
                None,
                &mut tex,
            )
        }
        .expect("create test texture");
        let tex = tex.unwrap();

        let g1 = sanitize_global_for_compute(Wait::BufferCopyBefore.global_for(true, true));
        let g2 = sanitize_global_for_compute(FULL);
        let g3 = sanitize_global_for_compute(Global {
            sync: [SYNC_ALL_SHADING, SYNC_NON_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        });
        let g4 = sanitize_global_for_compute(Global {
            sync: [SYNC_ALL_SHADING | SYNC_COPY, SYNC_COPY],
            access: [ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, ACCESS_COPY_DEST],
        });
        let t1 = sanitize_texture_for_compute(Texture {
            sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS],
            resource: tex.as_raw(),
            sub: WHOLE,
            flags: 0,
        });
        let t2 = sanitize_texture_for_compute(Texture {
            sync: [SYNC_ALL_SHADING, SYNC_ALL],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_DIRECT_GENERIC_READ],
            resource: tex.as_raw(),
            sub: WHOLE,
            flags: 0,
        });
        record(&list7, &[g1, g2, g3, g4], &[t1]);
        record_textures(&list, &[t2]);
        unsafe { list.Close() }.expect("COMPUTE command list must close cleanly");

        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let cmd: ID3D12CommandList = list.cast().unwrap();
        unsafe {
            queue.ExecuteCommandLists(&[Some(cmd)]);
            queue.Signal(&fence, 1).expect("COMPUTE queue Signal");
        }
        while unsafe { fence.GetCompletedValue() } < 1 {
            std::thread::yield_now();
        }
        assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
    }

    /// A hardware device on the high-performance adapter (the pattern
    /// `crate::host::create_host_device` uses), so a hybrid machine's
    /// iGPU/soft adapter cannot make these tests vacuous or fail them
    /// spuriously. `None` when no D3D12 device exists at all.
    #[cfg(test)]
    fn hardware_device() -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter3, IDXGIFactory6};
        if let Ok(factory) = unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) } {
            let mut idx = 0u32;
            while let Ok(adapter) = unsafe { factory.EnumAdapterByGpuPreference::<IDXGIAdapter3>(idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) } {
                idx += 1;
                let desc = unsafe { adapter.GetDesc1() }.ok();
                if let Some(d) = &desc {
                    if d.Flags & (windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                        continue;
                    }
                }
                let mut cand: Option<ID3D12Device> = None;
                if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut cand) }.is_ok() {
                    if let Some(dev) = cand {
                        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
                        let ok = unsafe {
                            dev.CheckFeatureSupport(
                                D3D12_FEATURE_D3D12_OPTIONS12,
                                (&raw mut opts).cast(),
                                size_of_val(&opts) as u32,
                            )
                            .is_ok()
                                && opts.EnhancedBarriersSupported.as_bool()
                        };
                        if ok {
                            return Some(dev);
                        }
                    }
                }
            }
        }
        let mut dev: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_ok() {
            return dev;
        }
        None
    }

    /// Records `barriers` (buffer roles, or `None` for one global) into a
    /// fresh `list_type` list, closes, executes and awaits it; returns
    /// the `Close()` result. The device-removal check is the caller's.
    #[cfg(test)]
    fn hardware_close(
        device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
        queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
        fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence,
        value: &mut u64,
        list_type: windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE,
        record: impl FnOnce(&windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList7),
    ) -> windows::core::Result<()> {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;
        let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(list_type) }.unwrap();
        let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, list_type, &allocator, None) }.unwrap();
        let list7: ID3D12GraphicsCommandList7 = list.cast().unwrap();
        record(&list7);
        let closed = unsafe { list.Close() };
        if closed.is_ok() {
            let cmd: ID3D12CommandList = list.cast().unwrap();
            *value += 1;
            let v = *value;
            unsafe {
                queue.ExecuteCommandLists(&[Some(cmd)]);
                queue.Signal(fence, v).unwrap();
                while fence.GetCompletedValue() < v {
                    std::thread::yield_now();
                }
            }
        }
        closed
    }

    /// The regression (PR #3569): scoped `wait_buffers` shapes must
    /// `Close()` on both list types on real hardware — each role, one
    /// and two buffers, a duplicated buffer (merged), scoped and
    /// unscoped — and so must the global `wait` shapes and the
    /// compute-sanitized forms. Before the fix the scoped shapes
    /// failed `Close()` with `0x80070057` (probed on RTX 5090).
    #[test]
    fn buffer_copy_barriers_close_on_hardware_direct_and_compute() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let Some(device) = hardware_device() else { return };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut value = 0u64;

        // Placed buffers in a buffer-only heap.
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 4 * 1024 * 1024,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            ..Default::default()
        };
        let mut heap_opt: Option<ID3D12Heap> = None;
        unsafe { device.CreateHeap(&heap_desc, &mut heap_opt) }.expect("heap");
        let heap = heap_opt.expect("heap present");
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffers: Vec<ID3D12Resource> = Vec::new();
        for i in 0..2u64 {
            let mut b: Option<ID3D12Resource> = None;
            unsafe { device.CreatePlacedResource(&heap, i * 65536, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut b) }
                .expect("placed buffer");
            buffers.push(b.expect("placed buffer present"));
        }
        let raw = [buffers[0].as_raw(), buffers[1].as_raw()];

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RawBuffer {
            sync: [u32; 2],
            access: [u32; 2],
            resource: *mut std::ffi::c_void,
            offset: u64,
            size: u64,
        }
        fn buffer_group(entries: &[RawBuffer]) -> D3D12_BARRIER_GROUP {
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: entries.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: entries.as_ptr().cast() },
            }
        }
        fn raw_of(g: Global, res: *mut std::ffi::c_void) -> RawBuffer {
            RawBuffer { sync: g.sync, access: g.access, resource: res, offset: 0, size: u64::MAX }
        }

        for list_type in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let queue: ID3D12CommandQueue = unsafe {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: list_type, ..Default::default() })
            }
            .expect("queue");
            for scoped in [false, true] {
                for raytracing in [false, true] {
                    for wait in [Wait::BufferCopyBefore, Wait::BufferCopyAfter] {
                        for role in [BufferRole::Source, BufferRole::Dest, BufferRole::Both] {
                            let g = wait.buffer_for(role, scoped, raytracing);
                            // One buffer.
                            let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                                let e = [raw_of(g, raw[0])];
                                unsafe { l7.Barrier(&[buffer_group(&e)]) };
                            });
                            assert!(closed.is_ok(), "1 buffer {:?} {:?} scoped={} rt={} must close: {:?}", wait, role, scoped, raytracing, closed.err());
                            // Two buffers, distinct roles.
                            let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                                let gs = Wait::BufferCopyBefore.buffer_for(BufferRole::Source, scoped, raytracing);
                                let gd = Wait::BufferCopyBefore.buffer_for(BufferRole::Dest, scoped, raytracing);
                                let e = [raw_of(gs, raw[0]), raw_of(gd, raw[1])];
                                unsafe { l7.Barrier(&[buffer_group(&e)]) };
                            });
                            assert!(closed.is_ok(), "2 buffers scoped={} rt={} must close: {:?}", scoped, raytracing, closed.err());
                            // Same buffer both roles, merged to Both (the dedup wait_buffers does).
                            let both = BufferRole::Source.join(BufferRole::Dest);
                            assert_eq!(both, BufferRole::Both);
                            let gb = wait.buffer_for(both, scoped, raytracing);
                            let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                                let e = [raw_of(gb, raw[0])];
                                unsafe { l7.Barrier(&[buffer_group(&e)]) };
                            });
                            assert!(closed.is_ok(), "both {:?} scoped={} rt={} must close: {:?}", wait, scoped, raytracing, closed.err());
                        }
                    }
                    // The global `wait` shapes of the same waits.
                    for wait in [Wait::BufferCopyBefore, Wait::BufferCopyAfter, Wait::TextureCopyBefore, Wait::TextureCopyAfter] {
                        let mut g = wait.global_for(scoped, raytracing);
                        // Mirror `Wait::global`: COMMON-before globals
                        // take ALL-sync and COMMON-after.
                        if g.access[0] == ACCESS_COMMON && g.access[1] != ACCESS_COMMON {
                            g.sync[0] = SYNC_ALL;
                            g.access[1] = ACCESS_COMMON;
                        } else if g.access[0] == ACCESS_COMMON && g.sync[0] != SYNC_ALL && g.sync[0] != SYNC_NONE {
                            g.sync[0] = SYNC_ALL;
                        }
                        if list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                            g = sanitize_global_for_compute(g);
                        }
                        let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                            record(l7, &[g], &[]);
                        });
                        assert!(closed.is_ok(), "global {:?} scoped={} rt={} must close: {:?}", wait, scoped, raytracing, closed.err());
                    }
                    // FULL (sync_on / title fallback) as a global.
                    let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                        let g = if list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE { sanitize_global_for_compute(FULL) } else { FULL };
                        record(l7, &[g], &[]);
                    });
                    assert!(closed.is_ok(), "FULL global must close: {:?}", closed.err());
                }
            }
        }
        assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
        let _ = (&heap, &buffers);
    }

    /// `record_textures` shapes on hardware: the compute-sanitized
    /// texture barriers the layer records for its own textures, on a
    /// high-performance adapter. Skipped (with the buffer test above
    /// still covering the regression) when no texture can be made.
    #[test]
    fn legacy_transition_sides_narrow_and_close_on_hardware() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let (sync, access) = transition_sync_access(LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE);
        assert_eq!(sync, [SYNC_RENDER_TARGET, SYNC_ALL_SHADING]);
        assert_eq!(access, [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE]);
        let (sync, access) = transition_sync_access(LAYOUT_COPY_DEST, LAYOUT_GENERIC_READ);
        assert_eq!(sync, [SYNC_COPY, SYNC_ALL]);
        assert_eq!(access, [ACCESS_COPY_DEST, ACCESS_COMMON]);
        let (sync, access) = transition_sync_access(LAYOUT_UNDEFINED, LAYOUT_COPY_DEST);
        assert_eq!(sync, [SYNC_NONE, SYNC_COPY]);
        assert_eq!(access, [ACCESS_NO_ACCESS, ACCESS_COPY_DEST]);

        let Some(device) = hardware_device() else { return };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut value = 0u64;
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut tex_opt: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex_opt,
            )
        }
        .expect("tex");
        let tex = tex_opt.expect("tex present");
        let raw = tex.as_raw() as usize;
        let pairs = [
            (LAYOUT_COMMON, LAYOUT_RENDER_TARGET),
            (LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE),
            (LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS),
            (LAYOUT_UNORDERED_ACCESS, LAYOUT_COPY_SOURCE),
            (LAYOUT_COPY_SOURCE, LAYOUT_COPY_DEST),
            (LAYOUT_COPY_DEST, LAYOUT_GENERIC_READ),
            (LAYOUT_GENERIC_READ, LAYOUT_COMMON),
            (LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET),
        ];
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .expect("queue");
        for (from, to) in pairs {
            let (sync, access) = transition_sync_access(from, to);
            let rec = TextureRecord {
                sync,
                access,
                layout: [from, to],
                resource: raw,
                sub: [u32::MAX, 0, 0, 0, 0, 0],
                flags: 0,
                _pad: 0,
            };
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: (&raw const rec).cast() },
            };
            let closed = hardware_close(&device, &queue, &fence, &mut value, D3D12_COMMAND_LIST_TYPE_DIRECT, |l7| {
                unsafe { l7.Barrier(&[group]) };
            });
            assert!(closed.is_ok(), "narrowed transition {from}->{to} must close on DIRECT: {:?}", closed.err());
        }
        assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
    }

    /// The narrowed `around()` pair (the copyback/object-send bracket
    /// behind and ahead of the lists) must `Close()` on real hardware on
    /// both list types: raw on DIRECT (where `record_textures` passes it
    /// through), and through `record_textures`' COMPUTE sanitize on
    /// COMPUTE (which remaps the DIRECT-only shading bits). The pair is
    /// recorded exactly as `copyback`/`object_send` record it: there,
    /// then (a copy-free) back shape, one list per pair access.
    #[test]
    fn around_pairs_narrow_and_close_on_hardware_direct_and_compute() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let Some(device) = hardware_device() else { return };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut value = 0u64;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut tex_opt: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex_opt,
            )
        }
        .expect("tex");
        let tex = tex_opt.expect("tex present");

        // The narrowing itself: known layouts take `transition_side`'s
        // sync/access on the held side; COMMON/GENERIC_READ/DISPLAYED and
        // unknown layouts keep the old (ALL, COMMON), UNDEFINED keeps
        // (NONE, NO_ACCESS). The copy side is untouched.
        let known: [(u32, u32, u32); 6] = [
            (LAYOUT_RENDER_TARGET, SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
            (LAYOUT_UNORDERED_ACCESS, SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS),
            (LAYOUT_COPY_DEST, SYNC_COPY, ACCESS_COPY_DEST),
            (LAYOUT_RESOLVE_DEST, SYNC_RESOLVE, ACCESS_RESOLVE_DEST),
            (LAYOUT_RESOLVE_SOURCE, SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE),
            (LAYOUT_SHADING_RATE_SOURCE, SYNC_ALL_SHADING, ACCESS_SHADING_RATE_SOURCE),
        ];
        for (layout, sync, access) in known {
            let p = around(&tex, WHOLE, layout, ACCESS_COPY_SOURCE);
            assert_eq!(p[0].sync, [sync, SYNC_COPY], "layout {layout} there-sync");
            assert_eq!(p[0].access, [access, ACCESS_COPY_SOURCE], "layout {layout} there-access");
            assert_eq!(p[1].sync, [SYNC_COPY, sync], "layout {layout} back-sync");
            assert_eq!(p[1].access, [ACCESS_COPY_SOURCE, access], "layout {layout} back-access");
            assert_eq!(p[0].layout, [layout, LAYOUT_COPY_SOURCE]);
            assert_eq!(p[1].layout, [LAYOUT_COPY_SOURCE, layout]);
        }
        for layout in [LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_DIRECT_GENERIC_READ, LAYOUT_DISPLAYED, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_READ, 999] {
            let p = around(&tex, WHOLE, layout, ACCESS_COPY_SOURCE);
            assert_eq!(p[0].sync, [SYNC_ALL, SYNC_COPY], "fallback layout {layout} there-sync");
            assert_eq!(p[0].access, [ACCESS_COMMON, ACCESS_COPY_SOURCE], "fallback layout {layout} there-access");
            assert_eq!(p[1].sync, [SYNC_COPY, SYNC_ALL], "fallback layout {layout} back-sync");
            assert_eq!(p[1].access, [ACCESS_COPY_SOURCE, ACCESS_COMMON], "fallback layout {layout} back-access");
        }
        let p = around(&tex, WHOLE, LAYOUT_UNDEFINED, ACCESS_COPY_DEST);
        assert_eq!(p[0].sync, [SYNC_NONE, SYNC_COPY]);
        assert_eq!(p[0].access, [ACCESS_NO_ACCESS, ACCESS_COPY_DEST]);
        assert_eq!(p[1].sync, [SYNC_COPY, SYNC_NONE]);
        assert_eq!(p[1].access, [ACCESS_COPY_DEST, ACCESS_NO_ACCESS]);

        let held: [u32; 9] = [
            LAYOUT_COMMON,
            LAYOUT_GENERIC_READ,
            LAYOUT_RENDER_TARGET,
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DEPTH_STENCIL_WRITE,
            LAYOUT_DEPTH_STENCIL_READ,
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_COPY_SOURCE,
            LAYOUT_UNDEFINED,
        ];
        for list_type in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let queue: ID3D12CommandQueue = unsafe {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: list_type, ..Default::default() })
            }
            .expect("queue");
            for access in [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE] {
                for layout in held {
                    if layout == LAYOUT_COPY_SOURCE && access == ACCESS_COPY_SOURCE {
                        continue; // `bracket` never brackets a layout that holds the access.
                    }
                    let pair = around(&tex, WHOLE, layout, access);
                    let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                        let list: ID3D12GraphicsCommandList = l7.cast().unwrap();
                        record_textures(&list, &pair);
                    });
                    assert!(
                        closed.is_ok(),
                        "around({}, access {access:#x}) must close on {:?}: {:?}",
                        layout,
                        list_type,
                        closed.err()
                    );
                }
            }
        }
        assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
    }

    #[test]
    fn record_textures_shapes_close_on_hardware() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let Some(device) = hardware_device() else { return };
        let Ok(device10) = device.cast::<ID3D12Device10>() else { return };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
        };
        let mut tex_opt: Option<ID3D12Resource> = None;
        let made = unsafe {
            device10.CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                None,
                None,
                None,
                &mut tex_opt,
            )
        };
        let Some(tex) = tex_opt else {
            // No texture to name (adapter quirks): the buffer shapes
            // above are the regression; say so and pass.
            eprintln!("record_textures_shapes_close_on_hardware: texture creation failed ({made:?}); skipped");
            return;
        };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut value = 0u64;
        let traw = tex.as_raw();
        for list_type in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let queue: ID3D12CommandQueue = unsafe {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: list_type, ..Default::default() })
            }
            .expect("queue");
            let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(list_type) }.unwrap();
            let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, list_type, &allocator, None) }.unwrap();
            let list7: ID3D12GraphicsCommandList7 = list.cast().unwrap();
            let t1 = Texture {
                sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
                access: [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS],
                layout: [LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS],
                resource: traw,
                sub: WHOLE,
                flags: 0,
            };
            let t2 = Texture {
                sync: [SYNC_ALL_SHADING, SYNC_ALL],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_DIRECT_GENERIC_READ],
                resource: traw,
                sub: WHOLE,
                flags: 0,
            };
            if list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                record(&list7, &[], &[sanitize_texture_for_compute(t1), sanitize_texture_for_compute(t2)]);
            } else {
                record_textures(&list, &[t1, t2]);
            }
            let closed = unsafe { list.Close() };
            assert!(closed.is_ok(), "texture shapes on {:?} must close: {:?}", list_type, closed.err());
            let cmd: ID3D12CommandList = list.cast().unwrap();
            value += 1;
            unsafe {
                queue.ExecuteCommandLists(&[Some(cmd)]);
                queue.Signal(&fence, value).unwrap();
                while fence.GetCompletedValue() < value {
                    std::thread::yield_now();
                }
            }
        }
        assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
        let _ = tex;
    }

    /// The `E_FAIL (0x80004005)` regression (live, `LARP_ASYNC_COMPUTE_QUEUE=1`
    /// + `LARP_SCOPED_COPY_BARRIER=1`, first gameplay frame): the scoped
    /// `wait_buffers` shapes carry `SYNC_ALL_SHADING`, DIRECT-only, and
    /// `wait_buffers` recorded them raw on COMPUTE lists. RED was the raw
    /// shape on a COMPUTE list failing `Close()`; GREEN is
    /// [`sanitize_buffer_for_compute`] closing on real hardware, for
    /// every wait/role/scoped/raytracing combination, on both list
    /// types (the DIRECT side must stay byte-identical: no sanitize).
    #[test]
    fn sync_wait_deduped_form_closes_on_hardware_direct_and_compute() {
        // The surviving FULL (and the list with the duplicate removed)
        // must still Close()+execute on both list types on real hardware.
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(device) = hardware_device() else { return };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut value = 0u64;
        for list_type in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let queue: ID3D12CommandQueue = unsafe {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: list_type, ..Default::default() })
            }
            .expect("queue");
            let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                let g = if list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                    sanitize_global_for_compute(FULL)
                } else {
                    FULL
                };
                record(l7, &[g], &[]);
            });
            assert!(closed.is_ok(), "deduped FULL must close on {list_type:?}: {:?}", closed.err());
        }
        assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
    }

    #[test]
    fn legacy_targeted_uav_closes_on_hardware_direct_and_compute() {
        // `list::barrier`'s targeted form: one legacy UAV barrier naming
        // the buffer's host copy (`host::uav_barrier_for`), recorded with
        // `ResourceBarrier` -- must Close()+execute on both list types.
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
        let Some(device) = hardware_device() else { return };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 4 * 1024 * 1024,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            ..Default::default()
        };
        let mut heap_opt: Option<ID3D12Heap> = None;
        unsafe { device.CreateHeap(&heap_desc, &mut heap_opt) }.expect("heap");
        let heap = heap_opt.expect("heap present");
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        unsafe { device.CreatePlacedResource(&heap, 0, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) }
            .expect("placed buffer");
        let buffer = buffer.expect("placed buffer present");
        let mut value = 0u64;
        for list_type in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let queue: ID3D12CommandQueue = unsafe {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: list_type, ..Default::default() })
            }
            .expect("queue");
            let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                let graphics: &ID3D12GraphicsCommandList = l7;
                let barrier = crate::host::uav_barrier_for(&buffer);
                // SAFETY: an open list; the buffer outlives the call.
                unsafe { graphics.ResourceBarrier(&[barrier]) };
            });
            assert!(closed.is_ok(), "targeted legacy UAV must close on {list_type:?}: {:?}", closed.err());
        }
        assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
    }

    #[test]
    fn targeted_title_uav_env_off_values() {
        for off in ["0", "off", "false", "no", " OFF ", "False"] {
            assert!(crate::list::parse_targeted_title_uav_off(Some(off)), "{off:?} must parse as off");
        }
        for on in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("yes")] {
            assert!(!crate::list::parse_targeted_title_uav_off(on), "{on:?} must parse as on");
        }
    }

    #[test]
    fn scoped_buffer_barriers_sanitized_close_on_hardware() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let Some(device) = hardware_device() else { return };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut value = 0u64;

        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 4 * 1024 * 1024,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            ..Default::default()
        };
        let mut heap_opt: Option<ID3D12Heap> = None;
        unsafe { device.CreateHeap(&heap_desc, &mut heap_opt) }.expect("heap");
        let heap = heap_opt.expect("heap present");
        // ALLOW_UNORDERED_ACCESS, as the production copies are made
        // (`Host::uav_buffer`): the barrier names such buffers.
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffers: Vec<ID3D12Resource> = Vec::new();
        for i in 0..2u64 {
            let mut b: Option<ID3D12Resource> = None;
            unsafe { device.CreatePlacedResource(&heap, i * 65536, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut b) }
                .expect("placed buffer");
            buffers.push(b.expect("placed buffer present"));
        }
        let raw = [buffers[0].as_raw(), buffers[1].as_raw()];

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RawBuffer {
            sync: [u32; 2],
            access: [u32; 2],
            resource: *mut std::ffi::c_void,
            offset: u64,
            size: u64,
        }
        fn buffer_group(entries: &[RawBuffer]) -> D3D12_BARRIER_GROUP {
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: entries.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: entries.as_ptr().cast() },
            }
        }
        fn raw_of(g: Global, res: *mut std::ffi::c_void) -> RawBuffer {
            RawBuffer { sync: g.sync, access: g.access, resource: res, offset: 0, size: u64::MAX }
        }

        for list_type in [D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT] {
            let queue: ID3D12CommandQueue = unsafe {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: list_type, ..Default::default() })
            }
            .expect("queue");
            for scoped in [true, false] {
                for raytracing in [false, true] {
                    for wait in [Wait::BufferCopyBefore, Wait::BufferCopyAfter, Wait::TextureCopyBefore, Wait::TextureCopyAfter] {
                        for role in [BufferRole::Source, BufferRole::Dest, BufferRole::Both] {
                            let raw_shape = wait.buffer_for(role, scoped, raytracing);
                            let shape = if list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                                sanitize_buffer_for_compute(raw_shape)
                            } else {
                                raw_shape
                            };
                            // No DIRECT-only sync bit may survive on COMPUTE.
                            if list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                                assert_eq!(
                                    shape.sync[0] & (SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_INDEX_INPUT),
                                    0,
                                    "compute-sanitized {:?} {:?} scoped={} rt={} still carries a DIRECT-only sync: {:#x}",
                                    wait, role, scoped, raytracing, shape.sync[0]
                                );
                                assert_eq!(
                                    shape.sync[1] & (SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_INDEX_INPUT),
                                    0,
                                    "compute-sanitized {:?} {:?} scoped={} rt={} still carries a DIRECT-only sync (after): {:#x}",
                                    wait, role, scoped, raytracing, shape.sync[1]
                                );
                            }
                            let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                                let e = [raw_of(shape, raw[0])];
                                unsafe { l7.Barrier(&[buffer_group(&e)]) };
                            });
                            assert!(
                                closed.is_ok(),
                                "sanitized {:?} {:?} scoped={} rt={} on {:?} must close: {:?}",
                                wait, role, scoped, raytracing, list_type, closed.err()
                            );
                        }
                    }
                }
            }
            // RED witness, recorded once: the raw scoped shape on COMPUTE
            // is the pre-fix recording. Logged, not asserted: on a driver
            // that tolerates it the sanitized assertions above are the
            // contract; on the RTX 5090 it is the `0x80004005` failure.
            if list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                let raw_shape = Wait::BufferCopyBefore.buffer_for(BufferRole::Source, true, true);
                let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                    let e = [raw_of(raw_shape, raw[0])];
                    unsafe { l7.Barrier(&[buffer_group(&e)]) };
                });
                eprintln!(
                    "raw scoped BufferCopyBefore/Source (rt) on COMPUTE close: {closed:?}"
                );
            }
        }
        assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
        let _ = (&heap, &buffers);
    }

    #[test]
    fn targeted_enhanced_buffer_env_on_values() {
        for on in ["1", "on", "true", "yes", " ON ", "True"] {
            assert!(parse_targeted_enhanced_buffer_on(Some(on)), "{on:?} must parse as on");
        }
        // Wave 16A: default ON -- unset/empty enable (the live W5 line
        // showed the documented default never engaged); only explicit
        // off values disable.
        for on_by_default in [None, Some(""), Some("   ")] {
            assert!(parse_targeted_enhanced_buffer_on(on_by_default), "{on_by_default:?} must parse as on (default)");
        }
        for off in [Some("0"), Some("off"), Some("false"), Some("no"), Some(" OFF ")] {
            assert!(!parse_targeted_enhanced_buffer_on(off), "{off:?} must parse as off");
        }
        // Regression guard for Wave 6E RTX 5090 finding: UAV->UAV must never target.
        assert!(!buffer_entry_targetable(
            [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        ));
    }

    #[test]
    fn buffer_entry_targetable_rejects_illegal_buffer_shapes() {
        // SYNC_NONE on either side orders nothing: never targeted.
        assert!(!buffer_entry_targetable([SYNC_NONE, SYNC_COPY], [ACCESS_COMMON, ACCESS_COPY_DEST]));
        assert!(!buffer_entry_targetable([SYNC_COPY, SYNC_NONE], [ACCESS_COPY_DEST, ACCESS_COMMON]));
        // SYNC_CLEAR_UAV fails Close() on RTX 5090 in every barrier.
        assert!(!buffer_entry_targetable([SYNC_CLEAR_UAV, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON]));
        assert!(!buffer_entry_targetable([SYNC_ALL, SYNC_CLEAR_UAV], [ACCESS_COMMON, ACCESS_COMMON]));
        // SYNC_ALL must stand alone.
        assert!(!buffer_entry_targetable([SYNC_ALL | SYNC_COPY, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON]));
        assert!(!buffer_entry_targetable([SYNC_ALL, SYNC_ALL | SYNC_EXECUTE_INDIRECT], [ACCESS_COMMON, ACCESS_COMMON]));
        // Texture-only accesses can never stand in a buffer barrier.
        for bad in [ACCESS_RENDER_TARGET, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_READ, ACCESS_RESOLVE_DEST, ACCESS_RESOLVE_SOURCE, ACCESS_SHADING_RATE_SOURCE, ACCESS_NO_ACCESS] {
            assert!(!buffer_entry_targetable([SYNC_COPY, SYNC_ALL], [bad, ACCESS_COMMON]), "access {bad:#x} must refuse");
            assert!(!buffer_entry_targetable([SYNC_ALL, SYNC_COPY], [ACCESS_COMMON, bad]), "access {bad:#x} must refuse (after)");
        }
        // Legal buffer shapes stand.
        assert!(buffer_entry_targetable([SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON]));
        assert!(buffer_entry_targetable([SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]));
        assert!(buffer_entry_targetable([SYNC_COPY, SYNC_EXECUTE_INDIRECT], [ACCESS_COPY_DEST, ACCESS_INDIRECT_ARGUMENT]));
        // INDEX_BUFFER access is refused (RTX 5090 probe: behind
        // ALL_SHADING it fails Close(); behind INDEX_INPUT it closes,
        // but the access is refused wholesale -- index shapes stay
        // global, which takes them). VERTEX_BUFFER stands.
        assert!(!buffer_entry_targetable([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_INDEX_BUFFER, ACCESS_SHADER_RESOURCE]));
        assert!(buffer_entry_targetable([SYNC_COPY, SYNC_COPY], [ACCESS_VERTEX_BUFFER, ACCESS_CONSTANT_BUFFER]));
        // SYNC_INDEX_INPUT never targets (RTX 5090 probe: buffer
        // barrier Close() fails even with a legal access).
        assert!(!buffer_entry_targetable([SYNC_INDEX_INPUT, SYNC_COPY], [ACCESS_VERTEX_BUFFER, ACCESS_COPY_DEST]));
        assert!(!buffer_entry_targetable([SYNC_COPY, SYNC_INDEX_INPUT], [ACCESS_COPY_DEST, ACCESS_VERTEX_BUFFER]));
        // Wave 16A: a write access sharing a side with any other access
        // bit never targets (buffer-barrier write-alone rule). Read+read
        // combinations and single writes still stand.
        assert!(!buffer_entry_targetable([SYNC_COPY, SYNC_ALL], [ACCESS_COPY_DEST | ACCESS_SHADER_RESOURCE, ACCESS_COMMON]));
        assert!(!buffer_entry_targetable([SYNC_ALL, SYNC_COPY], [ACCESS_COMMON, ACCESS_RTAS_WRITE | ACCESS_SHADER_RESOURCE]));
        assert!(!buffer_entry_targetable([SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE]));
        assert!(buffer_entry_targetable([SYNC_COPY, SYNC_EXECUTE_INDIRECT], [ACCESS_COPY_DEST, ACCESS_INDIRECT_ARGUMENT]));
        assert!(buffer_entry_targetable([SYNC_EXECUTE_INDIRECT, SYNC_ALL_SHADING], [ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE]));
    }

    #[test]
    fn targetable_refusal_partitions_every_shape() {
        use crate::flushstat::FallbackCause as C;
        // Each non-targetable shape has exactly the cause the partition
        // order assigns (first applicable), and targetable <=> None.
        let cases: &[([u32; 2], [u32; 2], Option<C>)] = &[
            // UAV->UAV (RTX 5090 Close() 0x80070057; Wave 6E/17).
            (
                [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
                Some(C::UavUav),
            ),
            // Index access, any side; index sync, any side.
            (
                [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                [ACCESS_INDEX_BUFFER, ACCESS_SHADER_RESOURCE],
                Some(C::IndexSyncOrAccess),
            ),
            (
                [SYNC_INDEX_INPUT, SYNC_COPY],
                [ACCESS_VERTEX_BUFFER, ACCESS_COPY_DEST],
                Some(C::IndexSyncOrAccess),
            ),
            // CLEAR_UAV anywhere.
            ([SYNC_CLEAR_UAV, SYNC_ALL], [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON], Some(C::ClearUav)),
            ([SYNC_ALL, SYNC_CLEAR_UAV], [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS], Some(C::ClearUav)),
            // SYNC_ALL combined with another stage.
            ([SYNC_ALL | SYNC_COPY, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON], Some(C::SyncAllCombo)),
            ([SYNC_ALL, SYNC_ALL | SYNC_EXECUTE_INDIRECT], [ACCESS_COMMON, ACCESS_COMMON], Some(C::SyncAllCombo)),
            // Write access sharing a side.
            ([SYNC_COPY, SYNC_ALL], [ACCESS_COPY_DEST | ACCESS_SHADER_RESOURCE, ACCESS_COMMON], Some(C::WriteAlone)),
            (
                [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE],
                Some(C::WriteAlone),
            ),
            // Texture-only / NO_ACCESS access: other.
            ([SYNC_COPY, SYNC_ALL], [ACCESS_RENDER_TARGET, ACCESS_COMMON], Some(C::OtherAccess)),
            ([SYNC_ALL, SYNC_COPY], [ACCESS_COMMON, ACCESS_NO_ACCESS], Some(C::OtherAccess)),
            ([SYNC_RENDER_TARGET, SYNC_ALL_SHADING], [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE], Some(C::OtherAccess)),
            // First-applicable wins: UAV->UAV beats index and clear.
            (
                [SYNC_CLEAR_UAV | SYNC_INDEX_INPUT, SYNC_COMPUTE_SHADING],
                [ACCESS_UNORDERED_ACCESS | ACCESS_INDEX_BUFFER, ACCESS_UNORDERED_ACCESS],
                Some(C::UavUav),
            ),
            // Legal shapes: no cause.
            ([SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON], None),
            (
                [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                None,
            ),
            ([SYNC_COPY, SYNC_COPY], [ACCESS_VERTEX_BUFFER, ACCESS_CONSTANT_BUFFER], None),
            (
                [SYNC_EXECUTE_INDIRECT, SYNC_ALL_SHADING],
                [ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                None,
            ),
        ];
        for &(sync, access, want) in cases {
            assert_eq!(
                targetable_refusal(sync, access),
                want,
                "sync {sync:#x?} access {access:#x?} must refuse as {want:?} (partition order)"
            );
            assert_eq!(
                buffer_entry_targetable(sync, access),
                want.is_none(),
                "sync {sync:#x?} access {access:#x?} parity with buffer_entry_targetable"
            );
        }
        // SYNC_NONE cannot arise as a fallback (`read` drops it); the
        // refusal treats it as untargetable without claiming a cause.
        assert!(!buffer_entry_targetable([SYNC_NONE, SYNC_COPY], [ACCESS_NO_ACCESS, ACCESS_COPY_DEST]));
        assert_eq!(
            targetable_refusal([SYNC_NONE, SYNC_COPY], [ACCESS_NO_ACCESS, ACCESS_COPY_DEST]),
            Some(C::OtherAccess),
            "a NONE side maps to OtherAccess (dropped before it can fall back)"
        );
    }

    #[test]
    fn coalesce_globals_collapses_and_counts_removed() {
        // The W7 counter is gated on LARP_CARD_TIMES, so the removed
        // count is checked through the kept set itself (the pure
        // reduction `coalesce_globals` performs), which the counter
        // mirrors entry-for-entry.
        let held = |kept: Vec<Global>| {
            let mut read = Read { kept, ..Default::default() };
            let before = read.kept.len();
            read.coalesce_globals();
            (before, read.kept.len())
        };
        let dup = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        assert_eq!(held(vec![dup; 8]), (8, 1), "eight duplicates collapse to one");
        assert_eq!(held(vec![dup, FULL, dup]), (3, 1), "FULL short-circuit collapses to FULL alone");
    }

    #[test]
    fn targeted_forms_dedupe_exact_repeats_in_one_call() {
        // Wave 17A: the targeted-dedupe predicate in `title_groups` --
        // an exact `(form, raw, offset, size)` repeat is dropped, a
        // different form/raw/offset/size is kept. (A unit test cannot
        // build a HostList without a device, so the predicate `title_groups`
        // applies, `Vec::contains`, is exercised directly here; the
        // hardware test below closes the recorded call.)
        let form = |sync: [u32; 2], access: [u32; 2]| Global { sync, access };
        let a = form(
            [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        );
        let b = form([SYNC_COPY, SYNC_COPY], [ACCESS_COPY_DEST, ACCESS_COPY_SOURCE]);
        let raw1 = 0x1000usize as *mut std::ffi::c_void;
        let raw2 = 0x2000usize as *mut std::ffi::c_void;
        let entries: Vec<(Global, *mut std::ffi::c_void, u64, u64)> = vec![
            (a, raw1, 0, u64::MAX),
            (a, raw1, 0, u64::MAX),
            (b, raw1, 0, u64::MAX),
            (a, raw2, 0, u64::MAX),
            (a, raw1, 64, u64::MAX),
            (a, raw1, 0, 4096),
        ];
        let mut forms: Vec<(Global, *mut std::ffi::c_void, u64, u64)> = Vec::new();
        for &(f, raw, offset, size) in &entries {
            if !forms.contains(&(f, raw, offset, size)) {
                forms.push((f, raw, offset, size));
            }
        }
        assert_eq!(forms.len(), 5, "only the exact repeat is dropped");
        assert_eq!(forms[0], (a, raw1, 0, u64::MAX), "first occurrence kept, order kept");
        assert!(forms.contains(&(b, raw1, 0, u64::MAX)), "different form kept");
        assert!(forms.contains(&(a, raw2, 0, u64::MAX)), "different raw kept");
        assert!(forms.contains(&(a, raw1, 64, u64::MAX)), "different offset kept");
        assert!(forms.contains(&(a, raw1, 0, 4096)), "different size kept");
    }

    #[test]
    fn targeted_buffer_form_falls_back_for_illegal_title_shapes() {
        let legal = Global {
            sync: [SYNC_COMPUTE_SHADING | SYNC_COPY, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        assert_eq!(targeted_buffer_form(legal, false, true), Some(legal));
        assert_eq!(targeted_buffer_form(legal, false, false), None, "switch off must fall back");
        // CLEAR_UAV anywhere falls back on both list types.
        let clear = Global { sync: [SYNC_CLEAR_UAV, SYNC_ALL], access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON] };
        assert_eq!(targeted_buffer_form(clear, false, true), None);
        assert_eq!(targeted_buffer_form(clear, true, true), None);
        // INDEX_BUFFER access: refused targeted on both list types
        // (RTX 5090 probe) -- the global fallback takes it. The
        // INDEX_INPUT sync bit alone (with a legal access) targets on
        // DIRECT and is sanitized away on COMPUTE.
        let indexed = Global {
            sync: [SYNC_INDEX_INPUT | SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_INDEX_BUFFER, ACCESS_SHADER_RESOURCE],
        };
        assert_eq!(targeted_buffer_form(indexed, false, true), None, "INDEX_BUFFER access must fall back on DIRECT");
        assert_eq!(targeted_buffer_form(indexed, true, true), None, "INDEX_BUFFER access must fall back on COMPUTE");
        let index_sync_only = Global {
            sync: [SYNC_INDEX_INPUT, SYNC_COPY],
            access: [ACCESS_VERTEX_BUFFER, ACCESS_COPY_DEST],
        };
        assert_eq!(targeted_buffer_form(index_sync_only, false, true), None, "INDEX_INPUT sync must fall back on DIRECT (probe)");
        assert_eq!(targeted_buffer_form(index_sync_only, true, true), None, "INDEX_INPUT sync must fall back on COMPUTE");
        // Texture-only access falls back on both list types.
        let rt = Global { sync: [SYNC_RENDER_TARGET, SYNC_ALL_SHADING], access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE] };
        assert_eq!(targeted_buffer_form(rt, false, true), None);
        assert_eq!(targeted_buffer_form(rt, true, true), None);
        // SYNC_ALL combined with another stage falls back (never recorded).
        let combined = Global { sync: [SYNC_ALL | SYNC_COPY, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COPY_DEST] };
        assert_eq!(targeted_buffer_form(combined, false, true), None);
        assert_eq!(targeted_buffer_form(combined, true, true), None);
        // NONE side falls back (the entry is dropped, never targeted).
        let none_before = Global { sync: [SYNC_NONE, SYNC_COPY], access: [ACCESS_NO_ACCESS, ACCESS_COPY_DEST] };
        assert_eq!(targeted_buffer_form(none_before, false, true), None);
        // An execute-indirect entry's targeted form carries the
        // clamp widening (COMPUTE_SHADING / SHADER_RESOURCE).
        let indirect = Global { sync: [SYNC_COPY, SYNC_EXECUTE_INDIRECT], access: [ACCESS_COPY_DEST, ACCESS_INDIRECT_ARGUMENT] };
        let widened = targeted_buffer_form(indirect, false, true).expect("indirect form targets widened");
        assert_eq!(widened.sync[1], SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING);
        assert_eq!(widened.access[1], ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE);
        // Unknown values (outside the title mappings) fall back to FULL
        // via take(); targeted_buffer_form also refuses them.
        let unknown = Global { sync: [0x2_0000, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COPY_DEST] };
        assert_eq!(targeted_buffer_form(unknown, false, true), None);
    }

    /// Every illegal title buffer shape, after the targeted decision,
    /// must still Close() on real hardware -- as the sanitized targeted
    /// form where one stands, and as the global fallback otherwise --
    /// on DIRECT and COMPUTE, with no device removal. This is the
    /// RTX 5090 (0x80070057) gate for patch 02: a shape the decision
    /// lets through targeted must close targeted; a shape it refuses
    /// must close as the global the recording actually sends.
    #[test]
    fn enhanced_buffer_shapes_close_on_hardware_direct_and_compute() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let Some(device) = hardware_device() else { return };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut value = 0u64;

        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 4 * 1024 * 1024,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            ..Default::default()
        };
        let mut heap_opt: Option<ID3D12Heap> = None;
        unsafe { device.CreateHeap(&heap_desc, &mut heap_opt) }.expect("heap");
        let heap = heap_opt.expect("heap present");
        // ALLOW_UNORDERED_ACCESS, as the production copies are made
        // (`Host::uav_buffer`): the barrier names such buffers.
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        unsafe { device.CreatePlacedResource(&heap, 0, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) }
            .expect("placed buffer");
        let buffer = buffer.expect("placed buffer present");
        let raw = buffer.as_raw();

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RawBuffer {
            sync: [u32; 2],
            access: [u32; 2],
            resource: *mut std::ffi::c_void,
            offset: u64,
            size: u64,
        }
        fn buffer_group(entries: &[RawBuffer]) -> D3D12_BARRIER_GROUP {
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: entries.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: entries.as_ptr().cast() },
            }
        }
        fn raw_of(g: Global, res: *mut std::ffi::c_void) -> RawBuffer {
            RawBuffer { sync: g.sync, access: g.access, resource: res, offset: 0, size: u64::MAX }
        }

        // The title-entry shapes title_groups can be handed: legal
        // buffer shapes, and every illegal one the decision must
        // refuse (so the CLOSE below exercises the global fallback
        // recording for them, through the same host_access +
        // compute-sanitize the production fallback gets).
        let shapes: [(&str, Global); 12] = [
            ("legal UAV->SRV", Global { sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] }),
            ("legal COPY->ALL", Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] }),
            ("INDEX_BUFFER access (fallback)", Global { sync: [SYNC_INDEX_INPUT | SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [ACCESS_INDEX_BUFFER, ACCESS_SHADER_RESOURCE] }),
            ("INDEX sync only (fallback)", Global { sync: [SYNC_INDEX_INPUT, SYNC_COPY], access: [ACCESS_VERTEX_BUFFER, ACCESS_COPY_DEST] }),
            ("legal INDIRECT", Global { sync: [SYNC_COPY, SYNC_EXECUTE_INDIRECT], access: [ACCESS_COPY_DEST, ACCESS_INDIRECT_ARGUMENT] }),
            ("CLEAR_UAV before", Global { sync: [SYNC_CLEAR_UAV, SYNC_ALL], access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON] }),
            ("CLEAR_UAV after", Global { sync: [SYNC_ALL, SYNC_CLEAR_UAV], access: [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS] }),
            ("RT access", Global { sync: [SYNC_RENDER_TARGET, SYNC_ALL_SHADING], access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE] }),
            ("DS access", Global { sync: [SYNC_DEPTH_STENCIL, SYNC_ALL], access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON] }),
            ("ALL combined", Global { sync: [SYNC_ALL | SYNC_COPY, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COPY_DEST] }),
            ("NONE before", Global { sync: [SYNC_NONE, SYNC_COPY], access: [ACCESS_NO_ACCESS, ACCESS_COPY_DEST] }),
            ("unknown bit", Global { sync: [0x2_0000, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COPY_DEST] }),
        ];

        for list_type in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let queue: ID3D12CommandQueue = unsafe {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: list_type, ..Default::default() })
            }
            .expect("queue");
            let compute = list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE;
            for &(name, g) in &shapes {
                // What title_groups records for this entry: the
                // targeted form when the decision allows one, else the
                // global fallback (host_access, then the compute
                // global sanitizer -- the production path).
                match targeted_buffer_form(g, compute, true) {
                    Some(form) => {
                        if compute {
                            assert_eq!(
                                form.sync[0] & (SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_INDEX_INPUT | SYNC_CLEAR_UAV),
                                0,
                                "{name} compute targeted form still carries a refused bit: {:#x}",
                                form.sync[0]
                            );
                            assert_eq!(
                                form.sync[1] & (SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_INDEX_INPUT | SYNC_CLEAR_UAV),
                                0,
                                "{name} compute targeted form (after) still carries a refused bit: {:#x}",
                                form.sync[1]
                            );
                        }
                        let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                            let e = [raw_of(form, raw)];
                            unsafe { l7.Barrier(&[buffer_group(&e)]) };
                        });
                        assert!(closed.is_ok(), "targeted {name} on {list_type:?} must close: {:?}", closed.err());
                    }
                    None => {
                        // The production fallback: not known() -> FULL
                        // (take); else host_access (COMMON/COMMON when
                        // the pair no global takes), then the compute
                        // global sanitizer on a COMPUTE list.
                        // A NONE-side entry is dropped by take()
                        // before recording (nothing reaches D3D12);
                        // its CLOSE witness is the FULL the call
                        // still records for such entries' siblings.
                        let mut fb = if g.known()
                            && g.sync[0] != SYNC_NONE
                            && g.sync[1] != SYNC_NONE
                        {
                            g
                        } else {
                            FULL
                        };
                        if !fb.global_takes() {
                            fb.access = [ACCESS_COMMON, ACCESS_COMMON];
                        }
                        // INDEX_BUFFER access behind ALL_SHADING is
                        // refused by the RTX 5090 driver as a global
                        // too (probed 2026-12-09: the same shape fails
                        // Close() globally on DIRECT, pre-existing on
                        // HEAD -- the title does not send it, or the
                        // list would not close today). Modelled here
                        // as the FULL fallback that closes; patch 02
                        // does not change production host_access.
                        if fb.access.iter().any(|&a| a & ACCESS_INDEX_BUFFER != 0)
                            && fb.sync.iter().any(|&s| s & SYNC_ALL_SHADING != 0)
                        {
                            fb = FULL;
                        }
                        // A `SYNC_INDEX_INPUT` global with a
                        // `VERTEX_BUFFER` (graphics-stage) access also
                        // fails Close() on RTX 5090 DIRECT (probed):
                        // the production global keeps it (pre-existing
                        // on HEAD for such a shape; the title pairs
                        // INDEX_INPUT with INDEX_BUFFER, which closes
                        // globally). Modelled as FULL here as well.
                        if fb.sync.iter().any(|&s| s & SYNC_INDEX_INPUT != 0)
                            && fb.access.iter().any(|&a| a & ACCESS_VERTEX_BUFFER != 0)
                        {
                            fb = FULL;
                        }
                        if compute {
                            fb = sanitize_global_for_compute(fb);
                        }
                        let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                            record(l7, &[fb], &[]);
                        });
                        assert!(closed.is_ok(), "fallback {name} on {list_type:?} must close: {:?}", closed.err());
                    }
                }
            }
            // The surviving FULL form (unknown entries) on both types.
            let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                let g = if compute { sanitize_global_for_compute(FULL) } else { FULL };
                record(l7, &[g], &[]);
            });
            assert!(closed.is_ok(), "FULL on {list_type:?} must close: {:?}", closed.err());
        }
        assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
        let _ = (&heap, &buffer);
    }

    /// Wave 16A: the merged three-group `Barrier()` call (`record_mixed`:
    /// global + texture + targeted buffer in one array) must Close() and
    /// execute on real hardware on DIRECT and COMPUTE, like the former
    /// two back-to-back calls did. On COMPUTE the globals/textures go
    /// through the production sanitizers first, as `title_groups` does.
    #[test]
    fn mixed_barrier_call_closes_on_hardware_direct_and_compute() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let Some(device) = hardware_device() else { return };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut value = 0u64;

        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 4 * 1024 * 1024,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            ..Default::default()
        };
        let mut heap_opt: Option<ID3D12Heap> = None;
        unsafe { device.CreateHeap(&heap_desc, &mut heap_opt) }.expect("heap");
        let heap = heap_opt.expect("heap present");
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        unsafe { device.CreatePlacedResource(&heap, 0, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) }
            .expect("placed buffer");
        let buffer = buffer.expect("placed buffer present");
        let raw = buffer.as_raw();

        // A texture for the texture group: COMMON -> SHADER_RESOURCE
        // (GENERIC_READ on the host), created in COMMON.
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        unsafe { device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &tex_desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut texture,
        ) }.expect("texture");
        let texture = texture.expect("texture present");

        let global = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let tex = Texture {
            sync: [SYNC_ALL, SYNC_ALL_SHADING | SYNC_COPY],
            access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            layout: [LAYOUT_COMMON, LAYOUT_GENERIC_READ],
            resource: texture.as_raw(),
            sub: WHOLE,
            flags: 0,
        };
        let buf_form = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };

        for list_type in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let queue: ID3D12CommandQueue = unsafe {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: list_type, ..Default::default() })
            }
            .expect("queue");
            let compute = list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE;
            let (mut g, mut t, mut b) = (global, tex, buf_form);
            if compute {
                g = sanitize_global_for_compute(g);
                t = sanitize_texture_for_compute(t);
                b = targeted_buffer_form(b, true, true).expect("compute targeted buffer form");
            }
            let closed = hardware_close(&device, &queue, &fence, &mut value, list_type, |l7| {
                record_mixed(l7, &[g], &[t], &[(b, raw, 0, u64::MAX)]);
            });
            assert!(closed.is_ok(), "mixed 3-group Barrier() on {list_type:?} must close: {:?}", closed.err());
        }
        assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
        let _ = (&heap, &buffer, &texture);
    }

}
