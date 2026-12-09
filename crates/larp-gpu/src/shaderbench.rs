//! Offline RTX 5090 compute-shader microbenchmark (Wave 5D, track B): real
//! translated GTA VI compute shaders dispatched on a real D3D12 device with
//! GPU timestamp queries, without the title.
//!
//! The translations are made in-process (`larp_shader::emit::translate`) from
//! the containers stored in `created-shaders.bin` (`VICPSHD1`, then
//! `u32`-length records, as `pipeline::created::visit_shaders` reads them),
//! so the `LARP_SHADER_FAST_LEGACY_MUL` A/B needs no dump step: run this
//! test twice, once per value of the switch (it is read once per process,
//! `emit::fast_legacy_mul`). Live flags for every other switch are the
//! `launch.ps1` values ??? the runner scripts set them.
//!
//! Binding model (v1, honest limits): the root signature is
//! `larp_shader::emit::host::Host::compute_pipeline`'s ??? user data as root
//! constants, every CBV/SRV/UAV a root descriptor in `ROOT_CBV_SPACE` ???
//! which is exactly the binding the emitted DXIL declares (`dxc -dumpbin`'s
//! Resource Bindings table). Buffers are dummy data: root SRVs (including
//! the heap-indexed `t252`/`t253`/`t255` slot tables) and root UAVs point
//! at 16 MiB `DEFAULT` buffers filled with `1`s; root CBVs at a 64 KiB
//! buffer. A UAV bound to a buffer is dummy data for a shader that expects
//! a texture: the dispatch measures instruction flow, not correctness
//! (correctness stays with `translate --validate` and the live playtest).
//! Group counts come from the DXIL's own `NumThreads` (the `dxc -dumpbin`
//! sidecar the dump runner saves beside each `.dxil`) at a 1080p-equivalent
//! grid, else a fixed 32??18??1 ??? the corpus records no group counts, and a
//! fixed grid keeps the A/B comparable while the mechanism is proven.
//!
//! With `LARP_BENCH_SAVE_DIR` set, each translated shader is also written
//! there as `<hash>.compute.dxil` / `<hash>.compute.cdxil` (the dump the
//! runner then feeds to `dxc -dumpbin` and back into `LARP_BENCH_DXIL_DIR`).
//!
//! Run (never in the default suite):
//! ```text
//! LARP_BENCH_DXIL_DIR=<dump dir> \
//!   cargo test -p larp-gpu --release --lib shaderbench::tests::bench_top_cs_on_5090 -- --ignored --nocapture --test-threads=1
//! ```
//! or `LARP_BENCH_RECORDS=<created-shaders.bin>` to translate in-process.
//! `LARP_BENCH_DISPATCH=<gx,gy,gz>` overrides the group count;
//! `LARP_BENCH_N=<n>` the measured iterations (default 100, after 10
//! warmup). [`DEFAULT_HASHES`] are the hottest compute programs of the
//! last `LARP_CARD_TIMES` steady log.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The hottest compute programs (`LARP_CARD_TIMES` steady, f253e63 live log).
const DEFAULT_HASHES: [&str; 5] = [
    "915ed81ea580a276",
    "87df99711607dd60",
    "2dc364df5d3278b8",
    "6697dff15287e544",
    "5a51983c7d66607b",
];

/// Dummy buffer behind every root SRV/UAV.
const DUMMY_BYTES: u64 = 16 << 20;
/// Dummy buffer behind every root CBV (user data rides root constants).
const CBV_BYTES: u64 = 64 * 1024;
/// Dispatches before timing and timed dispatches per shader.
const WARMUP: usize = 10;
const MEASURED: usize = 100;

/// The device: high-performance adapter, no software fallback
/// (`barriers::tests::hardware_device`'s pattern, kept local so this file
/// stands alone).
#[cfg(test)]
fn hardware_device() -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        IDXGIAdapter3, IDXGIFactory6,
    };
    if let Ok(factory) =
        unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) }
    {
        let mut idx = 0u32;
        while let Ok(adapter) = unsafe {
            factory.EnumAdapterByGpuPreference::<IDXGIAdapter3>(
                idx,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
            )
        } {
            idx += 1;
            let desc = unsafe { adapter.GetDesc1() }.ok();
            if let Some(d) = &desc {
                if d.Flags
                    & (windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)
                    != 0
                {
                    continue;
                }
            }
            let mut cand: Option<ID3D12Device> = None;
            if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut cand) }.is_ok()
                && let Some(dev) = cand
            {
                return Some(dev);
            }
        }
    }
    None
}

/// A `DEFAULT`-heap buffer resource (freshly created buffers are
/// zero-filled on NVIDIA; the SRV dummy is then filled with `1`s).
#[cfg(test)]
fn dummy_buffer(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    bytes: u64,
) -> windows::Win32::Graphics::Direct3D12::ID3D12Resource {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
            .expect("a dummy buffer on the card")
    };
    made.expect("a dummy buffer on the card")
}

/// Fills `dst` with `1` dwords through a 4 MiB staging buffer, in chunks.
/// The slot tables then name entry 0 (a view pair of `1, 1`) instead of a
/// wild address ??? the kindest dummy data for the heap-indexed reads, and a
/// uniform instruction flow. The list is left closed; the caller reopens.
#[cfg(test)]
fn fill_ones(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
    allocator: &windows::Win32::Graphics::Direct3D12::ID3D12CommandAllocator,
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    value: &mut u64,
    dst: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    bytes: u64,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    use windows::core::Interface;
    const CHUNK: u64 = 4 << 20;
    let staging_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: CHUNK,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let upload = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let mut staging: Option<ID3D12Resource> = None;
    unsafe {
        device
            .CreateCommittedResource(
                &upload,
                D3D12_HEAP_FLAG_NONE,
                &staging_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut staging,
            )
            .expect("a staging buffer");
    }
    let staging = staging.expect("a staging buffer");
    let mut at: *mut std::ffi::c_void = std::ptr::null_mut();
    unsafe { staging.Map(0, None, Some(&mut at)).expect("map staging") };
    // SAFETY: the staging buffer's whole chunk is mapped.
    let words =
        unsafe { std::slice::from_raw_parts_mut(at.cast::<u32>(), (CHUNK / 4) as usize) };
    words.fill(1);
    unsafe { staging.Unmap(0, None) };

    let mut off = 0u64;
    while off < bytes {
        let n = CHUNK.min(bytes - off);
        // SAFETY: an open list and two live buffers.
        unsafe {
            list.CopyBufferRegion(dst, off, &staging, 0, n);
            list.Close().expect("close a fill list");
        }
        *value += 1;
        let v = *value;
        let cmd: ID3D12CommandList = list.cast().expect("list casts");
        unsafe {
            queue.ExecuteCommandLists(&[Some(cmd)]);
            queue.Signal(fence, v).expect("signal");
            while fence.GetCompletedValue() < v {
                std::thread::yield_now();
            }
        }
        off += n;
        if off < bytes {
            // SAFETY: the list's last run is over (fence passed).
            unsafe { list.Reset(allocator, None) }.expect("reset for next chunk");
        }
    }
}

/// One dispatch's GPU time in microseconds from its two timestamps.
fn us_between(freq: u64, a: u64, b: u64) -> f64 {
    (b.wrapping_sub(a)) as f64 * 1_000_000.0 / freq.max(1) as f64
}

/// Median and p95 of `xs` (sorted copy; `xs` non-empty by construction).
fn median_p95(xs: &[f64]) -> (f64, f64) {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    (s[n / 2], s[(n * 95 / 100).min(n - 1)])
}

/// The group count: environment, else the `dxc -dumpbin` sidecar's
/// `NumThreads` at a 1080p-equivalent grid, else 32??18??1.
fn groups_for(numthreads: Option<(u32, u32, u32)>) -> (u32, u32, u32) {
    if let Ok(v) = std::env::var("LARP_BENCH_DISPATCH") {
        let p: Vec<u32> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        if p.len() == 3 && p.iter().all(|&g| g > 0) {
            return (p[0], p[1], p[2]);
        }
    }
    match numthreads {
        Some((tx, _, _)) if tx > 0 => (2048 / tx.max(1), 18, 1),
        _ => (32, 18, 1),
    }
}

/// The `NumThreads=(x,y,z)` of the runner's `dxc -dumpbin` text beside a
/// `.dxil` (`<name>.txt`), if it saved one.
fn sidecar_threads(dxil: &Path) -> Option<(u32, u32, u32)> {
    let txt = dxil.with_extension("txt");
    let text = std::fs::read_to_string(txt).ok()?;
    let at = text.find("NumThreads=(")? + "NumThreads=(".len();
    let rest = &text[at..];
    let end = rest.find(')')?;
    let p: Vec<u32> = rest[..end].split(',').filter_map(|s| s.trim().parse().ok()).collect();
    if p.len() == 3 {
        Some((p[0], p[1], p[2]))
    } else {
        None
    }
}

/// The containers named by `hashes` in a `VICPSHD1` records file
/// (`created-shaders.bin`): records are `u32` length + container, each
/// container named by the first 8 bytes of its BLAKE3 (`Shader::hash`).
fn records_named(path: &Path, hashes: &[&str]) -> Vec<(String, Vec<u8>)> {
    let bytes = std::fs::read(path).expect("the records file reads");
    let mut out = Vec::new();
    if !bytes.starts_with(b"VICPSHD1") {
        return out;
    }
    let want: std::collections::HashSet<&str> = hashes.iter().copied().collect();
    let mut at = b"VICPSHD1".len();
    while at + 4 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        if at + len > bytes.len() {
            break;
        }
        let container = &bytes[at..at + len];
        at += len;
        let hex = blake3::hash(container).to_hex();
        let hash = &hex[..16];
        if want.contains(hash) {
            out.push((hash.to_owned(), container.to_vec()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;

    /// The offline RTX 5090 microbenchmark: translates (or loads) the
    /// hottest compute programs, dispatches each on a real device and
    /// reports median/p95 GPU ??s per dispatch with `GetDeviceRemovedReason`.
    ///
    /// ```text
    /// LARP_BENCH_DXIL_DIR=<dir> cargo test -p larp-gpu --release --lib \
    ///   shaderbench::tests::bench_top_cs_on_5090 -- --ignored --nocapture --test-threads=1
    /// ```
    /// or `LARP_BENCH_RECORDS=<created-shaders.bin>` to translate in-process
    /// (the FAST_LEGACY_MUL A/B: set the switch, run once per value).
    #[test]
    #[ignore = "needs a real D3D12 device (RTX 5090) and translated CS DXIL"]
    fn bench_top_cs_on_5090() {
        let dxil_dir = std::env::var_os("LARP_BENCH_DXIL_DIR").map(PathBuf::from);
        let records = std::env::var_os("LARP_BENCH_RECORDS").map(PathBuf::from);
        assert!(
            dxil_dir.is_some() || records.is_some(),
            "set LARP_BENCH_DXIL_DIR (dumped .dxil) or LARP_BENCH_RECORDS (created-shaders.bin)"
        );
        let hashes_owned: Vec<String> = std::env::var("LARP_BENCH_HASHES")
            .map(|v| {
                v.split(',')
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let hashes: Vec<&str> = if hashes_owned.is_empty() {
            DEFAULT_HASHES.to_vec()
        } else {
            hashes_owned.iter().map(String::as_str).collect()
        };
        let measured_n: usize = std::env::var("LARP_BENCH_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(MEASURED)
            .max(1);
        let save_dir = std::env::var_os("LARP_BENCH_SAVE_DIR").map(PathBuf::from);

        let entries = bench_entries(dxil_dir.as_deref(), records.as_deref(), &hashes);
        assert!(!entries.is_empty(), "no benchmarkable compute shader found");
        if let Some(dir) = &save_dir {
            std::fs::create_dir_all(dir).expect("save dir");
            for e in &entries {
                let stem = format!("{}.compute", e.hash);
                std::fs::write(dir.join(format!("{stem}.dxil")), &e.host_shader.dxil)
                    .expect("save dxil");
                std::fs::write(dir.join(format!("{stem}.cdxil")), &e.container)
                    .expect("save container");
            }
            eprintln!("BENCHOUT saved={} dir={}", entries.len(), dir.display());
        }

        let Some(device) = hardware_device() else {
            panic!("no real D3D12 device on this machine");
        };
        let queue: ID3D12CommandQueue = unsafe {
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    Priority: 0,
                    Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                    NodeMask: 0,
                })
                .expect("a direct queue")
        };
        let freq = unsafe { queue.GetTimestampFrequency() }.unwrap_or(1);
        let fence: ID3D12Fence =
            unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("a fence");
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
                .expect("an allocator");
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .expect("a list");
        let mut fence_value = 0u64;

        let srv_buf = dummy_buffer(&device, DUMMY_BYTES);
        let uav_buf = dummy_buffer(&device, DUMMY_BYTES);
        let cbv_buf = dummy_buffer(&device, CBV_BYTES);
        fill_ones(
            &device,
            &queue,
            &allocator,
            &list,
            &fence,
            &mut fence_value,
            &srv_buf,
            DUMMY_BYTES,
        );
        // The list is closed after the last fill chunk; reopen it.
        unsafe { list.Reset(&allocator, None) }.expect("reset after fills");

        let stamp_count = 2 * (WARMUP + measured_n) + 2;
        let mut qheap: Option<ID3D12QueryHeap> = None;
        unsafe {
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: stamp_count as u32,
                        NodeMask: 0,
                    },
                    &mut qheap,
                )
                .expect("a timestamp heap");
        }
        let qheap = qheap.expect("a timestamp heap");
        let readback = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let rb_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: stamp_count as u64 * 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut rb: Option<ID3D12Resource> = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &readback,
                    D3D12_HEAP_FLAG_NONE,
                    &rb_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .expect("a read-back buffer");
        }
        let rb = rb.expect("a read-back buffer");
        let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
        unsafe { rb.Map(0, None, Some(&mut mapped)).expect("map read-back") };

        let fast = std::env::var_os("LARP_SHADER_FAST_LEGACY_MUL").is_some_and(|v| v == "1");
        eprintln!(
            "BENCHOUT header freq_hz={freq} fast_legacy_mul={} shaders={} warmup={WARMUP} measured={measured_n}",
            if fast { 1 } else { 0 },
            entries.len()
        );

        for entry in &entries {
            let host = larp_shader::emit::host::Host {
                device: device.clone(),
            };
            let (root, pso) = match host.compute_pipeline(&entry.host_shader) {
                Ok(pair) => pair,
                Err(e) => {
                    eprintln!("BENCHOUT hash={} stage=refused reason={e}", entry.hash);
                    continue;
                }
            };
            let (gx, gy, gz) = groups_for(entry.numthreads);
            let dwords = entry.host_shader.user_data_dwords().max(1) as usize;
            let constants = vec![1u32; dwords];
            let hs = &entry.host_shader;

            let total = WARMUP + measured_n;
            let mut stamp = 0u32;
            for _ in 0..total {
                // SAFETY: an open list, our heap, root and PSO live. 100+
                // dispatches in one list: the allocator holds them all.
                unsafe {
                    list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, stamp);
                    list.SetComputeRootSignature(&root);
                    list.SetPipelineState(&pso);
                    list.SetComputeRoot32BitConstants(
                        0,
                        constants.len() as u32,
                        constants.as_ptr().cast(),
                        0,
                    );
                    for &slot in &hs.root_cbvs {
                        list.SetComputeRootConstantBufferView(
                            root_index(hs, 0, slot),
                            cbv_buf.GetGPUVirtualAddress(),
                        );
                    }
                    for &slot in &hs.root_srvs {
                        list.SetComputeRootShaderResourceView(
                            root_index(hs, 1, slot),
                            srv_buf.GetGPUVirtualAddress(),
                        );
                    }
                    for &slot in &hs.root_uavs {
                        list.SetComputeRootUnorderedAccessView(
                            root_index(hs, 2, slot),
                            uav_buf.GetGPUVirtualAddress(),
                        );
                    }
                    list.Dispatch(gx, gy, gz);
                    list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, stamp + 1);
                }
                stamp += 2;
            }
            unsafe {
                list.ResolveQueryData(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, stamp, &rb, 0);
                list.Close().expect("close the bench list");
            }
            fence_value += 1;
            let v = fence_value;
            let cmd: ID3D12CommandList = list.cast().expect("list casts");
            unsafe {
                queue.ExecuteCommandLists(&[Some(cmd)]);
                queue.Signal(&fence, v).expect("signal");
                while fence.GetCompletedValue() < v {
                    std::thread::yield_now();
                }
            }
            // SAFETY: the stamps are mapped and the fence has passed.
            let values =
                unsafe { std::slice::from_raw_parts(mapped.cast::<u64>(), (2 * total) as usize) };
            let mut us = Vec::with_capacity(measured_n);
            for i in 0..measured_n {
                let at = 2 * (WARMUP + i);
                us.push(us_between(freq, values[at], values[at + 1]));
            }
            let (median, p95) = median_p95(&us);
            let removed = unsafe { device.GetDeviceRemovedReason() };
            eprintln!(
                "BENCHOUT hash={} median_us={median:.3} p95_us={p95:.3} groups={gx},{gy},{gz} \
                 dxil_bytes={} removed_ok={}",
                entry.hash,
                entry.host_shader.dxil.len(),
                removed.is_ok()
            );
            // Reopen for the next shader.
            unsafe { list.Reset(&allocator, None) }.expect("reset for next shader");
        }

        unsafe { rb.Unmap(0, None) };
        eprintln!(
            "BENCHOUT done removed_ok={}",
            unsafe { device.GetDeviceRemovedReason() }.is_ok()
        );
    }

    /// One benchmarkable shader: what the harness dispatches.
    struct BenchEntry {
        hash: String,
        container: Vec<u8>,
        host_shader: larp_shader::emit::HostShader,
        numthreads: Option<(u32, u32, u32)>,
    }

    /// The root-parameter index of view `kind` (`0` CBV, `1` SRV, `2` UAV)
    /// at `slot`, in `root_signature_for`'s order: the constants parameter
    /// first (index 0), then views sorted by slot then kind, deduplicated.
    fn root_index(hs: &larp_shader::emit::HostShader, kind: u8, slot: u8) -> u32 {
        let mut views: Vec<(u8, u8)> = hs
            .root_cbvs
            .iter()
            .map(|&r| (r, 0))
            .chain(hs.root_srvs.iter().map(|&r| (r, 1)))
            .chain(hs.root_uavs.iter().map(|&r| (r, 2)))
            .collect();
        views.sort_unstable();
        views.dedup();
        1 + views
            .iter()
            .position(|&v| v == (slot, kind))
            .unwrap_or(usize::MAX) as u32
    }

    /// The benchmark entries: from a dump dir (each shader's container
    /// `<hash>.<stage>.cdxil` beside its `.dxil`, translated here for its
    /// bindings) or from the records file. A `.dxil` without its container
    /// cannot recover its root bindings and is skipped, said out loud.
    fn bench_entries(
        dxil_dir: Option<&Path>,
        records: Option<&Path>,
        hashes: &[&str],
    ) -> Vec<BenchEntry> {
        let mut out: Vec<BenchEntry> = Vec::new();
        if let Some(dir) = dxil_dir {
            for hash in hashes {
                let mut dxil_path: Option<PathBuf> = None;
                if let Ok(rd) = std::fs::read_dir(dir) {
                    for e in rd.flatten() {
                        let name = e.file_name().to_string_lossy().to_lowercase();
                        if name.starts_with(hash) && name.ends_with(".dxil") {
                            dxil_path = Some(e.path());
                            break;
                        }
                    }
                }
                let Some(dxil_path) = dxil_path else { continue };
                let container_path = dxil_path.with_extension("cdxil");
                let Ok(container) = std::fs::read(&container_path) else {
                    eprintln!("BENCHOUT hash={hash} stage=nocdxil");
                    continue;
                };
                let Ok(host_shader) = larp_shader::emit::translate(&container) else {
                    eprintln!("BENCHOUT hash={hash} stage=notranslate");
                    continue;
                };
                if host_shader.stage != larp_shader::HwStage::Cs {
                    eprintln!("BENCHOUT hash={hash} stage=skip-not-cs");
                    continue;
                }
                out.push(BenchEntry {
                    hash: (*hash).to_owned(),
                    container,
                    host_shader,
                    numthreads: sidecar_threads(&dxil_path),
                });
            }
        }
        if let Some(path) = records {
            let named = records_named(path, hashes);
            let by_hash: HashMap<String, Vec<u8>> = named.into_iter().collect();
            for hash in hashes {
                if out.iter().any(|e| &e.hash == hash) {
                    continue;
                }
                let Some(container) = by_hash.get(*hash) else {
                    continue;
                };
                let Ok(host_shader) = larp_shader::emit::translate(container) else {
                    eprintln!("BENCHOUT hash={hash} stage=notranslate");
                    continue;
                };
                if host_shader.stage != larp_shader::HwStage::Cs {
                    eprintln!("BENCHOUT hash={hash} stage=skip-not-cs");
                    continue;
                }
                out.push(BenchEntry {
                    hash: (*hash).to_owned(),
                    container: container.clone(),
                    host_shader,
                    numthreads: None,
                });
            }
        }
        out
    }
}
