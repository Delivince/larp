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
//!
//! Steady-state power mode (Wave 8C): with `LARP_BENCH_STEADY_MS=<ms>`
//! set (positive integer), `bench_top_cs_on_5090` delegates to
//! `bench_steady_power_on_5090`'s runner instead of the burst sweep:
//! each of the heaviest compute shaders is re-dispatched back-to-back
//! for `<ms>` milliseconds (250-dispatch batches, 3 lists in flight,
//! so the GPU queue never drains) while a background thread polls
//! `nvidia-smi` (power, SM clock, GPU util) every 200 ms. The first
//! 400 ms (clock/power ramp-up) are discarded; the report carries the
//! steady-state median/max watts, SM MHz, util % and sustained
//! us/dispatch. Unset, everything above is exactly the fast burst
//! bench. Run the steady mode either way:
//! ```text
//! LARP_BENCH_STEADY_MS=1500 LARP_BENCH_RECORDS=<created-shaders.bin> \
//!   cargo test -p larp-gpu --release --lib bench_steady_power_on_5090 -- --ignored --nocapture --test-threads=1
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The hottest compute programs (`LARP_CARD_TIMES` steady, f253e63 live log).
const DEFAULT_HASHES: [&str; 12] = [
    "915ed81ea580a276",
    "87df99711607dd60",
    "8bbcbda6008eaa37",
    "2dc364df5d3278b8",
    "6697dff15287e544",
    "5cf00dc39042edaf",
    "34fb51b8a0312e82",
    "5a51983c7d66607b",
    "a53a7977fe762268",
    "940c2635dc1312f4",
    "6d7fe7745ab9c6d8",
    "55679a0547649d0b",
];

/// Wave 8C steady-state set: the heaviest CS programs only
/// (`915e`/`87df` are the same shader modulo one constant; both stay
/// so an A/B can prove the harness sees them as one datapoint).
const STEADY_HASHES: [&str; 5] = [
    "915ed81ea580a276",
    "87df99711607dd60",
    "8bbcbda6008eaa37",
    "6697dff15287e544",
    "5a51983c7d66607b",
];
/// Default steady window when `bench_steady_power_on_5090` runs
/// without `LARP_BENCH_STEADY_MS` (long enough for clocks and board
/// power to settle; the burst bench stays the 10 s default path).
const STEADY_DEFAULT_MS: u64 = 1500;
/// Dispatches per recorded batch list (~250 x 77 us = ~19 ms of GPU
/// work per batch on the heaviest shaders, so replays are cheap and
/// the queue stays fed).
const STEADY_BATCH: usize = 250;
/// Recorded batch lists kept in flight/submitted ahead of the fence
/// waits, so the GPU queue never runs dry between batches.
const STEADY_INFLIGHT: usize = 3;
/// `nvidia-smi` poll interval in the background sampler thread.
const STEADY_POLL_MS: u64 = 200;
/// Ramp-up discarded from both the power samples and the per-batch
/// timings (capped at a third of the window for short test runs).
const STEADY_RAMP_MS: u64 = 400;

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
        // Wave 6E: 4K-class grid. The old 32x18x1 floor (0.19 ??s) could not
        // separate shaders; far enough above the timestamp floor that the
        // differences are tens of microseconds, below 4K GTAVI grids so the
        // sweep over a dozen heavy CS stays in seconds. LARP_BENCH_DISPATCH
        // still wins.
        Some((tx, _, _)) if tx > 0 => (2048 / tx.max(1), 18, 1),
        _ => (256, 64, 1),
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

// ---------- Wave 6E additions (inserted before `#[cfg(test)] mod tests`) ----------

/// `nvidia-smi` on PATH (or beside the driver tools), for the power
/// sampler in `bench_top_cs_on_5090` (Wave 6E).
#[cfg(test)]
fn smi_command() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("LARP_BENCH_SMI") {
        let b = PathBuf::from(&p);
        if b.exists() {
            return Some(b);
        }
    }
    let path_var = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path_var) {
        for name in ["nvidia-smi.exe", "nvidia-smi"] {
            let c = dir.join(name);
            if c.exists() {
                return Some(c);
            }
        }
    }
    for guess in [
        "C:\\Windows\\System32\\nvidia-smi.exe",
        "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe",
    ] {
        let b = PathBuf::from(guess);
        if b.exists() {
            return Some(b);
        }
    }
    None
}

/// One board-power sample in watts (`nvidia-smi --query-gpu=power.draw`).
/// `None` on any failure; the bench reports `na`, never dies for it.
#[cfg(test)]
fn sample_power_w(smi: &Path) -> Option<f64> {
    let out = std::process::Command::new(smi)
        .args(["--query-gpu=power.draw", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .filter_map(|l| l.trim().parse::<f64>().ok())
        .next()
}

/// One steady-state `nvidia-smi` sample, stamped on the bench clock
/// (milliseconds since the steady loop started).
#[cfg(test)]
struct SteadySample {
    ms: f64,
    w: f64,
    sm_mhz: f64,
    util_pct: f64,
}

/// Leading unsigned number of one `nvidia-smi` csv field (`213.45`,
/// `2450`, `97 %` all parse; trailing unit text is ignored).
#[cfg(test)]
fn steady_num(field: &str) -> Option<f64> {
    let num: String = field
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    num.parse::<f64>().ok()
}

/// One `(power W, SM MHz, GPU util %)` sample from
/// `nvidia-smi --query-gpu=power.draw,clocks.sm,utilization.gpu`.
/// `None` on any failure; the bench reports `na`, never dies for it.
#[cfg(test)]
fn sample_steady_metrics(smi: &Path) -> Option<(f64, f64, f64)> {
    let out = std::process::Command::new(smi)
        .args([
            "--query-gpu=power.draw,clocks.sm,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?;
    let mut fields = line.split(',');
    Some((
        steady_num(fields.next()?)?,
        steady_num(fields.next()?)?,
        steady_num(fields.next()?)?,
    ))
}

/// Background sampler for the steady bench: polls `sample_steady_metrics`
/// every [`STEADY_POLL_MS`] until `stop` is set, stamping each sample on
/// the bench clock that started at `started`.
#[cfg(test)]
fn steady_poll_loop(
    smi: PathBuf,
    started: std::time::Instant,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Vec<SteadySample> {
    use std::sync::atomic::Ordering;
    let mut out = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        if let Some((w, sm_mhz, util_pct)) = sample_steady_metrics(&smi) {
            out.push(SteadySample {
                ms: started.elapsed().as_secs_f64() * 1000.0,
                w,
                sm_mhz,
                util_pct,
            });
        }
        std::thread::sleep(std::time::Duration::from_millis(STEADY_POLL_MS));
    }
    out
}

/// The `LARP_BENCH_STEADY_MS` window in milliseconds, when set to a
/// positive integer. Anything else (unset, `0`, unparsable) is off, so
/// the default burst bench is untouched unless explicitly opted in.
#[cfg(test)]
fn steady_ms_from_env() -> Option<u64> {
    let v = std::env::var("LARP_BENCH_STEADY_MS").ok()?;
    v.trim().parse::<u64>().ok().filter(|&ms| ms > 0)
}

/// `(median, max)` of a steady sample column (`NaN`s when empty).
#[cfg(test)]
fn steady_median_max(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    (
        median_ms(xs),
        xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    )
}

/// Creates a `ID3D12CommandList` of `list_type` paired with its allocator.
/// `None` on failure so the frontend bench can skip a queue type it
/// cannot build (e.g. no COMPUTE queue) instead of dying whole.
#[cfg(test)]
fn make_list(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    list_type: windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE,
) -> Option<(
    windows::Win32::Graphics::Direct3D12::ID3D12CommandAllocator,
    windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
)> {
    use windows::Win32::Graphics::Direct3D12::*;
    let alloc: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(list_type) }.ok()?;
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, list_type, &alloc, None) }.ok()?;
    Some((alloc, list))
}

/// Timestamp heap + mapped read-back pair for `stamps` u64 stamps.
/// Returns `(heap, resource, mapped_ptr)`. Caller unmaps + drops.
#[cfg(test)]
fn timestamp_rig(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    stamps: u32,
) -> (
    windows::Win32::Graphics::Direct3D12::ID3D12QueryHeap,
    windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    *mut std::ffi::c_void,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    let mut qheap: Option<ID3D12QueryHeap> = None;
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: stamps,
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
        Width: stamps as u64 * 8,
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
    (qheap, rb, mapped)
}

/// Median of wall-clock milliseconds (sorted copy; non-empty input).
#[cfg(test)]
fn median_ms(xs: &[f64]) -> f64 {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    s[s.len() / 2]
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
    /// With `LARP_BENCH_STEADY_MS=<ms>` set this delegates to the
    /// steady-state power bench (`run_steady_power_bench`) instead.
    #[test]
    #[ignore = "needs a real D3D12 device (RTX 5090) and translated CS DXIL"]
    fn bench_top_cs_on_5090() {
        // Wave 8C: with LARP_BENCH_STEADY_MS set, delegate to the
        // steady-state power bench (same harness, same hashes arg;
        // the steady runner defaults to the heaviest five CS).
        if let Some(ms) = steady_ms_from_env() {
            run_steady_power_bench(ms);
            return;
        }
        if std::env::var_os("LARP_BENCH_STEADY_MS").is_some() {
            eprintln!(
                "BENCHOUT steady_ms_env_invalid (need a positive integer ms); running the burst bench"
            );
        }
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
        let safe_fast = std::env::var_os("LARP_SHADER_SAFE_FAST_LEGACY_MUL").is_some_and(|v| v == "1");
        eprintln!(
            "BENCHOUT header freq_hz={freq} fast_legacy_mul={} safe_fast_legacy_mul={} shaders={} warmup={WARMUP} measured={measured_n} grid_heavy=256x64x1",
            if fast { 1 } else { 0 },
            if safe_fast { 1 } else { 0 },
            entries.len()
        );
        // Wave 6E: sample board power (nvidia-smi) around each shader's
        // burst so the heavy-grid medians carry the watts that produced
        // them. Misses are reported, never fatal.
        let smi_path = smi_command();
        if let Some(p) = &smi_path {
            eprintln!("BENCHOUT power_sampler={}", p.display());
        } else {
            eprintln!("BENCHOUT power_sampler=none");
        }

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
            let power_before = smi_path.as_deref().map(sample_power_w).flatten();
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
            let power_after = smi_path.as_deref().map(sample_power_w).flatten();
            let power_txt = match (power_before, power_after) {
                (Some(a), Some(b)) => format!("{:.1}", (a + b) / 2.0),
                (Some(a), None) => format!("{a:.1}"),
                (None, Some(b)) => format!("{b:.1}"),
                (None, None) => "na".to_owned(),
            };
            eprintln!(
                "BENCHOUT hash={} median_us={median:.3} p95_us={p95:.3} groups={gx},{gy},{gz} \
                 dxil_bytes={} power_w={} removed_ok={}",
                entry.hash,
                entry.host_shader.dxil.len(),
                power_txt,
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

    /// Wave 8C steady-state power/occupancy bench on a real RTX 5090:
    /// sustains each heavy CS at the bench grid for `LARP_BENCH_STEADY_MS`
    /// milliseconds (default [`STEADY_DEFAULT_MS`]) with no queue gaps,
    /// polling `nvidia-smi` (power.draw, clocks.sm, utilization.gpu) in a
    /// background thread every 200 ms. This replaces the burst bench's
    /// before/after single power samples, which cannot resolve sustained
    /// watts on a sub-10 ms burst (Wave 8A section 0).
    ///
    /// Per shader one `BENCHSTEADY` line: sustained `median_us` per
    /// dispatch (post-ramp batch brackets), `power_median_w`/
    /// `power_max_w`, `sm_median_mhz`/`sm_max_mhz`, `util_median_pct`/
    /// `util_max_pct` over the post-ramp window, plus the batch/dispatch
    /// counts that produced them. `LARP_BENCH_HASHES` overrides the
    /// shader set (default [`STEADY_HASHES`]); `LARP_BENCH_DISPATCH`
    /// still sets the grid (records path default: 256x64x1).
    ///
    /// ```text
    /// LARP_BENCH_STEADY_MS=1500 LARP_BENCH_RECORDS=<created-shaders.bin> \
    ///   cargo test -p larp-gpu --release --lib bench_steady_power_on_5090 -- --ignored --nocapture --test-threads=1
    /// ```
    #[test]
    #[ignore = "needs a real D3D12 device (RTX 5090) and translated CS DXIL; >=1.5 s per shader"]
    fn bench_steady_power_on_5090() {
        let ms = steady_ms_from_env().unwrap_or(STEADY_DEFAULT_MS);
        run_steady_power_bench(ms);
    }

    /// The steady-state runner behind `bench_steady_power_on_5090`
    /// (also reached from `bench_top_cs_on_5090` when
    /// `LARP_BENCH_STEADY_MS` is set). Records [`STEADY_INFLIGHT`] batch
    /// lists of [`STEADY_BATCH`] dispatches each (root state set once
    /// per batch: the bindings are identical for every dispatch), then
    /// replays them round-robin with up to [`STEADY_INFLIGHT`] batches
    /// in flight - the fence only gates reuse of a slot, never the GPU
    /// queue - until the window ends, then drains. Each slot carries
    /// its own two-stamp bracket + resolve, read back only after that
    /// slot's fence passes and before the slot is reused, so the
    /// reported us/dispatch is the sustained span of whole batches
    /// under steady clocks, with the ramp-up batches discarded.
    fn run_steady_power_bench(steady_ms: u64) {
        use std::collections::VecDeque;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};

        struct SteadySlot {
            // Held for the slot's whole life: an allocator must outlive
            // every replay of its list (last replay is fence-drained
            // before the slots drop at the end of the shader's window).
            #[allow(dead_code)]
            alloc: ID3D12CommandAllocator,
            list: ID3D12GraphicsCommandList,
            qheap: ID3D12QueryHeap,
            rb: ID3D12Resource,
            mapped: *mut std::ffi::c_void,
        }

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
            STEADY_HASHES.to_vec()
        } else {
            hashes_owned.iter().map(String::as_str).collect()
        };
        let entries = bench_entries(dxil_dir.as_deref(), records.as_deref(), &hashes);
        assert!(!entries.is_empty(), "no benchmarkable compute shader found");

        let ramp_ms = STEADY_RAMP_MS.min(steady_ms / 3);
        let ramp_f = ramp_ms as f64;
        let smi_path = smi_command();
        let fast = std::env::var_os("LARP_SHADER_FAST_LEGACY_MUL").is_some_and(|v| v == "1");
        let safe_fast =
            std::env::var_os("LARP_SHADER_SAFE_FAST_LEGACY_MUL").is_some_and(|v| v == "1");
        let licm_env = std::env::var("LARP_SHADER_OPT_LICM").unwrap_or_default();
        eprintln!(
            "BENCHSTEADY header steady_ms={steady_ms} ramp_ms={ramp_ms} batch={STEADY_BATCH} inflight={STEADY_INFLIGHT} poll_ms={STEADY_POLL_MS} fast_legacy_mul={} safe_fast_legacy_mul={} licm_env={} sampler={}",
            if fast { 1 } else { 0 },
            if safe_fast { 1 } else { 0 },
            licm_env,
            smi_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "none".to_owned())
        );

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
        let mut fence_value = 0u64;

        let srv_buf = dummy_buffer(&device, DUMMY_BYTES);
        let uav_buf = dummy_buffer(&device, DUMMY_BYTES);
        let cbv_buf = dummy_buffer(&device, CBV_BYTES);
        let (fill_allocator, fill_list) =
            make_list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT).expect("fill list");
        fill_ones(
            &device,
            &queue,
            &fill_allocator,
            &fill_list,
            &fence,
            &mut fence_value,
            &srv_buf,
            DUMMY_BYTES,
        );
        drop(fill_allocator);
        drop(fill_list);

        for entry in &entries {
            let host = larp_shader::emit::host::Host {
                device: device.clone(),
            };
            let (root, pso) = match host.compute_pipeline(&entry.host_shader) {
                Ok(pair) => pair,
                Err(e) => {
                    eprintln!("BENCHSTEADY hash={} stage=refused reason={e}", entry.hash);
                    continue;
                }
            };
            let (gx, gy, gz) = groups_for(entry.numthreads);
            let dwords = entry.host_shader.user_data_dwords().max(1) as usize;
            let constants = vec![1u32; dwords];
            let hs = &entry.host_shader;

            // Record the in-flight pool once; the window only replays
            // these closed lists (ExecuteCommandLists on a closed list
            // replays its recording verbatim).
            let mut slots: Vec<SteadySlot> = Vec::with_capacity(STEADY_INFLIGHT);
            for _ in 0..STEADY_INFLIGHT {
                let (alloc, list) =
                    make_list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT).expect("steady list");
                let (qheap, rb, mapped) = timestamp_rig(&device, 2);
                // SAFETY: an open list, our heap, root and PSO live.
                // Root state is bound once per batch: constants and
                // buffer views are the same for every dispatch in it.
                unsafe {
                    list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    list.SetComputeRootSignature(&root);
                    list.SetPipelineState(&pso);
                    list.SetComputeRoot32BitConstants(
                        0,
                        constants.len() as u32,
                        constants.as_ptr().cast(),
                        0,
                    );
                    for &view_slot in &hs.root_cbvs {
                        list.SetComputeRootConstantBufferView(
                            root_index(hs, 0, view_slot),
                            cbv_buf.GetGPUVirtualAddress(),
                        );
                    }
                    for &view_slot in &hs.root_srvs {
                        list.SetComputeRootShaderResourceView(
                            root_index(hs, 1, view_slot),
                            srv_buf.GetGPUVirtualAddress(),
                        );
                    }
                    for &view_slot in &hs.root_uavs {
                        list.SetComputeRootUnorderedAccessView(
                            root_index(hs, 2, view_slot),
                            uav_buf.GetGPUVirtualAddress(),
                        );
                    }
                    for _ in 0..STEADY_BATCH {
                        list.Dispatch(gx, gy, gz);
                    }
                    list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    list.ResolveQueryData(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &rb, 0);
                }
                unsafe { list.Close() }.expect("close a steady batch list");
                slots.push(SteadySlot {
                    alloc,
                    list,
                    qheap,
                    rb,
                    mapped,
                });
            }
            let cmd_lists: Vec<ID3D12CommandList> = slots
                .iter()
                .map(|s| s.list.cast().expect("steady list casts"))
                .collect();

            let start = Instant::now();
            let stop = std::sync::Arc::new(AtomicBool::new(false));
            let poller = smi_path.as_ref().map(|smi| {
                let smi = smi.clone();
                let stop = stop.clone();
                std::thread::spawn(move || steady_poll_loop(smi, start, stop))
            });
            // (fence value, slot index, submit time on the bench clock)
            let mut in_flight: VecDeque<(u64, usize, f64)> = VecDeque::new();
            let mut spans: Vec<(f64, f64)> = Vec::new();
            let mut batches = 0usize;
            let mut next_slot = 0usize;
            while start.elapsed() < Duration::from_millis(steady_ms) {
                if in_flight.len() >= STEADY_INFLIGHT {
                    let (done_fence, done_slot, done_ms) =
                        in_flight.pop_front().expect("in-flight batch");
                    while unsafe { fence.GetCompletedValue() } < done_fence {
                        std::thread::yield_now();
                    }
                    // SAFETY: this slot's fence has passed and the slot
                    // is only reused after this read, so its bracket
                    // stamps are stable in the mapped read-back.
                    let values = unsafe {
                        std::slice::from_raw_parts(slots[done_slot].mapped.cast::<u64>(), 2)
                    };
                    spans.push((done_ms, us_between(freq, values[0], values[1])));
                }
                let slot_idx = next_slot % STEADY_INFLIGHT;
                next_slot += 1;
                fence_value += 1;
                let v = fence_value;
                let submit_ms = start.elapsed().as_secs_f64() * 1000.0;
                unsafe {
                    queue.ExecuteCommandLists(&[Some(cmd_lists[slot_idx].clone())]);
                    queue.Signal(&fence, v).expect("signal");
                }
                in_flight.push_back((v, slot_idx, submit_ms));
                batches += 1;
            }
            let window_ms = start.elapsed().as_secs_f64() * 1000.0;
            while let Some((done_fence, done_slot, done_ms)) = in_flight.pop_front() {
                while unsafe { fence.GetCompletedValue() } < done_fence {
                    std::thread::yield_now();
                }
                // SAFETY: fence passed; see the in-loop read above.
                let values =
                    unsafe { std::slice::from_raw_parts(slots[done_slot].mapped.cast::<u64>(), 2) };
                spans.push((done_ms, us_between(freq, values[0], values[1])));
            }
            stop.store(true, Ordering::Relaxed);
            let samples: Vec<SteadySample> = match poller {
                Some(handle) => handle.join().unwrap_or_default(),
                None => Vec::new(),
            };
            for slot in &slots {
                // SAFETY: every replay of every slot has drained.
                unsafe { slot.rb.Unmap(0, None) };
            }

            let post_us: Vec<f64> = spans
                .iter()
                .filter(|(submit_ms, _)| *submit_ms >= ramp_f)
                .map(|(_, batch_us)| batch_us / STEADY_BATCH as f64)
                .collect();
            let median_us = if post_us.is_empty() {
                f64::NAN
            } else {
                median_ms(&post_us)
            };
            let steady: Vec<&SteadySample> = samples
                .iter()
                .filter(|s| s.ms >= ramp_f && s.ms <= window_ms)
                .collect();
            let (power_med, power_max) =
                steady_median_max(&steady.iter().map(|s| s.w).collect::<Vec<_>>());
            let (sm_med, sm_max) =
                steady_median_max(&steady.iter().map(|s| s.sm_mhz).collect::<Vec<_>>());
            let (util_med, util_max) =
                steady_median_max(&steady.iter().map(|s| s.util_pct).collect::<Vec<_>>());
            let f1 = |v: f64| {
                if v.is_finite() {
                    format!("{v:.1}")
                } else {
                    "na".to_owned()
                }
            };
            let f0 = |v: f64| {
                if v.is_finite() {
                    format!("{v:.0}")
                } else {
                    "na".to_owned()
                }
            };
            let removed = unsafe { device.GetDeviceRemovedReason() };
            eprintln!(
                "BENCHSTEADY hash={} median_us={median_us:.3} groups={gx},{gy},{gz} \
                 dxil_bytes={} batches={batches} dispatches={} \
                 power_median_w={} power_max_w={} sm_median_mhz={} sm_max_mhz={} \
                 util_median_pct={} util_max_pct={} samples={} removed_ok={}",
                entry.hash,
                entry.host_shader.dxil.len(),
                batches * STEADY_BATCH,
                f1(power_med),
                f1(power_max),
                f0(sm_med),
                f0(sm_max),
                f0(util_med),
                f0(util_max),
                steady.len(),
                removed.is_ok()
            );
        }

        eprintln!(
            "BENCHSTEADY done removed_ok={}",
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
        if let Some(ov_dir) = std::env::var_os("LARP_BENCH_OVERRIDE_DXIL").map(PathBuf::from) {
            for e in &mut out {
                let p = ov_dir.join(format!("{}.compute.dxil", e.hash));
                if let Ok(bytes) = std::fs::read(&p) {
                    eprintln!(
                        "BENCHOUT override_dxil hash={} old_bytes={} new_bytes={} file={}",
                        e.hash,
                        e.host_shader.dxil.len(),
                        bytes.len(),
                        p.display()
                    );
                    e.host_shader.dxil = bytes;
                    if !e.host_shader.root_srvs.contains(&larp_shader::emit::SLOT_SHIFTS) {
                        e.host_shader.root_srvs.push(larp_shader::emit::SLOT_SHIFTS);
                    }
                }
            }
        }
        out
    }
    /// Wave 6E ÔÇö the D3D12 front-end + barrier cost probe on a real RTX
    /// 5090 (Blackwell): exact GPU milliseconds for the patterns the
    /// title spends per frame, measured with 1 GHz timestamp queries
    /// bracketed around each recorded burst plus a CPU wall clock
    /// around recording. No GTA VI, no translated shaders: a tiny
    /// hand-compiled compute kernel (one read-modify-write of a dummy
    /// UAV buffer per thread) is the payload, so the deltas between
    /// variants are the front-end's, not the payload's.
    ///
    /// Variants (10 warmup + 50 measured frames each; env overrides
    /// `LARP_BENCH6E_WARMUP` / `LARP_BENCH6E_N`):
    /// - A lists: 7 000 tiny dispatches split over 1 / 30 / 100 / 200
    ///   command lists in ONE `ExecuteCommandLists` batch, each list
    ///   opening with `SetDescriptorHeaps` + `SetComputeRootSignature`
    ///   (pool of 200 allocators/lists, reset per frame).
    /// - B barriers: 200 tiny dispatches with, between each pair, one of
    ///   none / enhanced global `SYNC_ALL`+`ACCESS_COMMON` (the
    ///   `sync_wait` 0x420 shape) / legacy global `UAV_BARRIER(NULL)` /
    ///   targeted enhanced `D3D12_BUFFER_BARRIER` on 200 distinct
    ///   buffers and on 10 distinct buffers.
    /// - C churn: 7 000 tiny dispatches with vs without, per dispatch,
    ///   `SetComputeRoot32BitConstants` (16 dwords) +
    ///   `SetComputeRootShaderResourceView` x3. CPU recording time is
    ///   the wall clock around recording (outside the GPU bracket);
    ///   GPU time includes the front-end work of the same calls.
    /// - D overlap: a heavy chain (300 dispatches of 256x64, ~1 ms of
    ///   GPU work so launch latency cannot drown it) plus 40 medium
    ///   dispatches (256x64), serial on one DIRECT queue vs the
    ///   medium set on a COMPUTE queue with a fence wait between
    ///   submissions. GPU bracket is on DIRECT around both bursts;
    ///   `overlap_ms` = serial - parallel wall time is the Async
    ///   Compute win measured on this card.
    ///
    /// Output lines (grep `BENCH6E`):
    /// `BENCH6E header freq_hz=.. adapter=..`
    /// `BENCH6E A lists=N gpu_ms=M wall_ms=W cpu_rec_ms=C dispatches=7000`
    /// `BENCH6E B variant=none|sync_all|legacy_uav|buf200|buf10 gpu_ms=.. wall_ms=.. barriers=200 dispatches=200`
    /// `BENCH6E C churn=off|on gpu_ms=.. wall_ms=.. cpu_rec_ms=.. dispatches=7000`
    /// `BENCH6E D mode=serial|parallel gpu_ms=.. wall_ms=.. then BENCH6E D overlap_ms=..`
    /// `BENCH6E done removed_ok=..`
    ///
    /// ```text
    /// cargo test -p larp-gpu --release --lib bench_frontend_and_barriers_on_5090 -- --ignored --nocapture --test-threads=1
    /// ```
    #[test]
    #[ignore = "needs a real D3D12 device (RTX 5090); Wave 6E front-end/barrier probe"]
    fn bench_frontend_and_barriers_on_5090() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        const WARMUP6E: usize = 10;
        const MEASURED6E: usize = 50;
        const DISPATCHES_A: u32 = 7_000;
        const DISPATCHES_B: u32 = 200;
        const GROUPS_SMALL: (u32, u32, u32) = (1, 1, 1);
        const GROUPS_HEAVY: (u32, u32, u32) = (256, 64, 1);
        const HEAVY_CHAIN: usize = 300;
        const MED_SET: usize = 40;

        let warmup = std::env::var("LARP_BENCH6E_WARMUP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(WARMUP6E);
        let measured = std::env::var("LARP_BENCH6E_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(MEASURED6E)
            .max(1);
        let total_frames = warmup + measured;

        let dxc = std::env::var_os("LARP_BENCH_DXC")
            .map(PathBuf::from)
            .filter(|p| p.exists())
            .or_else(|| {
                [
                    "C:\\Program Files (x86)\\Windows Kits\\10\\bin\\10.0.26100.0\\x64\\dxc.exe",
                    "C:\\Program Files (x86)\\Windows Kits\\10\\bin\\10.0.26100.0\\arm64\\dxc.exe",
                ]
                .iter()
                .map(PathBuf::from)
                .find(|p| p.exists())
            })
            .expect("dxc.exe (set LARP_BENCH_DXC)");
        let src = "RWStructuredBuffer<uint> u;\n[numthreads(64,1,1)]\nvoid main(uint3 id: SV_DispatchThreadID) { u[id.x & 1023u] += 1u; }\n";
        let src_path = std::env::temp_dir().join("larp6e_kernel.hlsl");
        std::fs::write(&src_path, src).expect("kernel source");
        let dxil_path = std::env::temp_dir().join("larp6e_kernel.dxil");
        let dxc_out = std::process::Command::new(&dxc)
            .args([
                "-T", "cs_6_0", "-E", "main", "-O3",
                src_path.to_str().expect("temp path utf8"),
                "-Fo",
                dxil_path.to_str().expect("temp path utf8"),
            ])
            .output()
            .expect("run dxc");
        assert!(
            dxc_out.status.success(),
            "dxc failed: {}",
            String::from_utf8_lossy(&dxc_out.stderr)
        );
        let kernel = std::fs::read(&dxil_path).expect("kernel dxil");

        let Some(device) = hardware_device() else {
            panic!("no real D3D12 device on this machine");
        };
        let adapter_name = {
            use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter3, IDXGIFactory6};
            match unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) } {
                Ok(factory) => {
                    let mut name = String::from("unknown");
                    let mut idx = 0u32;
                    while let Ok(a) = unsafe { factory.EnumAdapterByGpuPreference::<IDXGIAdapter3>(idx, windows::Win32::Graphics::Dxgi::DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) } {
                        idx += 1;
                        if let Ok(d) = unsafe { a.GetDesc1() } {
                            if d.Description.iter().take_while(|&&c| c != 0).count() > 0 {
                                name = String::from_utf16_lossy(&d.Description.iter().take_while(|&&c| c != 0).copied().collect::<Vec<_>>());
                            }
                            break;
                        }
                    }
                    name
                }
                Err(_) => String::from("unknown"),
            }
        };

        let direct_q: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT, Priority: 0,
                Flags: D3D12_COMMAND_QUEUE_FLAG_NONE, NodeMask: 0,
            }).expect("direct queue")
        };
        let compute_q: Option<ID3D12CommandQueue> = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, Priority: 0,
                Flags: D3D12_COMMAND_QUEUE_FLAG_NONE, NodeMask: 0,
            }).ok()
        };
        let freq = unsafe { direct_q.GetTimestampFrequency() }.unwrap_or(1);
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("a fence");
        let mut fence_value = 0u64;

        // Kernel root signature: root0 = 16 dwords constants (the churn
        // payload), root1 = UAV buffer, root2..4 = SRV buffers.
        let root_sig: ID3D12RootSignature = {
            let descs = [
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 16 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 1, RegisterSpace: 0 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 2, RegisterSpace: 0 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
            ];
            let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: descs.len() as u32,
                pParameters: descs.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            unsafe { D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }
                .expect("serialize root signature");
            let blob = blob.expect("root signature blob");
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                )
                .to_vec()
            };
            unsafe { device.CreateRootSignature(0, &bytes) }.expect("create root signature")
        };
        let pso: ID3D12PipelineState = {
            let pso: ID3D12PipelineState = unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root_sig),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: kernel.as_ptr().cast(),
                        BytecodeLength: kernel.len(),
                    },
                    ..Default::default()
                })
            }
            .expect("compute pso");
            pso
        };

        // Descriptor heap (Larp always sets one per list) + dummy buffers.
        let dheap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 8,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0,
            })
        }
        .expect("descriptor heap");
        let uav_buf = dummy_buffer(&device, 16 << 20);
        let srv_bufs: Vec<ID3D12Resource> = (0..3).map(|_| dummy_buffer(&device, 1 << 20)).collect();
        let buf200: Vec<ID3D12Resource> = (0..200).map(|_| dummy_buffer(&device, 64 << 10)).collect();
        let buf10: Vec<ID3D12Resource> = (0..10).map(|_| dummy_buffer(&device, 64 << 10)).collect();
        let constants16 = [7u32; 16];

        // ---- shared timing helpers (closures over the rig) ----
        // A: 1/30/100/200 lists, 7000 dispatches total, stamps 0/1.
        let (qheap_a, rb_a, mapped_a) = timestamp_rig(&device, 2);
        let mut pool: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> = Vec::new();
        for _ in 0..200 {
            pool.push(make_list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT).expect("pool list"));
        }
        let (resolve_alloc_a, resolve_list_a) =
            make_list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT).expect("A resolve list");
        let mut run_a = |lists_n: usize,
                     pool: &[(ID3D12CommandAllocator, ID3D12GraphicsCommandList)]|
         -> (f64, f64, f64) {
            // Record into pool[0] brackets via list 0? Timestamps must
            // bracket the whole batch: stamps at start of list 0 and end
            // of last list. Re-record with stamps inserted.
            let per = DISPATCHES_A / lists_n as u32;
            let mut i = 0u32;
            let t0 = std::time::Instant::now();
            for li in 0..lists_n {
                let list = &pool[li].1;
                unsafe {
                    if li == 0 { list.EndQuery(&qheap_a, D3D12_QUERY_TYPE_TIMESTAMP, 0); }
                    list.SetDescriptorHeaps(&[Some(dheap.clone())]);
                    list.SetComputeRootSignature(&root_sig);
                    list.SetPipelineState(&pso);
                    list.SetComputeRootUnorderedAccessView(1, uav_buf.GetGPUVirtualAddress());
                }
                let n = if li + 1 == lists_n { DISPATCHES_A - i } else { per };
                for _ in 0..n {
                    unsafe { list.Dispatch(GROUPS_SMALL.0, GROUPS_SMALL.1, GROUPS_SMALL.2) };
                }
                i += n;
                if li + 1 == lists_n {
                    unsafe { list.EndQuery(&qheap_a, D3D12_QUERY_TYPE_TIMESTAMP, 1); }
                }
                unsafe { list.Close().expect("close A list") };
            }
            let cpu_rec = t0.elapsed().as_secs_f64() * 1000.0;
            // Resolve in a dedicated list submitted AFTER the batch in
            // the same ExecuteCommandLists (queue order guarantees the
            // stamps land first). Pool lists are closed by now, so the
            // resolve cannot ride in pool[0].
            unsafe {
                resolve_list_a.ResolveQueryData(&qheap_a, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &rb_a, 0);
                resolve_list_a.Close().expect("close A resolve list");
            }
            let t1 = std::time::Instant::now();
            let mut cmd_lists: Vec<ID3D12CommandList> = pool[..lists_n]
                .iter()
                .map(|(_, l)| l.cast::<ID3D12CommandList>().expect("cast"))
                .collect();
            cmd_lists.push(resolve_list_a.cast::<ID3D12CommandList>().expect("cast resolve"));
            let refs: Vec<Option<ID3D12CommandList>> = cmd_lists.iter().cloned().map(Some).collect();
            unsafe { direct_q.ExecuteCommandLists(&refs) };
            fence_value += 1;
            let v = fence_value;
            unsafe {
                direct_q.Signal(&fence, v).expect("signal");
                while fence.GetCompletedValue() < v { std::thread::yield_now(); }
            }
            let wall = t1.elapsed().as_secs_f64() * 1000.0;
            let vals = unsafe { std::slice::from_raw_parts(mapped_a.cast::<u64>(), 2) };
            let gpu = us_between(freq, vals[0], vals[1]) / 1000.0;
            // Reset pool lists used this frame.
            for li in 0..lists_n {
                unsafe { pool[li].1.Reset(&pool[li].0, None) }.expect("reset A list");
            }
            unsafe { resolve_list_a.Reset(&resolve_alloc_a, None) }.expect("reset A resolve");
            (gpu, wall, cpu_rec)
        };

        eprintln!("BENCH6E header freq_hz={freq} adapter={adapter_name} warmup={warmup} measured={measured}");
        for &lists_n in &[1usize, 30, 100, 200] {
            let mut gpus = Vec::new();
            let mut walls = Vec::new();
            let mut cpus = Vec::new();
            for f in 0..total_frames {
                let (g, w, c) = run_a(lists_n, &pool);
                if f >= warmup { gpus.push(g); walls.push(w); cpus.push(c); }
            }
            eprintln!(
                "BENCH6E A lists={lists_n} gpu_ms={:.4} wall_ms={:.4} cpu_rec_ms={:.4} dispatches={DISPATCHES_A}",
                median_ms(&gpus), median_ms(&walls), median_ms(&cpus)
            );
        }
        unsafe { rb_a.Unmap(0, None) };

        // ---- B: barriers between 200 tiny dispatches, ONE list ----
        let (alloc_b, list_b) = make_list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT).expect("B list");
        let stamps_b = 2u32;
        let (qheap_b, rb_b, mapped_b) = timestamp_rig(&device, stamps_b);
        let list7_b: ID3D12GraphicsCommandList7 = list_b.cast().expect("B list7");
        #[derive(Clone, Copy, PartialEq)]
        enum BVar { None_, SyncAll, LegacyUav, Buf200, Buf10, BufUav }
        let bvars = [
            (BVar::None_, "none"),
            (BVar::SyncAll, "sync_all"),
            (BVar::LegacyUav, "legacy_uav"),
            (BVar::Buf200, "buf200"),
            (BVar::Buf10, "buf10"),
            (BVar::BufUav, "buf_uav"),
        ];
        for &(variant, name) in &bvars {
            let mut failed = false;
            let mut gpus = Vec::new();
            let mut walls = Vec::new();
            for f in 0..total_frames {
                let t0 = std::time::Instant::now();
                unsafe {
                    list_b.EndQuery(&qheap_b, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    list_b.SetDescriptorHeaps(&[Some(dheap.clone())]);
                    list_b.SetComputeRootSignature(&root_sig);
                    list_b.SetPipelineState(&pso);
                    list_b.SetComputeRootUnorderedAccessView(1, uav_buf.GetGPUVirtualAddress());
                    for i in 0..DISPATCHES_B {
                        list_b.Dispatch(GROUPS_SMALL.0, GROUPS_SMALL.1, GROUPS_SMALL.2);
                        if i + 1 < DISPATCHES_B {
                            match variant {
                                BVar::None_ => {}
                                BVar::SyncAll => {
                                    let gb = D3D12_GLOBAL_BARRIER {
                                        SyncBefore: D3D12_BARRIER_SYNC_ALL,
                                        SyncAfter: D3D12_BARRIER_SYNC_ALL,
                                        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                                        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                                    };
                                    let group = D3D12_BARRIER_GROUP {
                                        Type: D3D12_BARRIER_TYPE_GLOBAL,
                                        NumBarriers: 1,
                                        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb },
                                    };
                                    list7_b.Barrier(&[group]);
                                }
                                BVar::LegacyUav => {
                                    let barrier = D3D12_RESOURCE_BARRIER {
                                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
                                        },
                                    };
                                    list_b.ResourceBarrier(&[barrier]);
                                }
                                BVar::Buf200 | BVar::Buf10 | BVar::BufUav => {
                                    let (res, uav_access): (&ID3D12Resource, bool) = match variant {
                                        BVar::Buf200 => (&buf200[i as usize % 200], false),
                                        BVar::Buf10 => (&buf10[i as usize % 10], false),
                                        _ => (&uav_buf, true),
                                    };
                                    let access = if uav_access {
                                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                                    } else {
                                        D3D12_BARRIER_ACCESS_COMMON
                                    };
                                    let bb = D3D12_BUFFER_BARRIER {
                                        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                        AccessBefore: access,
                                        AccessAfter: access,
                                        pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                                        Offset: 0,
                                        Size: u64::MAX,
                                    };
                                    let group = D3D12_BARRIER_GROUP {
                                        Type: D3D12_BARRIER_TYPE_BUFFER,
                                        NumBarriers: 1,
                                        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &bb },
                                    };
                                    list7_b.Barrier(&[group]);
                                }
                            }
                        }
                    }
                    list_b.EndQuery(&qheap_b, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    list_b.ResolveQueryData(&qheap_b, D3D12_QUERY_TYPE_TIMESTAMP, 0, stamps_b, &rb_b, 0);
                    match list_b.Close() {
                        Ok(()) => {}
                        Err(e) => {
                            eprintln!("BENCH6E B variant={name} stage=close-failed err={e}");
                            let _ = list_b.Reset(&alloc_b, None);
                            failed = true;
                        }
                    }
                }
                let _cpu = t0.elapsed();
                if failed {
                    // Close failed: the list was already reset in the
                    // handler; nothing executed, nothing to sample.
                    // Abandon this variant (reported above).
                    break;
                }
                let t1 = std::time::Instant::now();
                fence_value += 1;
                let v = fence_value;
                let cmd: ID3D12CommandList = list_b.cast().expect("cast B");
                unsafe {
                    direct_q.ExecuteCommandLists(&[Some(cmd)]);
                    direct_q.Signal(&fence, v).expect("signal");
                    while fence.GetCompletedValue() < v { std::thread::yield_now(); }
                }
                let wall = t1.elapsed().as_secs_f64() * 1000.0;
                let vals = unsafe { std::slice::from_raw_parts(mapped_b.cast::<u64>(), stamps_b as usize) };
                let gpu = us_between(freq, vals[0], vals[1]) / 1000.0;
                if f >= warmup { gpus.push(gpu); walls.push(wall); }
                unsafe { list_b.Reset(&alloc_b, None) }.expect("reset B list");
            }
            if gpus.is_empty() {
                let _ = failed;
                eprintln!("BENCH6E B variant={name} stage=no-samples");
            } else {
                eprintln!(
                    "BENCH6E B variant={name} gpu_ms={:.4} wall_ms={:.4} barriers={} dispatches={DISPATCHES_B}",
                    median_ms(&gpus), median_ms(&walls), DISPATCHES_B - 1
                );
            }
        }
        unsafe { rb_b.Unmap(0, None) };
        let _ = (&alloc_b, &list_b);

        // ---- C: root-constant churn, 7000 dispatches, ONE list ----
        let (alloc_c, list_c) = make_list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT).expect("C list");
        let (qheap_c, rb_c, mapped_c) = timestamp_rig(&device, 2);
        for &churn in &[false, true] {
            let mut gpus = Vec::new();
            let mut walls = Vec::new();
            let mut cpus = Vec::new();
            for f in 0..total_frames {
                let t0 = std::time::Instant::now();
                unsafe {
                    list_c.EndQuery(&qheap_c, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    list_c.SetDescriptorHeaps(&[Some(dheap.clone())]);
                    list_c.SetComputeRootSignature(&root_sig);
                    list_c.SetPipelineState(&pso);
                    list_c.SetComputeRootUnorderedAccessView(1, uav_buf.GetGPUVirtualAddress());
                    for _ in 0..DISPATCHES_A {
                        if churn {
                            list_c.SetComputeRoot32BitConstants(0, 16, constants16.as_ptr().cast(), 0);
                            list_c.SetComputeRootShaderResourceView(2, srv_bufs[0].GetGPUVirtualAddress());
                            list_c.SetComputeRootShaderResourceView(3, srv_bufs[1].GetGPUVirtualAddress());
                            list_c.SetComputeRootShaderResourceView(4, srv_bufs[2].GetGPUVirtualAddress());
                        }
                        list_c.Dispatch(GROUPS_SMALL.0, GROUPS_SMALL.1, GROUPS_SMALL.2);
                    }
                    list_c.EndQuery(&qheap_c, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    list_c.ResolveQueryData(&qheap_c, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &rb_c, 0);
                    list_c.Close().expect("close C list");
                }
                let cpu = t0.elapsed().as_secs_f64() * 1000.0;
                let t1 = std::time::Instant::now();
                fence_value += 1;
                let v = fence_value;
                let cmd: ID3D12CommandList = list_c.cast().expect("cast C");
                unsafe {
                    direct_q.ExecuteCommandLists(&[Some(cmd)]);
                    direct_q.Signal(&fence, v).expect("signal");
                    while fence.GetCompletedValue() < v { std::thread::yield_now(); }
                }
                let wall = t1.elapsed().as_secs_f64() * 1000.0;
                let vals = unsafe { std::slice::from_raw_parts(mapped_c.cast::<u64>(), 2) };
                let gpu = us_between(freq, vals[0], vals[1]) / 1000.0;
                if f >= warmup { gpus.push(gpu); walls.push(wall); cpus.push(cpu); }
                unsafe { list_c.Reset(&alloc_c, None) }.expect("reset C list");
            }
            eprintln!(
                "BENCH6E C churn={} gpu_ms={:.4} wall_ms={:.4} cpu_rec_ms={:.4} dispatches={DISPATCHES_A}",
                if churn { "on" } else { "off" },
                median_ms(&gpus), median_ms(&walls), median_ms(&cpus)
            );
        }
        unsafe { rb_c.Unmap(0, None) };
        let _ = (&alloc_c, &list_c);

        // ---- D: serial vs 2-queue overlap ----
        if let Some(cq) = &compute_q {
            let (alloc_d1, list_d1) = make_list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT).expect("D direct list");
            let (alloc_d2, list_d2) = make_list(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE).expect("D compute list");
            let (qheap_d, rb_d, mapped_d) = timestamp_rig(&device, 2);
            let record_chain = |list: &ID3D12GraphicsCommandList, groups: (u32, u32, u32), n: usize, bracket: Option<u32>| {
                unsafe {
                    if let Some(s) = bracket { list.EndQuery(&qheap_d, D3D12_QUERY_TYPE_TIMESTAMP, s); }
                    list.SetDescriptorHeaps(&[Some(dheap.clone())]);
                    list.SetComputeRootSignature(&root_sig);
                    list.SetPipelineState(&pso);
                    list.SetComputeRootUnorderedAccessView(1, uav_buf.GetGPUVirtualAddress());
                    for _ in 0..n { list.Dispatch(groups.0, groups.1, groups.2); }
                    // Stamp 1 is written by the caller (end of the whole
                    // frame), never here: in serial mode the medium set
                    // shares this list after the heavy chain.
                }
            };
            let mut serial_gpu = Vec::new();
            let mut serial_wall = Vec::new();
            let mut par_gpu = Vec::new();
            let mut par_wall = Vec::new();
            for f in 0..total_frames {
                // serial: heavy then medium on DIRECT, bracketed.
                record_chain(&list_d1, GROUPS_HEAVY, HEAVY_CHAIN, Some(0));
                record_chain(&list_d1, GROUPS_HEAVY, MED_SET, None);
                unsafe {
                    list_d1.EndQuery(&qheap_d, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    list_d1.ResolveQueryData(&qheap_d, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &rb_d, 0);
                    list_d1.Close().expect("close D serial");
                }
                let t1 = std::time::Instant::now();
                fence_value += 1;
                let v = fence_value;
                let cmd1: ID3D12CommandList = list_d1.cast().expect("cast D1");
                unsafe {
                    direct_q.ExecuteCommandLists(&[Some(cmd1)]);
                    direct_q.Signal(&fence, v).expect("signal");
                    while fence.GetCompletedValue() < v { std::thread::yield_now(); }
                }
                let swall = t1.elapsed().as_secs_f64() * 1000.0;
                let vals = unsafe { std::slice::from_raw_parts(mapped_d.cast::<u64>(), 2) };
                let sgpu = us_between(freq, vals[0], vals[1]) / 1000.0;
                unsafe { list_d1.Reset(&alloc_d1, None) }.expect("reset D1");

                // parallel: heavy on DIRECT (bracket start), medium on COMPUTE.
                record_chain(&list_d1, GROUPS_HEAVY, HEAVY_CHAIN, Some(0));
                unsafe { list_d1.Close().expect("close D heavy") };
                record_chain(&list_d2, GROUPS_HEAVY, MED_SET, None);
                unsafe { list_d2.Close().expect("close D med") };
                let t2 = std::time::Instant::now();
                fence_value += 1;
                let pv = fence_value;
                let cm1: ID3D12CommandList = list_d1.cast().expect("cast D1p");
                let cm2: ID3D12CommandList = list_d2.cast().expect("cast D2p");
                unsafe {
                    direct_q.ExecuteCommandLists(&[Some(cm1)]);
                    cq.ExecuteCommandLists(&[Some(cm2)]);
                    cq.Signal(&fence, pv).expect("signal compute");
                    direct_q.Signal(&fence, pv).expect("signal direct");
                    while fence.GetCompletedValue() < pv { std::thread::yield_now(); }
                }
                let pwall = t2.elapsed().as_secs_f64() * 1000.0;
                // GPU span: DIRECT bracket needs an end stamp after both
                // queues drain; record it in a follow-up tiny list. The
                // heavy list is closed, so Reset it first (its run is
                // fence-complete). The end stamp therefore lands a
                // submission-gap after the true parallel end; the wall
                // overlap_ms is the primary D number.
                unsafe { list_d1.Reset(&alloc_d1, None) }.expect("reset D1 for endstamp");
                unsafe {
                    list_d1.EndQuery(&qheap_d, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    list_d1.ResolveQueryData(&qheap_d, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &rb_d, 0);
                    list_d1.Close().expect("close D endstamp");
                }
                fence_value += 1;
                let ev = fence_value;
                let cme: ID3D12CommandList = list_d1.cast().expect("cast D1e");
                unsafe {
                    direct_q.ExecuteCommandLists(&[Some(cme)]);
                    direct_q.Signal(&fence, ev).expect("signal end");
                    while fence.GetCompletedValue() < ev { std::thread::yield_now(); }
                }
                let pvals = unsafe { std::slice::from_raw_parts(mapped_d.cast::<u64>(), 2) };
                let pgpu = us_between(freq, pvals[0], pvals[1]) / 1000.0;
                unsafe { list_d1.Reset(&alloc_d1, None) }.expect("reset D1p");
                unsafe { list_d2.Reset(&alloc_d2, None) }.expect("reset D2p");

                if f >= warmup {
                    serial_gpu.push(sgpu); serial_wall.push(swall);
                    par_gpu.push(pgpu); par_wall.push(pwall);
                }
            }
            let s_m = median_ms(&serial_wall);
            let p_m = median_ms(&par_wall);
            eprintln!(
                "BENCH6E D mode=serial gpu_ms={:.4} wall_ms={:.4} heavy={HEAVY_CHAIN} med={MED_SET}",
                median_ms(&serial_gpu), s_m
            );
            eprintln!(
                "BENCH6E D mode=parallel gpu_ms={:.4} wall_ms={:.4} heavy={HEAVY_CHAIN} med={MED_SET}",
                median_ms(&par_gpu), p_m
            );
            eprintln!("BENCH6E D overlap_ms={:.4}", s_m - p_m);
            unsafe { rb_d.Unmap(0, None) };
            let _ = (&alloc_d1, &alloc_d2, &list_d1, &list_d2);
        } else {
            eprintln!("BENCH6E D mode=unavailable reason=no-compute-queue");
        }

        eprintln!(
            "BENCH6E done removed_ok={}",
            unsafe { device.GetDeviceRemovedReason() }.is_ok()
        );
    }

    /// Wave 18A: targeted-legacy vs global UAV→UAV barrier cost on RTX 5090.
    ///
    /// Wave 17 live telemetry: ~99.7% of remaining ~600 `fallback-global`
    /// barriers/frame are UAV→UAV (`shadow-miss = 0.0`); `coalesce_globals`
    /// still leaves ~280 global UAV→UAV flushes/frame. Production keeps
    /// UAV→UAV global because a targeted enhanced `D3D12_BUFFER_BARRIER`
    /// with UAV on both sides fails `Close()` with `0x80070057` on RTX 5090
    /// (Wave 6E, driver 621.47; `barriers::buffer_entry_targetable`).
    /// This bench answers the remaining question with hard Blackwell data:
    /// is a *targeted legacy* UAV barrier (`D3D12_RESOURCE_BARRIER_TYPE_UAV`
    /// with `pResource = buf`, a different API path than enhanced buffer
    /// barriers) legal on DIRECT and COMPUTE, and what does each form cost?
    ///
    /// Forms measured (200 small dispatches back-to-back in ONE list,
    /// bracketed by two GPU timestamps; per-barrier µs = (form − none)/199):
    /// 1. `global-enhanced`: `D3D12_GLOBAL_BARRIER`
    ///    `SYNC_COMPUTE_SHADING / ACCESS_UNORDERED_ACCESS →
    ///     ACCESS_UNORDERED_ACCESS` (today's production form).
    /// 2. `global-legacy`: `D3D12_RESOURCE_BARRIER_TYPE_UAV`, `pResource = NULL`.
    /// 3. `targeted-legacy`: legacy UAV with `pResource = buf`
    ///    (alternating two buffers when `LARP_BENCH_UAV_TWO=1` semantics:
    ///    here always two buffers alternated) — plus a Close/execute
    ///    legality verdict on DIRECT and COMPUTE (no `0x80070057`).
    /// A `none` baseline (dispatches only) is subtracted so dispatch cost
    /// does not masquerade as barrier cost.
    ///
    /// ```text
    /// cargo test -p larp-gpu --release --lib \
    ///   shaderbench::tests::bench_uav_uav_legacy_targeted_vs_global_on_5090 \
    ///   -- --ignored --nocapture --test-threads=1
    /// ```
    /// Env: `LARP_BENCH_UAV_N` measured iterations (default 30, after 5
    /// warmup); `LARP_BENCH_UAV_DISPATCHES` dispatches per list (default 200).
    #[test]
    #[ignore = "needs a real D3D12 device (RTX 5090); Wave 18A UAV→UAV barrier probe"]
    fn bench_uav_uav_legacy_targeted_vs_global_on_5090() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;

        const WARMUP_UAV: usize = 5;
        const MEASURED_UAV: usize = 30;
        const DISPATCHES_UAV: u32 = 200;

        let measured_n: usize = std::env::var("LARP_BENCH_UAV_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(MEASURED_UAV)
            .max(1);
        let dispatches: u32 = std::env::var("LARP_BENCH_UAV_DISPATCHES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DISPATCHES_UAV)
            .max(2);
        let total = WARMUP_UAV + measured_n;
        let barriers_per_list = (dispatches - 1) as f64;

        let Some(device) = hardware_device() else {
            panic!("no real D3D12 device on this machine");
        };
        let direct_q: ID3D12CommandQueue = unsafe {
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    Priority: 0,
                    Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                    NodeMask: 0,
                })
                .expect("direct queue")
        };
        let compute_q: Option<ID3D12CommandQueue> = unsafe {
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    Priority: 0,
                    Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                    NodeMask: 0,
                })
                .ok()
        };
        let freq = unsafe { direct_q.GetTimestampFrequency() }.unwrap_or(1);
        let fence: ID3D12Fence =
            unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("a fence");
        let mut fence_value = 0u64;

        // Minimal compute kernel: one tiny UAV RMW dispatch. Compiled with
        // dxc when present (same probe as bench_frontend_and_barriers);
        // without dxc the legality legs below still run dispatch-free
        // (barrier-only lists), only the timed forms need the kernel.
        let kernel: Option<Vec<u8>> = (|| {
            let dxc = std::env::var_os("LARP_BENCH_DXC")
                .map(PathBuf::from)
                .filter(|p| p.exists())
                .or_else(|| {
                    [
                        "C:\\Program Files (x86)\\Windows Kits\\10\\bin\\10.0.26100.0\\x64\\dxc.exe",
                        "C:\\Program Files (x86)\\Windows Kits\\10\\bin\\10.0.26100.0\\arm64\\dxc.exe",
                    ]
                    .iter()
                    .map(PathBuf::from)
                    .find(|p| p.exists())
                })?;
            let src = "RWStructuredBuffer<uint> u;\n[numthreads(64,1,1)]\nvoid main(uint3 id: SV_DispatchThreadID) { u[id.x & 1023u] += 1u; }\n";
            let src_path = std::env::temp_dir().join("larp18a_uav_kernel.hlsl");
            std::fs::write(&src_path, src).ok()?;
            let dxil_path = std::env::temp_dir().join("larp18a_uav_kernel.dxil");
            let out = std::process::Command::new(&dxc)
                .args([
                    "-T", "cs_6_0", "-E", "main", "-O3",
                    src_path.to_str()?,
                    "-Fo",
                    dxil_path.to_str()?,
                ])
                .output()
                .ok()?;
            if !out.status.success() {
                return None;
            }
            std::fs::read(&dxil_path).ok()
        })();

        // Root signature + PSO: root0 = UAV buffer (the only binding the
        // kernel needs). Without a kernel, lists record barriers only.
        let (root_sig, pso): (Option<ID3D12RootSignature>, Option<ID3D12PipelineState>) =
            match &kernel {
                Some(dxil) => {
                    let descs = [D3D12_ROOT_PARAMETER {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                        Anonymous: D3D12_ROOT_PARAMETER_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR {
                                ShaderRegister: 0,
                                RegisterSpace: 0,
                            },
                        },
                        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                    }];
                    let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                        NumParameters: descs.len() as u32,
                        pParameters: descs.as_ptr(),
                        NumStaticSamplers: 0,
                        pStaticSamplers: std::ptr::null(),
                        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
                    };
                    let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
                    unsafe {
                        D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                    }
                    .expect("serialize root signature");
                    let blob = blob.expect("root signature blob");
                    let bytes = unsafe {
                        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
                            .to_vec()
                    };
                    let sig: ID3D12RootSignature =
                        unsafe { device.CreateRootSignature(0, &bytes) }.expect("create root signature");
                    let pso: ID3D12PipelineState = unsafe {
                        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                            pRootSignature: std::mem::transmute_copy(&sig),
                            CS: D3D12_SHADER_BYTECODE {
                                pShaderBytecode: dxil.as_ptr().cast(),
                                BytecodeLength: dxil.len(),
                            },
                            ..Default::default()
                        })
                    }
                    .expect("compute pso");
                    (Some(sig), Some(pso))
                }
                None => (None, None),
            };

        // Two distinct UAV buffers: targeted form alternates them, so a
        // win cannot be a same-resource no-op the driver elides.
        let buf_a = dummy_buffer(&device, 64 << 10);
        let buf_b = dummy_buffer(&device, 64 << 10);
        let bufs = [&buf_a, &buf_b];

        #[derive(Clone, Copy, PartialEq)]
        enum UavForm {
            None,
            GlobalEnhanced,
            GlobalLegacy,
            TargetedLegacy,
        }

        // Record one list: timestamps bracket dispatches+barriers. When
        // `with_dispatch` is false the list carries barriers only (1
        // barrier, legality probe). Returns the Close() result.
        fn record_uav_list(
            device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
            list_type: D3D12_COMMAND_LIST_TYPE,
            form: UavForm,
            dispatches: u32,
            with_dispatch: bool,
            root_sig: Option<&ID3D12RootSignature>,
            pso: Option<&ID3D12PipelineState>,
            bufs: [&ID3D12Resource; 2],
            qheap: &ID3D12QueryHeap,
            rb: &ID3D12Resource,
        ) -> (
            windows::core::Result<()>,
            ID3D12CommandAllocator,
            ID3D12GraphicsCommandList,
        ) {
            let (alloc, list) = make_list(device, list_type).expect("uav bench list");
            let list7: ID3D12GraphicsCommandList7 = list.cast().expect("list7 for enhanced barriers");
            unsafe {
                list.EndQuery(qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                if with_dispatch {
                    if let (Some(sig), Some(pso)) = (root_sig, pso) {
                        list.SetComputeRootSignature(sig);
                        list.SetPipelineState(pso);
                        list.SetComputeRootUnorderedAccessView(0, bufs[0].GetGPUVirtualAddress());
                    }
                }
                let n_barriers = if with_dispatch { dispatches.saturating_sub(1) } else { 1 };
                for i in 0..dispatches.max(u32::from(!with_dispatch)) {
                    if with_dispatch && pso.is_some() {
                        list.Dispatch(1, 1, 1);
                    }
                    if i < n_barriers {
                        match form {
                            UavForm::None => {}
                            UavForm::GlobalEnhanced => {
                                let gb = D3D12_GLOBAL_BARRIER {
                                    SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                    SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                    AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                    AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                };
                                let group = D3D12_BARRIER_GROUP {
                                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                                    NumBarriers: 1,
                                    Anonymous: D3D12_BARRIER_GROUP_0 {
                                        pGlobalBarriers: &gb,
                                    },
                                };
                                list7.Barrier(&[group]);
                            }
                            UavForm::GlobalLegacy => {
                                let barrier = D3D12_RESOURCE_BARRIER {
                                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                            pResource: std::mem::ManuallyDrop::new(None),
                                        }),
                                    },
                                };
                                list.ResourceBarrier(&[barrier]);
                            }
                            UavForm::TargetedLegacy => {
                                let res = bufs[(i as usize) % 2];
                                let barrier = D3D12_RESOURCE_BARRIER {
                                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                            pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                                        }),
                                    },
                                };
                                list.ResourceBarrier(&[barrier]);
                            }
                        }
                    }
                }
                list.EndQuery(qheap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                list.ResolveQueryData(qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, rb, 0);
            }
            let closed = unsafe { list.Close() };
            (closed, alloc, list)
        }

        // ---- Legality: targeted legacy UAV Close()+execute, DIRECT+COMPUTE ----
        let (qheap_l, rb_l, _mapped_l) = timestamp_rig(&device, 2);
        for (qname, qtype, queue) in [
            ("DIRECT", D3D12_COMMAND_LIST_TYPE_DIRECT, Some(&direct_q)),
            (
                "COMPUTE",
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                compute_q.as_ref(),
            ),
        ] {
            let Some(queue) = queue else {
                eprintln!("BENCH18A legal queue={qname} stage=unavailable reason=no-queue");
                continue;
            };
            for (fname, form) in [
                ("global-enhanced", UavForm::GlobalEnhanced),
                ("global-legacy", UavForm::GlobalLegacy),
                ("targeted-legacy", UavForm::TargetedLegacy),
            ] {
                let (closed, _alloc, list) =
                    record_uav_list(&device, qtype, form, 2, true, root_sig.as_ref(), pso.as_ref(), bufs, &qheap_l, &rb_l);
                match closed {
                    Ok(()) => {
                        fence_value += 1;
                        let v = fence_value;
                        let cmd: ID3D12CommandList = list.cast().expect("cast legal");
                        unsafe {
                            queue.ExecuteCommandLists(&[Some(cmd)]);
                            queue.Signal(&fence, v).expect("legal signal");
                            while fence.GetCompletedValue() < v {
                                std::thread::yield_now();
                            }
                        }
                        eprintln!(
                            "BENCH18A legal queue={qname} form={fname} close=ok execute=ok removed_ok={}",
                            unsafe { device.GetDeviceRemovedReason() }.is_ok()
                        );
                    }
                    Err(e) => {
                        eprintln!(
                            "BENCH18A legal queue={qname} form={fname} close=FAILED err={e} (0x80070057 = E_INVALIDARG)"
                        );
                    }
                }
            }
        }
        unsafe { rb_l.Unmap(0, None) };

        // ---- Timed: DIRECT queue, 200 dispatches/list (needs kernel) ----
        if kernel.is_none() {
            eprintln!("BENCH18A timed stage=skipped reason=no-dxc-kernel (set LARP_BENCH_DXC)");
            eprintln!(
                "BENCH18A done removed_ok={}",
                unsafe { device.GetDeviceRemovedReason() }.is_ok()
            );
            return;
        }
        let (qheap, rb, mapped) = timestamp_rig(&device, 2);
        let queue = &direct_q;
        let mut baseline_us: Option<f64> = None;
        for (fname, form) in [
            ("none", UavForm::None),
            ("global-enhanced", UavForm::GlobalEnhanced),
            ("global-legacy", UavForm::GlobalLegacy),
            ("targeted-legacy", UavForm::TargetedLegacy),
        ] {
            let mut gpus = Vec::new();
            let mut walls = Vec::new();
            let mut close_failed = false;
            for f in 0..total {
                let (closed, _alloc, list) = record_uav_list(
                    &device,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    form,
                    dispatches,
                    true,
                    root_sig.as_ref(),
                    pso.as_ref(),
                    bufs,
                    &qheap,
                    &rb,
                );
                if let Err(e) = closed {
                    eprintln!("BENCH18A timed form={fname} stage=close-failed err={e}");
                    close_failed = true;
                    break;
                }
                let t1 = std::time::Instant::now();
                fence_value += 1;
                let v = fence_value;
                let cmd: ID3D12CommandList = list.cast().expect("cast timed");
                unsafe {
                    queue.ExecuteCommandLists(&[Some(cmd)]);
                    queue.Signal(&fence, v).expect("timed signal");
                    while fence.GetCompletedValue() < v {
                        std::thread::yield_now();
                    }
                }
                let wall = t1.elapsed().as_secs_f64() * 1000.0;
                let vals = unsafe { std::slice::from_raw_parts(mapped.cast::<u64>(), 2) };
                let gpu = us_between(freq, vals[0], vals[1]) / 1000.0;
                if f >= WARMUP_UAV {
                    gpus.push(gpu);
                    walls.push(wall);
                }
            }
            if close_failed || gpus.is_empty() {
                eprintln!("BENCH18A timed form={fname} stage=no-samples");
                continue;
            }
            let gpu_ms = median_ms(&gpus);
            let wall_ms = median_ms(&walls);
            if form == UavForm::None {
                baseline_us = Some(gpu_ms * 1000.0);
            }
            let base = baseline_us.unwrap_or(0.0);
            let per_barrier_us = if form == UavForm::None {
                0.0
            } else {
                ((gpu_ms * 1000.0) - base) / barriers_per_list
            };
            eprintln!(
                "BENCH18A timed form={fname} gpu_ms={gpu_ms:.4} wall_ms={wall_ms:.4} barriers={} per_barrier_us={per_barrier_us:.4}",
                dispatches - 1
            );
        }
        unsafe { rb.Unmap(0, None) };
        eprintln!(
            "BENCH18A done removed_ok={}",
            unsafe { device.GetDeviceRemovedReason() }.is_ok()
        );
    }

}
