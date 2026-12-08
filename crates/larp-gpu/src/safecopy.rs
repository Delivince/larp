//! Reads of title memory in place, without a call into the system (x86_64
//! builds), where we know the pages are readable before touching them.
//!
//! A refresh reads title memory through the kernel
//! (`crate::host::copy_mapped`, `ReadProcessMemory` of our own process) so
//! that a page that is not there (the runtime remapping it, a streamed
//! texture's missing mips) makes the read fail instead of faulting. That is
//! a system call per range: 19,592 a frame in the refresh phase of one run,
//! 75.9 ms with their bytes, and under Wine each one also takes the lock
//! over the process's memory map.
//!
//! Here the bytes are copied by one `rep movsb`, only where the source is
//! known readable from our own notes, decided before the copy
//! (`crate::watch::read_only_why`): every 64 KiB block of the range is
//! view memory we made read-only ourselves and the runtime has not remapped
//! since, and the copy runs while the runtime cannot remap it
//! (`crate::watch::title_memory_reading_now`). Only into memory of ours
//! (`crate::host::read_to`). Anything else (write-watched heaps, whose
//! protection is the title's; blocks open for writing; memory that is no
//! title memory, such as the thread stack beside title memory that one run
//! read through its guard page) goes through the kernel, as before.
//!
//! Two kinds of memory are read in place with the guards not asked:
//! - a range that lies whole in one of the title's heaps committed at their
//!   reservation, the write-combined heap and the coherent heaps
//!   (`crate::regions::in_committed_heap`), with nothing asked at all: the
//!   title makes each with one call that reserves and commits it readable
//!   and writable, the runtime answers the call with plain committed memory
//!   and maps no view into it (`larp_hle`, `XMemVirtualAlloc`), the
//!   title has no call that changes a protection, and it frees them only as
//!   it ends. Buffer objects' and taken buffers' bytes are read from them
//!   at every close of a lock;
//! - a range that views the runtime mapped show whole
//!   (`crate::titleviews::shown`), asked while the mapping holds still, for
//!   every reader ([`read`] says why such a view is readable).
//!
//! A vectored handler stays as a backstop: an access violation or in-page
//! error at the routine's one copy instruction sends the thread to the
//! failure return, and the kernel then reads the range. The reads above
//! expect none; one reader relies on it ([`copy_known`] of memory that
//! may be gone). A guard page touched by the copy goes the same way, its
//! guard put back on before the thread moves on; stack overflows are not
//! taken. If the handler cannot be installed, nothing is copied in place.

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".section .text,\"xr\"",
    ".p2align 4",
    ".globl larp_read_in_place",
    ".def larp_read_in_place; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place",
    "larp_read_in_place:",
    "push rdi",
    ".seh_pushreg rdi",
    "push rsi",
    ".seh_pushreg rsi",
    ".seh_endprologue",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    ".globl larp_read_in_place_at",
    "larp_read_in_place_at:",
    "rep movsb",
    "xor eax, eax",
    "pop rsi",
    "pop rdi",
    "ret",
    ".globl larp_read_in_place_fault",
    "larp_read_in_place_fault:",
    "mov eax, 1",
    "pop rsi",
    "pop rdi",
    "ret",
    ".seh_endproc",
    // AVX2 128-byte-per-iteration streaming copy into write-combined (UPLOAD)
    // and write-back host memory. Avoids AMD Zen 4/5 `rep movsb` ~5 GB/s WC
    // degradation (reaches ~35-55 GB/s). Uses only volatile Windows x64 regs.
    // Args: rcx = dst, rdx = src, r8 = len. Returns 0 on success, 1 on fault.
    ".p2align 4",
    ".globl larp_read_in_place_avx2",
    ".def larp_read_in_place_avx2; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx2",
    "larp_read_in_place_avx2:",
    ".seh_endprologue",
    ".globl larp_read_in_place_avx2_begin",
    "larp_read_in_place_avx2_begin:",
    "cmp r8, 128",
    "jb 3f",
    // Align dst (rcx) up to a 32-byte boundary with an unaligned 32-byte head.
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "mov rax, rcx",
    "and rax, 31",
    "mov r9, 32",
    "sub r9, rax",
    "add rcx, r9",
    "add rdx, r9",
    "sub r8, r9",
    "cmp r8, 128",
    "jb 3f",
    ".p2align 4",
    "2:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "cmp r8, 128",
    "jae 2b",
    "3:",
    "cmp r8, 32",
    "jb 4f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "jmp 3b",
    "4:",
    "cmp r8, 8",
    "jb 5f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "jmp 4b",
    "5:",
    "test r8, r8",
    "jz 6f",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "inc rdx",
    "inc rcx",
    "dec r8",
    "jmp 5b",
    ".globl larp_read_in_place_avx2_end",
    "larp_read_in_place_avx2_end:",
    "6:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx2_fault",
    "larp_read_in_place_avx2_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    /// Copies `len` bytes from `src` to `dst`; 0 if done, 1 if a page
    /// faulted (part of `dst` may be written).
    fn larp_read_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn larp_read_in_place_avx2(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// The copy instruction, and where a fault in it goes on.
    static larp_read_in_place_at: u8;
    static larp_read_in_place_fault: u8;
    static larp_read_in_place_avx2_begin: u8;
    static larp_read_in_place_avx2_end: u8;
    static larp_read_in_place_avx2_fault: u8;
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn copy_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32 {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static MODE: AtomicU8 = AtomicU8::new(0);
    let mode = match MODE.load(Relaxed) {
        0 => {
            let m = if std::is_x86_feature_detected!("avx2") { 2 } else { 1 };
            MODE.store(m, Relaxed);
            m
        }
        m => m,
    };
    if mode == 2 {
        unsafe { larp_read_in_place_avx2(dst, src, len) }
    } else {
        unsafe { larp_read_in_place(dst, src, len) }
    }
}

/// Installs the vectored handler once; whether it is installed. Without
/// it a fault at the copy instruction would end the process, so every copy
/// in place is refused then ([`copy_if_installed`]) and the kernel reads.
#[cfg(target_arch = "x86_64")]
fn install() -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows_sys::Win32::Foundation::{
        EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR, NTSTATUS, STATUS_GUARD_PAGE_VIOLATION,
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and the
        // faulting thread's context.
        unsafe {
            let r = &*(*info).ExceptionRecord;
            let code = r.ExceptionCode;
            let guard = code == STATUS_GUARD_PAGE_VIOLATION;
            if !guard && code != EXCEPTION_ACCESS_VIOLATION as NTSTATUS && code != EXCEPTION_IN_PAGE_ERROR as NTSTATUS {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let context = &mut *(*info).ContextRecord;
            let rip = context.Rip as usize;
            let in_rep = rip == std::ptr::addr_of!(larp_read_in_place_at) as usize;
            let avx2_begin = std::ptr::addr_of!(larp_read_in_place_avx2_begin) as usize;
            let avx2_end = std::ptr::addr_of!(larp_read_in_place_avx2_end) as usize;
            let in_avx2 = rip >= avx2_begin && rip < avx2_end;
            if !in_rep && !in_avx2 {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            // A guard page our copy touched: the system took the guard off
            // the page as it raised this. It goes back on before the thread
            // moves on, so whatever the guard is for (another thread's stack
            // growing) still sees its next touch.
            if guard && r.NumberParameters >= 2 {
                rearm_guard(r.ExceptionInformation[1]);
            }
            // Not expected (the source is known readable, the destination
            // is ours): the kernel reads the range, as it would have.
            context.Rip = if in_avx2 { std::ptr::addr_of!(larp_read_in_place_avx2_fault) } else { std::ptr::addr_of!(larp_read_in_place_fault) } as u64;
            EXCEPTION_CONTINUE_EXECUTION
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    // SAFETY: the handler reads the exception and moves only a thread that
    // faulted on our copy instruction to that routine's failure return.
    ONCE.call_once(|| {
        let handle = unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
        let installed = registered(handle);
        if !installed {
            tracing::warn!("title memory reads in place: the fault handler could not be installed; every read goes through the kernel");
        }
        INSTALLED.store(installed, Ordering::Release);
    });
    INSTALLED.load(Ordering::Acquire)
}

/// Whether `AddVectoredExceptionHandler` installed the handler (null: it
/// did not).
fn registered(handle: *mut std::ffi::c_void) -> bool {
    !handle.is_null()
}

/// Puts the guard back on the page holding `at`, as it was before our copy
/// touched it (its protection now, with `PAGE_GUARD`).
#[cfg(target_arch = "x86_64")]
fn rearm_guard(at: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualProtect, VirtualQuery};
    let page = at & !0xfff;
    // SAFETY: plain queries and a protection change of one page that the
    // system has just raised a guard-page violation for (so it is there).
    unsafe {
        let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(page as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
            return;
        }
        let mut was = 0;
        VirtualProtect(page as *const _, 0x1000, info.Protect | PAGE_GUARD, &mut was);
    }
}

/// [`copy_known`]'s copy, only with the handler installed: without it a
/// page that faulted would end the process, so the copy is refused and the
/// caller reads through the kernel.
#[cfg(target_arch = "x86_64")]
fn copy_if_installed(installed: bool, src: *const u8, dst: *mut u8, len: usize) -> bool {
    // SAFETY: `dst` is the caller's mapped writable memory of `len`
    // bytes; a fault reading the source goes to the failure return.
    installed && unsafe { copy_in_place(dst, src, len) == 0 }
}

/// Whether `[at, at + len)` reaches below what this thread's stack has
/// committed: its guard page and the reserve under it, which the stack
/// grows into by touching the guard. The caller reads such a range through
/// the kernel, not in place.
#[cfg(target_arch = "x86_64")]
pub(crate) fn below_own_stack(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits;
    let (mut low, mut high) = (0usize, 0usize);
    // SAFETY: plain query of this thread's stack reservation.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    // The lowest committed address of this thread's stack (`NT_TIB.StackLimit`, at gs:[0x10]).
    let committed: usize;
    // SAFETY: reads this thread's own TEB.
    unsafe { std::arch::asm!("mov {}, gs:[0x10]", out(reg) committed, options(nostack, readonly, preserves_flags)) };
    at < committed && at.saturating_add(len.max(1)) > low
}

/// Elsewhere there is no copy in place, so nothing is below the stack.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn below_own_stack(_at: usize, _len: usize) -> bool {
    false
}

/// Since the last frame-rate line, reads of title memory that went through
/// the kernel, by why, as (reads, bytes): 0 into title memory (a title
/// buffer copy), 1 unused, 2 the runtime was changing the
/// range's mapping, 3 the guards' lock was held, 4 view memory the guards
/// know but do not hold read-only now, 5 memory the guards do not keep.
pub(crate) static NOT_IN_PLACE: [[std::sync::atomic::AtomicU64; 2]; 6] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 6];

/// Counts a read the kernel does, `why` as in [`NOT_IN_PLACE`].
pub(crate) fn not_in_place(why: usize, len: usize) {
    NOT_IN_PLACE[why][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    NOT_IN_PLACE[why][1].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
}

/// How a copy or fill step's first read of title memory went
/// ([`step`]); the index of a row of [`STEPS`].
pub(crate) mod how {
    /// In place: views the runtime mapped show every byte ([`super::read`]).
    pub(crate) const VIEWS: u8 = 0;
    /// In place by the guards' rule (blocks read-only by our hand).
    pub(crate) const GUARDS: u8 = 1;
    /// Done on the card (`host::copy_late`, `host::fill_late`): no
    /// read on the CPU.
    #[cfg(feature = "diagnostics")]
    pub(crate) const CARD: u8 = 2;
    /// Through the kernel: the destination is title memory (a title buffer
    /// copy on the CPU), which is only written through it.
    pub(crate) const TITLE_DST: u8 = 3;
    /// Through the kernel: views do not show every byte and the guards'
    /// rule says no.
    pub(crate) const NOT_SHOWN: u8 = 4;
    /// Through the kernel: the runtime was changing the range's mapping.
    pub(crate) const CHANGING: u8 = 5;
    /// Through the kernel: the copy in place faulted (expected never).
    pub(crate) const FAULTED: u8 = 6;
    /// In place: the source lies whole in a heap of the title's committed
    /// at its reservation, for the run ([`super::read`]).
    pub(crate) const HEAPS: u8 = 7;
    /// No read of title memory (nothing to copy, or a diagnostics copy
    /// mode).
    pub(crate) const NONE: u8 = 8;
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 9;
}

/// Outside a step.
const NOT_STEP: u8 = u8::MAX;

thread_local! {
    /// In a copy or fill step: [`how::NONE`] until its first read says how
    /// it went; [`NOT_STEP`] outside one.
    static STEP: std::cell::Cell<u8> = const { std::cell::Cell::new(NOT_STEP) };
}

/// While it lives, reads of title memory on this thread are a copy or
/// fill step's ([`step`]).
pub(crate) struct Step(());

impl Step {
    /// How the step's first read went ([`how`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn how(&self) -> u8 {
        STEP.with(|s| s.get())
    }
}

impl Drop for Step {
    fn drop(&mut self) {
        STEP.with(|s| s.set(NOT_STEP));
    }
}

/// Reads of title memory on this thread are a copy or fill step's until
/// what it returns is dropped.
pub(crate) fn step() -> Step {
    STEP.with(|s| s.set(how::NONE));
    Step(())
}

/// Notes how a read went, if it is a step's first.
pub(crate) fn step_read(how: u8) {
    STEP.with(|s| {
        if s.get() == how::NONE {
            s.set(how);
        }
    });
}

/// Diagnostics: copy and fill steps since the last line, by producer
/// (`crate::host::StepFrom`) and [`how`] their first read went, as
/// (steps, bytes).
#[cfg(feature = "diagnostics")]
static STEPS: [[[std::sync::atomic::AtomicU64; 2]; how::N]; crate::host::StepFrom::N] =
    [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; how::N] }; crate::host::StepFrom::N];

/// Diagnostics: counts a step of `from` of `len` bytes that went `how`.
#[cfg(feature = "diagnostics")]
pub(crate) fn count_step(from: crate::host::StepFrom, how: u8, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let row = &STEPS[from as usize][usize::from(how).min(how::N - 1)];
    row[0].fetch_add(1, Relaxed);
    row[1].fetch_add(len as u64, Relaxed);
}

/// Diagnostics: the steps' lines, one per producer that made steps, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn steps_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    for from in crate::host::StepFrom::ALL {
        let r: Vec<[f64; 2]> = STEPS[from as usize]
            .iter()
            .map(|r| [r[0].swap(0, Relaxed) as f64 / frames, r[1].swap(0, Relaxed) as f64 / 1e6 / frames])
            .collect();
        let (steps, mb) = r.iter().fold((0.0, 0.0), |(n, b), r| (n + r[0], b + r[1]));
        if steps == 0.0 {
            continue;
        }
        let kernel: f64 = [how::TITLE_DST, how::NOT_SHOWN, how::CHANGING, how::FAULTED]
            .iter()
            .map(|&h| r[usize::from(h)][0])
            .sum();
        let f = |h: u8| {
            let r = r[usize::from(h)];
            format!("{:.0} ({:.2} MB)", r[0], r[1])
        };
        tracing::debug!(
            "  copy and fill steps per frame, {}: {steps:.0} steps, {mb:.2} MB; in place by the runtime's views {}, \
             by the guards' rule {}, in a heap committed at its reservation {}; on the card {}; through the kernel {kernel:.0}: the destination title memory {}, \
             views not showing every byte {}, the runtime changing the mapping {}, the copy in place faulted {}; \
             no read {}",
            from.name(),
            f(how::VIEWS),
            f(how::GUARDS),
            f(how::HEAPS),
            f(how::CARD),
            f(how::TITLE_DST),
            f(how::NOT_SHOWN),
            f(how::CHANGING),
            f(how::FAULTED),
            f(how::NONE),
        );
    }
}

/// Copies `len` bytes of title memory at `src` to `dst` with the routine's
/// one instruction and nothing asked first: for a source the caller knows
/// committed (the fed heap's memory, `crate::heapfeed`, shown whole by the
/// runtime's views when its card buffer was made, and reserved for the
/// run), or for one that may be gone, where a failed read is the answer
/// (a piece's system copy in the streaming allocator's arena, read by the
/// rectangle expansion at submission: `crate::draw`). False if a page
/// faulted (the vectored handler's backstop; part of `dst` may be
/// written): the caller then reads through the kernel or gives up. `dst`
/// is mapped writable memory of ours of `len` bytes.
pub(crate) fn copy_known(src: *const u8, dst: *mut u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        copy_if_installed(install(), src, dst, len)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        false
    }
}

/// Copies `len` bytes of title memory at `src` to `dst` in place; false if
/// it did not (the source is not known readable, the runtime is changing
/// the range's mapping, or reads in place are off): the caller then reads
/// through the kernel. `dst` is mapped writable memory of ours of `len`
/// bytes.
///
/// A source that views the runtime mapped show whole is read in place,
/// whoever reads it. The guards' rule
/// ([`crate::watch::read_only_why`]) knows readable only what they made
/// read-only themselves; memory nothing guards would go to the kernel. A
/// view the runtime mapped and told of (`crate::titleviews::title_memory_view`) is
/// committed (`xmem` commits a reserved section's pages before it tells;
/// under Wine the section is committed whole) and read-write, or read-only
/// by the guards' hand; it stays so until the runtime changes the mapping,
/// which it does only under [`crate::watch::title_memory_remapping`] and
/// after taking the view out of the table
/// ([`crate::watch::title_memory_remapped`]). The read holds
/// [`crate::watch::title_memory_reading_now`] across the question and the
/// copy, so a view found there stays mapped until the bytes are read.
///
/// What it assumes, as the guards do: the title changes view memory's
/// mapping and protection only through the runtime. If not, the copy
/// faults, the vectored handler sends it to the failure return, and the
/// kernel reads the range (counted as "the copy faulted").
pub(crate) fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !install() {
            return false;
        }
        // A heap the title committed at its reservation: no view of the
        // runtime's, so nothing there is remapped or guarded and neither is
        // asked.
        if crate::regions::in_committed_heap(src as usize, len) {
            // SAFETY: `dst` is the caller's mapped writable memory of `len`
            // bytes; the source is committed readable memory of the
            // title's for the run (a fault goes to the failure return).
            let done = crate::vmcalls::timed(
                || unsafe { copy_in_place(dst, src, len) } == 0,
                |_| crate::vmcalls::Vm::ReadInPlace,
            );
            step_read(if done { how::HEAPS } else { how::FAULTED });
            return done;
        }
        // While the runtime cannot change what the range shows; if it is
        // changing it now, the kernel reads it (and waits for it there).
        let Some(_held) = crate::watch::title_memory_reading_now(src as usize, len) else {
            not_in_place(2, len);
            step_read(how::CHANGING);
            return false;
        };
        // A source that views the runtime mapped show whole, asked while
        // the mapping holds still: a step's or any other reader's.
        let shown = crate::titleviews::shown(src as usize, len);
        let taken = if shown {
            how::VIEWS
        } else {
            // Known readable, asked while the mapping holds still.
            let why = crate::watch::read_only_why(src as usize, len);
            if why != 0 {
                not_in_place(2 + usize::from(why), len);
                step_read(how::NOT_SHOWN);
                return false;
            }
            how::GUARDS
        };
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; the source's pages are committed and read-only by our
        // hand, or shown by views the runtime mapped committed, and stay
        // committed while `_held` is held.
        let done = crate::vmcalls::timed(
            || unsafe { copy_in_place(dst, src, len) } == 0,
            |_| crate::vmcalls::Vm::ReadInPlace,
        );
        step_read(if done { taken } else { how::FAULTED });
        done
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        false
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod backstop_tests {
    use super::*;

    #[test]
    fn a_handler_that_was_not_installed_refuses_every_copy() {
        assert!(!registered(std::ptr::null_mut()));
        assert!(registered(std::ptr::dangling_mut::<u8>().cast()));
        let src = [7u8; 64];
        let mut dst = [0u8; 64];
        // Not installed: nothing copied, the caller reads through the kernel.
        assert!(!copy_if_installed(false, src.as_ptr(), dst.as_mut_ptr(), src.len()));
        assert_eq!(dst, [0u8; 64]);
        // Installed: the copy.
        assert!(copy_if_installed(install(), src.as_ptr(), dst.as_mut_ptr(), src.len()));
        assert_eq!(dst, src);
    }

    #[test]
    fn a_guard_page_fails_the_copy_and_keeps_its_guard() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualQuery,
        };
        // SAFETY: one page of our own, read only through the copy and freed at the end.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD);
            assert!(!page.is_null());
            let mut dst = [0u8; 16];
            assert!(!copy_known(page.cast(), dst.as_mut_ptr(), dst.len()));
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(VirtualQuery(page, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()), 0);
            assert_eq!(info.Protect & PAGE_GUARD, PAGE_GUARD, "the guard is back on the page");
            VirtualFree(page, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn avx2_copy_matches_all_lengths_and_alignments() {
        let mut src_buf = vec![0u8; 2048];
        for (i, b) in src_buf.iter_mut().enumerate() {
            *b = ((i * 37) ^ (i >> 3) ^ 0xA5) as u8;
        }
        let mut dst_buf = vec![0x5Au8; 2048];
        for dst_off in [0usize, 1, 7, 15, 16, 31, 32] {
            for src_off in [0usize, 1, 7, 15, 31] {
                for len in [0usize, 1, 2, 7, 8, 9, 15, 31, 32, 33, 63, 64, 127, 128, 129, 159, 160, 255, 256, 257, 513] {
                    dst_buf.fill(0x5A);
                    let ok = copy_known(
                        unsafe { src_buf.as_ptr().add(src_off) },
                        unsafe { dst_buf.as_mut_ptr().add(dst_off) },
                        len,
                    );
                    assert!(ok);
                    assert_eq!(&dst_buf[dst_off..dst_off + len], &src_buf[src_off..src_off + len]);
                    assert!(dst_buf[..dst_off].iter().all(|&b| b == 0x5A));
                    assert!(dst_buf[dst_off + len..].iter().all(|&b| b == 0x5A));
                }
            }
        }
    }

    #[test]
    fn avx2_copy_catches_access_violation_via_veh() {
        let mut dst = vec![0u8; 4096];
        // Page 0x1000 is unmapped in user-mode Windows; VEH must catch and return false.
        let ok = copy_known(0x1000 as *const u8, dst.as_mut_ptr(), 4096);
        assert!(!ok);
    }

    #[test]
    fn only_ranges_below_the_committed_stack_are_below_it() {
        let local = 0u64;
        let here = std::ptr::addr_of!(local) as usize;
        assert!(!below_own_stack(here, 8), "a local is in the committed stack");
        let heap = vec![0u8; 64];
        assert!(!below_own_stack(heap.as_ptr() as usize, heap.len()));
        let (mut low, mut high) = (0usize, 0usize);
        // SAFETY: plain query of this thread's stack reservation.
        unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut low, &mut high) };
        assert!(below_own_stack(low, 16), "the bottom of the reservation is below the committed stack");
    }
}
