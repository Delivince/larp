//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! The upload and placed-copy experiments require explicit opt-in. The other
//! switches default on. Each reports its state once at info level.

use std::ffi::OsStr;
use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    read_flag(cell, var, label, flag_on)
}

fn read_flag(
    cell: &OnceLock<bool>,
    var: &str,
    label: &str,
    parse: fn(Option<&OsStr>) -> bool,
) -> bool {
    *cell.get_or_init(|| {
        let on = parse(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

fn opted_in(value: Option<&OsStr>) -> bool {
    value.and_then(OsStr::to_str).is_some_and(|value| {
        ["1", "on", "true", "yes"]
            .iter()
            .any(|word| value.trim().eq_ignore_ascii_case(word))
    })
}

/// `LARP_OVERLAY_OFF_PRESENT` (on unless `0`/`off`): the performance panel
/// is made and drawn into a picture on a thread of its own
/// (`crate::overlay::off_present`); the present takes the last finished
/// picture and never waits for one. Off, both run on the present (about
/// 15 ms at each refresh at 4K). For A/B runs.
#[inline]
pub(crate) fn overlay_off_present() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OVERLAY_OFF_PRESENT", "overlay: the panel made and drawn off the present")
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// Whether to install the title's native fence wait detour on supported builds.
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_FENCE_WAIT", "title fence wait")
}

#[inline]
pub(crate) fn opt_skip_untouched_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_SKIP_UNTOUCHED_LISTS",
        "skip submitting untouched title command lists",
    )
}

/// One storage thread makes an upload arena while the other callers wait.
#[inline]
pub(crate) fn upload_singleflight() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read_flag(
        &ON,
        "LARP_UPLOAD_SINGLEFLIGHT",
        "one upload arena made at a time",
        opted_in,
    )
}

/// Make upload arenas and heaps ahead on the worker and keep empty heaps above the RAM floor.
#[inline]
pub(crate) fn upload_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read_flag(
        &ON,
        "LARP_UPLOAD_AHEAD",
        "upload memory made ahead and kept",
        opted_in,
    )
}

/// Place buffer-object copies at fresh offsets in the owned-copy slabs.
#[inline]
pub(crate) fn copies_placed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read_flag(
        &ON,
        "LARP_COPIES_PLACED",
        "copies placed in heaps made ahead",
        opted_in,
    )
}

/// [`fed_direct_from`] for `LARP_FED_DIRECT`'s value.
pub(crate) fn fed_direct_from(value: Option<&OsStr>) -> bool {
    opted_in(value)
}

/// Write buffer-object and taken-buffer copies straight into card memory
/// the CPU maps (`GPU_UPLOAD` / CPU-visible VRAM), with no copies on the
/// copy queue; also asks for the fed heap's direct feed like
/// `LARP_FEED_DIRECT` (`crate::heapfeed`). Opt-in, off by default, so an
/// A/B run on a card with ReBAR (e.g. RTX 5090) can compare against the
/// staging + copy-queue path unchanged.
#[inline]
pub(crate) fn fed_direct() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read_flag(
        &ON,
        "LARP_FED_DIRECT",
        "buffer-object and taken copies written straight into card memory the CPU maps",
        fed_direct_from,
    )
}

#[cfg(test)]
mod tests {
    use super::{fed_direct_from, flag_on, opted_in};
    use std::ffi::OsStr;

    #[test]
    fn upload_and_copy_experiments_require_explicit_opt_in() {
        assert!(!opted_in(None));
        for value in ["", "0", "off", " false ", "no", "typo"] {
            assert!(!opted_in(Some(OsStr::new(value))), "{value:?}");
        }
        for value in ["1", " ON ", "true", "Yes"] {
            assert!(opted_in(Some(OsStr::new(value))), "{value:?}");
        }
    }

    #[test]
    fn fed_direct_is_opt_in_and_off_unless_asked() {
        assert!(!fed_direct_from(None));
        for value in ["", "0", "off", " false ", "no", "typo"] {
            assert!(!fed_direct_from(Some(OsStr::new(value))), "{value:?}");
        }
        for value in ["1", " ON ", "true", "Yes"] {
            assert!(fed_direct_from(Some(OsStr::new(value))), "{value:?}");
        }
    }

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }
}
