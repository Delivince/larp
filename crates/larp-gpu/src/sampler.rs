//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Aniso16Setting {
    Auto,
    On,
    Off,
}

fn aniso_16_setting_from(value: Option<&std::ffi::OsStr>) -> Aniso16Setting {
    let Some(s) = value.and_then(|v| v.to_str()) else {
        return Aniso16Setting::Auto;
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Aniso16Setting::Auto
    } else if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("no")
    {
        Aniso16Setting::Off
    } else {
        Aniso16Setting::On
    }
}

fn static_aniso_16_setting_from(
    static_val: Option<&std::ffi::OsStr>,
    dynamic_val: Option<&std::ffi::OsStr>,
) -> Aniso16Setting {
    match aniso_16_setting_from(static_val) {
        Aniso16Setting::Auto => aniso_16_setting_from(dynamic_val),
        explicit => explicit,
    }
}

fn aniso_16_active_for(
    setting: Aniso16Setting,
    wanted: bool,
    upscaler: u32,
    on_wine: bool,
) -> bool {
    match setting {
        Aniso16Setting::Off => false,
        Aniso16Setting::On => wanted && upscaler != crate::dlss::OWN,
        Aniso16Setting::Auto => wanted && upscaler == crate::dlss::DLSS && !on_wine,
    }
}

fn aniso_16_active() -> bool {
    static SETTING: std::sync::OnceLock<Aniso16Setting> = std::sync::OnceLock::new();
    let setting = *SETTING.get_or_init(|| aniso_16_setting_from(std::env::var_os("LARP_ANISO_16").as_deref()));
    aniso_16_active_for(setting, crate::dlss::wanted(), crate::dlss::upscaler(), crate::host::on_wine())
}

fn static_aniso_16_setting() -> Aniso16Setting {
    static SETTING: std::sync::OnceLock<Aniso16Setting> = std::sync::OnceLock::new();
    *SETTING.get_or_init(|| {
        static_aniso_16_setting_from(
            std::env::var_os("LARP_STATIC_ANISO_16").as_deref(),
            std::env::var_os("LARP_ANISO_16").as_deref(),
        )
    })
}

fn static_aniso_16_prime_needed_for(
    setting: Aniso16Setting,
    wanted: bool,
    may_use_dlss: bool,
    may_use_external: bool,
) -> bool {
    match setting {
        Aniso16Setting::Off => false,
        Aniso16Setting::Auto => wanted && may_use_dlss,
        Aniso16Setting::On => wanted && may_use_external,
    }
}

/// Whether `pipeline::samplers::prime` should eagerly prime `TITLE_ANISO16`
/// root signatures at device init (before NGX prepares). Keeps only the
/// original `TITLE` samplers primed when static 16x promotion is disabled or
/// cannot activate for the requested upscaler.
pub(crate) fn static_aniso_16_prime_needed() -> bool {
    static_aniso_16_prime_needed_for(
        static_aniso_16_setting(),
        crate::dlss::wanted(),
        crate::dlss::asked_may_use_dlss(),
        crate::dlss::asked_may_use_external(),
    )
}

pub(crate) fn static_aniso_16_active() -> bool {
    aniso_16_active_for(
        static_aniso_16_setting(),
        crate::dlss::wanted(),
        crate::dlss::upscaler(),
        crate::host::on_wine(),
    )
}

/// Whether a D3D12 filter code uses anisotropic filtering (standard,
/// comparison, minimum, or maximum reduction; point or linear mip).
pub(crate) fn is_anisotropic_filter(filter: u32) -> bool {
    filter & !0x181 == 0x54
}

/// Returns `s` with `max_anisotropy` promoted to a `16x` floor when
/// `promote_aniso_16` is set and `s` uses anisotropic filtering; point and
/// bilinear samplers keep their decoded value unchanged.
pub(crate) fn promote_static_sampler(
    s: &larp_shader::emit::StaticSampler,
    promote_aniso_16: bool,
) -> larp_shader::emit::StaticSampler {
    let mut out = *s;
    if promote_aniso_16 && is_anisotropic_filter(out.filter) {
        out.max_anisotropy = out.max_anisotropy.max(16).clamp(1, 16);
    }
    out
}

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self, promote_aniso_16: bool) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                if promote_aniso_16 {
                    self.anisotropy.max(16).clamp(1, 16)
                } else {
                    self.anisotropy.clamp(1, 16)
                }
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
fn console_with_aniso_16(words: &[u32; 27], promote_aniso_16: bool) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host(promote_aniso_16)
}

pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    console_with_aniso_16(words, aniso_16_active())
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use larp_shader::emit::StaticSampler;

    use super::*;

    #[test]
    fn aniso_16_floor_promotes_anisotropic_samplers_only_and_parses_kill_switch() {
        let mut w = [0u32; 27];
        w[1] = 3;
        w[2] = 3;
        w[3] = 2;
        w[13] = 4;
        assert_eq!(console_with_aniso_16(&w, true).MaxAnisotropy, 16);
        assert_eq!(console_with_aniso_16(&w, false).MaxAnisotropy, 4);

        w[1] = 1;
        w[2] = 1;
        assert_eq!(console_with_aniso_16(&w, true).MaxAnisotropy, 1);

        assert_eq!(aniso_16_setting_from(None), Aniso16Setting::Auto);
        assert_eq!(aniso_16_setting_from(Some(OsStr::new(""))), Aniso16Setting::Auto);
        assert_eq!(aniso_16_setting_from(Some(OsStr::new("  \t "))), Aniso16Setting::Auto);
        assert_eq!(aniso_16_setting_from(Some(OsStr::new("1"))), Aniso16Setting::On);
        assert_eq!(aniso_16_setting_from(Some(OsStr::new("on"))), Aniso16Setting::On);
        assert_eq!(aniso_16_setting_from(Some(OsStr::new("TRUE"))), Aniso16Setting::On);
        assert_eq!(aniso_16_setting_from(Some(OsStr::new("yes"))), Aniso16Setting::On);
        assert_eq!(aniso_16_setting_from(Some(OsStr::new("0"))), Aniso16Setting::Off);
        assert_eq!(aniso_16_setting_from(Some(OsStr::new(" 0 "))), Aniso16Setting::Off);
        assert_eq!(aniso_16_setting_from(Some(OsStr::new("false"))), Aniso16Setting::Off);
        assert_eq!(aniso_16_setting_from(Some(OsStr::new("OFF"))), Aniso16Setting::Off);
        assert_eq!(aniso_16_setting_from(Some(OsStr::new("no"))), Aniso16Setting::Off);
    }

    #[test]
    fn static_aniso_16_inherits_dynamic_toggle_and_allows_override() {
        assert_eq!(static_aniso_16_setting_from(None, None), Aniso16Setting::Auto);
        assert_eq!(
            static_aniso_16_setting_from(Some(OsStr::new("  ")), None),
            Aniso16Setting::Auto
        );
        assert_eq!(
            static_aniso_16_setting_from(None, Some(OsStr::new("1"))),
            Aniso16Setting::On
        );
        assert_eq!(
            static_aniso_16_setting_from(Some(OsStr::new("")), Some(OsStr::new("0"))),
            Aniso16Setting::Off
        );
        assert_eq!(
            static_aniso_16_setting_from(None, Some(OsStr::new("0"))),
            Aniso16Setting::Off
        );
        assert_eq!(
            static_aniso_16_setting_from(None, Some(OsStr::new("false"))),
            Aniso16Setting::Off
        );
        assert_eq!(
            static_aniso_16_setting_from(None, Some(OsStr::new("off"))),
            Aniso16Setting::Off
        );
        assert_eq!(
            static_aniso_16_setting_from(None, Some(OsStr::new("no"))),
            Aniso16Setting::Off
        );

        assert_eq!(
            static_aniso_16_setting_from(Some(OsStr::new("0")), None),
            Aniso16Setting::Off
        );
        assert_eq!(
            static_aniso_16_setting_from(Some(OsStr::new("false")), Some(OsStr::new("1"))),
            Aniso16Setting::Off
        );
        assert_eq!(
            static_aniso_16_setting_from(Some(OsStr::new("OFF")), Some(OsStr::new("on"))),
            Aniso16Setting::Off
        );
        assert_eq!(
            static_aniso_16_setting_from(Some(OsStr::new("no")), Some(OsStr::new("1"))),
            Aniso16Setting::Off
        );
        assert_eq!(
            static_aniso_16_setting_from(Some(OsStr::new("1")), Some(OsStr::new("0"))),
            Aniso16Setting::On
        );
        assert_eq!(
            static_aniso_16_setting_from(Some(OsStr::new("on")), Some(OsStr::new("false"))),
            Aniso16Setting::On
        );
    }

    #[test]
    fn aniso_16_active_gating_narrows_auto_to_native_windows_dlss_and_allows_explicit_opt_in() {
        use crate::dlss::{DITTO, DLSS, FSR, OWN};

        for upscaler in [DLSS, FSR, DITTO, OWN] {
            for on_wine in [false, true] {
                for wanted in [false, true] {
                    // Explicit Off always disables regardless of platform/upscaler.
                    assert!(
                        !aniso_16_active_for(Aniso16Setting::Off, wanted, upscaler, on_wine),
                        "Off: wanted={wanted} upscaler={upscaler} on_wine={on_wine}"
                    );
                    // Explicit On enables on any external upscaler (DLSS/FSR/DittoSR),
                    // including under Wine/Proton, but stays off when upscaler is OWN or unwanted.
                    let expect_on = wanted && upscaler != OWN;
                    assert_eq!(
                        aniso_16_active_for(Aniso16Setting::On, wanted, upscaler, on_wine),
                        expect_on,
                        "On: wanted={wanted} upscaler={upscaler} on_wine={on_wine}"
                    );
                    // Auto narrows default-ON strictly to native Windows DLSS.
                    let expect_auto = wanted && upscaler == DLSS && !on_wine;
                    assert_eq!(
                        aniso_16_active_for(Aniso16Setting::Auto, wanted, upscaler, on_wine),
                        expect_auto,
                        "Auto: wanted={wanted} upscaler={upscaler} on_wine={on_wine}"
                    );
                }
            }
        }
    }

    #[test]
    fn static_aniso_16_prime_needed_gates_eager_root_signature_priming() {
        for wanted in [false, true] {
            for may_use_dlss in [false, true] {
                for may_use_external in [false, true] {
                    assert!(
                        !static_aniso_16_prime_needed_for(
                            Aniso16Setting::Off,
                            wanted,
                            may_use_dlss,
                            may_use_external,
                        ),
                        "Off must never prime TITLE_ANISO16"
                    );
                    assert_eq!(
                        static_aniso_16_prime_needed_for(
                            Aniso16Setting::Auto,
                            wanted,
                            may_use_dlss,
                            may_use_external,
                        ),
                        wanted && may_use_dlss,
                        "Auto primes only when DLSS may be used"
                    );
                    assert_eq!(
                        static_aniso_16_prime_needed_for(
                            Aniso16Setting::On,
                            wanted,
                            may_use_dlss,
                            may_use_external,
                        ),
                        wanted && may_use_external,
                        "On primes when any external upscaler may be used"
                    );
                }
            }
        }
    }

    #[test]
    fn promote_static_sampler_promotes_anisotropic_filters_only() {
        for (mag, min) in [(0u32, 0u32), (1, 0), (0, 1), (1, 1)] {
            for mip in [0u32, 1, 2] {
                for reduction in [0u32, 1, 2] {
                    let w0 = (reduction << 29) | (2 << 9);
                    let w2 = (mip << 26) | (min << 22) | (mag << 20);
                    let mut s = StaticSampler::from_words([w0, 0, w2, 0]);
                    assert!(!is_anisotropic_filter(s.filter), "filter={:#x}", s.filter);
                    assert_eq!(promote_static_sampler(&s, false).max_anisotropy, 4);
                    assert_eq!(promote_static_sampler(&s, true).max_anisotropy, 4);

                    if reduction == 0 {
                        s.filter = (s.filter & !(3 << 7)) | (1 << 7);
                        assert!(!is_anisotropic_filter(s.filter), "cmp filter={:#x}", s.filter);
                        assert_eq!(promote_static_sampler(&s, true).max_anisotropy, 4);
                    }
                }
            }
        }

        for log2_aniso in 0u32..=4 {
            let decoded = 1u32 << log2_aniso;
            for mip in [1u32, 2] {
                for reduction in [0u32, 1, 2] {
                    let w0 = (reduction << 29) | (log2_aniso << 9);
                    let w2 = (mip << 26) | 0x00F0_0000;
                    let mut s = StaticSampler::from_words([w0, 0x00FF_F000, w2, 0]);
                    assert!(is_anisotropic_filter(s.filter), "filter={:#x}", s.filter);
                    assert_eq!(promote_static_sampler(&s, false).max_anisotropy, decoded);
                    assert_eq!(promote_static_sampler(&s, true).max_anisotropy, 16);

                    if reduction == 0 {
                        s.filter = (s.filter & !(3 << 7)) | (1 << 7);
                        assert!(is_anisotropic_filter(s.filter), "cmp filter={:#x}", s.filter);
                        assert_eq!(promote_static_sampler(&s, false).max_anisotropy, decoded);
                        assert_eq!(promote_static_sampler(&s, true).max_anisotropy, 16);
                    }
                }
            }
        }
    }
}
