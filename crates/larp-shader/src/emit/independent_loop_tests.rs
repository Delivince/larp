use super::*;
use crate::native::{ComputeIo, ResourceType, RootParam, StageIo, UsedResource};
const S_ENDPGM: u32 = 0xBF81_0000;

fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn independently_looping_waves(threads: u32) -> NativeProgram {
    let mut words = vec![
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0: output address
        0x2C0C_0086, // v_lshrrev_b32 v6, 6, v0: console wave id
        0x7E20_0506, // v_readfirstlane_b32 s16, v6
        0x8011_8110, // s_add_u32 s17, s16, 1: loop count
        0xBE92_0380, // s_mov_b32 s18, 0: iteration
        0xBE93_107E, // s_bcnt1_i32_b64 s19, exec: wave64 lane count
        0x360E_00BF, // v_and_b32 v7, 63, v0: console lane
        0x7D86_0E00, // v_cmp_le_u32 vcc, s0, v7
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000, // s_cbranch_execz to restore
    ];
    let skip = words.len() - 1;
    let head = words.len();
    words.extend([
        0x4A04_0012, // v_add_nc_u32 v2, s18, v0
        0x7E28_0502, // v_readfirstlane_b32 s20, v2
        0x7E04_0214, // v_mov_b32 v2, s20
        0x4A04_0413, // v_add_nc_u32 v2, s19, v2
        0xE070_1000,
        0x8002_0205, // buffer_store_dword v2, v5, s[8:11]
        0x8012_8112, // s_add_u32 s18, s18, 1
        0xBF0A_1112, // s_cmp_lt_u32 s18, s17
    ]);
    let back = (head as i32 - (words.len() as i32 + 1)) as i16;
    words.push(0xBF85_0000 | u32::from(back as u16)); // s_cbranch_scc1
    words[skip] |= (words.len() - skip - 1) as u32;
    words.push(0xBEFE_040C); // restore EXEC
    native_of(&words, true, threads)
}

#[test]
fn independent_wave_loops_use_exact_wave32_pairs() {
    let bytes = container::build(&[]);
    let container = Container::parse(&bytes).unwrap();
    let previous = lower::TEST_HOST_WAVE32.replace(Some(true));
    for threads in [128, 256] {
        let native = independently_looping_waves(threads);
        let program = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let shader = translate_built(&container, &native, &program).unwrap();
        let psv = Container::parse(&shader.dxil)
            .unwrap()
            .part(FourCC::PSV0)
            .unwrap()
            .data;
        assert_eq!(
            u32::from_le_bytes(psv[40..44].try_into().unwrap()),
            threads / 2
        );
    }
    lower::TEST_HOST_WAVE32.set(previous);
}
#[test]
fn unrelated_first_lane_read_does_not_select_pairs() {
    let mut native = independently_looping_waves(128);
    let word = native
        .code
        .chunks_exact_mut(4)
        .find(|word| *word == 0x8011_8110u32.to_le_bytes())
        .unwrap();
    word.copy_from_slice(&0xBE91_0382u32.to_le_bytes());
    let program = ir::build(&native.code, true, native.vgprs).unwrap();
    assert!(!independently_counted_loop(&program));
}

#[test]
#[ignore = "requires hardware wave operations and the DXIL validator"]
fn independent_loops_match_the_guest_lane_values() {
    let _serial = host::GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let bytes = container::build(&[]);
    let container = Container::parse(&bytes).unwrap();
    let mut validator =
        validator::Validator::load(validator::Validator::default_path().as_deref()).unwrap();
    for width in [32, 64] {
        let hosts = super::buffer_tests::gpu::wave_hosts(width);
        if width == 32 {
            assert!(!hosts.is_empty(), "requires a wave32 adapter");
        }
        for (adapter, host) in hosts {
            let mut checked = 0;
            for threads in [128, 256] {
                let native = independently_looping_waves(threads);
                let program = ir::build(&native.code, true, native.vgprs).unwrap();
                let previous = lower::TEST_HOST_WAVE32.replace(Some(width == 32));
                let result = translate_built(&container, &native, &program);
                lower::TEST_HOST_WAVE32.set(previous);
                let mut shader = result.unwrap();
                validator.validate(&mut shader.dxil).unwrap();
                for cutoff in [0, 1, 16, 32, 47, 63, 64] {
                    let words = super::buffer_tests::gpu::run_words(
                        &host,
                        &shader,
                        [cutoff, 0, 0, 0],
                        threads as usize,
                    )
                    .unwrap();
                    for (thread, value) in (0..threads).zip(words) {
                        let expected = if thread % 64 >= cutoff {
                            64 + (thread / 64) * 65 + cutoff
                        } else {
                            0
                        };
                        assert_eq!(
                            value, expected,
                            "{adapter}, width {width}, thread {thread}, cutoff {cutoff}"
                        );
                        checked += 1;
                    }
                }
            }
            eprintln!("{adapter}: width {width}, {checked} lane values matched");
        }
    }
}
