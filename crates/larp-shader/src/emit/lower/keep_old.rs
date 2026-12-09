//! Elides guard `select` instructions on VGPR writes when no lane outside the guard can read
//! the previous register value (`keep_old::free_writes`).
//!
//! A guarded vector instruction retains the old VGPR value in inactive lanes by emitting
//! `select(guard, new, old)`. That `select` is unnecessary when every lane that could read the
//! value before it is overwritten runs under conditions that contradict `!guard`.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{Program, Reg, Value};
use crate::structure::{Bool, Meets, Structured};

/// Where a value is read.
#[derive(Debug, Clone, Copy)]
enum Use {
    /// Instruction `i` of block `b` reads it from `Reg`.
    Inst(usize, usize, Reg),
    /// Phi `k` of block `b` takes it from predecessor `p` (an index into `preds`).
    Phi(usize, usize, usize),
}

/// Values followed per guarded write before analysis gives up conservatively.
const BUDGET: usize = 256;
/// Maximum stacked guard conditions tracked along one chain.
const MAX_GUARDS: usize = 8;

/// Whether `inst` may read a VGPR from another lane than its own (or let a lane's register
/// affect another lane's result).
fn cross_lane(inst: &crate::ir::Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || name.contains("lane")
                || name.starts_with("v_movrel")
                || name.contains("permute")
                || name.starts_with("v_interp")
        }
        Fields::Ds { .. } => {
            name.contains("swizzle") || name.contains("permute") || name.contains("gws")
        }
        // Implicit-LOD image samples/gathers read quad derivatives from neighbor lanes.
        Fields::Image { .. } => {
            let sampled = name.starts_with("image_sample") || name.starts_with("image_gather");
            let explicit = name.contains("_lz")
                || name.contains("_l_")
                || name.ends_with("_l")
                || name.contains("_d");
            sampled && !explicit
        }
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } => false,
        Fields::Buffer { .. } | Fields::Flat { .. } => false,
        _ => true,
    }
}

/// Whether `inst` is a load/sample-shaped instruction whose VGPR results `lower.rs` writes
/// through `write` under the instruction guard, so eliding the guard `select` on a result
/// (`write_placed`/`write_f`) is exactly the optimization [`free_writes`] reasons about.
///
/// Only the plain 32-bit forms qualify: 16-bit destinations (`_d16`, `_hi`, `byte`, `short`,
/// `ubyte`, `ushort`, `sbyte`, `sshort`, `u8`, `i8`, `u16`, `i16`, `b8`, `b16`, `f16`) are
/// written by `lower.rs` as a merge with the register's old bits, so there the guarded
/// `select` is not the only place the old value survives and eliding it would corrupt the
/// untouched half. Atomics (their guarded result is a phi against the old value, never a
/// `select`), stores (no VGPR result), `ds_swizzle`/`ds_permute`/`ds_bpermute` (their
/// operands are other lanes; see [`cross_lane`]), GDS and `tfe`/`lwe`/`lds` buffer forms
/// (rejected in `lower.rs` before any write) are likewise excluded, as is anything whose
/// result operand overlaps its address/data operands: a result register that is also read
/// as an address must keep its old value in lanes outside the guard, because those lanes
/// still hold the address the (unguarded) load itself reads.
fn load_write_candidate(inst: &crate::ir::Inst) -> bool {
    let name = inst.name();
    if name.contains("16")
        || name.contains("d16")
        || name.contains("byte")
        || name.contains("short")
        || name.contains("_b8")
        || name.contains("_b16")
        || name.contains("_u8")
        || name.contains("_i8")
        || name.contains("_u16")
        || name.contains("_i16")
        || name.contains("swizzle")
        || name.contains("permute")
        || name.contains("gws")
        || name.contains("addtid")
        || name.contains("_atomic_")
        || name.contains("_store")
        || name == "ds_nop"
        || name == "ds_append"
        || name == "ds_consume"
        || name == "ds_ordered_count"
    {
        return false;
    }
    // The VGPR range of a result operand, if it is a vector register range.
    fn range(op: &Operand) -> Option<(u8, u8)> {
        match *op {
            Operand::Vector { reg, dwords } if dwords > 0 => {
                Some((reg, reg.saturating_add(dwords)))
            }
            _ => None,
        }
    }
    let (dst, read_ops): (Option<Operand>, Vec<Operand>) = match &inst.fields {
        Fields::Ds {
            dst,
            addr,
            data,
            gds,
            ..
        } => {
            if *gds || !name.starts_with("ds_read") {
                return false;
            }
            let mut ops: Vec<Operand> = Vec::new();
            if let Some(a) = addr {
                ops.push(*a);
            }
            ops.extend(data.iter().copied());
            (*dst, ops)
        }
        Fields::Buffer {
            data,
            addr,
            lds,
            tfe,
            ..
        } => {
            if *lds || *tfe || !name.contains("_load_") {
                return false;
            }
            // A load's `data` operand is its result (a write), not a read; only the
            // address operand is genuinely read. Atomics are excluded above.
            (*data, vec![*addr])
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            d16,
            tfe,
            lwe,
            ..
        } => {
            if *d16 || *tfe || *lwe {
                return false;
            }
            let load_like = name.starts_with("image_load")
                || name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name.starts_with("image_get_");
            if !load_like {
                return false;
            }
            let mut ops: Vec<Operand> = addr.clone();
            ops.push(*rsrc);
            if let Some(s) = sampler {
                ops.push(*s);
            }
            (Some(*data), ops)
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            lds,
            ..
        } => {
            if *lds || !name.contains("_load_") {
                return false;
            }
            let mut ops: Vec<Operand> = Vec::new();
            if let Some(a) = addr {
                ops.push(*a);
            }
            if let Some(s) = saddr {
                ops.push(*s);
            }
            if let Some(d) = data {
                ops.push(*d);
            }
            (*dst, ops)
        }
        _ => return false,
    };
    let Some(dst_op) = dst else { return false };
    let Some((d, dend)) = range(&dst_op) else {
        return false;
    };
    // A result register that is also read as an address/data operand must not be freed:
    // lanes outside the guard still hold the address the load reads, so their old value is
    // observable. Scalar descriptor operands (`rsrc`/`sampler`/`saddr`) are register-file
    // scalars, never VGPR results, and are ignored here.
    let reads = read_ops.iter().filter_map(range);
    !reads.into_iter().any(|(s, e)| s < dend && d < e)
}

/// Whether `inst` writes VGPR `reg` whole (every bit of the 32-bit register) in every active
/// lane and does not read `reg` as an operand, for the load-shaped forms of
/// [`load_write_candidate`] whose destination is `reg`. Such a downstream write kills the
/// old value outright, so [`unread`] may look through it to the value the write itself
/// produces (under the write's guard) instead of having to prove the old value unread.
fn load_writes_whole(inst: &crate::ir::Inst, reg: u8) -> bool {
    if !load_write_candidate(inst) {
        return false;
    }
    let dst = match &inst.fields {
        Fields::Ds { dst, .. } => *dst,
        Fields::Buffer { data, .. } => *data,
        Fields::Image { data, .. } => Some(*data),
        Fields::Flat { dst, .. } => *dst,
        _ => None,
    };
    let Some(Operand::Vector { reg: d, dwords }) = dst else {
        return false;
    };
    (d..d.saturating_add(dwords.max(1))).contains(&reg)
}

/// Whether `inst` writes VGPR `reg` whole in every active lane without reading `reg` as a source
/// operand (plain 32-bit VALU destination, or a plain 32-bit load destination).
fn writes_whole(inst: &crate::ir::Inst, reg: u8) -> bool {
    if load_writes_whole(inst, reg) {
        return true;
    }
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    let name = inst.name();
    if v.dpp.is_some()
        || v.sdwa.is_some()
        || v.opsel != 0
        || v.carry.is_some()
        || name.contains("16")
        || name.contains("lane")
        || name.contains("mac")
        || name.contains("dot")
        || name.starts_with("v_movrel")
        || name.starts_with("v_swap")
        || name.starts_with("v_interp")
    {
        return false;
    }
    let Some(Operand::Vector { reg: d, dwords }) = v.dst else {
        return false;
    };
    if !(d..d.saturating_add(dwords.max(1))).contains(&reg) {
        return false;
    }
    !v.src.iter().any(|op| match *op {
        Operand::Vector { reg: s, dwords } => (s..s.saturating_add(dwords.max(1))).contains(&reg),
        _ => false,
    })
}

/// Returns the set of guarded VGPR write [`Value`]s whose previous value no lane can observe.
pub(super) fn free_writes(p: &Program, st: &Structured) -> HashSet<Value> {
    let n = p.blocks.len();
    let mut rpo = vec![usize::MAX; n];
    for (k, b) in crate::ir::reverse_postorder(&p.blocks)
        .into_iter()
        .enumerate()
    {
        rpo[b] = k;
    }
    let mut uses: HashMap<Value, Vec<Use>> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (k, phi) in block.phis.iter().enumerate() {
            for (at, &a) in phi.args.iter().enumerate() {
                uses.entry(a).or_default().push(Use::Phi(b, k, at));
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(reg, v) in &inst.reads {
                uses.entry(v).or_default().push(Use::Inst(b, i, reg));
            }
        }
    }
    let mut meets = Meets::default();
    let mut free = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate() {
        if rpo[b] == usize::MAX {
            continue;
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let Some(g) = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten() else {
                continue;
            };
            // Plain VALU (the original optimization) and plain 32-bit loads/samples
            // (`load_write_candidate`): both write their VGPR results through `write` under
            // this guard in `lower.rs`, so eliding the guard `select` is the same reasoning.
            // A load that reads another lane's register (`cross_lane`, e.g. an implicit-LOD
            // `image_sample`) is still a candidate: the *result* register keeps its old
            // value only in lanes outside the guard, and whether the loaded value came from
            // neighbours does not change who may read that old value. `unread` still refuses
            // any cross-lane *reader* of the old value.
            let is_valu = matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_none());
            let name = inst.name();
            if !is_valu && !load_write_candidate(inst) {
                continue;
            }
            if name.contains("lane") || name.starts_with("v_movrel") || name.starts_with("v_swap") {
                continue;
            }
            for &(reg, w) in &inst.writes {
                if !matches!(reg, Reg::V(_)) {
                    continue;
                }
                let mut budget = BUDGET;
                let mut memo = HashSet::new();
                if unread(
                    p,
                    st,
                    &uses,
                    &rpo,
                    w,
                    &[(g, false)],
                    &mut budget,
                    &mut meets,
                    &mut memo,
                ) {
                    free.insert(w);
                }
            }
        }
    }
    free
}

/// Whether no lane in `bad` can read `v` or a downstream value that preserves `v`.
#[allow(clippy::too_many_arguments)]
fn unread(
    p: &Program,
    st: &Structured,
    uses: &HashMap<Value, Vec<Use>>,
    rpo: &[usize],
    v: Value,
    bad: &[(Bool, bool)],
    budget: &mut usize,
    meets: &mut Meets,
    seen: &mut HashSet<(Value, Vec<(Bool, bool)>)>,
) -> bool {
    if bad.len() > MAX_GUARDS || *budget == 0 {
        return false;
    }
    let key = (v, bad.to_vec());
    if seen.contains(&key) {
        return true;
    }
    *budget -= 1;
    let Some(list) = uses.get(&v) else {
        seen.insert(key);
        return true;
    };
    for &u in list {
        match u {
            Use::Phi(b, k, at) => {
                let block = &p.blocks[b];
                let Some(&pred) = block.preds.get(at) else {
                    return false;
                };
                if rpo[b] == usize::MAX || rpo[pred] == usize::MAX || rpo[b] <= rpo[pred] {
                    // Reject back edges and unreachable joins conservatively.
                    return false;
                }
                if !unread(
                    p,
                    st,
                    uses,
                    rpo,
                    block.phis[k].value,
                    bad,
                    budget,
                    meets,
                    seen,
                ) {
                    return false;
                }
            }
            Use::Inst(b, i, reg) => {
                let inst = &p.blocks[b].insts[i];
                if cross_lane(inst) {
                    return false;
                }
                let guard = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten();
                let Reg::V(r) = reg else {
                    return false;
                };
                let result = inst.write(reg);
                if let Some(next) = result
                    && writes_whole(inst, r)
                {
                    let Some(g) = guard else { continue };
                    let mut more = bad.to_vec();
                    more.push((g, false));
                    if !unread(p, st, uses, rpo, next, &more, budget, meets, seen) {
                        return false;
                    }
                    continue;
                }
                let mut runs = bad.to_vec();
                runs.push((st.reach[b], true));
                if let Some(g) = guard {
                    runs.push((g, true));
                }
                if st.bools.meet_seen(&runs, meets) {
                    return false;
                }
                if let Some(next) = result
                    && guard.is_some()
                    && !unread(p, st, uses, rpo, next, bad, budget, meets, seen)
                {
                    return false;
                }
            }
        }
    }
    seen.insert(key);
    true
}

#[cfg(test)]
mod tests {
    use super::{free_writes, load_write_candidate, writes_whole};
    use crate::gfx10::{Fields, Operand, Valu};
    use crate::ir::{self, Inst};
    use crate::structure;

    #[test]
    fn writes_whole_rejects_carry_and_self_read() {
        // v_add_f32 v2, v0, v1 (VOP2 opcode 0x03): dst=v2, src=[v0, v1]
        let words: &[u32] = &[(0x03 << 25) | (2 << 17) | (1 << 9) | 256, 0xBF81_0000];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 4).expect("ir build");
        let base = &p.blocks[0].insts[0];
        assert!(
            writes_whole(base, 2),
            "plain 32-bit VALU not reading dst writes whole"
        );
        assert!(
            !writes_whole(base, 0),
            "unrelated VGPR is not written whole"
        );

        // Carry-bearing VALU must be rejected conservatively.
        let mut with_carry: Inst = base.clone();
        if let Fields::Valu(Valu { carry, .. }) = &mut with_carry.fields {
            *carry = Some(Operand::Scalar {
                code: 106,
                dwords: 2,
            });
        }
        assert!(
            !writes_whole(&with_carry, 2),
            "VALU with carry must not be treated as writes_whole"
        );
    }

    #[test]
    fn guarded_write_used_only_inside_guard_is_free_but_outside_use_is_kept() {
        // v_cmp_eq_u32 vcc, 0, v0;
        // s_and_saveexec_b64 s[20:21], vcc;
        // v_mov_b32 v1, 1;           // inst 2: used only inside guard (free)
        // v_mov_b32 v2, 2;           // inst 3: also used after exec restore (kept)
        // v_add_f32 v3, v1, v2;      // inst 4: inside guard
        // s_mov_b64 exec, s[20:21];  // inst 5: restore exec
        // v_add_f32 v4, v2, v2;      // inst 6: reads v2 outside guard!
        // s_endpgm
        let v_cmp_eq_0_v0 = 0x7C00_0000 | (0xC2 << 17) | 128;
        let s_and_saveexec_s20_vcc = 0xBE80_0000 | (20 << 16) | (0x24 << 8) | 106;
        let v_mov_v1_1 = 0x7E00_0000 | (1 << 17) | (0x01 << 9) | 129;
        let v_mov_v2_2 = 0x7E00_0000 | (2 << 17) | (0x01 << 9) | 130;
        let v_add_v3_v1_v2 = (0x03 << 25) | (3 << 17) | (2 << 9) | (256 + 1);
        let s_mov_exec_s20 = 0xBE80_0000 | (126 << 16) | (0x04 << 8) | 20;
        let v_add_v4_v2_v2 = (0x03 << 25) | (4 << 17) | (2 << 9) | (256 + 2);
        let words: &[u32] = &[
            v_cmp_eq_0_v0,
            s_and_saveexec_s20_vcc,
            v_mov_v1_1,
            v_mov_v2_2,
            v_add_v3_v1_v2,
            s_mov_exec_s20,
            v_add_v4_v2_v2,
            0xBF81_0000,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 6).expect("ir build");
        let st = structure::structure(&p).expect("structured");
        let free = free_writes(&p, &st);
        let w_v1 = p.blocks[0].insts[2]
            .write(crate::ir::Reg::V(1))
            .expect("v1 write");
        let w_v2 = p.blocks[0].insts[3]
            .write(crate::ir::Reg::V(2))
            .expect("v2 write");
        assert!(
            free.contains(&w_v1),
            "v1 only read under same guard should be free"
        );
        assert!(
            !free.contains(&w_v2),
            "v2 read after exec restore must keep old value"
        );
    }

    // ---- Load forms (Wave 15A): guarded Buffer/Flat/Image/Ds writes ----

    const CMP: u32 = 0x7C00_0000 | (0xC2 << 17) | 128; // v_cmp_eq_u32 vcc, 0, v0
    const SAVEEXEC: u32 = 0xBE80_0000 | (20 << 16) | (0x24 << 8) | 106; // s_and_saveexec_b64 s[20:21], vcc
    const RESTORE: u32 = 0xBE80_0000 | (126 << 16) | (0x04 << 8) | 20; // s_mov_b64 exec, s[20:21]
    const END: u32 = 0xBF81_0000; // s_endpgm

    fn v_add(dst: u8, a: u8, b: u8) -> u32 {
        (0x03 << 25) | (u32::from(dst) << 17) | (u32::from(b) << 9) | (256 + u32::from(a))
    }

    /// `buffer_load_dword v<dst>, v<addr>(offen), s[8:11]` (MUBUF opcode 0x00C).
    fn buffer_load_dword(dst: u8, addr: u8) -> [u32; 2] {
        [
            0x38 << 26 | 0x00C << 18 | 1 << 12,
            0x80 << 24 | (2 << 16) | (u32::from(dst) << 8) | u32::from(addr),
        ]
    }

    /// `buffer_load_ushort` (MUBUF opcode 0x00A): a 16-bit destination form.
    fn buffer_load_ushort(dst: u8, addr: u8) -> [u32; 2] {
        [
            0x38 << 26 | 0x00A << 18 | 1 << 12,
            0x80 << 24 | (2 << 16) | (u32::from(dst) << 8) | u32::from(addr),
        ]
    }

    /// `buffer_load_format_d16_x` (MUBUF opcode 0x080): a d16 destination form.
    fn buffer_load_d16(dst: u8, addr: u8) -> [u32; 2] {
        [
            0x38 << 26 | 1 << 25 | 1 << 12,
            0x80 << 24 | (2 << 16) | (u32::from(dst) << 8) | u32::from(addr),
        ]
    }

    /// `ds_read_b32 v<dst>, v<addr>` (DS opcode 0x036).
    fn ds_read_b32(dst: u8, addr: u8) -> [u32; 2] {
        [
            0x36 << 26 | 0x036 << 18,
            (u32::from(dst) << 24) | u32::from(addr),
        ]
    }

    /// `ds_read_u16 v<dst>, v<addr>` (DS opcode 0x03C): a 16-bit destination form.
    fn ds_read_u16(dst: u8, addr: u8) -> [u32; 2] {
        [
            0x36 << 26 | 0x03C << 18,
            (u32::from(dst) << 24) | u32::from(addr),
        ]
    }

    /// `ds_add_rtn_u32` (DS opcode 0x020): an atomic return, never a load candidate.
    fn ds_add_rtn(dst: u8, addr: u8, data: u8) -> [u32; 2] {
        [
            0x36 << 26 | 0x020 << 18,
            (u32::from(dst) << 24) | (u32::from(data) << 8) | u32::from(addr),
        ]
    }

    /// `ds_swizzle_b32` (DS opcode 0x035): a cross-lane source form.
    fn ds_swizzle(dst: u8, src: u8) -> [u32; 2] {
        [
            0x36 << 26 | 0x035 << 18,
            (u32::from(dst) << 24) | u32::from(src),
        ]
    }

    /// `image_load v<dst>, v[<addr>:<addr>+1], s[8:15]` (MIMG opcode 0, dim 2D, dmask 1).
    fn image_load(dst: u8, addr: u8) -> [u32; 2] {
        [
            0x3C << 26 | 1 << 8 | 1 << 3,
            (2 << 16) | (u32::from(dst) << 8) | u32::from(addr),
        ]
    }

    /// `image_sample_l v<dst>, ...` (MIMG opcode 0x024, explicit LOD).
    fn image_sample_l(dst: u8, addr: u8) -> [u32; 2] {
        [
            0x3C << 26 | 0x024 << 18 | 1 << 8 | 1 << 3,
            (2 << 16) | (u32::from(dst) << 8) | u32::from(addr),
        ]
    }

    /// `global_load_dword v<dst>, v[<addr>:<addr>+1]` (GLOBAL segment 2, opcode 0x00C).
    fn global_load_dword(dst: u8, addr: u8) -> [u32; 2] {
        [
            0x37 << 26 | 0x00C << 18 | 2 << 14,
            (u32::from(dst) << 24) | (125 << 16) | u32::from(addr),
        ]
    }

    fn build_free(
        words: &[u32],
        vgprs: u16,
    ) -> (
        crate::ir::Program,
        std::collections::HashSet<crate::ir::Value>,
    ) {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, vgprs).expect("ir build");
        let st = structure::structure(&p).expect("structured");
        let free = free_writes(&p, &st);
        (p, free)
    }

    #[test]
    fn guarded_ds_read_used_only_inside_guard_is_free() {
        // v_cmp; s_and_saveexec;
        // ds_read_b32 v1, v0;        // inst 2: used only inside the guard (free)
        // v_add_f32 v3, v1, v1;      // inst 3: inside the guard
        // s_mov_b64 exec, s[20:21];  // restore
        // s_endpgm
        let mut words = vec![CMP, SAVEEXEC];
        words.extend_from_slice(&ds_read_b32(1, 0));
        words.push(v_add(3, 1, 1));
        words.extend_from_slice(&[RESTORE, END]);
        let (p, free) = build_free(&words, 6);
        let w = p.blocks[0].insts[2]
            .write(crate::ir::Reg::V(1))
            .expect("ds_read write");
        assert!(
            load_write_candidate(&p.blocks[0].insts[2]),
            "ds_read_b32 is a load candidate"
        );
        assert!(
            free.contains(&w),
            "ds_read_b32 only read under its guard should be free"
        );
    }

    #[test]
    fn guarded_ds_read_used_after_restore_is_kept() {
        // v_cmp; s_and_saveexec;
        // ds_read_b32 v1, v0;        // inst 2
        // v_add_f32 v3, v1, v1;      // inst 3: inside
        // s_mov_b64 exec, s[20:21];  // restore
        // v_add_f32 v4, v1, v1;      // inst 5: outside -> old value must be kept
        // s_endpgm
        let mut words = vec![CMP, SAVEEXEC];
        words.extend_from_slice(&ds_read_b32(1, 0));
        words.push(v_add(3, 1, 1));
        words.push(RESTORE);
        words.push(v_add(4, 1, 1));
        words.push(END);
        let (p, free) = build_free(&words, 6);
        let w = p.blocks[0].insts[2]
            .write(crate::ir::Reg::V(1))
            .expect("ds_read write");
        assert!(
            !free.contains(&w),
            "ds_read_b32 read after exec restore must keep old value"
        );
    }

    #[test]
    fn guarded_buffer_load_used_only_inside_guard_is_free() {
        // v_cmp; s_and_saveexec;
        // buffer_load_dword v1, v0(offen), s[8:11];  // inst 2 (dst != addr)
        // v_add_f32 v3, v1, v1;                       // inside
        // s_mov_b64 exec, s[20:21];
        // s_endpgm
        let mut words = vec![CMP, SAVEEXEC];
        words.extend_from_slice(&buffer_load_dword(1, 0));
        words.push(v_add(3, 1, 1));
        words.extend_from_slice(&[RESTORE, END]);
        let (p, free) = build_free(&words, 6);
        let inst = &p.blocks[0].insts[2];
        assert!(
            load_write_candidate(inst),
            "buffer_load_dword is a load candidate"
        );
        let w = inst.write(crate::ir::Reg::V(1)).expect("buffer_load write");
        assert!(
            free.contains(&w),
            "buffer_load_dword only read under its guard should be free"
        );
    }

    #[test]
    fn guarded_buffer_load_used_after_restore_is_kept() {
        let mut words = vec![CMP, SAVEEXEC];
        words.extend_from_slice(&buffer_load_dword(1, 0));
        words.push(v_add(3, 1, 1));
        words.push(RESTORE);
        words.push(v_add(4, 1, 1));
        words.push(END);
        let (p, free) = build_free(&words, 6);
        let w = p.blocks[0].insts[2]
            .write(crate::ir::Reg::V(1))
            .expect("buffer_load write");
        assert!(
            !free.contains(&w),
            "buffer_load_dword read after exec restore must keep old value"
        );
    }

    #[test]
    fn guarded_buffer_load_with_result_as_address_is_not_a_candidate() {
        // buffer_load_dword v1, v1(offen), s[8:11]: the result register is also the
        // address operand. Lanes outside the guard must keep their address, so the
        // guarded select can never be elided here.
        let mut words = vec![CMP, SAVEEXEC];
        words.extend_from_slice(&buffer_load_dword(1, 1));
        words.push(v_add(3, 1, 1));
        words.extend_from_slice(&[RESTORE, END]);
        let (p, free) = build_free(&words, 6);
        let inst = &p.blocks[0].insts[2];
        assert!(
            !load_write_candidate(inst),
            "result overlapping the address operand must not be a candidate"
        );
        let w = inst.write(crate::ir::Reg::V(1)).expect("buffer_load write");
        assert!(
            !free.contains(&w),
            "result-as-address load must keep its old value"
        );
    }

    #[test]
    fn guarded_image_load_used_only_inside_guard_is_free() {
        // image_load v1, v[0:1], s[8:15]; v_add inside; restore; end.
        let mut words = vec![CMP, SAVEEXEC];
        words.extend_from_slice(&image_load(3, 0));
        words.push(v_add(4, 3, 3));
        words.extend_from_slice(&[RESTORE, END]);
        let (p, free) = build_free(&words, 6);
        let inst = &p.blocks[0].insts[2];
        assert!(load_write_candidate(inst), "image_load is a load candidate");
        let w = inst.write(crate::ir::Reg::V(3)).expect("image_load write");
        assert!(
            free.contains(&w),
            "image_load only read under its guard should be free"
        );
    }

    #[test]
    fn guarded_image_sample_l_used_only_inside_guard_is_free() {
        // Explicit-LOD sample (not cross-lane); result used only inside its guard.
        let mut words = vec![CMP, SAVEEXEC];
        words.extend_from_slice(&image_sample_l(3, 0));
        words.push(v_add(4, 3, 3));
        words.extend_from_slice(&[RESTORE, END]);
        let (p, free) = build_free(&words, 6);
        let inst = &p.blocks[0].insts[2];
        assert!(
            load_write_candidate(inst),
            "image_sample_l is a load candidate"
        );
        let w = inst
            .write(crate::ir::Reg::V(3))
            .expect("image_sample_l write");
        assert!(
            free.contains(&w),
            "image_sample_l only read under its guard should be free"
        );
    }

    #[test]
    fn guarded_global_load_used_only_inside_guard_is_free() {
        // global_load_dword v1, v[0:1]; v_add inside; restore; end.
        let mut words = vec![CMP, SAVEEXEC];
        words.extend_from_slice(&global_load_dword(3, 0));
        words.push(v_add(4, 3, 3));
        words.extend_from_slice(&[RESTORE, END]);
        let (p, free) = build_free(&words, 6);
        let inst = &p.blocks[0].insts[2];
        assert!(
            load_write_candidate(inst),
            "global_load_dword is a load candidate"
        );
        let w = inst.write(crate::ir::Reg::V(3)).expect("global_load write");
        assert!(
            free.contains(&w),
            "global_load_dword only read under its guard should be free"
        );
    }

    #[test]
    fn sixteen_bit_and_atomic_and_swizzle_loads_are_never_candidates() {
        // Each form is guarded and its result used only inside the guard; none may be
        // freed: 16-bit forms merge with the old bits in `lower.rs`, atomics return via
        // a phi (never a select), and swizzle reads other lanes through its address field.
        let cases: &[(&str, Vec<u32>, u8)] = &[
            (
                "buffer_load_ushort",
                {
                    let mut w = vec![CMP, SAVEEXEC];
                    w.extend_from_slice(&buffer_load_ushort(1, 0));
                    w.push(v_add(3, 1, 1));
                    w.extend_from_slice(&[RESTORE, END]);
                    w
                },
                1,
            ),
            (
                "buffer_load_format_d16_x",
                {
                    let mut w = vec![CMP, SAVEEXEC];
                    w.extend_from_slice(&buffer_load_d16(1, 0));
                    w.push(v_add(3, 1, 1));
                    w.extend_from_slice(&[RESTORE, END]);
                    w
                },
                1,
            ),
            (
                "ds_read_u16",
                {
                    let mut w = vec![CMP, SAVEEXEC];
                    w.extend_from_slice(&ds_read_u16(1, 0));
                    w.push(v_add(3, 1, 1));
                    w.extend_from_slice(&[RESTORE, END]);
                    w
                },
                1,
            ),
            (
                "ds_add_rtn_u32",
                {
                    let mut w = vec![CMP, SAVEEXEC];
                    w.extend_from_slice(&ds_add_rtn(1, 0, 2));
                    w.push(v_add(3, 1, 1));
                    w.extend_from_slice(&[RESTORE, END]);
                    w
                },
                1,
            ),
            (
                "ds_swizzle_b32",
                {
                    let mut w = vec![CMP, SAVEEXEC];
                    w.extend_from_slice(&ds_swizzle(1, 0));
                    w.push(v_add(3, 1, 1));
                    w.extend_from_slice(&[RESTORE, END]);
                    w
                },
                1,
            ),
        ];
        for (label, words, dst) in cases {
            let (p, free) = build_free(words, 6);
            let inst = &p.blocks[0].insts[2];
            assert!(
                !load_write_candidate(inst),
                "{label} must not be a load candidate"
            );
            assert!(
                !writes_whole(inst, *dst),
                "{label} must not be writes_whole"
            );
            if let Some(w) = inst.write(crate::ir::Reg::V(*dst)) {
                assert!(
                    !free.contains(&w),
                    "{label} guarded result must keep its old value"
                );
            }
        }
    }

    #[test]
    fn writes_whole_sees_plain_loads_but_not_sixteen_bit_ones() {
        // Plain 32-bit loads kill the whole register for a downstream `unread` chain;
        // 16-bit forms (old half merged in `lower.rs`) must not. (A leading `v_nop` keeps
        // the decode walk at a known boundary; its encoding is word 0x7E00_0000.)
        let mut words = vec![0x7E00_0000];
        words.extend_from_slice(&ds_read_b32(2, 0));
        words.extend_from_slice(&buffer_load_dword(3, 0));
        words.extend_from_slice(&ds_read_u16(4, 0));
        words.push(END);
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 6).expect("ir build");
        assert!(
            writes_whole(&p.blocks[0].insts[0], 2),
            "ds_read_b32 writes v2 whole"
        );
        assert!(
            writes_whole(&p.blocks[0].insts[1], 3),
            "buffer_load_dword writes v3 whole"
        );
        assert!(
            !writes_whole(&p.blocks[0].insts[2], 4),
            "ds_read_u16 must not be writes_whole"
        );
        assert!(
            !writes_whole(&p.blocks[0].insts[0], 0),
            "ds_read_b32 does not write v0 whole"
        );
    }
}
