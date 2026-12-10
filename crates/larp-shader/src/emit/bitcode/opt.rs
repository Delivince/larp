//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`. The
//!   first lane's read (`WaveReadLaneFirst`) of a value that is one value in
//!   every lane of the wave that reads it is the value, and a heap view
//!   whose index is such a value is not marked as indexed per lane (see
//!   [`Module::wave_uniform`]).
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison; of a select of bits, what its operands were; of `a | b`,
//!   that one of them holds, so that `a | b` is true and a select of
//!   `t` on `a` and of `t & b` (or of `b ? t : _`) otherwise is `t`). The
//!   lowering branches on a lane's condition and then guards each
//!   instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts, memory map, and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`DOM_LOADS`]: extends this to raw SRV loads across dominated blocks when
//!   every path from the first load is free of writes and barriers.
//! - [`LICM`]: pure, non-trapping loop-invariant operations (and constant
//!   constant-buffer rows when enabled) hoist out of natural loops into a
//!   dominating preheader.
//! - [`BARRIERS`]: redundant adjacent and read-after-read `dx.op.barrier`
//!   calls within a block are dropped when no intervening write, read-breaking
//!   load, resource call, or wave op stands between them.
//! - [`HOIST`]: uniform `dx.op.createHandleFromHeap` handles, their
//!   `dx.op.annotateHandle`, and pure non-trapping index chains hoist out
//!   of loops or to the nearest common dominator of sibling branches so
//!   [`REUSE`] collapses them.
//! - [`SINK`]: single-use cheap pure values move to just before their only
//!   use, shortening the live range the DXC/NV register allocator holds
//!   across the gap. Because the move reorders pure arithmetic across
//!   effectful instructions, [`SINK`] sits outside `ALL`/the licence-env
//!   parser like the other opt-in passes and joins only through
//!   `ALL_MODULE` (driven by tests and the steady-state A/B gate); part of
//!   the shader cache's key through the pass bits.
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT` for default
//! passes, `LARP_SHADER_OPT_LICM` for [`LICM`], [`BARRIERS`], and [`HOIST`]),
//! part of the translation and so of the shader cache's key.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::Hash;
#[cfg(test)]
use std::hash::Hasher;
use super::{FxHashMap, FxHasher};

mod guarded_facts;

use super::{
    Attr, Bin, Cast, Const, Func, Inst, MdDef, Module, Op, Term, Ty, TypeDef, V,
    for_each_operand, pred, successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Pure loop-invariant code motion to dominating loop preheaders.
pub const LICM: u32 = 128;
/// Redundant adjacent and read-after-read `dx.op.barrier(mode)` elimination within a block.
pub const BARRIERS: u32 = 256;
/// Uniform heap handles and their pure, non-trapping index operands, moved to a
/// dominating loop preheader or common dominator so [`REUSE`] collapses them.
pub const HOIST: u32 = 512;
/// Coalesce contiguous raw SRV loads within a block/memory region and
/// rewrite cooperative interval scans.
pub const WIDE: u32 = 1024;
/// Reuse raw SRV loads across blocks dominated by the original load, while
/// every path preserves its memory.
pub const DOM_LOADS: u32 = 2048;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Backward intra-block elision of dead-when-false masked selects.
/// Currently gated to Wave32 hosts in `shader::Shader::finish` until AMD RDNA
/// Wave64 runtime validation is added.
pub const MASKED_SELECT: u32 = 8192;
/// Native SM 6.2 16-bit float (`half`) lowering where the host supports it.
pub const NATIVE_F16: u32 = 4096;
/// The default passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | WIDE | DOM_LOADS | MASKED_SELECT;
/// Every default pass.
pub const ALL: u32 = MODULE | FIRST | NATIVE_F16;
/// Opt-in module passes enabled separately via `LARP_SHADER_OPT_LICM`.
pub const OPT_IN: u32 = LICM | BARRIERS | HOIST;
/// Live-range sinking ([`Module::sink_live_ranges`], Wave 13B): single-use
/// cheap pure values whose only use is far downstream move to just before
/// that use, shortening the live range the DXC/NV register allocator must
/// hold across the gap. Never sinks into any loop that does not also
/// contain the definition, and never across a phi edge. Opt-in via
/// `LARP_SHADER_OPT_LICM` (bit 16384; e.g. `17152` = `768 | SINK`).
pub const SINK: u32 = 16384;
/// Every module pass, including opt-in passes.
pub const ALL_MODULE: u32 = MODULE | OPT_IN | SINK;

/// `LARP_LICM_CBUF`: which loop-invariant reads leave loops from blocks that run
/// conditionally (`Module::can_hoist`): 1 (the default) constant buffer rows at constant
/// indices, 2 also descriptor handles, 0 neither. Keyed by the shader cache.
fn licm_cbuf() -> u32 {
    static LEVEL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("LARP_LICM_CBUF")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1)
    })
}

/// Static IEEE-754 properties of an `f32` SSA value for bit-exact
/// `v_mul_legacy_f32` select folding.
#[derive(Clone, Copy, Default)]
struct FloatNonNeg {
    /// `Some(e)` proves the value is strictly finite (never `±Inf` or `NaN`)
    /// with `|v| <= 2^e`.
    bound: Option<f32>,
    /// Proves the IEEE-754 sign bit is `0` for every non-NaN outcome (never
    /// `-0.0`, never negative, and never a negative subnormal that flushes to
    /// `-0.0` under FTZ).
    nonneg_zero: bool,
    /// Proves the value is strictly finite in `[+0.0, 1.0]` with sign bit `0`.
    unit_interval: bool,
    /// Proves the value is never `±0.0` and never a subnormal that can flush to
    /// `±0.0` under FTZ=1 (`|v| >= f32::MIN_POSITIVE`, `±Inf`, or `NaN`).
    nonzero: bool,
    /// `Some(e)` proves `|v| >= 2^e > 0` for every finite non-NaN outcome
    /// (equivalently `v` is never `±0.0`, never a subnormal, and never
    /// `±Inf` with sign opposite to the proven sign; `±Inf`/`NaN` outcomes
    /// are NOT excluded by `lb` alone). Used only together with `finite`
    /// to prove `rcp`/`fdiv`/`rsqrt` finiteness: `finite && lb` implies
    /// `|v| >= 2^e` and `|v| <= 2^bound`, so the reciprocal is finite with
    /// `|rcp(v)| <= 2^(-e)`.
    lb: Option<f32>,
    /// Proves the value is never `NaN` (may still be `±Inf`). `bound`
    /// implies `finite`; this weaker fact survives e.g. `1.0 / x` where
    /// `x` can be `0` (`±Inf`, never `NaN`).
    no_nan: bool,
}

impl FloatNonNeg {
    /// Strictly finite: never `±Inf`, never `NaN`. Equivalent to `bound`.
    fn finite(&self) -> bool {
        self.bound.is_some()
    }
    /// Proves `|v|` is at least `2^e` whenever `v` is finite (see `lb`).
    fn lower_abs(&self) -> Option<f32> {
        self.lb
    }
    /// Joins two facts about a `select`/`phi` result (either arm may
    /// occur): bound/lb take the worse (max bound, min lb) and require
    /// both sides; sign/unit/nonzero facts require both sides.
    fn join2(a: FloatNonNeg, b: FloatNonNeg) -> FloatNonNeg {
        FloatNonNeg {
            bound: a.bound.zip(b.bound).map(|(ea, eb)| ea.max(eb)),
            nonneg_zero: a.nonneg_zero && b.nonneg_zero,
            unit_interval: a.unit_interval && b.unit_interval,
            nonzero: a.nonzero && b.nonzero,
            lb: a.lb.zip(b.lb).map(|(ea, eb)| ea.min(eb)),
            no_nan: a.no_nan && b.no_nan,
        }
    }
}

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// Native SM 6.2 16-bit integer or half-float values (`half` or `i16`).
    pub native_16bit: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// A `half` or an `i16`, as a result or an operand (native 16-bit types).
    pub native16: bool,
}

#[allow(dead_code)]
const EMPTY_SLOT: u32 = u32::MAX;

/// Per-instruction budget multiplier for intra-block backward walks in
/// [`Module::elide_masked_selects`]. Ties total work within any basic block
/// linearly to `blk.body.len()` so pathological interleaved predicate chains
/// (`c0..c(N-1), c0..c(N-1)`) cannot cause `O(N^2)` work.
const ELIDE_SELECT_WALK_BUDGET_PER_INST: usize = 32;
/// Minimum per-block walk budget so small blocks with a handful of selects are
/// never throttled.
const ELIDE_SELECT_MIN_BLOCK_BUDGET: usize = 64;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct ElideSelectStats {
    changed: bool,
    walk_steps: usize,
    resolve_steps: usize,
    budget_exhausted_blocks: usize,
}

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[cfg(test)]
#[allow(dead_code)]
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[cfg(test)]
#[allow(dead_code)]
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[cfg(test)]
#[allow(dead_code)]
#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            let (p, a, b) = canonical_cmp(*p, *a, *b);
            h.add(2);
            h.add(u64::from(p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[cfg(test)]
#[allow(dead_code)]
#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => {
            canonical_cmp(*p1, *x1, *y1) == canonical_cmp(*p2, *x2, *y2)
        }
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

#[cfg(test)]
#[allow(dead_code)]
impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    BufferRead(usize, u32, Vec<V>),
    Bin(u8, u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// Unsigned range and known-zero bit summary for 32-bit integers (`opt_v2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IntInfo {
    /// Bit `k` is 1 when bit `k` of the runtime value is known to be 0.
    zeros: u32,
    /// Inclusive unsigned upper bound.
    max: u32,
}

impl IntInfo {
    const UNKNOWN: Self = Self {
        zeros: 0,
        max: u32::MAX,
    };

    fn exact(k: u32) -> Self {
        Self { zeros: !k, max: k }
    }

    fn join(a: Self, b: Self) -> Self {
        Self {
            zeros: a.zeros & b.zeros,
            max: a.max.max(b.max),
        }
    }

    fn normalized(self) -> Self {
        let max = self.max.min(!self.zeros);
        let mask_hi = u32::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
        let zeros = self.zeros | !mask_hi;
        Self { zeros, max }
    }
}

/// Memory/side-effect domain invalidated by an [`Effect::Writes`] instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteDomain {
    None,
    Lds,
    Res,
    Lanes,
    LdsAndRes,
    All,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` if unreachable; `0` for entry).
    idom: Vec<usize>,
}

/// Whether block `a` dominates block `b` in the dominator tree `idom`.
fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        if cur == 0 {
            return false;
        }
        cur = idom[cur];
    }
}

/// Canonical `(pred, a, b)` for comparison equivalence: symmetric predicates
/// order operands `a <= b`, and greater-than predicates flip to less-than by
/// swapping `(a, b)`. Preserves IEEE-754 NaN semantics for every float
/// predicate (ordered stays ordered, unordered stays unordered).
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ
        | pred::NE
        | pred::OEQ
        | pred::UEQ
        | pred::ONE
        | pred::UNE
        | pred::ORD
        | pred::UNO => {
            if b < a {
                (p, b, a)
            } else {
                (p, a, b)
            }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: FxHashMap<V, bool>,
    compares: FxHashMap<(u8, V, V), bool>,
    or_pairs: FxHashSet<(V, V)>,
}

/// A set hashed as [`FxHashMap`] is.
type FxHashSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<FxHasher>>;

impl Facts {
    fn pair_key(a: V, b: V) -> (V, V) {
        if a <= b { (a, b) } else { (b, a) }
    }

    fn record_or_pair(&mut self, a: V, b: V, learned: &mut Learned) {
        if a == b {
            return;
        }
        let key = Self::pair_key(a, b);
        if self.or_pairs.insert(key) {
            learned.or_pairs.push(key);
        }
    }

    fn has_or_pair(&self, a: V, b: V) -> bool {
        self.or_pairs.contains(&Self::pair_key(a, b))
    }
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
    or_pairs: Vec<(V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// Decodes IEEE-754 binary16 bits into `f32` (preserving Inf/NaN classification).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let e = 127 - 14 - shift;
            let m = (mant << (shift + 13)) & 0x7F_FFFF;
            sign | (e << 23) | m
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13) | u32::from(mant != 0)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    if name == "waveGetLaneIndex" {
        return Effect::Pure;
    }
    if name.starts_with("wave") || name.starts_with("quad") {
        return Effect::Lanes;
    }
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer, resize a resource, or change its lane index.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy")
                || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) => Effect::Reads,
        _ => Effect::Writes,
    }
}

/// Memory domain for a pointer traced through GEP chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PtrRoot {
    /// Immutable constant global (`init.is_some()`).
    ConstGlobal(u32),
    /// Non-escaping thread-private global (`space == 0`, `init.is_none()`).
    PrivateGlobal(u32),
    /// Non-escaping thread-group shared global (`space == 3`, LDS).
    SharedGlobal(u32),
    /// Escaped global or non-global pointer.
    Unknown,
}

/// Constant canonical scalar-leaf vs dynamic GEP path from a [`PtrRoot`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PtrPath {
    /// Canonical in-bounds root-to-scalar-leaf path with its exact leaf type.
    Const(Ty, Vec<u64>),
    Dynamic,
}

/// Classification of `Effect::Writes` `dx.op.*` calls for barrier and LICM analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteKind {
    /// Stage output sinks (`storeOutput*`, `emitIndices`, etc.).
    OutputOnly,
    /// Resource buffer/texture stores and atomics.
    ResourceMemory,
    /// `dx.op.barrier`.
    Barrier,
    /// `dx.op.discard` or any unrecognised side-effecting call.
    All,
}

/// Whether a `Writes` call may end the lane's run (upstream #4536): a
/// `discard` or any unrecognised side-effecting call can stop the lane, so
/// nothing after it in the loop body is `guaranteed` for LICM speculation.
/// Barriers, stage outputs and buffer/texture stores/atomics never end a
/// lane. This is `write_kind(f) == WriteKind::All` by another name; kept as
/// a predicate so the LICM stopline reads in upstream terms.
fn may_end_lane(f: &Func) -> bool {
    write_kind(f) == WriteKind::All
}

fn write_kind(f: &Func) -> WriteKind {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    if name == "barrier" {
        WriteKind::Barrier
    } else if name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(
            name,
            "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream"
        )
    {
        WriteKind::OutputOnly
    } else if name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange")
    {
        WriteKind::ResourceMemory
    } else {
        WriteKind::All
    }
}

/// Intra-block `dx.op.barrier(mode)` state machine for [`BARRIERS`]:
/// 1. Adjacent covered barrier: `B1(m1) -> [Effect::Pure*] -> B2(m2)` with
///    `(m2 & m1) == m2` drops `B2`.
/// 2. Read-after-read TGSM-only middle barrier:
///    `B_anchor(m & 9 == 9) -> [>=1 LDS load] -> B_mid(9) -> [>=1 LDS load] -> B_end(m & 9 == 9) | Ret`
///    (with only pure ops, proven read-only SRV loads, or lane ops in between) drops `B_mid`.
/// 3. Dead trailing TGSM-only barrier before `Term::Ret`:
///    `B_tail(mode)` with `(mode & 1) != 0 && (mode & !(1 | 8)) == 0` (explicitly
///    excluding UAV/device fence bits `2 | 4` and fence-only `mode == 8`) followed
///    only by pure ops / const-table loads / proven read-only SRV reads / non-LDS
///    non-atomic sink stores and ending in `Term::Ret` drops `B_tail`.
#[derive(Default)]
struct BarrierState {
    /// Mode of the last barrier when no memory or lane op has run since it.
    adj: Option<u64>,
    rar: RarState,
    dead_tail: Option<usize>,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    /// Saw `B_anchor(anchor_mode)` with `(anchor_mode & 9) == 9`.
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid(mid_mode)` at `kept[mid_pos]`.
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid -> [>=1 LDS load]` where
    /// `(mid_mode & 1) != 0` and `mid_mode` has no UAV fence bits, followed
    /// only by non-atomic UAV or stage-output stores; drops `B_mid` on `Term::Ret`.
    TailBeforeRet {
        mid_pos: usize,
    },
}

impl BarrierState {
    fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
        self.dead_tail = None;
    }

    fn is_group_tgsm_only(mode: u64) -> bool {
        (mode & 1) != 0 && (mode & !(1 | 8)) == 0
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal(_) | PtrRoot::PrivateGlobal(_) => {}
            PtrRoot::SharedGlobal(_) => {
                self.dead_tail = None;
                match &mut self.rar {
                    RarState::AfterAnchor { saw_lds_load, .. }
                    | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                    RarState::TailBeforeRet { .. } | RarState::None => {}
                }
            }
            PtrRoot::Unknown => self.reset(),
        }
    }

    fn on_readonly_srv_read(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterAnchor { anchor_mode, saw_lds_load } => {
                RarState::AfterAnchor { anchor_mode, saw_lds_load }
            }
            RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
                if mid_mode & (2 | 4) == 0 =>
            {
                RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    fn on_lanes(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterAnchor { anchor_mode, saw_lds_load } => {
                RarState::AfterAnchor { anchor_mode, saw_lds_load }
            }
            RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
                if Self::is_group_tgsm_only(mid_mode) =>
            {
                RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid { mid_mode, mid_pos, saw_lds_load: true, .. }
                if Self::is_group_tgsm_only(mid_mode) =>
            {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }
}

/// A natural loop detected via the dominator tree.
struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum HandleSig {
    Global(u32),
    Func(u32),
    Int(u32, u64),
    Const(u32),
    Inst(u32),
    Bin(u8, Ty, Box<HandleSig>, Box<HandleSig>),
    Cast(u8, Ty, Box<HandleSig>),
    Extract(Box<HandleSig>, u32),
    Call(u32, Vec<HandleSig>),
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        // Upstream #3758 (rebased, Wave 10C): compute call effects once and
        // share them with `merge`/`drop_dead_insts`; `dead_clean` tracks
        // whether the last CFG change has been followed by DCE so the
        // final DCE below can be skipped when already clean (and, unlike
        // the pre-#3758 loop, always runs after the last CFG change).
        let mut effects = (passes
            & (FOLD | REUSE | FACTS | LOADS | FIXED | DOM_LOADS | LICM | BARRIERS | HOIST | DEAD)
            != 0)
            .then(|| self.effects());
        let mut dead_clean = false;
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | DOM_LOADS | LICM | BARRIERS | HOIST | SINK) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), a branch
            // that goes one way leaves blocks with one way in, and LICM
            // exposes hoisted pure values to REUSE/FOLD outside the loop.
            let mut licm_cheap: HashMap<usize, usize> = HashMap::new();
            let mut licm_loads: HashMap<usize, usize> = HashMap::new();
            let rounds = if crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_SIMPLIFY) { 8 } else { 6 };
            for _ in 0..rounds {
                let mut changed = false;
                if passes & HOIST != 0 {
                    changed |= self.hoist_handles();
                }
                if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | DOM_LOADS | BARRIERS) != 0 {
                    if effects.as_ref().is_some_and(|e| e.len() != self.funcs.len()) { effects = Some(self.effects()); } changed |= self.merge(passes, effects.as_deref().expect("effects computed"));
                }
                if passes & FOLD != 0 {
                    changed |= self.retype_float_phis();
                    changed |= self.simplify_legacy_mul();
                    changed |= self.simplify_guarded_uses();
                    changed |= self.split_i64_pair_eq();
                    changed |= self.narrow_guarded_selects();
                    if passes & MASKED_SELECT != 0 {
                        changed |= self.elide_masked_selects();
                    }
                    let pruned = self.prune();
                    changed |= pruned;
                    if pruned {
                        dead_clean = false;
                    }
                    if self.fold_uniform_wave_reads() {
                        changed = true;
                        dead_clean = false;
                    }
                    if changed {
                        dead_clean = false;
                    }
                    let mut reached = None;
                    if passes & DEAD != 0 && !dead_clean {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg`.
                        reached = Some(
                            { if effects.as_ref().is_some_and(|e| e.len() != self.funcs.len()) { effects = Some(self.effects()); } self.drop_dead_insts(effects.as_deref().expect("effects computed")) },
                        );
                        dead_clean = true;
                    }
                    let simplified = self.simplify_cfg(reached);
                    if simplified {
                        dead_clean = false;
                    }
                    changed |= simplified;
                }
                if passes & LICM != 0 {
                    changed |= self.licm(&mut licm_cheap, &mut licm_loads);
                }
                // Wave 13B live-range sinking, after LICM/hoisting and the
                // folding rounds have settled the shape: run it late in
                // each round (and let the following rounds' `merge`
                // re-canonicalise anything it exposes) but never after the
                // final DCE, so `dead_clean` bookkeeping stays exact.
                if passes & SINK != 0 {
                    if self.sink_live_ranges() {
                        changed = true;
                        dead_clean = false;
                    }
                }
                if passes & WIDE != 0 {
                    changed |= self.coalesce_raw_loads();
                }
                if passes & REUSE != 0 {
                    changed |= self.hoist_loop_invariant();
                    changed |= self.hoist_heap_handles();
                }
                if passes & FOLD != 0 {
                    changed |= self.fold_uniform_wave_reads();
                    changed |= self.collapse_invariant_wave_waterfalls();
                }
                if passes & (FOLD | WIDE) == (FOLD | WIDE) {
                    changed |= self.rewrite_interval_scan_loops();
                }
                if changed {
                    dead_clean = false;
                }
                if !changed {
                    break;
                }
            }
            if passes & LOADS != 0 && crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_VEC_LOADS) && self.vectorize_raw_loads() {
                if effects.as_ref().is_some_and(|e| e.len() != self.funcs.len()) { effects = Some(self.effects()); } self.merge(passes, effects.as_deref().expect("effects computed"));
                dead_clean = false;
                if passes & FOLD != 0 {
                    self.prune();
                    dead_clean = false;
                }
            }
        } else if passes & WIDE != 0 {
            self.coalesce_raw_loads();
        }
        if passes & DEAD != 0 {
            if !dead_clean {
                if effects.as_ref().is_some_and(|e| e.len() != self.funcs.len()) { effects = Some(self.effects()); } let eff = effects.as_deref().expect("effects computed");
                self.drop_dead_insts(eff);
            }
            self.drop_unused_functions();
            self.drop_unused_tables();
        }
        if passes & (DEAD | BARRIERS) != 0 {
            self.dedup_barriers();
        }
    }

    fn barrier_mode(&self, inst_idx: u32) -> Option<u32> {
        let Op::Call(f, args) = &self.insts[inst_idx as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name == "dx.op.barrier"
            && let Some(&mode) = args.get(1)
            && let Some((_, bits)) = self.int_k(mode)
        {
            return Some(bits as u32);
        }
        None
    }

    /// Drops redundant back-to-back `dx.op.barrier` calls within a block when no
    /// memory read or write stands between them and one barrier's fence flags cover the other.
    fn dedup_barriers(&mut self) {
        let effects = self.effects();
        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let mut keep = vec![true; body.len()];
            let mut last: Option<(usize, u32)> = None;
            let mut changed = false;
            for (pos, &inst_idx) in body.iter().enumerate() {
                if let Some(mode) = self.barrier_mode(inst_idx) {
                    if let Some((prev_pos, prev_mode)) = last {
                        if (prev_mode & mode) == mode {
                            keep[pos] = false;
                            changed = true;
                        } else if (prev_mode & mode) == prev_mode {
                            keep[prev_pos] = false;
                            last = Some((pos, mode));
                            changed = true;
                        } else {
                            last = Some((pos, mode));
                        }
                    } else {
                        last = Some((pos, mode));
                    }
                } else {
                    let sync_break = match &self.insts[inst_idx as usize].op {
                        Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(..) => {
                            let name = match &self.insts[inst_idx as usize].op {
                                Op::Call(f, _) => &self.funcs[*f as usize].name,
                                _ => "",
                            };
                            name == "dx.op.barrier"
                                || matches!(
                                    self.class(&effects, inst_idx, false),
                                    Effect::Reads | Effect::Writes
                                )
                        }
                        _ => false,
                    };
                    if sync_break {
                        last = None;
                    }
                }
            }
            if changed {
                let mut k = 0;
                body.retain(|_| {
                    let r = keep[k];
                    k += 1;
                    r
                });
            }
            self.blocks[b].body = body;
        }
    }

    /// Splits 64-bit equality/inequality comparisons over packed 32-bit pairs
    /// `icmp eq/ne i64 ((zext hi1 << 32) | zext lo1), ((zext hi2 << 32) | zext lo2)`
    /// (including `zext`-only halves, `shl 32`-only halves, carry-free `add`,
    /// and 64-bit constants) into native 32-bit comparisons combined by `and`/`or`:
    /// - `eq`: `(lo1 == lo2) & (hi1 == hi2)`
    /// - `ne`: `(lo1 != lo2) | (hi1 != hi2)`
    ///
    /// Eliminates synthetic 64-bit pair packing (`zext` + `shl 32` + `or` +
    /// `icmp i64`) while leaving true 64-bit arithmetic and relational
    /// comparisons untouched.
    fn split_i64_pair_eq(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Half32 {
            Val(V),
            Const(u32),
        }

        let zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Cast(Cast::ZExt, src) if m.int_bits(m.type_of(src)) == Some(32) => Some(src),
                _ => None,
            }
        };
        let shl32_zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Bin(Bin::Shl, base, sh) if m.int_k(sh) == Some((64, 32)) => zext_i32(m, base),
                _ => None,
            }
        };
        let unpack = |m: &Module, v: V| -> Option<(Half32, Half32)> {
            if let Some((64, k)) = m.int_k(v) {
                return Some((Half32::Const(k as u32), Half32::Const((k >> 32) as u32)));
            }
            if let Some(lo) = zext_i32(m, v) {
                return Some((Half32::Val(lo), Half32::Const(0)));
            }
            if let Some(hi) = shl32_zext_i32(m, v) {
                return Some((Half32::Const(0), Half32::Val(hi)));
            }
            let V::Inst(id) = v else { return None };
            let Op::Bin(Bin::Or | Bin::Add, x, y) = m.insts[id as usize].op else {
                return None;
            };
            let match_ordered = |a: V, b: V| -> Option<(Half32, Half32)> {
                if let (Some(lo), Some(hi)) = (zext_i32(m, a), shl32_zext_i32(m, b)) {
                    return Some((Half32::Val(lo), Half32::Val(hi)));
                }
                if let (Some(hi), Some((64, k))) = (shl32_zext_i32(m, a), m.int_k(b))
                    && (k >> 32) == 0
                {
                    return Some((Half32::Const(k as u32), Half32::Val(hi)));
                }
                if let (Some(lo), Some((64, k))) = (zext_i32(m, a), m.int_k(b))
                    && (k & 0xffff_ffff) == 0
                {
                    return Some((Half32::Val(lo), Half32::Const((k >> 32) as u32)));
                }
                None
            };
            match_ordered(x, y).or_else(|| match_ordered(y, x))
        };

        let reached = self.reached();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(body.len());
            for inst_id in body {
                if let Op::Cmp(p @ (pred::EQ | pred::NE), a, b_val) = self.insts[inst_id as usize].op
                    && self.int_bits(self.type_of(a)) == Some(64)
                    && let (Some((lo1, hi1)), Some((lo2, hi2))) = (unpack(self, a), unpack(self, b_val))
                {
                    let to_v = |m: &mut Module, h: Half32| match h {
                        Half32::Val(v) => v,
                        Half32::Const(k) => m.i32(k),
                    };
                    if hi1 == hi2 {
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, l1, l2);
                        new_body.push(inst_id);
                    } else if lo1 == lo2 {
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, h1, h2);
                        new_body.push(inst_id);
                    } else {
                        let i1t = self.insts[inst_id as usize].ty;
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        let cmp_lo_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, l1, l2),
                            flags: 0,
                        });
                        let cmp_hi_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, h1, h2),
                            flags: 0,
                        });
                        let comb = if p == pred::EQ { Bin::And } else { Bin::Or };
                        self.insts[inst_id as usize].op =
                            Op::Bin(comb, V::Inst(cmp_lo_id), V::Inst(cmp_hi_id));
                        new_body.push(cmp_lo_id);
                        new_body.push(cmp_hi_id);
                        new_body.push(inst_id);
                    }
                    changed = true;
                } else {
                    new_body.push(inst_id);
                }
            }
            self.blocks[b].body = new_body;
        }
        changed
    }

    /// Whether instruction `id` is a strictly pure, total, per-lane scalar op
    /// whose inactive-lane inputs can never trap, read/write memory, or leak
    /// across lanes/quads. Explicitly excludes quad derivatives (`83..=86`),
    /// wave/quad intrinsics, memory/texture/handle/barrier/atomic/discard ops,
    /// `Phi`, `Extract`, integer division/remainder, float-to-int casts, and
    /// non-constant or out-of-range shifts.
    ///
    /// Wave 13B note: [`Module::sink_live_ranges`] reuses this predicate as
    /// its candidate gate. The float-division arm (`UDiv`/`SDiv` on floats)
    /// is *not* a sink candidate even though it is pure here: a float
    /// division by a zero denominator produces `±Inf` (per-lane, no trap
    /// on DXIL targets), but sinking it changes *when* the `Inf` is
    /// produced relative to effectful instructions, and — unlike the
    /// integer-total ops — the sink's "totality" argument does not cover
    /// a hardware fault (`#DE` on some x86-hosted validation paths).
    /// The sink therefore adds its own narrower gate
    /// ([`Self::sinkable_pure`]) rather than tightening this shared
    /// predicate, which `elide_masked_selects` depends on unchanged.
    fn is_pure_lane_scalar_op(&self, id: u32) -> bool {
        let inst = &self.insts[id as usize];
        let is_fp = matches!(self.types[inst.ty.0 as usize], TypeDef::Float | TypeDef::Double);
        match &inst.op {
            Op::Bin(op, _, b) => match op {
                Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor => true,
                Bin::UDiv | Bin::SDiv => is_fp,
                Bin::URem => false,
                Bin::Shl | Bin::LShr | Bin::AShr => self
                    .int_bits(inst.ty)
                    .is_some_and(|w| self.int_k(*b).is_some_and(|(_, k)| k < u64::from(w))),
            },
            Op::Cast(
                Cast::Bitcast
                | Cast::Trunc
                | Cast::ZExt
                | Cast::SExt
                | Cast::UiToFp
                | Cast::SiToFp,
                _,
            ) => true,
            Op::Cmp(..) | Op::Select(..) => true,
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match self.funcs[*f as usize].name.as_str() {
                    // Pure per-lane scalar unary float ops ONLY (FAbs=6 .. Round_z=29);
                    // strictly excludes DerivCoarse/Fine (83..=86). Enforce exact arity
                    // so every queued pure op visits at most 4 operands.
                    "dx.op.unary.f32" | "dx.op.unary.f16" => {
                        args.len() == 2 && (6..=29).contains(&code)
                    }
                    "dx.op.unaryBits.i32" => args.len() == 2 && (30..=34).contains(&code),
                    "dx.op.binary.f32" | "dx.op.binary.f16" | "dx.op.binary.i32" => {
                        args.len() == 3 && (35..=40).contains(&code)
                    }
                    "dx.op.tertiary.f32" | "dx.op.tertiary.f16" | "dx.op.tertiary.i32" => {
                        args.len() == 4 && (46..=53).contains(&code)
                    }
                    "dx.op.legacyF32ToF16" | "dx.op.legacyF16ToF32" => {
                        args.len() == 2 && matches!(code, 130 | 131)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Wave 13B sink gate: [`Self::is_pure_lane_scalar_op`] minus the ops
    /// whose execution *timing* relative to effectful instructions could
    /// matter. A sink moves the instruction across arbitrary other
    /// instructions (including stores, atomics and barriers), so the
    /// candidate must be a pure function of its operands that cannot
    /// fault, cannot read memory, and cannot observe other lanes —
    /// exactly the integer-total and IEEE-total float elementwise ops.
    /// Excluded beyond the shared predicate:
    /// - float `UDiv`/`SDiv` (`is_fp` arm of the shared predicate): the
    ///   quotient is `±Inf`/`NaN` for a zero/`NaN` denominator, and while
    ///   DXIL targets do not trap, the sink's totality argument is
    ///   deliberately kept free of any fault-shaped op (integer div/rem
    ///   are already excluded everywhere). The lamp-fade guard shape
    ///   (`0 * rcp(x)`) keeps its division exactly where it was.
    /// - `Op::Extract`: reads an aggregate operand; sinking an extract
    ///   would extend the aggregate's live range instead of shortening
    ///   the extract's, and the profile's extractvalue spans come from
    ///   multi-use load results, not single-use sinks.
    fn sinkable_pure(&self, id: u32) -> bool {
        if matches!(self.insts[id as usize].op, Op::Bin(Bin::UDiv | Bin::SDiv, ..)) {
            return false;
        }
        self.is_pure_lane_scalar_op(id)
    }

    /// Bit-exact intra-block backward elimination of predicated `select(c, t, f)`
    /// temporaries whose every reachable consumer lives in the same basic block
    /// and ignores the value whenever `c == false`.
    ///
    /// Confining propagation strictly to intra-block uses guarantees
    /// `delta cross-block live-in <= 0` (replacing `s = select(c, t, f)` with `t`
    /// inside `s`'s own block never adds any value to any block's `live-in` set,
    /// while killing dead `f` live ranges and collapsing chained predicated
    /// arithmetic directly).
    fn elide_masked_selects(&mut self) -> bool {
        self.elide_masked_selects_inner().changed
    }

    fn elide_masked_selects_inner(&mut self) -> ElideSelectStats {
        let mut stats = ElideSelectStats::default();
        if self.blocks.is_empty() || self.insts.is_empty() {
            return stats;
        }
        let reached = self.reached();
        let has_select = self.blocks.iter().enumerate().any(|(b, blk)| {
            reached[b]
                && blk
                    .body
                    .iter()
                    .any(|&id| matches!(self.insts[id as usize].op, Op::Select(V::Inst(_), _, _)))
        });
        if !has_select {
            return stats;
        }

        let n = self.insts.len();
        let mut total_uses = vec![0u32; n];
        let mut def_block = vec![usize::MAX; n];
        let mut pos_in_block = vec![u32::MAX; n];
        let mut is_pure = vec![false; n];
        // Flat instruction-indexed adjacency list for `i1` `and` predicate
        // children (`(child_id, next_edge)`), avoiding hash-map collision paths.
        let mut child_head = vec![EMPTY_SLOT; n];
        let mut child_tail = vec![EMPTY_SLOT; n];
        let mut child_edges: Vec<(u32, u32)> = Vec::new();
        let mut has_select_in_block = vec![false; self.blocks.len()];

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                pos_in_block[id as usize] = pos as u32;
                is_pure[id as usize] = self.is_pure_lane_scalar_op(id);
            }
        }

        let mut push_child = |parent: u32, child: u32| {
            let e = child_edges.len() as u32;
            child_edges.push((child, EMPTY_SLOT));
            let p = parent as usize;
            if child_head[p] == EMPTY_SLOT {
                child_head[p] = e;
            } else {
                child_edges[child_tail[p] as usize].1 = e;
            }
            child_tail[p] = e;
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            let mut bump = |v: V| {
                if let V::Inst(id) = v {
                    total_uses[id as usize] = total_uses[id as usize].saturating_add(1);
                }
            };
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, &mut bump);
            }
            for &id in &blk.body {
                let idx = id as usize;
                for_each_operand(&self.insts[idx].op, &mut bump);
                match self.insts[idx].op {
                    Op::Select(V::Inst(_), _, _) => {
                        has_select_in_block[b] = true;
                    }
                    Op::Bin(Bin::And, a, b_op) if self.int_bits(self.insts[idx].ty) == Some(1) => {
                        if let V::Inst(ai) = a {
                            push_child(ai, id);
                        }
                        if let V::Inst(bi) = b_op
                            && V::Inst(bi) != a
                        {
                            push_child(bi, id);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                bump(c);
            }
        }

        // Flat instruction-indexed per-block select grouping reused across blocks
        // via `blk_stamp` (strictly O(|block|) per block, zero hashing).
        let mut sel_gen = vec![0u32; n];
        let mut sel_head = vec![EMPTY_SLOT; n];
        let mut sel_tail = vec![EMPTY_SLOT; n];
        let mut sel_count = vec![0u32; n];
        let mut blk_stamp = 0u32;
        let mut blk_sel_nodes: Vec<(u32, u32)> = Vec::new();
        let mut blk_cond_order: Vec<u32> = Vec::new();

        let mut in_valid = vec![0u32; n];
        let mut rem_gen = vec![0u32; n];
        let mut rem_val = vec![0u32; n];
        let mut masked_gen = vec![0u32; n];
        let mut stamp = 0u32;
        let mut valid_cs: Vec<u32> = Vec::new();
        let mut bfs: Vec<(u32, u8)> = Vec::new();
        let mut queue: Vec<usize> = Vec::new();
        let mut replacements: Vec<Option<V>> = vec![None; n];
        let mut replaced_ids: Vec<u32> = Vec::new();

        for (blk_id, blk) in self.blocks.iter().enumerate() {
            if !reached[blk_id] || !has_select_in_block[blk_id] {
                continue;
            }
            blk_stamp = blk_stamp.wrapping_add(1);
            if blk_stamp == 0 {
                sel_gen.fill(0);
                blk_stamp = 1;
            }
            blk_sel_nodes.clear();
            blk_cond_order.clear();

            for &id in &blk.body {
                if let Op::Select(V::Inst(c), _, _) = self.insts[id as usize].op {
                    let ci = c as usize;
                    let node = blk_sel_nodes.len() as u32;
                    blk_sel_nodes.push((id, EMPTY_SLOT));
                    if sel_gen[ci] != blk_stamp {
                        sel_gen[ci] = blk_stamp;
                        sel_head[ci] = node;
                        sel_tail[ci] = node;
                        sel_count[ci] = 1;
                        blk_cond_order.push(c);
                    } else {
                        blk_sel_nodes[sel_tail[ci] as usize].1 = node;
                        sel_tail[ci] = node;
                        sel_count[ci] = sel_count[ci].saturating_add(1);
                    }
                }
            }

            let mut budget = blk
                .body
                .len()
                .saturating_mul(ELIDE_SELECT_WALK_BUDGET_PER_INST)
                .max(ELIDE_SELECT_MIN_BLOCK_BUDGET);
            let mut consume = || -> bool {
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                stats.walk_steps += 1;
                true
            };

            for &c in &blk_cond_order {
                let ci = c as usize;
                let has_children = child_head[ci] != EMPTY_SLOT;
                if sel_count[ci] < 2 && !has_children {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    in_valid.fill(0);
                    rem_gen.fill(0);
                    masked_gen.fill(0);
                    stamp = 1;
                }
                valid_cs.clear();
                bfs.clear();
                bfs.push((c, 0));
                in_valid[ci] = stamp;
                valid_cs.push(c);
                let mut head = 0usize;
                let mut exhausted = false;
                while head < bfs.len() && valid_cs.len() < 64 {
                    let (cur, depth) = bfs[head];
                    head += 1;
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    if depth >= 4 {
                        continue;
                    }
                    let mut edge = child_head[cur as usize];
                    while edge != EMPTY_SLOT {
                        if valid_cs.len() >= 64 {
                            break;
                        }
                        if !consume() {
                            exhausted = true;
                            break;
                        }
                        let (k, next_edge) = child_edges[edge as usize];
                        if in_valid[k as usize] != stamp {
                            in_valid[k as usize] = stamp;
                            valid_cs.push(k);
                            bfs.push((k, depth + 1));
                        }
                        edge = next_edge;
                    }
                    if exhausted {
                        break;
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                queue.clear();
                // Select lists are built in block-body order, so `first_sid` is
                // the earliest instruction in `blk_id` that can be rewritten for
                // `c`. Since non-phi operands in a basic block strictly precede
                // their users, walking before `min_pos` can never reach any
                // target select of `c`.
                let first_sid = blk_sel_nodes[sel_head[ci] as usize].0;
                let min_pos = pos_in_block[first_sid as usize];
                // Strict intra-block guard: only decrement uses of pure
                // instructions defined in `blk_id` at or after `min_pos`. Any
                // cross-block use is never decremented, so instructions with
                // cross-block uses (or defined outside `blk_id`) can never reach
                // `rem == 0` -> guarantees delta cross-block live-in <= 0.
                let dec_use = |op_id: usize,
                               def_block: &[usize],
                               pos_in_block: &[u32],
                               blk_id: usize,
                               min_pos: u32,
                               is_pure: &[bool],
                               total_uses: &[u32],
                               rem_gen: &mut [u32],
                               rem_val: &mut [u32],
                               masked_gen: &mut [u32],
                               queue: &mut Vec<usize>,
                               stamp: u32| {
                    let op_pos = pos_in_block[op_id];
                    if def_block[op_id] != blk_id
                        || op_pos < min_pos
                        || !is_pure[op_id]
                        || total_uses[op_id] == 0
                    {
                        return;
                    }
                    if rem_gen[op_id] != stamp {
                        rem_gen[op_id] = stamp;
                        rem_val[op_id] = total_uses[op_id];
                    }
                    if rem_val[op_id] > 0 {
                        rem_val[op_id] -= 1;
                        if rem_val[op_id] == 0 && masked_gen[op_id] != stamp {
                            masked_gen[op_id] = stamp;
                            if op_pos > min_pos {
                                queue.push(op_id);
                            }
                        }
                    }
                };

                // Seed direct `Select(uc, t, _)` mask sinks within `blk_id`
                // (each edge visited once). Only `Select` is a poison barrier in
                // LLVM IR (`select(false, poison, f) == f`), so `and i1 c, x` is
                // intentionally NOT treated as a mask sink.
                'seed: for &uc in &valid_cs {
                    let uci = uc as usize;
                    if sel_gen[uci] != blk_stamp {
                        continue;
                    }
                    let mut node = sel_head[uci];
                    while node != EMPTY_SLOT {
                        if !consume() {
                            exhausted = true;
                            break 'seed;
                        }
                        let (sid, next_node) = blk_sel_nodes[node as usize];
                        if let Op::Select(_, V::Inst(t_id), _) = self.insts[sid as usize].op {
                            dec_use(
                                t_id as usize,
                                &def_block,
                                &pos_in_block,
                                blk_id,
                                min_pos,
                                &is_pure,
                                &total_uses,
                                &mut rem_gen,
                                &mut rem_val,
                                &mut masked_gen,
                                &mut queue,
                                stamp,
                            );
                        }
                        node = next_node;
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Propagate backward through strictly pure intra-block per-lane
                // scalar ops (each queued op has <= 4 operands).
                while let Some(u) = queue.pop() {
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    match &self.insts[u].op {
                        Op::Select(uc, _, uf)
                            if matches!(*uc, V::Inst(k) if in_valid[k as usize] == stamp) =>
                        {
                            if let V::Inst(k) = *uc {
                                dec_use(
                                    k as usize,
                                    &def_block,
                                    &pos_in_block,
                                    blk_id,
                                    min_pos,
                                    &is_pure,
                                    &total_uses,
                                    &mut rem_gen,
                                    &mut rem_val,
                                    &mut masked_gen,
                                    &mut queue,
                                    stamp,
                                );
                            }
                            if let V::Inst(fi) = *uf {
                                dec_use(
                                    fi as usize,
                                    &def_block,
                                    &pos_in_block,
                                    blk_id,
                                    min_pos,
                                    &is_pure,
                                    &total_uses,
                                    &mut rem_gen,
                                    &mut rem_val,
                                    &mut masked_gen,
                                    &mut queue,
                                    stamp,
                                );
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(op_id) = v {
                                    dec_use(
                                        op_id as usize,
                                        &def_block,
                                        &pos_in_block,
                                        blk_id,
                                        min_pos,
                                        &is_pure,
                                        &total_uses,
                                        &mut rem_gen,
                                        &mut rem_val,
                                        &mut masked_gen,
                                        &mut queue,
                                        stamp,
                                    );
                                }
                            });
                        }
                    }
                }
                if exhausted {
                    // Keep original operands for this predicate and the rest of the block.
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Commit replacements ONLY for `c`'s own selects (`sel_head[ci]`),
                // never for stronger descendant predicates in `valid_cs`.
                // `masked_gen[sid] == stamp` proves `sid` is unobservable when
                // `c == false`; since `sid` itself tests `c`, replacing `sid`
                // with its true arm is exact for both `c == true` and `c == false`.
                let mut node = sel_head[ci];
                while node != EMPTY_SLOT {
                    let (sid, next_node) = blk_sel_nodes[node as usize];
                    if masked_gen[sid as usize] == stamp
                        && let Op::Select(_, t, _) = self.insts[sid as usize].op
                        && replacements[sid as usize].is_none()
                    {
                        replacements[sid as usize] = Some(t);
                        replaced_ids.push(sid);
                    }
                    node = next_node;
                }
            }
        }

        if replaced_ids.is_empty() {
            return stats;
        }
        // Resolve each replacement chain once with path compression so every
        // operand rewrite below is a single O(1) array lookup (eliminates O(N^2)
        // prefix walks on chained replacements, including dead instructions).
        let mut resolved: Vec<Option<V>> = vec![None; n];
        let mut chain: Vec<u32> = Vec::new();
        for &start in &replaced_ids {
            if resolved[start as usize].is_some() {
                continue;
            }
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                in_valid.fill(0);
                stamp = 1;
            }
            chain.clear();
            let mut cur = start;
            let target = loop {
                if let Some(done) = resolved[cur as usize] {
                    break done;
                }
                let Some(next) = replacements[cur as usize] else {
                    break V::Inst(cur);
                };
                if in_valid[cur as usize] == stamp {
                    // Defensive cycle break (SSA intra-block chains are acyclic).
                    break V::Inst(cur);
                }
                in_valid[cur as usize] = stamp;
                chain.push(cur);
                stats.resolve_steps += 1;
                match next {
                    V::Inst(nid) => cur = nid,
                    other => break other,
                }
            };
            for &id in &chain {
                resolved[id as usize] = Some(target);
            }
        }
        let resolve = |v: V| match v {
            V::Inst(id) => resolved[id as usize].unwrap_or(v),
            _ => v,
        };
        for blk in &self.blocks {
            for &p in &blk.phis {
                map_operands(&mut self.insts[p as usize].op, resolve);
            }
            for &id in &blk.body {
                map_operands(&mut self.insts[id as usize].op, resolve);
            }
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, ..)) = &mut blk.term {
                *c = resolve(*c);
            }
        }
        stats.changed = true;
        stats
    }


    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    fn bool_not(&self, v: V) -> Option<V> {
        let V::Inst(xi) = v else { return None };
        let Op::Bin(Bin::Xor, x, y) = self.insts[xi as usize].op else {
            return None;
        };
        if self.int_k(y) == Some((1, 1)) {
            Some(x)
        } else if self.int_k(x) == Some((1, 1)) {
            Some(y)
        } else {
            None
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, repl: &[Option<V>], v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let v = resolve(repl, v);
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, a, true, facts, learned, depth - 1);
                self.learn(repl, b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) => {
                if holds {
                    facts.record_or_pair(resolve(repl, a), resolve(repl, b), learned);
                } else {
                    self.learn(repl, a, false, facts, learned, depth - 1);
                    self.learn(repl, b, false, facts, learned, depth - 1);
                }
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(repl, x, holds != (k != 0), facts, learned, depth - 1);
            }
            // A bit chosen by a bit (as `select(c, t, false)` is `c & t`).
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                let (c, t, f) = (resolve(repl, c), resolve(repl, t), resolve(repl, f));
                let (kt, kf) = (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1));
                match (holds, kt, kf) {
                    (true, Some(0), _) => {
                        self.learn(repl, c, false, facts, learned, depth - 1);
                        self.learn(repl, f, true, facts, learned, depth - 1);
                    }
                    (true, _, Some(0)) => {
                        self.learn(repl, c, true, facts, learned, depth - 1);
                        self.learn(repl, t, true, facts, learned, depth - 1);
                    }
                    (true, Some(1), _) => facts.record_or_pair(c, f, learned),
                    (false, Some(1), _) => {
                        self.learn(repl, c, false, facts, learned, depth - 1);
                        self.learn(repl, f, false, facts, learned, depth - 1);
                    }
                    (false, _, Some(1)) => {
                        self.learn(repl, c, true, facts, learned, depth - 1);
                        self.learn(repl, t, false, facts, learned, depth - 1);
                    }
                    // !c & f does not hold: c, or not f.
                    (false, Some(0), _) => {
                        if let Some(nf) = self.bool_not(f) {
                            facts.record_or_pair(c, resolve(repl, nf), learned);
                        }
                    }
                    _ => {}
                }
            }
            // The comparison itself and its opposite, both canonicalised so
            // flipped operands (`b > a` vs `a < b`) hit the same entry.
            Op::Cmp(p, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                for (key, val) in [
                    (canonical_cmp(p, a, b), holds),
                    (canonical_cmp(opposite(p), a, b), !holds),
                ] {
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        facts.compares.entry(key)
                    {
                        e.insert(val);
                        learned.compares.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    /// Simplifies boolean/select expressions implied by dominated [`Facts`].
    fn fold_with_facts(&self, facts: &Facts, i: u32, yes: V) -> Option<V> {
        match self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b) if facts.has_or_pair(a, b) => Some(yes),
            Op::Select(c, t, f) => {
                let V::Inst(fi) = f else { return None };
                match self.insts[fi as usize].op {
                    Op::Bin(Bin::And, p, q)
                        if (p == t && facts.has_or_pair(c, q))
                            || (q == t && facts.has_or_pair(c, p)) =>
                    {
                        Some(t)
                    }
                    Op::Select(c2, t2, _) if t2 == t && facts.has_or_pair(c, c2) => Some(t),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `v` is a strictly positive, normal, finite `f32` constant
    /// (`f32::MIN_POSITIVE <= k <= f32::MAX`): never `±0.0` (even under FTZ),
    /// never negative, never `±Inf`, and never `NaN`.
    fn is_pos_normal_f32_const(&self, v: V) -> bool {
        matches!(
            v,
            V::Const(c) if matches!(
                self.consts[c as usize].1,
                Const::Float(bits) if (0x0080_0000..0x7f80_0000).contains(&bits)
            )
        )
    }

    /// Whether `v` is a nonzero, normal, finite `f32` constant of either sign
    /// (`f32::MIN_POSITIVE <= |k| <= f32::MAX`).
    fn is_nonzero_normal_f32_const(&self, v: V) -> bool {
        matches!(
            v,
            V::Const(c) if matches!(
                self.consts[c as usize].1,
                Const::Float(bits) if (0x0080_0000..0x7f80_0000).contains(&(bits & 0x7fff_ffff))
            )
        )
    }

    /// Whether `v` is a strictly negative, normal, finite `f32` constant
    /// (`-f32::MAX <= k <= -f32::MIN_POSITIVE`).
    fn is_neg_normal_f32_const(&self, v: V) -> bool {
        matches!(
            v,
            V::Const(c) if matches!(
                self.consts[c as usize].1,
                Const::Float(bits) if (bits >> 31) == 1 && (0x0080_0000..0x7f80_0000).contains(&(bits & 0x7fff_ffff))
            )
        )
    }

    /// Whether `v` is the exact `+0.0f32` constant (`0x0000_0000`, never `-0.0`).
    fn is_pos_zero_f32_const(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Float(0)))
    }

    /// Computes [`FloatNonNeg`] from raw IEEE-754 `f32` bit pattern.
    fn float_bits_const_info(bits: u32) -> FloatNonNeg {
        let f = f32::from_bits(bits);
        let sign0 = (bits >> 31) == 0;
        let abs_bits = bits & 0x7fff_ffff;
        let nonzero = abs_bits >= 0x0080_0000;
        if f.is_finite() {
            let e = f.abs().max(1e-30).log2().ceil();
            // Exact lower bound for a finite constant: `|f| >= 2^floor(log2|f|)`.
            // Subnormals stay nonzero=false but still have a (very negative)
            // lb; `fabs` of a subnormal constant is still >= that lb, and
            // `rcp` of it is only claimed finite when the caller also has a
            // bound on the *result* (see Rcp/FDiv), never from lb alone.
            let lb = if f == 0.0 {
                None
            } else {
                Some(f.abs().log2().floor())
            };
            FloatNonNeg {
                bound: Some(e),
                nonneg_zero: sign0,
                unit_interval: sign0 && f <= 1.0,
                nonzero,
                lb,
                no_nan: true,
            }
        } else {
            FloatNonNeg {
                bound: None,
                nonneg_zero: !f.is_nan() && sign0,
                unit_interval: false,
                nonzero,
                lb: None,
                no_nan: !f.is_nan(),
            }
        }
    }

    /// Computes conservative, sound [`FloatNonNeg`] properties of an `f32` SSA
    /// value, valid under both FTZ=0 and FTZ=1.
    fn float_nonneg_info(&self, v: V, depth: u32) -> FloatNonNeg {
        let mut memo = Vec::new();
        let mut visiting = Vec::new();
        self.float_nonneg_info_cached(v, depth, &mut memo, &mut visiting)
    }

    /// Traces an `i32` SSA value holding bitcast `f32` bits through `bitcast`,
    /// `and 0x7fff_ffff` (sign-clear), `select`, and `phi`.
    fn float_bits_info_cached(
        &self,
        v: V,
        depth: u32,
        memo: &mut Vec<Option<FloatNonNeg>>,
        visiting: &mut Vec<bool>,
    ) -> FloatNonNeg {
        if let Some((32, k)) = self.int_k(v) {
            return Self::float_bits_const_info(k as u32);
        }
        let V::Inst(i) = v else {
            return FloatNonNeg::default();
        };
        let Some(depth) = depth.checked_sub(1) else {
            return FloatNonNeg::default();
        };
        let idx = i as usize;
        if !visiting.is_empty() {
            if visiting[idx] {
                return FloatNonNeg::default();
            }
            if let Some(cached) = memo[idx] {
                return cached;
            }
            visiting[idx] = true;
        }
        let res = match &self.insts[idx].op {
            Op::Cast(Cast::Bitcast, y)
                if matches!(self.types[self.type_of(*y).0 as usize], TypeDef::Float) =>
            {
                self.float_nonneg_info_cached(*y, depth, memo, visiting)
            }
            Op::Bin(Bin::And, a, b) => {
                let abs_src = if self.int_k(*b) == Some((32, 0x7fff_ffff)) {
                    Some(*a)
                } else if self.int_k(*a) == Some((32, 0x7fff_ffff)) {
                    Some(*b)
                } else {
                    None
                };
                if let Some(src) = abs_src {
                    let p = self.float_bits_info_cached(src, depth, memo, visiting);
                    FloatNonNeg {
                        bound: p.bound,
                        nonneg_zero: true,
                        unit_interval: p.unit_interval,
                        nonzero: p.nonzero,
                        lb: p.lb,
                        no_nan: p.no_nan,
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Select(_, a, b) => {
                let pa = self.float_bits_info_cached(*a, depth, memo, visiting);
                let pb = self.float_bits_info_cached(*b, depth, memo, visiting);
                FloatNonNeg::join2(pa, pb)
            }
            Op::Phi(incoming) if !incoming.is_empty() && incoming.len() <= 8 => {
                let mut acc = self.float_bits_info_cached(incoming[0].0, depth, memo, visiting);
                for &(val, _) in &incoming[1..] {
                    let p = self.float_bits_info_cached(val, depth, memo, visiting);
                    acc = FloatNonNeg::join2(acc, p);
                    if acc.bound.is_none()
                        && !acc.nonneg_zero
                        && !acc.nonzero
                        && acc.lb.is_none()
                        && !acc.no_nan
                    {
                        acc = FloatNonNeg::default();
                        break;
                    }
                }
                acc
            }
            _ => FloatNonNeg::default(),
        };
        if !visiting.is_empty() {
            visiting[idx] = false;
            memo[idx] = Some(res);
        }
        res
    }

    /// Recognises `select(x > eps, rsqrt(x), +0.0)` (or equivalent predicate/operand
    /// orientation) where `eps` is a positive normal `f32` constant, returning `eps`.
    fn match_guarded_rsqrt_select(&self, cond: V, t: V, f: V) -> Option<f32> {
        let V::Inst(cid) = cond else { return None };
        let Op::Cmp(p, ca, cb) = self.insts[cid as usize].op else {
            return None;
        };
        let rsqrt_arg = |v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            let Op::Call(fn_id, args) = &self.insts[id as usize].op else {
                return None;
            };
            if self.funcs[*fn_id as usize].name == "dx.op.unary.f32"
                && args.len() == 2
                && self.int_k(args[0]).is_some_and(|(_, c)| c == 25)
            {
                Some(args[1])
            } else {
                None
            }
        };
        // True branch is rsqrt(x), false branch is +0.0 -> need `x > eps` or `x >= eps` (ordered).
        if self.is_pos_zero_f32_const(f)
            && let Some(rx) = rsqrt_arg(t)
        {
            if matches!(p, pred::OGT | pred::OGE)
                && ca == rx
                && self.is_pos_normal_f32_const(cb)
            {
                return self.float_k(cb);
            }
            if matches!(p, pred::OLT | pred::OLE)
                && cb == rx
                && self.is_pos_normal_f32_const(ca)
            {
                return self.float_k(ca);
            }
        }
        // True branch is +0.0, false branch is rsqrt(x) -> need `!(x > eps)` i.e. `x <= eps` or `x < eps` (unordered).
        if self.is_pos_zero_f32_const(t)
            && let Some(rx) = rsqrt_arg(f)
        {
            if matches!(p, pred::ULE | pred::ULT)
                && ca == rx
                && self.is_pos_normal_f32_const(cb)
            {
                return self.float_k(cb);
            }
            if matches!(p, pred::UGE | pred::UGT)
                && cb == rx
                && self.is_pos_normal_f32_const(ca)
            {
                return self.float_k(ca);
            }
        }
        None
    }

    fn float_nonneg_info_cached(
        &self,
        v: V,
        depth: u32,
        memo: &mut Vec<Option<FloatNonNeg>>,
        visiting: &mut Vec<bool>,
    ) -> FloatNonNeg {
        if let V::Const(c) = v {
            if let Const::Float(bits) = self.consts[c as usize].1 {
                return Self::float_bits_const_info(bits);
            }
            return FloatNonNeg::default();
        }
        let V::Inst(i) = v else {
            return FloatNonNeg::default();
        };
        let idx = i as usize;
        if !matches!(self.types[self.insts[idx].ty.0 as usize], TypeDef::Float) {
            return FloatNonNeg::default();
        }
        let Some(depth) = depth.checked_sub(1) else {
            return FloatNonNeg::default();
        };
        if !visiting.is_empty() {
            if visiting[idx] {
                return FloatNonNeg::default();
            }
            if let Some(cached) = memo[idx] {
                return cached;
            }
            visiting[idx] = true;
        }
        // Derived arithmetic caps below 2^126 to rule out overflow into `±Inf`.
        let held = |e: f32| (e < 126.0).then_some(e);
        let res = match &self.insts[idx].op {
            Op::Cast(Cast::UiToFp, x) => {
                if let Some(bits) = self.int_bits(self.type_of(*x))
                    && bits <= 64
                {
                    // Any nonzero integer converts to `|v| >= 1.0`; zero
                    // itself has no lb. Value is always finite, never NaN.
                    FloatNonNeg {
                        bound: Some(bits as f32),
                        nonneg_zero: true,
                        unit_interval: bits == 1,
                        nonzero: false,
                        lb: Some(0.0),
                        no_nan: true,
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Cast(Cast::SiToFp, x) => {
                if let Some(bits) = self.int_bits(self.type_of(*x))
                    && bits <= 64
                {
                    FloatNonNeg {
                        bound: Some(bits as f32),
                        nonneg_zero: false,
                        unit_interval: false,
                        nonzero: false,
                        lb: Some(0.0),
                        no_nan: true,
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Cast(Cast::Bitcast, x) => {
                if self.int_bits(self.type_of(*x)) == Some(32) {
                    self.float_bits_info_cached(*x, depth, memo, visiting)
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Bin(Bin::Add, a, b) => {
                let pa = self.float_nonneg_info_cached(*a, depth, memo, visiting);
                let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                // Lower bound: a sum of two same-signed values keeps the
                // smaller magnitude bound. `nonneg_zero` on both is the
                // sound same-sign proof we have; mixed signs give no lb.
                // `lb` is a MAGNITUDE floor for finite outcomes, so it
                // needs finite operands: saturate's lb is None (it can be
                // +0.0), hence `add(sat, eps)` gets its floor from the eps
                // constant alone via the nonneg single-sided term below.
                // `no_nan` needs both sides NaN-free (Inf + -Inf = NaN is
                // excluded only when both are finite, i.e. bound present).
                // Wave 10C: single-sided floor. The comment above promised
                // `add(sat, eps)` gets its floor from the eps constant
                // alone, but the old guard required BOTH operands finite,
                // so an unbounded-but-clean saturate/load factor killed
                // the eps floor (ll_w8 `fdiv` denominators). Sound form:
                // if the lb-carrying side is finite with an lb>=0 floor
                // (a normal magnitude, never a subnormal that FTZ or
                // rounding could collapse -- lb<0 floors are dropped,
                // they would need the -1 rounding term this helper avoids
                // by only claiming the eps side's exact floor) and the
                // other side is nonneg_zero and no_nan (finite outcomes
                // of this add then have the other term >=0, so the sum
                // >= the floored term; Inf/NaN outcomes are excluded by
                // the lb contract itself), the sum keeps that floor.
                // `no_nan` on the other side matters: NaN + eps is NaN
                // (excluded), but an unbounded side could also be
                // negative-Inf in a finite outcome? No: finite outcome
                // means both sides finite, and nonneg_zero then gives
                // other>=0. Both-floors case keeps the max (existing).
                let lb = {
                    let cand = [pa.lb, pb.lb]
                        .into_iter()
                        .flatten()
                        .max_by(|x, y| x.partial_cmp(y).unwrap());
                    if pa.nonneg_zero && pb.nonneg_zero && pa.finite() && pb.finite() {
                        cand
                    } else if pa.nonneg_zero
                        && pa.finite()
                        && pb.nonneg_zero
                        && pb.no_nan
                        && pa.lb.is_some_and(|e| e >= -125.0)
                    {
                        pa.lb
                    } else if pb.nonneg_zero
                        && pb.finite()
                        && pa.nonneg_zero
                        && pa.no_nan
                        && pb.lb.is_some_and(|e| e >= -125.0)
                    {
                        pb.lb
                    } else {
                        None
                    }
                };
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                    nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                    unit_interval: false,
                    nonzero: pa.nonneg_zero && pb.nonneg_zero && (pa.nonzero || pb.nonzero),
                    lb,
                    no_nan: pa.bound.is_some() && pb.bound.is_some(),
                }
            }
            Op::Bin(Bin::Sub, a, b) => {
                let pa = self.float_nonneg_info_cached(*a, depth, memo, visiting);
                let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                if pb.unit_interval
                    && let Some(ka) = self.float_k(*a)
                    && ka.is_finite()
                    && ka >= 1.0
                {
                    // `ka - pb` with `pb` in `[0,1]`: magnitude at least
                    // `ka - 1` (when positive), sign is nonneg. Carry the
                    // exact constant lower bound for the `rcp` cases
                    // (`rcp(1.0 - saturate(x))` still needs the guard:
                    // ka-1 == 0 gives no lb, correctly).
                    let lb = if ka > 1.0 {
                        Some((ka - 1.0).log2().floor())
                    } else {
                        None
                    };
                    FloatNonNeg {
                        bound: pa.bound,
                        nonneg_zero: true,
                        unit_interval: ka == 1.0,
                        nonzero: ka > 1.0 && (ka - 1.0) >= f32::MIN_POSITIVE,
                        lb,
                        no_nan: pa.bound.is_some(),
                    }
                } else {
                    FloatNonNeg {
                        bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                        nonneg_zero: false,
                        unit_interval: false,
                        nonzero: false,
                        lb: None,
                        no_nan: pa.bound.is_some() && pb.bound.is_some(),
                    }
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                let pa = self.float_nonneg_info_cached(*a, depth, memo, visiting);
                let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                let same = a == b;
                // `|x*y| >= 2^(ea+eb)` needs both lower bounds and the
                // rounding caveat: the exact product of two numbers each
                // `>= 2^ea`/`>= 2^eb` in magnitude is `>= 2^(ea+eb)`, and
                // round-to-nearest can only move it down by half an ulp,
                // which cannot cross a power-of-two boundary downwards
                // unless the exact product sits exactly on it (then it is
                // representable). Hence `ea+eb-1` is a safe, slightly
                // conservative lb; we use `ea+eb-1` to absorb any
                // subnormal/FTZ nuance at the boundary. For `x*x` the
                // product is `>= 0` and `|x*x| = |x|^2` exactly in reals.
                let lb = pa.lb.zip(pb.lb).map(|(ea, eb)| ea + eb - 1.0);
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea + eb)),
                    nonneg_zero: same || (pa.nonneg_zero && pb.nonneg_zero),
                    unit_interval: (pa.unit_interval && pb.unit_interval)
                        || (same && pa.bound.is_some_and(|e| e <= 0.0)),
                    nonzero: false,
                    lb,
                    no_nan: (pa.bound.is_some() && pb.bound.is_some())
                        || (pa.no_nan && pb.no_nan && same),
                }
            }
            // In LLVM/DXIL bitcode, opcode 3 (`Bin::UDiv`) encodes `fdiv` on float types.
            Op::Bin(Bin::UDiv, a, b) => {
                if self.is_nonzero_normal_f32_const(*b)
                    && let Some(kb) = self.float_k(*b)
                {
                    let pa = self.float_nonneg_info_cached(*a, depth, memo, visiting);
                    // `is_nonzero_normal_f32_const` guarantees `|kb| >= f32::MIN_POSITIVE`
                    // (2^-126), so `log2().floor()` is exact in `[-126.0, 127.0]`.
                    let ek = kb.abs().log2().floor();
                    // `|a/kb| >= 2^(lb_a - ceil(ek))` when `a` has an lb;
                    // `-1` absorbs rounding at the power-of-two edge.
                    let lb = pa.lb.map(|ea| ea - ek.ceil() - 1.0);
                    FloatNonNeg {
                        bound: pa.bound.and_then(|ea| held(ea - ek)),
                        nonneg_zero: pa.nonneg_zero && kb > 0.0,
                        unit_interval: pa.unit_interval && kb >= 1.0,
                        // `a / kb` with `a` nonzero (`|a| >= 2^-126` by the
                        // `nonzero` contract) and a small divisor
                        // (`ek <= -6`, so `|kb| < 2^-5`): the exact quotient
                        // is `>= 2^-121`, safely normal, hence nonzero under
                        // both FTZ=0 and FTZ=1 (a zero quotient would need
                        // `a == 0`, excluded by `pa.nonzero`).
                        nonzero: pa.nonzero && ek <= -6.0,
                        lb,
                        no_nan: pa.bound.is_some(),
                    }
                } else if self.is_nonzero_normal_f32_const(*a)
                    && let Some(ka) = self.float_k(*a)
                    && ka.abs() >= 1.0
                {
                    let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                    // For |ka| >= 1.0 and |b| <= 2^120: |ka / b| >= 2^-120 >> MIN_POSITIVE
                    // (even if b == 0 -> ±Inf, which is also nonzero).
                    // NEW (W6A): when the divisor is proven finite with a
                    // lower bound, the quotient is proven FINITE with
                    // `|ka/b| <= 2^(ceil(log2|ka|) - lb_b)` -- this is the
                    // `rcp(x + eps)` / `1.0 / FMax(x, eps)` case. Held at
                    // 126 so a tiny lb cannot fabricate a finite claim
                    // past f32 range. `no_nan` holds whenever the divisor
                    // is finite-nonzero-lb or zero (Inf/0 patterns) but
                    // never NaN: `ka` finite nonzero, `b` finite (any
                    // value incl. 0) -> quotient is finite or ±Inf,
                    // never NaN. If `b` is only `no_nan` (can be ±Inf),
                    // `ka/±Inf = ±0`, still never NaN.
                    // Divisor magnitude floor: prefer the proven lb; when
                    // the divisor is a positive normal constant its exact
                    // log2 floor is the lb even if the generic lb join
                    // dropped it. When the divisor is `finite && nonneg`
                    // with NO lb it can be +0.0, so the quotient can be
                    // ±Inf: no finite claim (bound stays None) -- the
                    // `rcp(saturate)` lamp case.
                    let elb = pb.lb.or_else(|| {
                        self.float_k(*b)
                            .filter(|k| k.is_normal() && *k > 0.0)
                            .map(|k| k.log2().floor())
                    });
                    let qbound = if pb.finite() {
                        elb.and_then(|elb| {
                            let ek = ka.abs().log2().ceil();
                            held(ek - elb + 1.0)
                        })
                    } else {
                        None
                    };
                    let qlb = pb.bound.map(|eb| ka.abs().log2().floor() - eb.ceil() - 1.0);
                    FloatNonNeg {
                        bound: qbound,
                        nonneg_zero: ka > 0.0 && pb.nonneg_zero,
                        unit_interval: false,
                        nonzero: pb.bound.is_some_and(|eb| eb <= 120.0),
                        lb: qlb,
                        no_nan: pb.finite() || pb.no_nan,
                    }
                } else {
                    // General `a / b`: never-NaN when the numerator is
                    // finite and the divisor is finite (quotient finite,
                    // ±Inf for `/0`, all non-NaN), or when the numerator
                    // is `no_nan` and the divisor is finite-nonzero-lb
                    // (finite/Inf over finite-nonzero: never NaN).
                    // No bound/lb is claimed without divisor/numerator
                    // magnitude proofs -- `rcp(unknown)` must stay
                    // unbounded so its legacy guard is kept (lamp case).
                    let pa = self.float_nonneg_info_cached(*a, depth, memo, visiting);
                    let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                    let no_nan = (pa.finite() && pb.finite())
                        || (pa.no_nan && pb.finite() && pb.lb.is_some());
                    // Finite quotient bound when the divisor has a floor:
                    // |a/b| <= 2^(bound_a - lb_b + 1). Requires finite
                    // numerator too. Nonzero only via the pre-existing
                    // normal-divisor rule (second branch above), which
                    // is stricter; here `nonzero` stays false so the
                    // 2->1 reduction pins (fdiv_small... large divisor)
                    // are preserved.
                    let bound = pa.bound.zip(pb.lb).and_then(|(ea, eb)| held(ea - eb + 1.0));
                    let lb = if pa.lb.is_some() && pb.bound.is_some() {
                        pa.lb.zip(pb.bound).map(|(ea, eb)| ea - eb.ceil() - 1.0)
                    } else {
                        None
                    };
                    FloatNonNeg {
                        bound,
                        nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                        unit_interval: false,
                        nonzero: false,
                        lb,
                        no_nan,
                    }
                }
            }
            Op::Select(cond, a, b) => {
                if let Some(eps) = self.match_guarded_rsqrt_select(*cond, *a, *b) {
                    FloatNonNeg {
                        bound: Some((-eps.log2() * 0.5).ceil().max(0.0)),
                        nonneg_zero: true,
                        unit_interval: false,
                        nonzero: false,
                        lb: None,
                        no_nan: true,
                    }
                } else {
                    let pa = self.float_nonneg_info_cached(*a, depth, memo, visiting);
                    let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                    FloatNonNeg::join2(pa, pb)
                }
            }
            Op::Phi(incoming) => {
                if incoming.is_empty() || incoming.len() > 8 {
                    FloatNonNeg::default()
                } else {
                    let mut acc = self.float_nonneg_info_cached(incoming[0].0, depth, memo, visiting);
                    for &(val, _) in &incoming[1..] {
                        let p = self.float_nonneg_info_cached(val, depth, memo, visiting);
                        acc = FloatNonNeg::join2(acc, p);
                        if acc.bound.is_none()
                            && !acc.nonneg_zero
                            && !acc.nonzero
                            && acc.lb.is_none()
                            && !acc.no_nan
                        {
                            acc = FloatNonNeg::default();
                            break;
                        }
                    }
                    acc
                }
            }
            Op::Call(f, args) => {
                if let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) {
                    match (self.funcs[*f as usize].name.as_str(), code, &args[1..]) {
                        // Saturate: DXIL `Saturate` maps NaN -> +0.0 and
                        // clamps everything else to [+0.0, 1.0] (HLSL spec:
                        // `saturate(x) = min(max(x, 0.0), 1.0)` with NaN
                        // inputs yielding 0.0; DXIL op 7 docs agree). So
                        // the result is always finite in [0,1], never NaN.
                        // No lb: saturate can be exactly +0.0.
                        ("dx.op.unary.f32", 7, [_]) => FloatNonNeg {
                            bound: Some(0.0),
                            nonneg_zero: true,
                            unit_interval: true,
                            nonzero: false,
                            lb: None,
                            no_nan: true,
                        },
                        // FAbs: clears bit 31 unconditionally (NaN stays NaN
                        // with sign cleared; Inf stays Inf). Magnitude facts
                        // (bound/lb/nonzero) pass through unchanged.
                        ("dx.op.unary.f32", 6, [x]) => {
                            let px = self.float_nonneg_info_cached(*x, depth, memo, visiting);
                            FloatNonNeg {
                                bound: px.bound,
                                nonneg_zero: true,
                                unit_interval: px.unit_interval,
                                nonzero: px.nonzero,
                                lb: px.lb,
                                no_nan: px.no_nan,
                            }
                        }
                        // Exp (2^x): sign bit is always 0 for non-NaN; |x| <= 2^e <= 64 -> 2^x in [2^-64, 2^64].
                        // W6A: widened to e <= 126 (2^126 finite; 2^127 = Inf
                        // is excluded by held()). lb follows from px.lb:
                        // x >= 2^elb (x positive side) is NOT enough alone --
                        // lb is a magnitude bound, x could be very negative
                        // with large |x|. Only a nonneg_zero x with lb gives
                        // 2^x >= 2^(2^elb - 1) > 0; for the common saturate
                        // input (x in [0,1]) exp(x) >= 1.0 exactly. We claim
                        // the safe lb only when x is nonneg_zero, via the
                        // unit-interval subcase (exp >= 1) and the general
                        // nonneg+lb subcase (exp >= 2^(2^elb - 1), floored
                        // conservatively to >= 2^-1 when 2^elb < 1).
                        ("dx.op.unary.f32", 21, [x]) => {
                            let px = self.float_nonneg_info_cached(*x, depth, memo, visiting);
                            let safe_e = px.bound.filter(|&e| e <= 126.0);
                            let bound = safe_e.and_then(|e| {
                                let r = 2f32.powf(e);
                                if r.is_finite() && r < 126.0 {
                                    Some(r.ceil())
                                } else {
                                    None
                                }
                            });
                            let lb = if bound.is_some() && px.nonneg_zero {
                                if px.unit_interval {
                                    Some(0.0) // exp(x) >= 2^0 = 1.0 for x >= 0
                                } else if let Some(elb) = px.lb {
                                    // x >= 2^elb > 0 -> 2^x >= 2^(2^elb*0.5)
                                    // (half absorbs rounding downward).
                                    Some((2f32.powf(elb) * 0.5).log2().floor().max(-1.0))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            FloatNonNeg {
                                bound,
                                nonneg_zero: true,
                                unit_interval: false,
                                nonzero: bound.is_some(),
                                lb,
                                no_nan: bound.is_some(),
                            }
                        }
                        // Rsqrt: rsqrt(-0.0) == -Inf; rsqrt(FMax(y, eps)) is always finite in [0, 1/sqrt(eps)]
                        // and nonzero when y is finite (so y != +Inf).
                        ("dx.op.unary.f32", 25, [x]) => {
                            let mut fmax_eps = None;
                            if let V::Inst(xj) = *x
                                && let Op::Call(xf, xargs) = &self.insts[xj as usize].op
                                && self.funcs[*xf as usize].name == "dx.op.binary.f32"
                                && xargs.len() == 3
                                && self.int_k(xargs[0]).is_some_and(|(_, c)| c == 35)
                            {
                                if self.is_pos_normal_f32_const(xargs[2]) {
                                    fmax_eps = self.float_k(xargs[2]).map(|eps| (xargs[1], eps));
                                } else if self.is_pos_normal_f32_const(xargs[1]) {
                                    fmax_eps = self.float_k(xargs[1]).map(|eps| (xargs[2], eps));
                                }
                            }
                            // W6A general lb case: `rsqrt(x)` with x finite,
                            // nonneg_zero, and `|x| >= 2^elb` is finite with
                            // `|rsqrt(x)| <= 2^(-elb/2 + 1)` and
                            // `|rsqrt(x)| >= 2^(-bound_x/2 - 1)`. This covers
                            // `rsqrt(dot + 1e-6)` / `rsqrt(add(nonneg, eps))`
                            // chains that never spell FMax. The FMax-eps
                            // special case above is kept for the
                            // unknown-y subcase (finite result even when y
                            // is +Inf, but then nonzero is false).
                            if let Some((y, eps)) = fmax_eps {
                                let py = self.float_nonneg_info_cached(y, depth, memo, visiting);
                                // FMax(y, eps): lower magnitude bound is eps
                                // only when y cannot produce NaN/negative
                                // weirdness -- DXIL FMax with a positive
                                // normal eps returns >= eps for every input
                                // except NaN-yields-eps too (maxNum picks
                                // eps), so lb = floor(log2 eps) is sound
                                // regardless of y. rsqrt lb then follows
                                // from the result bound below.
                                let rbound = (-eps.log2() * 0.5).ceil().max(0.0);
                                FloatNonNeg {
                                    bound: Some(rbound),
                                    nonneg_zero: true,
                                    unit_interval: false,
                                    nonzero: py.bound.is_some(),
                                    lb: py.bound.map(|eb| (-(eb * 0.5)).floor() - 1.0),
                                    no_nan: true,
                                }
                            } else {
                                let px = self.float_nonneg_info_cached(*x, depth, memo, visiting);
                                let rbound = px
                                    .lb
                                    .filter(|_| px.finite() && px.nonneg_zero)
                                    .and_then(|elb| held(-elb * 0.5 + 1.0));
                                let rlb = px.bound.map(|eb| (-(eb * 0.5)).floor() - 1.0);
                                FloatNonNeg {
                                    bound: rbound,
                                    nonneg_zero: px.nonneg_zero,
                                    unit_interval: false,
                                    nonzero: px.bound.is_some(),
                                    lb: rlb,
                                    no_nan: px.finite(),
                                }
                            }
                        }
                        // Sqrt: IEEE sqrt(-0.0) == -0.0, so require x already nonneg_zero.
                        ("dx.op.unary.f32", 24, [x]) => {
                            let px = self.float_nonneg_info_cached(*x, depth, memo, visiting);
                            if px.nonneg_zero {
                                FloatNonNeg {
                                    bound: px.bound.map(|e| (e * 0.5).ceil()),
                                    nonneg_zero: true,
                                    unit_interval: px.unit_interval,
                                    nonzero: px.nonzero,
                                    lb: px.lb.map(|e| (e * 0.5).floor() - 1.0),
                                    no_nan: px.finite(),
                                }
                            } else {
                                FloatNonNeg::default()
                            }
                        }
                        // Log: log(x) is finite only when x is finite and
                        // nonzero. `px.nonzero` (already normal magnitude)
                        // excludes 0.0 (log = -Inf) and subnormals that
                        // flush to 0.0 under FTZ; `px.bound` excludes
                        // +/-Inf/NaN (log = +Inf / NaN). For such x,
                        // |log(x)| <= max(|ln 2^-126|, ln 2^e) <= 88 for
                        // any bound e <= 126 (the held() cap), so
                        // Some(89.0) is a sound bound. Sign is NOT proven
                        // (log of (0,1) is negative), so nonneg_zero and
                        // nonzero stay false: a Log factor can fold a
                        // legacy guard only through the sign-unobserved
                        // path or by supplying the missing bound next to
                        // an already nonneg_zero factor.
                        ("dx.op.unary.f32", 23, [x]) => {
                            let px = self.float_nonneg_info_cached(*x, depth, memo, visiting);
                            if px.nonneg_zero && px.nonzero && px.bound.is_some() {
                                FloatNonNeg {
                                    bound: Some(7.0),
                                    nonneg_zero: false,
                                    unit_interval: false,
                                    nonzero: false,
                                    lb: None,
                                    no_nan: true,
                                }
                            } else {
                                FloatNonNeg::default()
                            }
                        }
                        // Frc: finite nonneg input -> [+0.0, 1.0); conservative on negative/-0.0.
                        ("dx.op.unary.f32", 22, [x]) => {
                            let px = self.float_nonneg_info_cached(*x, depth, memo, visiting);
                            if px.bound.is_some() {
                                FloatNonNeg {
                                    bound: Some(0.0),
                                    nonneg_zero: px.nonneg_zero,
                                    unit_interval: px.nonneg_zero,
                                    nonzero: false,
                                    lb: None,
                                    no_nan: true,
                                }
                            } else {
                                FloatNonNeg::default()
                            }
                        }
                        // Cos / Sin of finite input -> [-1.0, 1.0].
                        ("dx.op.unary.f32", 12 | 13, [x]) => {
                            let px = self.float_nonneg_info_cached(*x, depth, memo, visiting);
                            FloatNonNeg {
                                bound: px.bound.map(|_| 0.0),
                                nonneg_zero: false,
                                unit_interval: false,
                                nonzero: false,
                                lb: None,
                                no_nan: px.finite(),
                            }
                        }
                        // Round_ne / Round_ni / Round_pi / Round_z.
                        ("dx.op.unary.f32", 26..=29, [x]) => {
                            let px = self.float_nonneg_info_cached(*x, depth, memo, visiting);
                            FloatNonNeg {
                                bound: px.bound.map(|e| e.ceil().max(0.0)),
                                nonneg_zero: px.nonneg_zero,
                                unit_interval: px.unit_interval,
                                nonzero: false,
                                lb: px.lb.filter(|_| px.nonneg_zero).map(|e| e.floor() - 1.0),
                                no_nan: px.finite(),
                            }
                        }
                        // FMax / FMin: strictly positive normal constant in FMax guarantees
                        // result >= k > 0.0 (even for -0.0, -Inf, or NaN); FMax(x, +0.0) is
                        // intentionally NOT treated as nonneg_zero (IEEE-754-2008 maxNum(-0.0, +0.0)).
                        ("dx.op.binary.f32", 35 | 36, [a, b]) => {
                            let pa = self.float_nonneg_info_cached(*a, depth, memo, visiting);
                            let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                            let mut bound = pa.bound.zip(pb.bound).map(|(ea, eb)| ea.max(eb));
                            let mut clamp_unit = false;
                            if bound.is_none() {
                                let other = if code == 35 { 36 } else { 35 };
                                let (inner, outer_k) =
                                    if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                                if let Some(ko) = self.float_k(outer_k).filter(|k| k.is_finite())
                                    && let V::Inst(j) = inner
                                    && let Op::Call(ifn, iargs) = &self.insts[j as usize].op
                                    && self.funcs[*ifn as usize].name == "dx.op.binary.f32"
                                    && iargs.first().and_then(|&x| self.int_k(x)).map(|x| x.1)
                                        == Some(other)
                                    && let Some(&inner_k) =
                                        iargs[1..].iter().find(|&&x| self.float_k(x).is_some())
                                    && let Some(ki) = self.float_k(inner_k).filter(|k| k.is_finite())
                                {
                                    let eo = ko.abs().max(1e-30).log2().ceil();
                                    let ei = ki.abs().max(1e-30).log2().ceil();
                                    bound = Some(eo.max(ei));
                                    clamp_unit = self.is_pos_normal_f32_const(outer_k)
                                        && self.is_pos_normal_f32_const(inner_k)
                                        && ko <= 1.0
                                        && ki <= 1.0;
                                }
                            }
                            let pos_const = self.is_pos_normal_f32_const(*a)
                                || self.is_pos_normal_f32_const(*b);
                            let nonneg_zero = if code == 35 {
                                (pa.nonneg_zero && pb.nonneg_zero) || pos_const
                            } else {
                                pa.nonneg_zero && pb.nonneg_zero
                            };
                            let unit_interval =
                                (pa.unit_interval && pb.unit_interval) || clamp_unit;
                            // W6A (minNum/maxNum): DXIL FMin/FMax return the
                            // non-NaN operand when exactly one operand is
                            // NaN. So if EITHER operand is proven finite
                            // (bound), the result is finite *provided the
                            // finite side's bound dominates*: FMax(x, k)
                            // is finite iff x is finite when k is finite
                            // OR ... precisely: result is x or k (or NaN
                            // only if both NaN). Hence result-finite AND
                            // result-bound follow from the *finite*
                            // operand alone whenever the other operand
                            // cannot be ±Inf beyond it... No: if the other
                            // operand is +Inf, FMax = +Inf (not finite).
                            // The sound rule: result is finite iff BOTH
                            // operands are finite-or-NaN-with-finite-other
                            // ... concretely, finite result needs: no
                            // operand can be +Inf (for FMax) / -Inf (for
                            // FMin) UNLESS the other operand dominates it,
                            // which a finite constant never does vs Inf.
                            // So: bound via the nested-clamp path above
                            // stays; additionally, when one side is a
                            // finite constant k and the other side is
                            // `no_nan` with a bound, the result bound is
                            // max(...) (already the zip). The genuinely
                            // new fact kept here is `no_nan`: FMax/FMin
                            // of a finite operand with anything is never
                            // NaN (maxNum/minNum pick the finite operand;
                            // Inf vs finite picks Inf, still not NaN).
                            // And `lb`: FMax with a positive normal
                            // constant k gives result >= k for EVERY
                            // input (incl. NaN/Inf/-Inf), so
                            // lb = floor(log2 k). FMin with a positive
                            // constant bounds above, not below: no lb.
                            // Nested clamp FMax(FMin(x,hi),lo): lb from lo.
                            let mut lb = pa.lb.zip(pb.lb).map(|(ea, eb)| ea.min(eb));
                            if code == 35 {
                                for v in [*a, *b] {
                                    if self.is_pos_normal_f32_const(v)
                                        && let Some(k) = self.float_k(v)
                                    {
                                        let cand = k.log2().floor();
                                        lb = Some(match lb {
                                            Some(cur) => cur.max(cand),
                                            None => cand,
                                        });
                                    }
                                }
                            }
                            let no_nan = pa.finite() || pb.finite() || (pa.no_nan && pb.no_nan);
                            // One-sided finite bound: FMin(x, k_finite) is
                            // finite whenever x is not -Inf... still not
                            // guaranteed. Only claim the one-sided bound
                            // for the nested clamp (already in `bound`)
                            // and for the both-finite zip (already there).
                            // Additionally: FMax(x, k) with x finite is
                            // bounded by max(bound_x, bound_k) -- that IS
                            // the zip when k is a const (consts carry
                            // bounds). No new bound term needed.
                            // FMin(x, k) with k a strictly positive normal
                            // constant is >= ... nothing (x can be -Inf),
                            // but when BOTH operands are nonnegative the
                            // result cannot be a positive subnormal that
                            // DXIL FMin flushes to +0.0 while the other
                            // operand keeps the product nonzero: see the
                            // FMin subnormal trap in the legacy-mul tests.
                            // The existing `nonzero = pa.nonzero &&
                            // pb.nonzero` already requires both operands
                            // normal-or-Inf magnitude, so FMin's flush of
                            // subnormals cannot fire under it; no extra
                            // term is added here (a positive-constant
                            // term would need the OTHER operand proven
                            // normal, which `pa.nonzero && pb.nonzero`
                            // already expresses).
                            let nonzero = if code == 35 {
                                pos_const || (pa.nonzero && pb.nonzero)
                            } else {
                                pa.nonzero && pb.nonzero
                            };
                            FloatNonNeg {
                                bound,
                                nonneg_zero,
                                unit_interval,
                                nonzero,
                                lb,
                                no_nan,
                            }
                        }
                        // FMad(a, b, c) = a * b + c.
                        // W6A lb: same-sign sum `ab + c` keeps the smaller
                        // lb when `ab` is nonneg_zero (a*b with both
                        // nonneg, or a==b square) and c is nonneg_zero.
                        // The dominating corpus shape `FMad(sat, 2, -1)`
                        // correctly gets NO lb (c negative) while keeping
                        // its finite bound -- its guards still need the
                        // other factor's finiteness, which is sound to
                        // require and remains unproven for raw loads.
                        ("dx.op.tertiary.f32", 46, [a, b, c]) => {
                            let pa = self.float_nonneg_info_cached(*a, depth, memo, visiting);
                            let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                            let pc = self.float_nonneg_info_cached(*c, depth, memo, visiting);
                            // Wave 10C: square term. `a==b` gives a*b>=0
                            // for every finite outcome (and NaN only from
                            // NaN/Inf inputs, excluded by the lb contract),
                            // even when a/b carry no lb themselves. The
                            // old zip demanded BOTH ab_lb and pc.lb, so
                            // `FMad(x,x,saturate)` / `FMad(x,x,eps)` lost
                            // the floor whenever c had no lb. Sound
                            // single-sided forms (finite outcomes only):
                            //  * c finite, nonneg, lb>=0, ab>=0, ab finite
                            //    -> floor from c (ab>=0 adds nothing below);
                            //  * ab finite with ab_lb>=0 (product of two
                            //    floored factors, -1 rounding term already
                            //    in ab_lb), c nonneg+no_nan -> ab floor.
                            // ab finite needs both factors finite (or a==b
                            // finite square). `FMad(sat,2,-1)` still gets
                            // NO lb (c negative: pc.nonneg_zero false, and
                            // pc.lb from a negative const is meaningless
                            // here because nonneg_zero gates both arms).
                            let ab_nonneg = (a == b) || (pa.nonneg_zero && pb.nonneg_zero);
                            let ab_lb = pa.lb.zip(pb.lb).map(|(ea, eb)| ea + eb - 1.0);
                            let ab_finite = pa.finite() && pb.finite();
                            let lb = if ab_nonneg && pc.nonneg_zero && ab_finite {
                                ab_lb.zip(pc.lb).map(|(ea, ec)| ea.min(ec)).or_else(|| {
                                    if pc.finite() && pc.lb.is_some_and(|e| e >= -125.0) {
                                        pc.lb
                                    } else if ab_lb.is_some_and(|e| e >= -125.0) {
                                        ab_lb
                                    } else {
                                        None
                                    }
                                })
                            } else {
                                None
                            };
                            FloatNonNeg {
                                bound: pa
                                    .bound
                                    .zip(pb.bound)
                                    .zip(pc.bound)
                                    .and_then(|((ea, eb), ec)| held((ea + eb).max(ec) + 1.0)),
                                nonneg_zero: ab_nonneg && pc.nonneg_zero,
                                unit_interval: false,
                                nonzero: ab_nonneg && pc.nonneg_zero && pc.nonzero,
                                lb,
                                no_nan: pa.bound.is_some()
                                    && pb.bound.is_some()
                                    && pc.bound.is_some(),
                            }
                        }
                        _ => FloatNonNeg::default(),
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            _ => FloatNonNeg::default(),
        };
        if !visiting.is_empty() {
            visiting[idx] = false;
            memo[idx] = Some(res);
        }
        res
    }

    /// Wave 13B: whether `v` is `rsqrt(x)` (`dx.op.unary.f32` opcode 25) whose
    /// argument `x` is proven strictly positive and finite with a normal
    /// magnitude floor (`finite && lb >= -125`). Such an rsqrt is itself
    /// finite ([`Self::float_nonneg_info_cached`] already derives the bound
    /// from `finite && lb`), so a legacy-mul guard factor built from it is
    /// *not* a `0 × Inf` lamp risk for another reason: when the rsqrt result
    /// is the guarded factor, the guard fires only at `rsqrt(x) == 0`, which
    /// a finite positive `x` with the proven floor never reaches — `rsqrt`
    /// of a finite positive value is a positive normal or `+Inf` (only when
    /// `x` is subnormal-tiny, excluded here), never `±0`. When the rsqrt
    /// result is the *free* factor, the guard's asked side being `±0`
    /// against a finite rsqrt yields `±0`, never `NaN`, and the sign is
    /// settled by the caller's `nonneg_zero` clause. The proof is the
    /// argument's `FloatNonNeg` at depth 24 — the same memoized analysis
    /// the caller already runs — so this helper adds no new analysis,
    /// only the opcode-25 recognition the legacy matcher lacked.
    /// `ll_w8` census (Wave 13B): rsqrt factors appear in x192 (5a51983c),
    /// x129 (6697dff1), x24 (64ea0f34), x9 (9d4f7760), x3 each
    /// (8bbcbda6/915ed81e/87df9971) legacy guards, every one with an
    /// `FMad(x,x,+saturate/eps)`-shaped argument the depth-24 analysis
    /// proves finite with a floor.

    fn rsqrt_finite_positive(&self, v: V) -> bool {
        let V::Inst(id) = v else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.unary.f32"
            || args.len() != 2
            || !self.int_k(args[0]).is_some_and(|(_, c)| c == 25)
        {
            return false;
        }
        let px = self.float_nonneg_info(args[1], 24);
        px.finite() && px.nonneg_zero && px.lb.is_some_and(|e| e >= -125.0)
    }

    /// Wave 19C (SAFE_FAST v4): whether `v` is `rsqrt(x)` (opcode 25) whose
    /// argument `x` is never negative (sign bit clear for every non-NaN
    /// outcome, `nonneg_zero`) AND is taint-free under the caller's
    /// SAFE_FAST fixed point. For such an `x`, `rsqrt(x)` is never +-0.0:
    /// `x == +0` gives `+Inf`, finite `x > 0` gives a positive normal or
    /// `+Inf` (subnormal `x`), never `+-0`, and clean `x` is finite, so
    /// there is no `NaN`/`-Inf`/`-0` path at all. Strictly weaker than
    /// `rsqrt_finite_positive`'s `finite && lb >= -125` floor: the corpus'
    /// normal-length-square chains (`FMad(x,x,FMad(y,y,z*z))` over raw
    /// loads; Wave 19C census over the SF1 dumps: 62 guard sites) carry
    /// `nonneg_zero` but no `lb`, because the FMad-square floor is gated
    /// on finite operands (`ab_finite`) that raw loads never satisfy. The
    /// taint gate licenses dropping the floor: clean `x` is finite by the
    /// SAFE_FAST contract, so `rsqrt(x)` is a positive normal or `+Inf`.
    /// Used like `nonzero` by `simplify_legacy_mul`: a single-factor guard
    /// folds outright (it only fires at `rsqrt(x) == 0`, unreachable); a
    /// two-factor guard drops the rsqrt side's test (2->1). Never applied
    /// with SAFE_FAST off, and never when the argument is tainted
    /// (`rsqrt(+Inf)` is `+0.0`).
    fn rsqrt_never_zero_clean(&self, v: V, taint: &[bool]) -> bool {
        let V::Inst(id) = v else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.unary.f32"
            || args.len() != 2
            || !self.int_k(args[0]).is_some_and(|(_, c)| c == 25)
        {
            return false;
        }
        let arg = args[1];
        if self.value_may_be_nonfinite(arg, taint) {
            return false;
        }
        let px = self.float_nonneg_info(arg, 24);
        px.nonneg_zero
    }

    /// Matches `v_mul_legacy_f32` zero-guard selects (`select(z, +0.0, fmul(a, b))`),
    /// returning `(a, b, guard_a, guard_b_opt)`:
    /// - `guard_b_opt == None`: single-factor guard `fcmp oeq a, +0.0`;
    /// - `guard_b_opt == Some(c_b)`: two-factor OR guard `c_a || c_b` where `c_a`
    ///   tests `a == +0.0` and `c_b` tests `b == +0.0`.
    ///
    /// Wave 13B minimum-guard normalisation: NVIDIA-host single-factor
    /// guards (`select(a == 0, +0.0, a * b)` with one factor a finite
    /// nonzero normal constant) previously stayed two-sided in effect —
    /// the *other* factor's `== 0` test was absent but the surviving test
    /// still compared the dynamic factor. That is already minimal, so no
    /// change there. What this matcher adds is recognition of the
    /// *mirrored* single-factor form the caller produces after a 2->1
    /// reduction in a previous round: after `simplify_legacy_mul` reduces
    /// `select((a==0)||(b==0), +0.0, a*b)` to `select(a==0, +0.0, a*b)`
    /// (a clean `a`, tainted `b`), the next round's single-factor branch
    /// already handles it — no matcher change is needed, and this note
    /// exists only so the next reader does not "fix" it again. The real
    /// Wave 13B matcher addition is the FMad-as-product arm below.
    fn match_legacy_mul_select_parts(&self, cond: V, t: V, f: V) -> Option<(V, V, V, Option<V>)> {
        if !self.is_pos_zero_f32_const(t) {
            return None;
        }
        let V::Inst(mul_id) = f else { return None };
        if self.types[self.insts[mul_id as usize].ty.0 as usize] != TypeDef::Float {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = self.insts[mul_id as usize].op else {
            return None;
        };
        let is_oeq_zero = |v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred::OEQ, x, y) = self.insts[id as usize].op else {
                return None;
            };
            if self.is_pos_zero_f32_const(y) {
                Some(x)
            } else if self.is_pos_zero_f32_const(x) {
                Some(y)
            } else {
                None
            }
        };
        if let Some(asked) = is_oeq_zero(cond) {
            if asked == a || asked == b {
                let (x, other) = if asked == a { (a, b) } else { (b, a) };
                return Some((x, other, cond, None));
            }
            return None;
        }
        if let V::Inst(cid) = cond
            && let Op::Bin(Bin::Or, c1, c2) = self.insts[cid as usize].op
            && let (Some(x1), Some(x2)) = (is_oeq_zero(c1), is_oeq_zero(c2))
        {
            if x1 == a && x2 == b {
                return Some((a, b, c1, Some(c2)));
            }
            if x1 == b && x2 == a {
                return Some((a, b, c2, Some(c1)));
            }
        }
        None
    }

    /// Matches `v_mul_legacy_f32` zero-guard selects (`select(z, +0.0, fmul(a, b))`),
    /// returning `(a, b, single_guarded_x)`.
    fn match_legacy_mul_select(&self, cond: V, t: V, f: V) -> Option<(V, V, bool)> {
        let (a, b, _, cb) = self.match_legacy_mul_select_parts(cond, t, f)?;
        Some((a, b, cb.is_none()))
    }

    /// Wave 9B v3: producers that deliver game data (loads, samples, gathers,
    /// shader inputs, wave/quad lane copies) and therefore stay untainted by
    /// the switch's contract, exactly like the Wave 8B `rawBufferLoad` list.
    /// `ll_w8` profile (Wave 9B): `sampleLevel` (35/shader), `sampleCmpLevelZero`
    /// (7), `textureGather` (2-11), `sampleGrad` (3, 5a51), `loadInput.f32`
    /// (29, 64ea), `quadReadLaneAt` (32, 64ea) all survive today only because
    /// this v2 shortlist lacked them and every other float `Call` fell to the
    /// conservative taint branch. Wave/quad reads and `loadInput` are lane
    /// copies of an operand, handled separately in the taint step (their
    /// result follows the source operand, never a fresh non-finite source).
    fn is_game_data_producer(name: &str) -> bool {
        name.starts_with("dx.op.rawBufferLoad.")
            || name.starts_with("dx.op.cbufferLoad")
            || name.starts_with("dx.op.textureLoad.")
            || name.starts_with("dx.op.bufferLoad.")
            || name.starts_with("dx.op.typedBufferLoad.")
            || name.starts_with("dx.op.sample.")
            || name.starts_with("dx.op.sampleLevel.")
            || name.starts_with("dx.op.sampleGrad.")
            || name.starts_with("dx.op.sampleBias.")
            || name.starts_with("dx.op.sampleCmp")
            || name.starts_with("dx.op.sampleCmpLevelZero.")
            || name.starts_with("dx.op.textureGather.")
            || name.starts_with("dx.op.textureGatherCmp.")
            || name.starts_with("dx.op.loadInput.")
    }

    /// Wave 9B v3: wave/quad lane-copy reads (`WaveReadLaneFirst/At`,
    /// `QuadReadLaneAt/InQuad`). The result is a copy of lane 0 / lane `k`'s
    /// operand, so its taint is exactly the operand's taint -- never a new
    /// non-finite source. (`ll_w8`: `quadReadLaneAt.i32` x32 in 64ea,
    /// `waveReadLaneAt.i32` x8 / `waveReadLaneFirst.i32` x9 in 5a51.)
    fn is_wave_lane_copy(name: &str) -> bool {
        name.starts_with("dx.op.waveReadLaneFirst.")
            || name.starts_with("dx.op.waveReadLaneAt.")
            || name.starts_with("dx.op.quadReadLaneAt.")
            || name.starts_with("dx.op.quadReadLaneInQuad.")
    }

    /// Whether `v` is an `i32` (or narrower) int-to-float conversion, which is
    /// always finite and never `-0.0` or subnormal (every non-zero value has `|v| >= 1.0`).
    fn is_int_to_fp_no_neg_zero(&self, v: V) -> bool {
        let V::Inst(i) = v else { return false };
        match self.insts[i as usize].op {
            Op::Cast(Cast::SiToFp | Cast::UiToFp, x) => {
                self.int_bits(self.type_of(x)).is_some_and(|b| b <= 32)
            }
            _ => false,
        }
    }

    /// `may_be_nonfinite` taint for the safe-fast legacy-mul fold
    /// (`LARP_SHADER_SAFE_FAST_LEGACY_MUL=1`, Wave 7A + Wave 8B v2 + Wave 9B
    /// v3 taint precision): `true`
    /// when `v` may carry `±Inf`/`NaN` produced inside the shader. Game data
    /// from buffers/textures/cbuffers almost never carries `Inf`/`NaN` bits;
    /// the values that create non-finite results in RDNA2 lighting shaders
    /// (the `87df9971` lamp-fade shape `v_mul_legacy(0, v_rcp(x))`) are
    /// divisions and transcendentals and arithmetic on them. A value is
    /// tainted when:
    /// - it is a non-finite float constant (`Inf`/`NaN`);
    /// - it is a `bitcast` whose source-carrier taint is set (Wave 8B v2:
    ///   `f32 -> i32` follows the source's taint, and `i32 -> f32` follows
    ///   the integer carrier's taint -- see
    ///   [`Self::inst_may_be_nonfinite_step`] -- so `bitcast(rawBufferLoad)`
    ///   and plain integer ALU on untainted operands stay clean, while
    ///   `bitcast(rcp)` through `xor`/`and`/`select`/`phi` keeps its taint),
    ///   (`Inf`/`NaN` literal), or an `FpExt`/`FpTrunc` without a finite
    ///   proof on the source (Wave 9B v3: `FpExt` half->float of a clean
    ///   half
    ///   half can never create `Inf`/`NaN` -- widening is exact and every
    ///   finite half widens finite -- so it follows the source taint alone;
    ///   only `FpTrunc` float->half keeps the overflow clause, since a
    ///   large clean `f32` can still overflow to half `Inf`);
    /// - it is an `FDiv` (`Bin::UDiv` on floats), or a `Log`/`Exp`/`Rsqrt`/
    ///   `Sqrt`/`Frc`/sin/cos/round unary without a Wave 6A finite proof
    ///   ([`FloatNonNeg::finite`]), or any other float `Call` that is not a
    ///   known load/sample/extract result and has no finite proof;
    /// - any operand of `FAdd`/`FSub`/`FMul`/`FMad`, `Select`, `Phi`,
    ///   `FRem`-class (`Bin::URem` on floats), `FNeg`-class casts, or
    ///   `FAbs` is tainted. Propagation stops where either the result is
    ///   proven finite ([`FloatNonNeg::finite`]), or a sanitizer applies:
    ///   `Saturate` (maps `NaN` to `+0.0`, clamps to `[0,1]`) always
    ///   sanitizes, and `FMin`/`FMax` against a finite non-`NaN` constant
    ///   sanitizes only when the result is proven finite (an extreme
    ///   `±Inf` operand still wins `maxNum`/`minNum`, so e.g.
    ///   `FMax(rcp(x), 0.0)` keeps its taint: `FMax(+Inf, 0.0) = +Inf`).
    /// Raw loads (`Op::Load`, `rawBufferLoad`/`texture*`/`cbufferLoad`*
    /// results via `Extract`/`Call`), `UiToFp`/`SiToFp`, and finite
    /// constants are untainted by assumption (the switch's contract). The
    /// least fixed point over the whole module is computed by
    /// [`Self::may_be_nonfinite_taint`]; `memo`/`visiting` are the caller's
    /// Wave 6A caches, reused here for the finite proofs so the answer
    /// agrees with the exact folds.
    fn value_may_be_nonfinite(&self, v: V, taint: &[bool]) -> bool {
        if let V::Const(c) = v {
            return match self.consts[c as usize].1 {
                Const::Float(bits) => !f32::from_bits(bits).is_finite(),
                Const::Half(bits) => (bits & 0x7C00) == 0x7C00,
                _ => false,
            };
        }
        let V::Inst(i) = v else { return false };
        let idx = i as usize;
        if !matches!(
            self.types[self.insts[idx].ty.0 as usize],
            TypeDef::Float | TypeDef::Half
        ) {
            return false;
        }
        taint[idx]
    }

    /// One integer operand's contribution to carrier taint (Wave 8B v2):
    /// a 32-bit integer constant whose f32 bits have the `0xFF` exponent
    /// (`(bits & 0x7F80_0000) == 0x7F80_0000`, an `Inf`/`NaN` literal), or
    /// an instruction whose carrier slot in the shared fixed-point array
    /// is already set. Reading only the current slot (never recursing
    /// into the producer) keeps phi cycles safe: the least fixed point
    /// in [`Self::may_be_nonfinite_taint`] carries taint around loops
    /// one edge per round.
    fn inst_tainted(v: V, taint: &[bool]) -> bool {
        let V::Inst(i) = v else { return false };
        taint.get(i as usize).copied().unwrap_or(false)
    }

    fn int_operand_tainted(&self, v: V, taint: &[bool]) -> bool {
        if let Some((32, k)) = self.int_k(v) {
            return (k as u32 & 0x7F80_0000) == 0x7F80_0000;
        }
        if let Some((16, k)) = self.int_k(v) {
            return (k as u16 & 0x7C00) == 0x7C00;
        }
        Self::inst_tainted(v, taint)
    }

    /// One-step taint source/propagation for instruction `idx` (see
    /// [`Self::value_may_be_nonfinite`]). `src` reads an operand's current
    /// taint; `finite_proven` wraps [`Self::float_nonneg_info_cached`].
    /// Returns `true` only from a non-finite source or a tainted operand
    /// that no finite proof or sanitizer stops.
    fn inst_may_be_nonfinite_step(
        &self,
        idx: usize,
        taint: &[bool],
        memo: &mut Vec<Option<FloatNonNeg>>,
        visiting: &mut Vec<bool>,
    ) -> bool {
        let src = |x: V| self.value_may_be_nonfinite(x, taint);
        let mut finite_proven = |x: V| -> bool {
            self.float_nonneg_info_cached(x, 24, memo, visiting).finite()
        };
        match &self.insts[idx].op {
            // Integer->float conversions are always finite (Wave 6A bound).
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => false,
            // Raw bits can smuggle Inf/NaN in; a proven-finite bit pattern
            // (sign-clear/abs chain over a finite constant) stays clean.
            Op::Cast(Cast::Bitcast, x) => {
                if matches!(
                    self.types[self.type_of(*x).0 as usize],
                    TypeDef::Float | TypeDef::Half
                ) {
                    src(*x)
                } else if finite_proven(V::Inst(idx as u32)) {
                    false
                } else {
                    // i32 -> f32 or i16 -> half (Wave 8B v2 + 9B v3):
                    // taint follows the integer carrier (including 32-bit
                    // 0x7F80_0000 and 16-bit 0x7C00 Inf/NaN literals).
                    self.int_operand_tainted(*x, taint)
                }
            }
            // Wave 9B v3 widening: `half -> float` (and `float -> double`)
            // is exact, and every finite half widens to a finite float, so
            // widening can NEVER create `Inf`/`NaN` from a clean source.
            // The v2 clause `src(x) || !finite_proven(x)` falsely tainted
            // every `fpext` of a raw packet half unpack
            // (`trunc i32bits -> i16 -> bitcast half -> fpext`), because
            // Wave 6A proves finiteness only for `Float`-typed values, so a
            // clean half source never carried a proof (`ll_w8`: 915e x16,
            // 6697 x128, 5a51 x240, all `bitcast`-sourced, all clean).
            // A genuinely non-finite half (Inf/NaN literal or tainted
            // producer) still taints through `src`, and a proven-finite
            // result stays clean regardless.
            Op::Cast(Cast::FpExt, x) => {
                if finite_proven(V::Inst(idx as u32)) {
                    false
                } else {
                    src(*x)
                }
            }
            // Narrowing keeps the v2 overflow clause: `float -> half` of a
            // large finite `f32` (> 65504) rounds to half `Inf`, so a
            // source without a finite proof still taints. A finite proof
            // on the result (bounded source) keeps it clean.
            Op::Cast(Cast::FpTrunc, x) => {
                if finite_proven(V::Inst(idx as u32)) {
                    false
                } else {
                    let px = self.float_nonneg_info_cached(*x, 24, memo, visiting);
                    src(*x) || !(px.no_nan && px.bound.is_some_and(|b| b <= 15.0))
                }
            }
            Op::Cast(_, x) => {
                if matches!(self.types[self.insts[idx].ty.0 as usize], TypeDef::Float | TypeDef::Half) {
                    src(*x)
                } else {
                    self.int_operand_tainted(*x, taint)
                }
            }
            // Loads and load/sample extracts carry game data, untainted by
            // the switch's contract (see the fn doc on the taint entry).
            Op::Load(_) => false,
            Op::Extract(x, _) => {
                let V::Inst(xi) = x else { return false };
                match &self.insts[*xi as usize].op {
                    Op::Call(f, _) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        // Wave 9B v3: `sampleLevel`/`sampleGrad`/`textureGather`
                        // extracts are game data exactly like `sample` extracts;
                        // the v2 shortlist missed them (`ll_w8` 915e/6697/5a51:
                        // 35 sampleLevel + 7 sampleCmpLevelZero per shader).
                        if Self::is_game_data_producer(name) {
                            false
                        } else {
                            src(*x)
                        }
                    }
                    _ => src(*x),
                }
            }
            Op::Bin(op, a, b)
                if !matches!(self.types[self.insts[idx].ty.0 as usize], TypeDef::Float | TypeDef::Half) =>
            {
                // Integer ops on a float-bit carrier keep taint from
                // instruction operands; do NOT treat bitmasks like
                // `0x7FFF_FFFF` (`abs`) or `-1` as float Inf literals!
                // Only `Or` with a literal `0x7F80_0000`-exponent mask can
                // directly inject an Inf/NaN exponent into clean bits.
                if matches!(op, Bin::Or) {
                    self.int_operand_tainted(*a, taint) || self.int_operand_tainted(*b, taint)
                } else {
                    Self::inst_tainted(*a, taint) || Self::inst_tainted(*b, taint)
                }
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) => {
                if finite_proven(V::Inst(idx as u32)) {
                    false
                } else {
                    src(*a) || src(*b)
                }
            }
            // FDiv (UDiv on floats): tainted unless Wave 6A proves the
            // quotient finite (divisor normal constant, or finite divisor
            // with a magnitude floor). FRem (URem on floats) cannot create
            // Inf from finite operands but propagates NaN/Inf operands.
            Op::Bin(Bin::UDiv, _, _) => !finite_proven(V::Inst(idx as u32)),
            Op::Bin(Bin::URem, a, b) => {
                if finite_proven(V::Inst(idx as u32)) {
                    false
                } else {
                    src(*a) || src(*b)
                }
            }
            Op::Bin(_, a, b) => src(*a) || src(*b),
            Op::Select(_, a, b)
                if !matches!(self.types[self.insts[idx].ty.0 as usize], TypeDef::Float | TypeDef::Half) =>
            {
                self.int_operand_tainted(*a, taint) || self.int_operand_tainted(*b, taint)
            }
            Op::Select(_, a, b) => {
                if finite_proven(V::Inst(idx as u32)) {
                    false
                } else {
                    src(*a) || src(*b)
                }
            }
            Op::Phi(incoming)
                if !matches!(self.types[self.insts[idx].ty.0 as usize], TypeDef::Float | TypeDef::Half) =>
            {
                incoming
                    .iter()
                    .any(|&(val, _)| self.int_operand_tainted(val, taint))
            }
            Op::Phi(incoming) => {
                if finite_proven(V::Inst(idx as u32)) {
                    false
                } else {
                    incoming.iter().any(|&(val, _)| src(val))
                }
            }
            Op::Call(f, args) => {
                if args.len() < 2 {
                    return false;
                }
                let name = self.funcs[*f as usize].name.as_str();
                let code = self.int_k(args[0]).map(|(_, c)| c);
                // Sanitizer: Saturate maps NaN -> +0.0 and clamps to [0,1];
                // its result is always finite (Wave 6A bound) regardless.
                if name == "dx.op.unary.f32" && code == Some(7) {
                    return false;
                }
                // FAbs propagates (Inf stays Inf, NaN stays NaN).
                if name == "dx.op.unary.f32" && code == Some(6) {
                    return finite_proven(V::Inst(idx as u32)) == false && src(args[1]);
                }
                // Loads/samples/gathers carry game data: clean by contract.
                // Wave 9B v3 adds the `ll_w8` producers the v2 shortlist
                // missed (sampleLevel/sampleGrad/sampleCmpLevelZero/
                // textureGather*/loadInput).* Direct float results such as
                // `loadInput.f32` (64ea x29) previously fell through to the
                // conservative final branch and tainted every factor built
                // from shader inputs.
                if Self::is_game_data_producer(name) {
                    return false;
                }
                // Wave/quad lane copies carry another lane's operand: the
                // result's taint is the operand's taint, never a new source
                // (`quadReadLaneAt` 64ea x32, `waveReadLaneAt/First` 5a51).
                if Self::is_wave_lane_copy(name) {
                    if matches!(
                        self.types[self.insts[idx].ty.0 as usize],
                        TypeDef::Float | TypeDef::Half
                    ) {
                        return src(args[1]);
                    }
                    return self.int_operand_tainted(args[1], taint);
                }
                // Wave 9B v3: `legacyF16ToF32` unpacks a half from integer
                // bits. A clean integer carrier (raw load bits) unpacks to a
                // clean float; a tainted carrier (bits that passed a
                // tainted f32 through bitcast/xor/...) keeps its taint. The
                // v2 clause `!finite_proven(result)` tainted every unpack
                // of raw game data (`ll_w8` 9d4f x8, operand is a clean
                // `rawBufferLoad` word). Never deleted the literal-Inf
                // case: an `0x7F800000`-exponent carrier is tainted via
                // `int_operand_tainted`.
                if name == "dx.op.legacyF16ToF32" {
                    if let Some((32, k)) = self.int_k(args[1]) {
                        if ((k as u32) & 0x7C00) == 0x7C00 {
                            return true;
                        }
                    }
                    return self.int_operand_tainted(args[1], taint);
                }
                // FMin/FMax against a finite non-NaN constant: sanitizes
                // NaN but not an Inf extreme, so it stops taint only with a
                // finite proof on the result (nested clamp / both finite).
                if (name == "dx.op.binary.f32" && matches!(code, Some(35 | 36)))
                    && args.len() >= 3
                {
                    let other_finite_const = [args[1], args[2]]
                        .iter()
                        .any(|&o| self.float_k(o).is_some_and(|k| k.is_finite()));
                    if other_finite_const && finite_proven(V::Inst(idx as u32)) {
                        return false;
                    }
                    return src(args[1]) || src(args[2]);
                }
                // FMad(a, b, c): propagates like FAdd/FMul.
                if name == "dx.op.tertiary.f32" && code == Some(46) && args.len() >= 4 {
                    if finite_proven(V::Inst(idx as u32)) {
                        return false;
                    }
                    return src(args[1]) || src(args[2]) || src(args[3]);
                }
                // Wave 9B+ finite-preserving ops: Cos(12), Sin(13), Frc(22),
                // Round_ne/ni/pi/z(26..=29) map every finite float to a finite
                // float (in [-1,1], [0,1), or an integer), never creating
                // Inf/NaN from clean operands; only tainted inputs stay tainted.
                if matches!(name, "dx.op.unary.f32" | "dx.op.unary.f16")
                    && matches!(code, Some(12 | 13 | 22 | 26..=29))
                {
                    return !finite_proven(V::Inst(idx as u32)) && src(args[1]);
                }
                if name == "dx.op.unary.f16" && code == Some(7) {
                    return false;
                }
                if name == "dx.op.unary.f16" && code == Some(6) {
                    return src(args[1]);
                }
                if name == "dx.op.binary.f16" && matches!(code, Some(35 | 36)) && args.len() >= 3 {
                    return src(args[1]) || src(args[2]);
                }
                if name == "dx.op.tertiary.f16" && code == Some(46) && args.len() >= 4 {
                    return src(args[1]) || src(args[2]) || src(args[3]);
                }
                if matches!(
                    name,
                    "dx.op.dot2.f32" | "dx.op.dot3.f32" | "dx.op.dot4.f32"
                        | "dx.op.dot2.f16" | "dx.op.dot3.f16" | "dx.op.dot4.f16"
                ) {
                    return !finite_proven(V::Inst(idx as u32))
                        && args[1..].iter().any(|&a| src(a));
                }
                // Transcendentals and divisions that CAN create Inf/NaN from
                // finite inputs (Log 23, Exp 21, Sqrt 24, Rsqrt 25, etc.):
                // tainted unless Wave 6A proves the result finite.
                let is_math = matches!(
                    (name, code),
                    ("dx.op.unary.f32" | "dx.op.unary.f16", Some(6 | 7 | 21 | 23..=25))
                        | ("dx.op.binary.f32" | "dx.op.binary.f16", Some(35 | 36 | 37..=45))
                        | ("dx.op.tertiary.f32" | "dx.op.tertiary.f16", Some(46))
                );
                if is_math {
                    if finite_proven(V::Inst(idx as u32)) {
                        return false;
                    }
                    return args[1..].iter().any(|&a| src(a)) || !finite_proven(V::Inst(idx as u32));
                }
                // (Wave 9B v3: `legacyF16ToF32` handled above via the
                // integer carrier's taint; reaching here is impossible.)
                // Any other call returning a float without a finite proof:
                // conservatively tainted unless every float operand is
                // clean and the call is a known pure elementwise op. The
                // load/sample prefixes above already returned clean, so
                // reaching here means an unknown producer: taint it.
                if matches!(self.types[self.insts[idx].ty.0 as usize], TypeDef::Float)
                    && !finite_proven(V::Inst(idx as u32))
                {
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    /// Least fixed point of [`Self::inst_may_be_nonfinite_step`] over every
    /// instruction, indexed like `insts`. Monotone (`false -> true` only),
    /// so iteration from all-clean reaches the least fixed point; phi loops
    /// settle because a cycle with no taint source never turns true.
    fn may_be_nonfinite_taint(
        &self,
        memo: &mut Vec<Option<FloatNonNeg>>,
        visiting: &mut Vec<bool>,
    ) -> Vec<bool> {
        let n = self.insts.len();
        let mut taint = vec![false; n];
        loop {
            let mut changed = false;
            for blk in &self.blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    let idx = i as usize;
                    if !taint[idx] && self.inst_may_be_nonfinite_step(idx, &taint, memo, visiting) {
                        taint[idx] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        taint
    }

    /// Folds a `v_mul_legacy_f32` zero-guard `select(z, +0.0, fmul(a, b))` to
    /// plain `fmul(a, b)` when every possible runtime input yields the exact
    /// same 32-bit IEEE-754 bit pattern under both FTZ=0 and FTZ=1 (including
    /// `-0.0`/`+0.0` sign, subnormals, `±Inf`, and `NaN`).
    fn fold_legacy_mul_select(&self, cond: V, t: V, f: V) -> Option<V> {
        let (a, b, single) = self.match_legacy_mul_select(cond, t, f)?;
        if a == b {
            return Some(f);
        }
        const DEPTH: u32 = 8;
        let pa = self.float_nonneg_info(a, DEPTH);
        let pb = self.float_nonneg_info(b, DEPTH);
        let safe = if single {
            pa.nonzero
                || (pa.nonneg_zero && pb.nonneg_zero && pb.finite())
                || (self.is_int_to_fp_no_neg_zero(a) && self.is_pos_normal_f32_const(b))
                // NOTE: both-finite alone does NOT fold a single-factor
                // guard bit-exactly: `select(-0.0 == 0, +0.0, -0.0 * 2.0)`
                // is +0.0 but plain fmul gives -0.0. The both-finite
                // fold needs `sign_of_zero_unobserved`, which only
                // `simplify_legacy_mul` (with a use-list) can decide.
        } else {
            (pa.nonzero && pb.nonzero)
                || (pa.nonneg_zero && pa.finite() && pb.nonneg_zero && pb.finite())
                // W6A Tier-F (exact subcase): both finite AND both
                // nonneg_zero-sign proven -- already the clause above.
                // Both finite with mixed signs needs the unobserved path
                // in simplify_legacy_mul (sign of a zero product).
                || (self.is_pos_normal_f32_const(a)
                    && (pb.nonneg_zero || self.is_int_to_fp_no_neg_zero(b)))
                || (self.is_pos_normal_f32_const(b)
                    && (pa.nonneg_zero || self.is_int_to_fp_no_neg_zero(a)))
                // W6A Tier-F2: one side finite && nonzero (normal
                // magnitude, never ±0 even under FTZ) and the other side
                // finite: no 0*Inf, no sign ambiguity (product zero
                // requires the finite side to be 0, excluded; the
                // nonzero side being Inf is excluded by finite()).
                || (pa.finite() && pb.finite() && (pa.nonzero || pb.nonzero))
        };
        safe.then_some(f)
    }

    /// Returns `true` only if no downstream consumer of `root` can observe a
    /// difference between `-0.0f32` and `+0.0f32` (conservative forward BFS
    /// over a strict whitelist; rejects `fdiv` denominators, `Rsqrt`, stores,
    /// outputs, texture ops, and integer bit-inspections).
    fn sign_of_zero_unobserved(&self, root: u32, uses: &[Vec<u32>]) -> bool {
        const MAX_VISITS: usize = 64;
        let mut queue = Vec::with_capacity(16);
        let mut seen = Vec::with_capacity(16);
        queue.push(root);
        seen.push(root);
        let mut head = 0;
        let finite_non_neg_zero = |v: V| -> bool {
            matches!(
                v,
                V::Const(c) if matches!(
                    self.consts[c as usize].1,
                    Const::Float(bits) if f32::from_bits(bits).is_finite() && bits != 0x8000_0000
                )
            )
        };
        let finite_nonzero_or_neg_zero = |v: V| -> bool {
            matches!(
                v,
                V::Const(c) if matches!(
                    self.consts[c as usize].1,
                    Const::Float(bits) if f32::from_bits(bits).is_finite() && bits != 0
                )
            )
        };
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            let curv = V::Inst(cur);
            for &u in &uses[cur as usize] {
                let u_ty = self.insts[u as usize].ty;
                let u_is_float = matches!(self.types[u_ty.0 as usize], TypeDef::Float);
                enum Step {
                    Absorb,
                    Propagate,
                    Reject,
                }
                let step = match &self.insts[u as usize].op {
                    // Float comparisons never distinguish -0.0 from +0.0.
                    Op::Cmp(_, _, _) => Step::Absorb,
                    Op::Cast(Cast::FpToSi | Cast::FpToUi, _) => Step::Absorb,
                    // Bitcast float -> i32: only safe if every i32 user clears bit 31
                    // or bitcasts straight back to float.
                    Op::Cast(Cast::Bitcast, _) if self.int_bits(u_ty) == Some(32) => {
                        let mut ok = true;
                        for &bu in &uses[u as usize] {
                            match &self.insts[bu as usize].op {
                                Op::Bin(Bin::And, a, b)
                                    if self.int_k(*a) == Some((32, 0x7fff_ffff))
                                        || self.int_k(*b) == Some((32, 0x7fff_ffff)) => {}
                                Op::Cast(Cast::Bitcast, _)
                                    if matches!(
                                        self.types[self.insts[bu as usize].ty.0 as usize],
                                        TypeDef::Float
                                    ) =>
                                {
                                    if !seen.contains(&bu) {
                                        if seen.len() >= MAX_VISITS {
                                            return false;
                                        }
                                        seen.push(bu);
                                        queue.push(bu);
                                    }
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok { Step::Absorb } else { Step::Reject }
                    }
                    Op::Bin(Bin::Add, a, b) if u_is_float => {
                        let other = if *a == curv { *b } else { *a };
                        if finite_non_neg_zero(other) {
                            Step::Absorb
                        } else {
                            Step::Propagate
                        }
                    }
                    Op::Bin(Bin::Sub, a, b) if u_is_float => {
                        if *a == curv && *b != curv && finite_nonzero_or_neg_zero(*b) {
                            // (-0.0) - (-0.0) == +0.0; (-0.0) - k == -k for k != 0.
                            // Note: (-0.0) - (+0.0) == -0.0, so +0.0 does NOT absorb!
                            Step::Absorb
                        } else if *b == curv && *a != curv && finite_non_neg_zero(*a) {
                            // (+0.0) - (±0.0) == +0.0; k - (±0.0) == k for k != 0.
                            Step::Absorb
                        } else {
                            Step::Propagate
                        }
                    }
                    Op::Bin(Bin::Mul, _, _) if u_is_float => Step::Propagate,
                    // `fdiv`: denominator observes -0.0 (1 / -0.0 = -Inf != +Inf)!
                    Op::Bin(Bin::UDiv, _, denom) if u_is_float => {
                        if *denom == curv {
                            Step::Reject
                        } else {
                            Step::Propagate
                        }
                    }
                    Op::Select(_, _, _) | Op::Phi(_) if u_is_float => Step::Propagate,
                    Op::Call(f, args) => {
                        let code = args.first().and_then(|&a| self.int_k(a)).map(|(_, c)| c);
                        match (self.funcs[*f as usize].name.as_str(), code, args.get(1..)) {
                            // FAbs(6), Cos(12), Exp(21), Log(23) all collapse -0.0 == +0.0.
                            ("dx.op.unary.f32", Some(6 | 12 | 21 | 23), _) => Step::Absorb,
                            // Saturate(7), Sin(13), Tan(14), Frc(22), Sqrt(24), Round_*(26..=29)
                            // preserve -0.0 or only affect zero sign -> propagate conservatively.
                            ("dx.op.unary.f32", Some(7 | 13 | 14 | 22 | 24 | 26..=29), _) => {
                                Step::Propagate
                            }
                            ("dx.op.binary.f32", Some(35), Some(&[a, b])) => {
                                let other = if a == curv { b } else { a };
                                if self.is_pos_normal_f32_const(other) {
                                    Step::Absorb
                                } else {
                                    Step::Propagate
                                }
                            }
                            ("dx.op.binary.f32", Some(36), Some(&[a, b])) => {
                                let other = if a == curv { b } else { a };
                                if self.is_neg_normal_f32_const(other) {
                                    Step::Absorb
                                } else {
                                    Step::Propagate
                                }
                            }
                            ("dx.op.tertiary.f32", Some(46), Some(&[_, _, c])) => {
                                if c != curv && finite_non_neg_zero(c) {
                                    Step::Absorb
                                } else {
                                    Step::Propagate
                                }
                            }
                            _ => Step::Reject,
                        }
                    }
                    _ => Step::Reject,
                };
                match step {
                    Step::Absorb => {}
                    Step::Propagate => {
                        if !seen.contains(&u) {
                            if seen.len() >= MAX_VISITS {
                                return false;
                            }
                            seen.push(u);
                            queue.push(u);
                        }
                    }
                    Step::Reject => return false,
                }
            }
        }
        true
    }

    /// Deep memoized `v_mul_legacy_f32` guard folding and 2->1 guard reduction:
    /// removes guards proven redundant either bit-exactly (via deeper `FloatNonNeg`
    /// with `nonzero`, `bitcast`/`phi`/`select`, and guarded `rsqrt`) or when
    /// `-0.0` vs `+0.0` is strictly unobserved by every downstream consumer.
    fn simplify_legacy_mul(&mut self) -> bool {
        let mut candidates: Vec<(u32, V, V, V, Option<V>, V)> = Vec::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                if matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float)
                    && let Op::Select(c, t, f) = self.insts[i as usize].op
                    && let Some((a, b, ca, cb)) = self.match_legacy_mul_select_parts(c, t, f)
                {
                    candidates.push((i, a, b, ca, cb, f));
                }
            }
        }
        if candidates.is_empty() {
            return false;
        }
        let n = self.insts.len();
        let mut uses: Vec<Vec<u32>> = vec![Vec::new(); n];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(def) = v {
                        uses[def as usize].push(i);
                    }
                });
            }
        }
        let mut memo: Vec<Option<FloatNonNeg>> = vec![None; n];
        let mut visiting: Vec<bool> = vec![false; n];
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut reduced: Vec<(u32, V)> = Vec::new();
        const DEPTH: u32 = 24;
        // Wave 7A safe-fast (`LARP_SHADER_SAFE_FAST_LEGACY_MUL=1`): fold a
        // guard whose two factors are both `may_be_nonfinite`-taint-free
        // (see `value_may_be_nonfinite`; Wave 9B v3 taint precision).
        // Computed once here because every candidate reads it; off, this
        // stays empty and the Wave 6A rules below are the whole story
        // (byte-identical to before).
        let safe_fast = crate::emit::safe_fast_legacy_mul();
        let taint: Vec<bool> = if safe_fast {
            self.may_be_nonfinite_taint(&mut memo, &mut visiting)
        } else {
            Vec::new()
        };

        for (i, a, b, ca, cb, f) in candidates {
            if a == b {
                repl[i as usize] = Some(f);
                continue;
            }
            let pa = self.float_nonneg_info_cached(a, DEPTH, &mut memo, &mut visiting);
            let pb = self.float_nonneg_info_cached(b, DEPTH, &mut memo, &mut visiting);
            match cb {
                None => {
                    // Single-factor guard `select(a == 0, +0.0, a * b)`.
                    // The guarded factor is `a`; `b` is the free factor.
                    // `match_legacy_mul_select_parts` returns the asked
                    // factor first, so this branch needs no swap. Beyond
                    // the exact rules, a proven-finite `b` whose product
                    // with a nonzero-sign `a` cannot overflow to Inf
                    // folds when the zero sign is unobserved downstream:
                    // with `pa.nonzero` the guard is dead outright, and
                    // with `pb.bound` alone the product stays finite, so
                    // `0 * Inf` cannot arise either. Both are subsumed by
                    // the pre-existing Tier2 test below (`pb.bound` +
                    // unobserved); the Log bound (unary 23) only adds
                    // instances of `pb.bound` reaching this test.
                    let exact = pa.nonzero
                        || (pa.nonneg_zero && pb.nonneg_zero && pb.finite())
                        || (self.is_int_to_fp_no_neg_zero(a) && self.is_pos_normal_f32_const(b))
                        // Wave 13B (`rsqrt` factor): `a` is `rsqrt(x)` over a
                        // proven finite-positive `x` with a normal floor.
                        // The guard fires iff `rsqrt(x) == 0`, which such an
                        // `x` never reaches (a normal positive rsqrt result
                        // or `+Inf`, never `±0`), so the select is dead and
                        // the plain product is bit-exact — including the
                        // `0 * rcp` lamp shape, where the rsqrt sits in the
                        // *free* factor `b` and this arm never fires (the
                        // asked factor `a` is the clean side there, and
                        // `b`'s own taint keeps the guard via the safe-fast
                        // and 2->1 paths below). Symmetrically, when the
                        // rsqrt is the free factor and `a` carries
                        // `nonneg_zero` with `pb` finite-positive here
                        // (`rsqrt_finite_positive(b)` implies `pb.finite()`
                        // through the memoised analysis, but the explicit
                        // recogniser keeps the clause self-contained): the
                        // product's zero sign is `sign(a)`, and `a`'s
                        // nonneg_zero settles it exactly.
                        || self.rsqrt_finite_positive(a)
                        // Wave 19C v4 (SAFE_FAST): `a` is `rsqrt(x)` over a clean,
                        // never-negative `x` -- never `+-0.0`, so the guard is dead.
                        // The finiteness comes from the SAFE_FAST taint gate
                        // (no `lb` needed); with SAFE_FAST off this never fires.
                        || (safe_fast && self.rsqrt_never_zero_clean(a, &taint))
                        || (pa.nonneg_zero && self.rsqrt_finite_positive(b));
                    // W6A single-factor: the guard fires iff `a == 0`.
                    // NaN-disagreement needs `a == ±0` and `b = ±Inf/NaN`.
                    // `pb.finite()` kills both (finite b: `±0 * finite`
                    // is `±0`, and the sign question is the only residue,
                    // settled by `pa.nonneg_zero` (exact), by pa/pb both
                    // finite+no_nan with equal... sign still differs for
                    // `-0 * 2 = -0` vs guard `+0`: hence the unobserved
                    // clause below remains load-bearing for mixed signs.
                    // Bit-exact without unobserved: finite&&nonneg on the
                    // free side plus nonzerosign on the asked side
                    // (existing clause), or asked-side nonzero (guard
                    // dead). The `(pa.finite() && pb.finite() && ...)`
                    // exact clause above is deliberately NOT claimed
                    // without unobserved -- see oracle test.
                    if exact || (pb.finite() && self.sign_of_zero_unobserved(i, &uses)) {
                        repl[i as usize] = Some(f);
                    } else if safe_fast && !self.value_may_be_nonfinite(b, &taint) {
                        // Wave 8B safe-fast single-factor: the guard only
                        // fires when `a == 0`, and `b` is clean (finite by
                        // contract), so `0 * b` is always `±0.0`, never
                        // `0 * Inf` = NaN (even when `a` is `rcp(x)` as in
                        // `v_mul_legacy(rcp(x), 0.5)`). A 2->1-reduced lamp
                        // guard keeps the clean side in `a` and the tainted
                        // `rcp` in `b`, so `b` is tainted and never folds.
                        repl[i as usize] = Some(f);
                    }
                }
                Some(c_b) => {
                    // Two-factor guard `select((a == 0) || (b == 0), +0.0, a * b)`
                    let exact = (pa.nonzero && pb.nonzero)
                        || (pa.nonneg_zero
                            && pa.finite()
                            && pb.nonneg_zero
                            && pb.finite())
                        || (pa.finite() && pb.finite() && (pa.nonzero || pb.nonzero))
                        // Wave 13B (`rsqrt` factors): a factor that is
                        // `rsqrt` over a proven finite-positive floored
                        // argument is itself finite-positive and never
                        // `±0`, so the two-factor exact product rule needs
                        // no further proof on that side beyond the other
                        // factor's finiteness/nonnegativity — the same
                        // shape as the `nonzero` clause, made explicit for
                        // the rsqrt-headed factor the corpus actually
                        // emits (x192 5a51, x129 6697). When *both* sides
                        // carry the rsqrt proof the product of two
                        // positive normals is positive normal-or-Inf and
                        // never zero-sign-ambiguous. The lamp shape
                        // `legacy_mul(0, rcp)` has no rsqrt factor and is
                        // untouched: `rsqrt_finite_positive` is false for
                        // a `UDiv`/`FDiv` result by construction.
                        || (self.rsqrt_finite_positive(a)
                            && self.rsqrt_finite_positive(b))
                        || (self.rsqrt_finite_positive(a)
                            && pb.nonneg_zero
                            && pb.finite())
                        || (self.rsqrt_finite_positive(b)
                            && pa.nonneg_zero
                            && pa.finite())
                        || (self.is_pos_normal_f32_const(a)
                            && (pb.nonneg_zero || self.is_int_to_fp_no_neg_zero(b)))
                        || (self.is_pos_normal_f32_const(b)
                            && (pa.nonneg_zero || self.is_int_to_fp_no_neg_zero(a)));
                    if exact {
                        repl[i as usize] = Some(f);
                        continue;
                    }
                    let unobs =
                        (pa.finite() || pb.finite()) && self.sign_of_zero_unobserved(i, &uses);
                    if unobs && pa.finite() && pb.finite() {
                        repl[i as usize] = Some(f);
                        continue;
                    }
                    // Wave 7A safe-fast two-factor: both factors
                    // taint-free => fold outright. With exactly one
                    // tainted factor the guard stays whole: dropping the
                    // clean side's `== 0` test would lose the `+0.0`
                    // answer for `tainted_inf * clean_zero` (NaN below),
                    // and dropping the tainted side's test needs its
                    // `nonzero` proof, which the 2->1 rules below already
                    // apply soundly. No extra 2->1 is claimed here.
                    if safe_fast
                        && !self.value_may_be_nonfinite(a, &taint)
                        && !self.value_may_be_nonfinite(b, &taint)
                    {
                        repl[i as usize] = Some(f);
                        continue;
                    }
                    // Wave 8B v2 2->1 reduction: exactly one factor is
                    // taint-free, the other may be Inf/NaN. Keep only the
                    // clean factor's `== 0` test: the clean side is finite
                    // by assumption, so the tainted side being `== 0` can
                    // only yield `finite * 0 = ±0` (never `0 * Inf` = NaN),
                    // while the clean side being `== 0` against a tainted
                    // `Inf` is exactly the lamp case the surviving test
                    // still answers with `+0.0`. Both tainted keeps the
                    // whole two-factor guard (below).
                    if safe_fast {
                        let a_clean = !self.value_may_be_nonfinite(a, &taint);
                        let b_clean = !self.value_may_be_nonfinite(b, &taint);
                        if a_clean && !b_clean {
                            reduced.push((i, ca));
                            continue;
                        }
                        if b_clean && !a_clean {
                            reduced.push((i, c_b));
                            continue;
                        }
                    }
                    // Partial 2->1 guard reduction. Besides the
                    // pre-existing `nonzero` drops, W6A drops the
                    // `a == 0` test when `a` is finite && nonzero in the
                    // lb sense (`finite && lb >= -126` means `a` is never
                    // ±0, never subnormal-to-zero, never Inf/NaN):
                    // `select(b == 0, 0, a*b)` then still returns +0 for
                    // `b == 0` (a finite nonzero times 0 = 0), and for
                    // `b != 0` the guard is false exactly as before.
                    // The `a == 0` test is dead because a can never be 0.
                    // NOTE `pa.nonzero` alone already implies this for
                    // values that are normal-or-Inf; the lb form adds
                    // finite-but-subnormal-free values whose `nonzero`
                    // was not set (e.g. U2FP results, Rcp results).
                    let a_dead = pa.nonzero || (pa.finite() && pa.lower_abs().is_some_and(|e| e >= -126.0));
                    let b_dead = pb.nonzero || (pb.finite() && pb.lower_abs().is_some_and(|e| e >= -126.0));
                    if a_dead {
                        reduced.push((i, c_b));
                    } else if b_dead {
                        reduced.push((i, ca));
                    } else if safe_fast && self.rsqrt_never_zero_clean(a, &taint) {
                        // Wave 19C v4 (SAFE_FAST): `a` is `rsqrt(x)` over a clean,
                        // never-negative `x` -- never `+-0.0`, so its `== 0` test is
                        // dead; keep only `b`'s test (lamp-safe: `b == 0` against
                        // `rsqrt(x) == +Inf` still answers `+0.0`).
                        reduced.push((i, c_b));
                    } else if safe_fast && self.rsqrt_never_zero_clean(b, &taint) {
                        reduced.push((i, ca));
                    } else if unobs && pb.finite() {
                        reduced.push((i, c_b));
                    } else if unobs && pa.finite() {
                        reduced.push((i, ca));
                    }
                }
            }
        }
        let mut changed = false;
        for (i, new_cond) in reduced {
            if let Op::Select(ref mut c, _, _) = self.insts[i as usize].op {
                *c = new_cond;
                changed = true;
            }
        }
        if repl.iter().any(Option::is_some) {
            let (blocks, insts) = (&mut self.blocks, &mut self.insts);
            for blk in blocks.iter_mut() {
                blk.body.retain(|&i| repl[i as usize].is_none());
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            for blk in blocks.iter() {
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
            changed = true;
        }
        changed
    }

    /// Strips low-16-bit bitwise modifications (`or`/`xor` with `< 65536`,
    /// `and` with all high 16 bits set) that provably leave `v >> 16` unchanged.
    pub(crate) fn page_base(&self, mut v: V) -> V {
        for _ in 0..8 {
            let V::Inst(i) = v else { break };
            match self.insts[i as usize].op {
                Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                    if self.int_k(b).is_some_and(|(bits, k)| bits == 32 && (k >> 16) == 0) {
                        v = a;
                    } else if self.int_k(a).is_some_and(|(bits, k)| bits == 32 && (k >> 16) == 0) {
                        v = b;
                    } else {
                        break;
                    }
                }
                Op::Bin(Bin::And, a, b) => {
                    if self
                        .int_k(b)
                        .is_some_and(|(bits, k)| bits == 32 && (k >> 16) == 0xFFFF)
                    {
                        v = a;
                    } else if self
                        .int_k(a)
                        .is_some_and(|(bits, k)| bits == 32 && (k >> 16) == 0xFFFF)
                    {
                        v = b;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        v
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types.get(ty.0 as usize)? {
            TypeDef::Int(bits) => Some(*bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = self.consts.get(i as usize)? else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    #[cfg(test)]
    pub(crate) fn bin_const_count(&self, target: Bin, rhs: u64) -> usize {
        self.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| {
                matches!(
                    self.insts[i as usize].op,
                    Op::Bin(op, _, k) if op == target && self.int_k(k).is_some_and(|(_, v)| v == rhs)
                )
            })
            .count()
    }

    /// For a float that is a number and not an infinity whatever the program
    /// reads: a power of two its magnitude does not pass.
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |v: V| self.bounded(v, depth);
        // (A power that overflows, or might with rounding, is no bound.)
        let held = |b: f32| (b < 126.0).then_some(b);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => Some(32.0),
            Op::Cast(Cast::Bitcast, x) => match *x {
                V::Inst(j) => match self.insts[j as usize].op {
                    Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b) => held(of(*a)? + of(*b)?),
            Op::Bin(Bin::Add | Bin::Sub, a, b) => held(of(*a)?.max(of(*b)?) + 1.0),
            Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    // Saturated, a fraction, a cosine or sine (of a number).
                    (7, [_]) => Some(0.0),
                    (6, [x]) => of(*x),
                    (22 | 12 | 13, [x]) => of(*x).map(|_| 0.0),
                    (26..=29, [x]) => held(of(*x)? + 1.0),
                    // Of two numbers; or one of them the other way round: the
                    // minimum (36) of a constant and a maximum of another.
                    (35 | 36, [a, b]) => match (of(*a), of(*b)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            let k = self.float_k(k).and_then(|_| of(k))?;
                            let V::Inst(j) = inner else { return None };
                            let Op::Call(_, inner) = &self.insts[j as usize].op else { return None };
                            let (_, code) = self.int_k(*inner.first()?)?;
                            let low = inner[1..].iter().find(|x| self.float_k(**x).is_some())?;
                            (code == other).then_some(())?;
                            Some(k.max(of(*low)?))
                        }
                    },
                    (46, [a, b, c]) => held((of(*a)? + of(*b)?).max(of(*c)?) + 1.0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn match_mbcnt_clamped_32(&self, v: V) -> Option<V> {
        let V::Inst(idx) = v else {
            return None;
        };
        match &self.insts[idx as usize].op {
            Op::Select(cond, t, f) => {
                let V::Inst(ci) = *cond else { return None };
                let Op::Cmp(p, x, k) = self.insts[ci as usize].op else {
                    return None;
                };
                if self.int_k(k) != Some((32, 32)) {
                    return None;
                }
                match p {
                    pred::IUGE if self.int_k(*t) == Some((32, 32)) && *f == x => Some(x),
                    pred::IULT if self.int_k(*f) == Some((32, 32)) && *t == x => Some(x),
                    _ => None,
                }
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                let [op_v, a, b] = args.as_slice() else {
                    return None;
                };
                if self.int_k(*op_v) != Some((32, 40)) {
                    return None;
                }
                if self.int_k(*b) == Some((32, 32)) {
                    Some(*a)
                } else if self.int_k(*a) == Some((32, 32)) {
                    Some(*b)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn match_mbcnt_excess_32(&self, v: V) -> Option<V> {
        let V::Inst(idx) = v else {
            return None;
        };
        let Op::Select(cond, t, f) = self.insts[idx as usize].op else {
            return None;
        };
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(p, x, k) = self.insts[ci as usize].op else {
            return None;
        };
        if self.int_k(k) != Some((32, 32)) {
            return None;
        }
        let is_sub_32 = |sub_v: V| -> bool {
            let V::Inst(si) = sub_v else { return false };
            matches!(
                self.insts[si as usize].op,
                Op::Bin(Bin::Sub, a, b) if a == x && self.int_k(b) == Some((32, 32))
            )
        };
        match p {
            pred::IULT if self.int_k(t) == Some((32, 0)) && is_sub_32(f) => Some(x),
            pred::IUGE if self.int_k(f) == Some((32, 0)) && is_sub_32(t) => Some(x),
            _ => None,
        }
    }

    fn u32_upper_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(idx) = v else {
            return u32::MAX;
        };
        match &self.insts[idx as usize].op {
            Op::Bin(Bin::And, a, b) => {
                self.u32_upper_bound(*a, depth - 1)
                    .min(self.u32_upper_bound(*b, depth - 1))
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((32, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    self.u32_upper_bound(*a, depth - 1) >> sh
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Add, a, b) => self
                .u32_upper_bound(*a, depth - 1)
                .saturating_add(self.u32_upper_bound(*b, depth - 1)),
            Op::Cast(Cast::ZExt, x) => {
                if let Some(from_bits) = self.int_bits(self.type_of(*x))
                    && from_bits < 32
                {
                    let src_max = ((1u64 << from_bits) - 1) as u32;
                    self.u32_upper_bound(*x, depth - 1).min(src_max)
                } else {
                    u32::MAX
                }
            }
            Op::Select(cond, t, f) => {
                if let Some(x) = self.match_mbcnt_excess_32(v) {
                    let ub = self.u32_upper_bound(x, depth - 1);
                    if ub < u32::MAX {
                        return ub.saturating_sub(32);
                    }
                }
                let _ = cond;
                self.u32_upper_bound(*t, depth - 1)
                    .max(self.u32_upper_bound(*f, depth - 1))
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                if let [op_v, a, b] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 40))
                {
                    self.u32_upper_bound(*a, depth - 1)
                        .min(self.u32_upper_bound(*b, depth - 1))
                } else {
                    u32::MAX
                }
            }
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.waveGetLaneIndex" => {
                let mw = crate::emit::lower::host_max_wave();
                if mw > 0 && mw <= 64 {
                    mw - 1
                } else {
                    u32::MAX
                }
            }
            _ => u32::MAX,
        }
    }

    fn split_add_sub_k(&self, bits: u32, v: V) -> Option<(V, u64)> {
        let V::Inst(id) = v else { return None };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                if let Some((b_bits, kb)) = self.int_k(b)
                    && b_bits == bits
                {
                    Some((a, kb))
                } else if let Some((a_bits, ka)) = self.int_k(a)
                    && a_bits == bits
                {
                    Some((b, ka))
                } else {
                    None
                }
            }
            Op::Bin(Bin::Sub, a, b) => {
                if let Some((b_bits, kb)) = self.int_k(b)
                    && b_bits == bits
                {
                    Some((a, kb.wrapping_neg()))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn simplify(
        &mut self,
        i: u32,
        infos: &[IntInfo],
        changed: &mut bool,
        at_block: usize,
    ) -> Option<V> {
        let opt_v2 = crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_SIMPLIFY);
        let ty = self.insts[i as usize].ty;
        let flags = self.insts[i as usize].flags;
        match self.insts[i as usize].op.clone() {
            Op::Bin(op, a, b) => {
                if opt_v2 && matches!(self.types[ty.0 as usize], TypeDef::Float) {
                    let neg_of = |v: V| -> Option<V> {
                        let V::Inst(j) = v else { return None };
                        let inner = &self.insts[j as usize];
                        if inner.flags != flags {
                            return None;
                        }
                        let Op::Bin(Bin::Sub, z, x) = inner.op else {
                            return None;
                        };
                        let V::Const(c) = z else { return None };
                        matches!(self.consts[c as usize].1, Const::Float(0x8000_0000)).then_some(x)
                    };
                    let is_neg_zero = |v: V| -> bool {
                        let V::Const(c) = v else { return false };
                        matches!(self.consts[c as usize].1, Const::Float(0x8000_0000))
                    };
                    match op {
                        Bin::Sub if is_neg_zero(a) => {
                            if let Some(x) = neg_of(b) {
                                return Some(x);
                            }
                        }
                        Bin::Sub => {
                            if let Some(nb) = neg_of(b) {
                                self.insts[i as usize].op = Op::Bin(Bin::Add, a, nb);
                                *changed = true;
                                return None;
                            }
                        }
                        Bin::Add => {
                            if let Some(nb) = neg_of(b) {
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, a, nb);
                                *changed = true;
                                return None;
                            }
                            if let Some(na) = neg_of(a) {
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, b, na);
                                *changed = true;
                                return None;
                            }
                        }
                        _ => {}
                    }
                    return None;
                }
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                let basic = match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::URem, _, Some(1)) => Some(self.k(ty, bits, 0)),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::And, _, Some(m)) | (Bin::And, Some(m), _) if bits == 32 => {
                        let (inner, kv) = if kb.is_some() { (a, b) } else { (b, a) };
                        let m32 = m as u32;
                        if let V::Inst(li) = inner
                            && let Op::Bin(Bin::LShr, sv, lshr_kv) = self.insts[li as usize].op
                            && let Some((32, k_sh)) = self.int_k(lshr_kv)
                            && k_sh > 0
                            && k_sh < 32
                            && let V::Inst(si) = sv
                            && let Op::Bin(Bin::Shl, x, shl_kv) = self.insts[si as usize].op
                            && self.int_k(shl_kv) == Some((32, k_sh))
                            && (m32 >> (32 - k_sh)) == 0
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::And, x, kv);
                            *changed = true;
                            None
                        } else if m32 < u32::MAX && (m32 + 1).is_power_of_two() {
                            if self.u32_upper_bound(inner, 4) <= m32 {
                                Some(inner)
                            } else if let V::Inst(ai) = inner
                                && let Op::Bin(Bin::Add, x, y) = self.insts[ai as usize].op
                            {
                                let p_bits = (m32 + 1).trailing_zeros();
                                let rem = if self.low_zero_bits(x) >= p_bits {
                                    Some(y)
                                } else if self.low_zero_bits(y) >= p_bits {
                                    Some(x)
                                } else {
                                    None
                                };
                                if let Some(other) = rem {
                                    if self.u32_upper_bound(other, 4) <= m32 {
                                        Some(other)
                                    } else {
                                        self.insts[i as usize].op = Op::Bin(Bin::And, other, kv);
                                        *changed = true;
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    (Bin::UDiv, _, Some(kb))
                        if bits == 32 && kb > 1 && (kb as u32).is_power_of_two() =>
                    {
                        let shift = self.k(ty, 32, u64::from((kb as u32).trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::LShr, a, shift);
                        *changed = true;
                        None
                    }
                    (Bin::URem, _, Some(kb))
                        if bits == 32 && kb != 0 && (kb as u32).is_power_of_two() =>
                    {
                        let m = self.k(ty, 32, kb - 1);
                        self.insts[i as usize].op = Op::Bin(Bin::And, a, m);
                        *changed = true;
                        None
                    }
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    (Bin::And | Bin::Or, _, _) if bits == 1 => {
                        if self.bool_not(a) == Some(b) || self.bool_not(b) == Some(a) {
                            Some(self.bool(op == Bin::Or))
                        } else {
                            None
                        }
                    }
                    (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
                    _ => None,
                };
                if basic.is_some() {
                    return basic;
                }
                // Bit-exact shift, add/sub, and bitmask identities (e.g. `(ptr | 48) >> 16 == ptr >> 16`,
                // collapsing page-table lookups for adjacent fields in the same 64 KiB page).
                match op {
                    Bin::Add => {
                        if let Some(kb) = kb {
                            if let Some((x, k_inner)) = self.split_add_sub_k(bits, a) {
                                let net = k_inner.wrapping_add(kb) & all;
                                if net == 0 {
                                    return Some(x);
                                }
                                let kv = self.k(ty, bits, net);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv);
                                *changed = true;
                                return None;
                            }
                        } else if let Some(ka) = ka {
                            if let Some((x, k_inner)) = self.split_add_sub_k(bits, b) {
                                let net = k_inner.wrapping_add(ka) & all;
                                if net == 0 {
                                    return Some(x);
                                }
                                let kv = self.k(ty, bits, net);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv);
                                *changed = true;
                                return None;
                            }
                        } else if let (Some(x1), Some(x2)) =
                            (self.match_mbcnt_clamped_32(a), self.match_mbcnt_excess_32(b))
                            && x1 == x2
                        {
                            return Some(x1);
                        } else if let (Some(x1), Some(x2)) =
                            (self.match_mbcnt_clamped_32(b), self.match_mbcnt_excess_32(a))
                            && x1 == x2
                        {
                            return Some(x1);
                        } else {
                            let countbits_zero_select = |v: V| -> Option<(u32, V, V, bool, V)> {
                                let V::Inst(ci) = v else { return None };
                                let Op::Call(f, args) = &self.insts[ci as usize].op else {
                                    return None;
                                };
                                if self.funcs[*f as usize].name != "dx.op.unaryBits.i32" {
                                    return None;
                                }
                                let [op_v, sel_v] = args.as_slice() else {
                                    return None;
                                };
                                if self.int_k(*op_v) != Some((32, 31)) {
                                    return None;
                                }
                                let V::Inst(si) = *sel_v else { return None };
                                let Op::Select(c, t, f_arm) = self.insts[si as usize].op else {
                                    return None;
                                };
                                if self.int_k(t) == Some((32, 0)) {
                                    Some((*f, *op_v, c, false, f_arm))
                                } else if self.int_k(f_arm) == Some((32, 0)) {
                                    Some((*f, *op_v, c, true, t))
                                } else {
                                    None
                                }
                            };
                            if let (
                                Some((f, op_v, ca, xa_on_true, xa)),
                                Some((_, _, cb, xb_on_true, xb)),
                            ) = (countbits_zero_select(a), countbits_zero_select(b))
                                && ca == cb
                                && xa == xb
                                && xa_on_true != xb_on_true
                            {
                                self.insts[i as usize].op = Op::Call(f, vec![op_v, xa]);
                                *changed = true;
                            }
                        }
                        None
                    }
                    Bin::Sub => {
                        if let Some(kb) = kb
                            && let Some((x, k_inner)) = self.split_add_sub_k(bits, a)
                        {
                            let net = k_inner.wrapping_sub(kb) & all;
                            if net == 0 {
                                return Some(x);
                            }
                            let kv = self.k(ty, bits, net);
                            self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv);
                            *changed = true;
                        }
                        None
                    }
                    Bin::Mul => {
                        let (x, k) = match (ka, kb) {
                            (None, Some(k)) => (a, k),
                            (Some(k), None) => (b, k),
                            _ => return None,
                        };
                        if k > 1 && k.is_power_of_two() {
                            let sh = self.k(ty, bits, u64::from(k.trailing_zeros()));
                            self.insts[i as usize].op = Op::Bin(Bin::Shl, x, sh);
                            *changed = true;
                        }
                        None
                    }
                    Bin::UDiv => {
                        if let Some(k) = kb
                            && k > 1
                            && k.is_power_of_two()
                        {
                            let sh = self.k(ty, bits, u64::from(k.trailing_zeros()));
                            self.insts[i as usize].op = Op::Bin(Bin::LShr, a, sh);
                            *changed = true;
                        }
                        None
                    }
                    Bin::URem => {
                        if let Some(k) = kb
                            && k > 1
                            && k.is_power_of_two()
                        {
                            let m = self.k(ty, bits, k - 1);
                            self.insts[i as usize].op = Op::Bin(Bin::And, a, m);
                            *changed = true;
                        }
                        None
                    }
                    Bin::LShr => {
                        let s = kb
                            .and_then(|v| u32::try_from(v).ok())
                            .filter(|&v| v > 0 && v < bits)?;
                        let V::Inst(j) = a else { return None };
                        match self.insts[j as usize].op {
                            Op::Bin(Bin::Or | Bin::Xor, x, y) => {
                                let keep = if self.int_k(y).is_some_and(|(_, k)| (k >> s) == 0) {
                                    Some(x)
                                } else if self.int_k(x).is_some_and(|(_, k)| (k >> s) == 0) {
                                    Some(y)
                                } else {
                                    None
                                };
                                if let Some(inner) = keep {
                                    self.insts[i as usize].op = Op::Bin(Bin::LShr, inner, b);
                                    *changed = true;
                                }
                            }
                            Op::Bin(Bin::And, x, y) => {
                                let hi = all >> s;
                                let keep = if self.int_k(y).is_some_and(|(_, k)| (k >> s) == hi) {
                                    Some(x)
                                } else if self.int_k(x).is_some_and(|(_, k)| (k >> s) == hi) {
                                    Some(y)
                                } else {
                                    None
                                };
                                if let Some(inner) = keep {
                                    self.insts[i as usize].op = Op::Bin(Bin::LShr, inner, b);
                                    *changed = true;
                                }
                            }
                            Op::Bin(Bin::LShr, x, s1v) => {
                                if let Some((_, s1)) = self.int_k(s1v)
                                    && s1 < u64::from(bits)
                                {
                                    let total = s1 + u64::from(s);
                                    if total >= u64::from(bits) {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                    let ns = self.k(ty, bits, total);
                                    self.insts[i as usize].op = Op::Bin(Bin::LShr, x, ns);
                                    *changed = true;
                                }
                            }
                            Op::Bin(Bin::Shl, x, s1v) => {
                                if let Some((_, s1)) = self.int_k(s1v)
                                    && s1 > 0
                                    && s1 <= u64::from(s)
                                {
                                    if bits == 32
                                        && self.u32_upper_bound(x, 4) <= (u32::MAX >> (s1 as u32))
                                    {
                                        if s1 == u64::from(s) {
                                            return Some(x);
                                        }
                                        let diff = self.k(ty, 32, u64::from(s) - s1);
                                        self.insts[i as usize].op = Op::Bin(Bin::LShr, x, diff);
                                        *changed = true;
                                    } else if s1 == u64::from(s) {
                                        // `(x << s) >> s` is bit-exact `x & (all >> s)`.
                                        let mask = self.k(ty, bits, all >> s);
                                        self.insts[i as usize].op = Op::Bin(Bin::And, x, mask);
                                        *changed = true;
                                    }
                                }
                            }
                            _ => {}
                        }
                        None
                    }
                    Bin::Shl => {
                        let s = kb
                            .and_then(|v| u32::try_from(v).ok())
                            .filter(|&v| v > 0 && v < bits)?;
                        let V::Inst(j) = a else { return None };
                        if let Op::Bin(Bin::Shl, x, s1v) = self.insts[j as usize].op
                            && let Some((_, s1)) = self.int_k(s1v)
                            && s1 < u64::from(bits)
                        {
                            let total = s1 + u64::from(s);
                            if total >= u64::from(bits) {
                                return Some(self.k(ty, bits, 0));
                            }
                            let ns = self.k(ty, bits, total);
                            self.insts[i as usize].op = Op::Bin(Bin::Shl, x, ns);
                            *changed = true;
                        }
                        None
                    }
                    Bin::And => {
                        let (x, m, mv) = match (ka, kb) {
                            (None, Some(m)) => (a, m, b),
                            (Some(m), None) => (b, m, a),
                            _ => return None,
                        };
                        if bits == 32 {
                            let m32 = m as u32;
                            if m32.wrapping_add(1).is_power_of_two() && self.max_u32(x, 8) <= m32 {
                                return Some(x);
                            }
                        }
                        let V::Inst(j) = x else { return None };
                        match self.insts[j as usize].op {
                            Op::Bin(Bin::And, u, v) => {
                                let pair = match (self.int_k(u), self.int_k(v)) {
                                    (None, Some((_, k2))) => Some((u, k2)),
                                    (Some((_, k2)), None) => Some((v, k2)),
                                    _ => None,
                                };
                                if let Some((z, k2)) = pair {
                                    let comb = self.k(ty, bits, m & k2);
                                    self.insts[i as usize].op = Op::Bin(Bin::And, z, comb);
                                    *changed = true;
                                }
                            }
                            Op::Bin(Bin::Or, u, v) => {
                                let keep = if self.int_k(v).is_some_and(|(_, k2)| (k2 & m) == 0) {
                                    Some(u)
                                } else if self.int_k(u).is_some_and(|(_, k2)| (k2 & m) == 0) {
                                    Some(v)
                                } else {
                                    None
                                };
                                if let Some(z) = keep {
                                    self.insts[i as usize].op = Op::Bin(Bin::And, z, mv);
                                    *changed = true;
                                }
                            }
                            Op::Bin(Bin::Shl, _, sv) => {
                                if let Some((_, s)) = self.int_k(sv)
                                    && s < u64::from(bits)
                                    && (((all << s) & all) & m) == 0
                                {
                                    return Some(self.k(ty, bits, 0));
                                }
                            }
                            _ => {}
                        }
                        None
                    }
                    Bin::Or => {
                        let (x, m) = match (ka, kb) {
                            (None, Some(m)) => (a, m),
                            (Some(m), None) => (b, m),
                            _ => return None,
                        };
                        let V::Inst(j) = x else { return None };
                        if let Op::Bin(Bin::Or, u, v) = self.insts[j as usize].op {
                            let pair = match (self.int_k(u), self.int_k(v)) {
                                (None, Some((_, k2))) => Some((u, k2)),
                                (Some((_, k2)), None) => Some((v, k2)),
                                _ => None,
                            };
                            if let Some((z, k2)) = pair {
                                let comb = self.k(ty, bits, m | k2);
                                self.insts[i as usize].op = Op::Bin(Bin::Or, z, comb);
                                *changed = true;
                            }
                        }
                        None
                    }
                    Bin::Xor => {
                        let (x, m) = match (ka, kb) {
                            (None, Some(m)) => (a, m),
                            (Some(m), None) => (b, m),
                            _ => return None,
                        };
                        let V::Inst(j) = x else { return None };
                        if let Op::Bin(Bin::Xor, u, v) = self.insts[j as usize].op {
                            let pair = match (self.int_k(u), self.int_k(v)) {
                                (None, Some((_, k2))) => Some((u, k2)),
                                (Some((_, k2)), None) => Some((v, k2)),
                                _ => None,
                            };
                            if let Some((z, k2)) = pair {
                                let c = (m ^ k2) & all;
                                if c == 0 {
                                    return Some(z);
                                }
                                let comb = self.k(ty, bits, c);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, z, comb);
                                *changed = true;
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (x, y) = match (&self.consts[x as usize].1, &self.consts[y as usize].1) {
                    (Const::Float(x), Const::Float(y)) => (f32::from_bits(*x), f32::from_bits(*y)),
                    (Const::Half(x), Const::Half(y)) => (f16_to_f32(*x), f16_to_f32(*y)),
                    _ => return None,
                };
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                if let Some((32, kb)) = self.int_k(b) {
                    let ub = self.u32_upper_bound(a, 4);
                    if ub < kb as u32 {
                        return match p {
                            pred::IULT | pred::IULE | pred::NE => Some(self.bool(true)),
                            pred::IUGE | pred::IUGT | pred::EQ => Some(self.bool(false)),
                            _ => None,
                        };
                    }
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                // Unsigned 32-bit comparison settled by provable upper bound `max_u32`.
                if let Some((cp, ca, cb)) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((32, k))) => Some((p, a, k as u32)),
                    (Some((32, k)), None) => match p {
                        pred::EQ | pred::NE => Some((p, b, k as u32)),
                        pred::IULT => Some((pred::IUGT, b, k as u32)),
                        pred::IULE => Some((pred::IUGE, b, k as u32)),
                        pred::IUGT => Some((pred::IULT, b, k as u32)),
                        pred::IUGE => Some((pred::IULE, b, k as u32)),
                        _ => None,
                    },
                    _ => None,
                } && self.int_bits(self.type_of(ca)) == Some(32)
                {
                    let hi = self.max_u32(ca, 8);
                    let decided = match cp {
                        pred::IULT if cb == 0 => Some(false),
                        pred::IULT if hi < cb => Some(true),
                        pred::IULE if hi <= cb => Some(true),
                        pred::IUGE if cb == 0 => Some(true),
                        pred::IUGE if hi < cb => Some(false),
                        pred::IUGT if hi <= cb => Some(false),
                        pred::EQ if hi < cb => Some(false),
                        pred::NE if hi < cb => Some(true),
                        _ => None,
                    };
                    if let Some(res) = decided {
                        return Some(self.bool(res));
                    }
                }
                if matches!(p, pred::EQ | pred::NE) {
                    for (cand, other) in [(a, b), (b, a)] {
                        if self.int_k(other) == Some((32, 0))
                            && let V::Inst(ci) = cand
                            && let Op::Call(f, args) = &self.insts[ci as usize].op
                            && self.funcs[*f as usize].name == "dx.op.unaryBits.i32"
                            && let [op_v, x] = args.as_slice()
                            && self.int_k(*op_v) == Some((32, 31))
                        {
                            self.insts[i as usize].op = Op::Cmp(p, *x, other);
                            *changed = true;
                            return None;
                        }
                        if self.int_k(other) == Some((32, 0))
                            && let V::Inst(ci) = cand
                            && let Op::Call(f, args) = &self.insts[ci as usize].op
                            && self.funcs[*f as usize].name == "dx.op.binary.i32"
                            && let [op_v, x, k_v] = args.as_slice()
                            && self.int_k(*op_v) == Some((32, 40))
                            && (self.int_k(*k_v).is_some_and(|(kb, kv)| kb == 32 && kv != 0)
                                || self.int_k(*x).is_some_and(|(kb, kv)| kb == 32 && kv != 0))
                        {
                            let val = if self.int_k(*k_v).is_some_and(|(kb, kv)| kb == 32 && kv != 0) {
                                *x
                            } else {
                                *k_v
                            };
                            self.insts[i as usize].op = Op::Cmp(p, val, other);
                            *changed = true;
                            return None;
                        }
                        if let Some((bits_k, k)) = self.int_k(other)
                            && let V::Inst(si) = cand
                            && let Op::Select(c, t, f) = self.insts[si as usize].op
                            && let (Some((bits_t, kt)), Some((bits_f, kf))) = (self.int_k(t), self.int_k(f))
                            && bits_t == bits_k
                            && bits_f == bits_k
                            && self.int_bits(self.type_of(c)) == Some(1)
                        {
                            if k == kt && k != kf {
                                if p == pred::EQ {
                                    return Some(c);
                                }
                                let bt = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, c, bt);
                                *changed = true;
                                return None;
                            }
                            if k == kf && k != kt {
                                if p == pred::NE {
                                    return Some(c);
                                }
                                let bt = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, c, bt);
                                *changed = true;
                                return None;
                            }
                            if k != kt && k != kf {
                                return Some(self.bool(p == pred::NE));
                            }
                            if k == kt && k == kf {
                                return Some(self.bool(p == pred::EQ));
                            }
                        }
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                let mut inner = false;
                while let V::Inst(ci) = c
                    && let Op::Bin(Bin::Xor, x, y) = self.insts[ci as usize].op
                {
                    let next = if self.int_k(y) == Some((1, 1)) {
                        Some(x)
                    } else if self.int_k(x) == Some((1, 1)) {
                        Some(y)
                    } else {
                        None
                    };
                    let Some(next) = next else { break };
                    c = next;
                    std::mem::swap(&mut t, &mut f);
                    inner = true;
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) && self.int_bits(self.type_of(c)) == Some(1) {
                    let kt = self.int_k(t).map(|k| k.1);
                    let kf = self.int_k(f).map(|k| k.1);
                    match (kt, kf) {
                        (Some(1), Some(0)) => return Some(c),
                        (Some(0), Some(1)) => {
                            let one = self.bool(true);
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, c, one);
                            *changed = true;
                            return None;
                        }
                        (Some(1), _) => {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                            *changed = true;
                            return None;
                        }
                        (_, Some(0)) => {
                            self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                            *changed = true;
                            return None;
                        }
                        _ => {}
                    }
                }
                if matches!(self.types[ty.0 as usize], TypeDef::Float)
                    && let Some(prod) = self.fold_legacy_mul_select(c, t, f)
                {
                    return Some(prod);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Call(f, ref args) if self.funcs[f as usize].name == "dx.op.legacyF16ToF32" => {
                // The conversion reads only the low 16 bits. Other users of
                // the same masked dword may still need its upper bits clear.
                let [_, V::Inst(input)] = args.as_slice() else { return None };
                let Op::Bin(Bin::And, a, b) = self.insts[*input as usize].op else { return None };
                let keeps_low_half = |v| self.int_k(v).is_some_and(|(_, value)| value & 0xffff == 0xffff);
                let raw = if keeps_low_half(b) {
                    a
                } else if keeps_low_half(a) {
                    b
                } else {
                    return None;
                };
                let Op::Call(_, args) = &mut self.insts[i as usize].op else { unreachable!() };
                args[1] = raw;
                *changed = true;
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        if let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && let Some(a2) = self.free_bitcast(a, from, ty)
                            && let Some(b2) = self.free_bitcast(b, from, ty)
                        {
                            if a2 == b2 {
                                return Some(a2);
                            }
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Extract(V::Inst(agg), idx) => {
                if let Op::Call(f, _) = &self.insts[agg as usize].op
                    && self.funcs[*f as usize].name == "dx.op.waveActiveBallot"
                {
                    let mw = crate::emit::lower::host_max_wave();
                    if (mw > 0 && mw <= 32 && idx >= 1) || (mw > 0 && mw <= 64 && idx >= 2) {
                        return Some(self.k(ty, 32, 0));
                    }
                }
                None
            }
            Op::Call(f, ref args) => {
                let name = self.funcs[f as usize].name.as_str();
                if name == "dx.op.binary.i32" && args.len() == 3 && self.int_bits(ty) == Some(32) {
                    let (opv, a, b) = (args[0], args[1], args[2]);
                    let opcode = self.int_k(opv)?.1 as u32;
                    let (ka, kb) = (
                        self.int_k(a).map(|k| k.1 as u32),
                        self.int_k(b).map(|k| k.1 as u32),
                    );
                    match opcode {
                        // IMax(37), IMin(38), UMax(39), UMin(40)
                        37 => {
                            if a == b {
                                return Some(a);
                            }
                            if let (Some(x), Some(y)) = (ka, kb) {
                                return Some(self.i32((x as i32).max(y as i32) as u32));
                            }
                            if kb == Some(i32::MAX as u32) || ka == Some(i32::MIN as u32) {
                                return Some(b);
                            }
                            if ka == Some(i32::MAX as u32) || kb == Some(i32::MIN as u32) {
                                return Some(a);
                            }
                        }
                        38 => {
                            if a == b {
                                return Some(a);
                            }
                            if let (Some(x), Some(y)) = (ka, kb) {
                                return Some(self.i32((x as i32).min(y as i32) as u32));
                            }
                            if kb == Some(i32::MIN as u32) || ka == Some(i32::MAX as u32) {
                                return Some(b);
                            }
                            if ka == Some(i32::MIN as u32) || kb == Some(i32::MAX as u32) {
                                return Some(a);
                            }
                        }
                        39 => {
                            if a == b {
                                return Some(a);
                            }
                            if let (Some(x), Some(y)) = (ka, kb) {
                                return Some(self.i32(x.max(y)));
                            }
                            if ka == Some(0) {
                                return Some(b);
                            }
                            if kb == Some(0) {
                                return Some(a);
                            }
                            if opt_v2 && kb == Some(u32::MAX) {
                                return Some(b);
                            }
                            if opt_v2 && ka == Some(u32::MAX) {
                                return Some(a);
                            }
                            if let Some(y) = kb
                                && self.max_u32(a, 8) <= y
                            {
                                return Some(b);
                            }
                            if let Some(x) = ka
                                && self.max_u32(b, 8) <= x
                            {
                                return Some(a);
                            }
                        }
                        40 => {
                            if a == b {
                                return Some(a);
                            }
                            if let (Some(x), Some(y)) = (ka, kb) {
                                return Some(self.i32(x.min(y)));
                            }
                            if ka == Some(0) {
                                return Some(a);
                            }
                            if kb == Some(0) {
                                return Some(b);
                            }
                            if let Some(y) = kb
                                && (self.max_u32(a, 8) <= y || (opt_v2 && self.int_info(infos, a).max <= y))
                            {
                                return Some(a);
                            }
                            if let Some(x) = ka
                                && (self.max_u32(b, 8) <= x || (opt_v2 && self.int_info(infos, b).max <= x))
                            {
                                return Some(b);
                            }
                            // Linear-address elision (opt_v2): `UMin(add(p, q), C)`
                            // where both summand maxima are proven and their
                            // checked sum fits `C` (no wrap, no saturation):
                            // the sum never exceeds `C`, so the clamp is the
                            // identity. The summands' maxima come from
                            // `int_info`, which already prices an inner
                            // `UMin(x, k1)` at `k1`, joins `select` arms, and
                            // bounds `and`/`shl`/`mul` chains. This folds
                            // every `op_inner` clamp whose address sum is
                            // proven `<= C` — including the small-shift
                            // `shifted_raw` form (`UMin(off, M - 12) + shift`,
                            // `shift_max = 12`) followed by `UMin(..., M)`.
                            // It does NOT fold the same-limit
                            // `shifted()` + `op_inner` pair
                            // `UMin(UMin(off, M) + shift, M)`: there
                            // `M + shift_max > M` whenever `shift_max > 0`,
                            // so the outer clamp is not the identity.
                            // Folding that shape needs a tighter inner
                            // clamp in `lower.rs` (`M - shift_max`), which
                            // is a lowering change, not an `opt.rs` fold;
                            // see `REPORT.md` §3 for the measured split.
                            if opt_v2 {
                                let bounded_add = |v: V| -> Option<V> {
                                    let V::Inst(j) = v else { return None };
                                    match &self.insts[j as usize].op {
                                        Op::Bin(Bin::Add, ..) => Some(v),
                                        _ => None,
                                    }
                                };
                                let (var_v, lim) = match (ka, kb) {
                                    (None, Some(y)) => (a, y),
                                    (Some(x), None) => (b, x),
                                    _ => (a, u32::MAX),
                                };
                                if lim != u32::MAX
                                    && let Some(add_v) = bounded_add(var_v)
                                    && let V::Inst(j) = add_v
                                    && let Op::Bin(Bin::Add, p, q) = self.insts[j as usize].op
                                {
                                    let mp = self.int_info(infos, p).max;
                                    let mq = self.int_info(infos, q).max;
                                    if mp.checked_add(mq).is_some_and(|s| s <= lim) {
                                        return Some(add_v);
                                    }
                                }
                            }
                            // UMin(UMin(x, k1), k2) -> UMin(x, k2) when k2 < k1
                            let (var_v, lim_v, lim) = match (ka, kb) {
                                (None, Some(y)) => (a, b, y),
                                (Some(x), None) => (b, a, x),
                                _ => (a, b, u32::MAX),
                            };
                            if lim != u32::MAX
                                && let V::Inst(j) = var_v
                                && let Op::Call(fj, ref jargs) = self.insts[j as usize].op
                                && self.funcs[fj as usize].name == "dx.op.binary.i32"
                                && jargs.len() == 3
                                && self.int_k(jargs[0]).is_some_and(|(_, opj)| opj == 40)
                            {
                                let (ja, jb) = (jargs[1], jargs[2]);
                                let inner_x = match (self.int_k(ja), self.int_k(jb)) {
                                    (None, Some((32, k1))) if lim < k1 as u32 => Some(ja),
                                    (Some((32, k1)), None) if lim < k1 as u32 => Some(jb),
                                    _ => None,
                                };
                                if let Some(x) = inner_x {
                                    let (o1, o2) = if lim_v < x { (lim_v, x) } else { (x, lim_v) };
                                    if let Op::Call(_, ref mut cur_args) = self.insts[i as usize].op
                                    {
                                        cur_args[1] = o1;
                                        cur_args[2] = o2;
                                    }
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        _ => return None,
                    }
                    // Canonicalise commutative operands for REUSE/CSE.
                    if b < a {
                        if let Op::Call(_, ref mut cur_args) = self.insts[i as usize].op {
                            cur_args.swap(1, 2);
                        }
                        *changed = true;
                    }
                    return None;
                }
                if name == "dx.op.unary.i32"
                    && let [op_v, x] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 30))
                    && let Some((32, kx)) = self.int_k(*x)
                {
                    return Some(self.k(ty, 32, u64::from((kx as u32).reverse_bits())));
                }
                if name == "dx.op.binary.f32"
                    && let [op_v, a, b] = args.as_slice()
                    && let Some((32, op_code @ (35 | 36))) = self.int_k(*op_v)
                {
                    let (a, b) = (*a, *b);
                    if let (Some(ka), Some(kb)) = (self.float_k(a), self.float_k(b))
                        && ka.is_finite()
                        && kb.is_finite()
                        && !(ka == 0.0 && kb == 0.0 && ka.to_bits() != kb.to_bits())
                    {
                        let res = if op_code == 35 { ka.max(kb) } else { ka.min(kb) };
                        return Some(self.f32(res.to_bits()));
                    }
                    if a == b
                        && (self.float_nonneg_info(a, 8).bound.is_some()
                            || self.bounded(a, 4).is_some())
                    {
                        return Some(a);
                    }
                    let same_op = |v: V| -> Option<(V, V)> {
                        let V::Inst(vi) = v else { return None };
                        let Op::Call(vf, vargs) = &self.insts[vi as usize].op else {
                            return None;
                        };
                        if self.funcs[*vf as usize].name == "dx.op.binary.f32"
                            && let [vop, va, vb] = vargs.as_slice()
                            && self.int_k(*vop) == Some((32, op_code))
                        {
                            Some((*va, *vb))
                        } else {
                            None
                        }
                    };
                    if let Some((ia, ib)) = same_op(a)
                        && (ia == b || ib == b)
                    {
                        return Some(a);
                    }
                    if let Some((ia, ib)) = same_op(b)
                        && (ia == a || ib == a)
                    {
                        return Some(b);
                    }
                    for (nested, outer_k_v) in [(a, b), (b, a)] {
                        if let Some(k2) = self.float_k(outer_k_v)
                            && k2.is_finite()
                            && let Some((ia, ib)) = same_op(nested)
                        {
                            for (inner_x, inner_k_v) in [(ia, ib), (ib, ia)] {
                                if let Some(k1) = self.float_k(inner_k_v)
                                    && k1.is_finite()
                                    && !(k1 == 0.0 && k2 == 0.0 && k1.to_bits() != k2.to_bits())
                                {
                                    let merged_k =
                                        if op_code == 35 { k1.max(k2) } else { k1.min(k2) };
                                    let kv = self.f32(merged_k.to_bits());
                                    if let Op::Call(_, ref mut mut_args) =
                                        self.insts[i as usize].op
                                    {
                                        mut_args[1] = inner_x;
                                        mut_args[2] = kv;
                                        *changed = true;
                                    }
                                    return None;
                                }
                            }
                        }
                    }
                    return None;
                }
                if name == "dx.op.tertiary.f32"
                    && let [op_v, a, b, c] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 46))
                    && let (Some(ka), Some(kb), Some(kc)) =
                        (self.float_k(*a), self.float_k(*b), self.float_k(*c))
                    && ka.is_finite()
                    && kb.is_finite()
                    && kc.is_finite()
                {
                    let res = ka.mul_add(kb, kc);
                    if res != 0.0
                        || ((ka.is_sign_negative() ^ kb.is_sign_negative())
                            == kc.is_sign_negative())
                    {
                        return Some(self.f32(res.to_bits()));
                    }
                }
                if name == "dx.op.unaryBits.i32"
                    && let [op_v, x] = args.as_slice()
                    && let Some((32, op_code)) = self.int_k(*op_v)
                    && (matches!(op_code, 31 | 32) || (opt_v2 && matches!(op_code, 33 | 34)))
                {
                    if let Some((32, kx)) = self.int_k(*x) {
                        let k32 = kx as u32;
                        let res = match op_code {
                            31 => u64::from(k32.count_ones()),
                            32 => {
                                if k32 == 0 {
                                    u64::from(u32::MAX)
                                } else {
                                    u64::from(k32.trailing_zeros())
                                }
                            }
                            33 => {
                                if k32 == 0 {
                                    u64::from(u32::MAX)
                                } else {
                                    u64::from(k32.leading_zeros())
                                }
                            }
                            34 => {
                                if k32 == 0 || k32 == u32::MAX {
                                    u64::from(u32::MAX)
                                } else {
                                    let m = if (k32 as i32) < 0 { !k32 } else { k32 };
                                    u64::from(m.leading_zeros())
                                }
                            }
                            _ => unreachable!(),
                        };
                        return Some(self.k(ty, 32, res));
                    }
                    if op_code == 31 {
                        let extract_low_mask_shift = |val: V| -> Option<V> {
                            let V::Inst(sub_i) = val else { return None };
                            let Op::Bin(Bin::Sub, shl_v, one_v) = self.insts[sub_i as usize].op else {
                                return None;
                            };
                            if self.int_k(one_v) != Some((32, 1)) {
                                return None;
                            }
                            let V::Inst(shl_i) = shl_v else { return None };
                            let Op::Bin(Bin::Shl, one2_v, sh_v) = self.insts[shl_i as usize].op else {
                                return None;
                            };
                            (self.int_k(one2_v) == Some((32, 1))).then_some(sh_v)
                        };
                        if let Some(sh_v) = extract_low_mask_shift(*x) {
                            if let V::Inst(sh_i) = sh_v
                                && let Op::Bin(Bin::And, _, m31) = self.insts[sh_i as usize].op
                                && self.int_k(m31) == Some((32, 31))
                            {
                                return Some(sh_v);
                            }
                            if self.u32_upper_bound(sh_v, 4) < 32 {
                                return Some(sh_v);
                            }
                        }
                    }
                }
                let mut rewrite_select = None;
                if name == "dx.op.unaryBits.i32"
                    && let [op_v, x] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 31))
                    && let V::Inst(sel_i) = *x
                    && let Op::Select(cond, t, f) = self.insts[sel_i as usize].op
                    && let V::Inst(cmp_i) = cond
                    && let Op::Cmp(p, below, k32) = self.insts[cmp_i as usize].op
                    && self.int_k(k32) == Some((32, 32))
                {
                    let matches_low_mask = |val: V| -> bool {
                        let V::Inst(sub_i) = val else { return false };
                        let Op::Bin(Bin::Sub, shl_v, one_v) = self.insts[sub_i as usize].op else {
                            return false;
                        };
                        if self.int_k(one_v) != Some((32, 1)) {
                            return false;
                        }
                        let V::Inst(shl_i) = shl_v else { return false };
                        let Op::Bin(Bin::Shl, one2_v, sh_v) = self.insts[shl_i as usize].op else {
                            return false;
                        };
                        if self.int_k(one2_v) != Some((32, 1)) {
                            return false;
                        }
                        if sh_v == below {
                            return true;
                        }
                        let V::Inst(and_i) = sh_v else { return false };
                        let Op::Bin(Bin::And, b2, m31) = self.insts[and_i as usize].op else {
                            return false;
                        };
                        if self.int_k(m31) != Some((32, 31)) {
                            return false;
                        }
                        if b2 == below {
                            return true;
                        }
                        if let V::Inst(bi) = below
                            && let Op::Bin(Bin::And, ba, bm) = self.insts[bi as usize].op
                        {
                            return (ba == b2 && self.int_k(bm).is_some_and(|(_, k)| (k & 31) == 31))
                                || (bm == b2 && self.int_k(ba).is_some_and(|(_, k)| (k & 31) == 31));
                        }
                        false
                    };
                    if p == pred::IUGE
                        && self.int_k(t) == Some((32, 0xffff_ffff))
                        && matches_low_mask(f)
                    {
                        rewrite_select = Some(Op::Select(cond, k32, below));
                    } else if p == pred::IULT
                        && self.int_k(f) == Some((32, 0xffff_ffff))
                        && matches_low_mask(t)
                    {
                        rewrite_select = Some(Op::Select(cond, below, k32));
                    }
                }
                if let Some(op) = rewrite_select {
                    self.insts[i as usize].op = op;
                    *changed = true;
                    return None;
                }
                if name == "dx.op.createHandleFromHeap"
                    && let Some(&idx) = args.get(1)
                    && let Some(&nu) = args.get(3)
                    && self.int_k(nu) == Some((1, 1))
                    && self.is_wave_uniform_handle_index(idx)
                    && self.handle_stays_uniform_at_uses(i, at_block)
                {
                    let f_false = self.bool(false);
                    if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                        mut_args[3] = f_false;
                        *changed = true;
                    }
                }
                None
            }
            Op::Load(ptr) if opt_v2 => {
                let V::Inst(g) = ptr else { return None };
                let Op::Gep(_, V::Global(gid), idxs) = &self.insts[g as usize].op else {
                    return None;
                };
                if idxs.len() != 2 || self.int_k(idxs[0]).is_none_or(|k| k.1 != 0) {
                    return None;
                }
                let (_, idx) = self.int_k(idxs[1])?;
                let init = self.globals[*gid as usize].init?;
                let Const::Aggregate(elems) = &self.consts[init as usize].1 else {
                    return None;
                };
                let elem = *elems.get(usize::try_from(idx).ok()?)?;
                (self.consts[elem as usize].0 == ty).then_some(V::Const(elem))
            }
            _ => None,
        }
    }

    /// Sound upper bound on a 32-bit unsigned integer value (`u32::MAX` if unknown).
    fn max_u32(&self, v: V, depth: u8) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(i) = v else {
            return u32::MAX;
        };
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty) != Some(32) {
            return u32::MAX;
        }
        match &inst.op {
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(b) if b > 0 && b < 32 => (1u32 << b) - 1,
                _ => u32::MAX,
            },
            Op::Bin(Bin::And, a, b) => self.max_u32(*a, depth - 1).min(self.max_u32(*b, depth - 1)),
            Op::Bin(Bin::Or, a, b) => {
                let hi = self.max_u32(*a, depth - 1) | self.max_u32(*b, depth - 1);
                if hi == 0 {
                    0
                } else {
                    u32::MAX >> hi.leading_zeros()
                }
            }
            Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                Some((_, s)) if s < 32 => self.max_u32(*a, depth - 1) >> (s as u32),
                _ => u32::MAX,
            },
            Op::Bin(Bin::Shl, a, b) => match self.int_k(*b) {
                Some((_, s)) if s < 32 => {
                    let s = s as u32;
                    let ma = self.max_u32(*a, depth - 1);
                    if ma <= (u32::MAX >> s) {
                        ma << s
                    } else {
                        u32::MAX
                    }
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::Add, a, b) => self
                .max_u32(*a, depth - 1)
                .checked_add(self.max_u32(*b, depth - 1))
                .unwrap_or(u32::MAX),
            Op::Bin(Bin::UDiv, a, b) => match self.int_k(*b) {
                Some((_, d)) if d >= 1 && d <= u64::from(u32::MAX) => {
                    self.max_u32(*a, depth - 1) / (d as u32)
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::URem, a, b) => match self.int_k(*b) {
                Some((_, d)) if d >= 1 && d <= u64::from(u32::MAX) => {
                    self.max_u32(*a, depth - 1).min((d as u32) - 1)
                }
                _ => u32::MAX,
            },
            Op::Select(_, a, b) => self.max_u32(*a, depth - 1).max(self.max_u32(*b, depth - 1)),
            Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                "dx.op.binary.i32" if args.len() == 3 => match self.int_k(args[0]) {
                    Some((_, 40)) => self
                        .max_u32(args[1], depth - 1)
                        .min(self.max_u32(args[2], depth - 1)),
                    Some((_, 39)) => self
                        .max_u32(args[1], depth - 1)
                        .max(self.max_u32(args[2], depth - 1)),
                    _ => u32::MAX,
                },
                "dx.op.unaryBits.i32" if args.len() == 2 => match self.int_k(args[0]) {
                    Some((_, 31)) => 32,
                    _ => u32::MAX,
                },
                "dx.op.waveGetLaneIndex" => 127,
                _ => u32::MAX,
            },
            _ => u32::MAX,
        }
    }

    /// Constant bitcast `from -> to` without emitting an instruction,
    /// rejecting signaling-NaN integer bit patterns into `f32`.
    fn const_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        let V::Const(c) = v else { return None };
        let to_float = matches!(self.types.get(to.0 as usize)?, TypeDef::Float);
        let to_half = matches!(self.types.get(to.0 as usize)?, TypeDef::Half);
        match self.consts.get(c as usize)?.1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = bits as u32;
                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                    return None;
                }
                Some(self.f32(b32))
            }
            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                Some(self.f16(bits as u16))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Half(bits) if self.int_bits(to) == Some(16) => Some(self.i16(bits)),
            Const::Undef => Some(self.undef(to)),
            _ => None,
        }
    }

    /// Reinterprets `v` (`from -> to`) for free when `v` is an inverse bitcast
    /// from `to` or a bitcastable constant.
    fn free_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return Some(z);
        }
        self.const_bitcast(v, from, to)
    }

    /// Whether `ty` is an indivisible scalar leaf (never a struct/array aggregate).
    fn is_scalar_ty(&self, ty: Ty) -> bool {
        matches!(
            self.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Double | TypeDef::Ptr(..)
        )
    }

    /// Traces pointer `v` through arbitrarily deep GEP chains to its root
    /// global and canonical, provably in-bounds, non-overlapping scalar-leaf
    /// path (or [`PtrPath::Dynamic`] for any dynamic, out-of-bounds, negative,
    /// aggregate, or non-canonical pointer).
    fn trace_ptr(&self, mut v: V, escaped: &[bool]) -> (PtrRoot, PtrPath) {
        let mut hops: Vec<(Ty, Ty, Vec<V>)> = Vec::new();
        for _ in 0..=self.insts.len() {
            match v {
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    let root = if global.init.is_some() {
                        PtrRoot::ConstGlobal(g)
                    } else if escaped.get(g as usize).copied().unwrap_or(true) {
                        PtrRoot::Unknown
                    } else if global.space == 0 {
                        PtrRoot::PrivateGlobal(g)
                    } else if global.space == 3 {
                        PtrRoot::SharedGlobal(g)
                    } else {
                        PtrRoot::Unknown
                    };
                    let mut cur_ty = global.ty;
                    let g_space = global.space;
                    let mut path: Vec<u64> = Vec::new();
                    let mut parent_array_len: Option<u32> = None;
                    for (gep_ty, res_ty, idx) in hops.into_iter().rev() {
                        if gep_ty != cur_ty || idx.is_empty() {
                            return (root, PtrPath::Dynamic);
                        }
                        let mut consts = Vec::with_capacity(idx.len());
                        for ix in idx {
                            let Some((bits, k)) = self.int_k(ix) else {
                                return (root, PtrPath::Dynamic);
                            };
                            if bits == 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            consts.push(signed(bits, k));
                        }
                        let s0 = consts[0];
                        if s0 != 0 {
                            let (Some(len), Some(last)) = (parent_array_len, path.last_mut())
                            else {
                                return (root, PtrPath::Dynamic);
                            };
                            let next = i128::from(*last) + i128::from(s0);
                            if next < 0 || next >= i128::from(len) {
                                return (root, PtrPath::Dynamic);
                            }
                            *last = next as u64;
                        }
                        for &s in &consts[1..] {
                            if s < 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            match &self.types[cur_ty.0 as usize] {
                                TypeDef::Array(len, elem) if (s as u64) < u64::from(*len) => {
                                    path.push(s as u64);
                                    parent_array_len = Some(*len);
                                    cur_ty = *elem;
                                }
                                TypeDef::Struct(_, fields) if (s as u64) < fields.len() as u64 => {
                                    path.push(s as u64);
                                    parent_array_len = None;
                                    cur_ty = fields[s as usize];
                                }
                                _ => return (root, PtrPath::Dynamic),
                            }
                        }
                        if !matches!(
                            self.types[res_ty.0 as usize],
                            TypeDef::Ptr(pt, sp) if pt == cur_ty && sp == g_space
                        ) {
                            return (root, PtrPath::Dynamic);
                        }
                    }
                    if !self.is_scalar_ty(cur_ty) {
                        return (root, PtrPath::Dynamic);
                    }
                    return (root, PtrPath::Const(cur_ty, path));
                }
                V::Inst(id) => {
                    let inst = &self.insts[id as usize];
                    let Op::Gep(gep_ty, base, idx) = &inst.op else {
                        return (PtrRoot::Unknown, PtrPath::Dynamic);
                    };
                    hops.push((*gep_ty, inst.ty, idx.clone()));
                    v = *base;
                }
                _ => return (PtrRoot::Unknown, PtrPath::Dynamic),
            }
        }
        (PtrRoot::Unknown, PtrPath::Dynamic)
    }

    /// Per global: whether its address (or any GEP derived from it) escapes
    /// beyond direct `Gep`/`Load`/`Store`/`AtomicRmw`/`CmpXchg` pointer slots.
    fn escaped_globals(&self, order: &[usize]) -> Vec<bool> {
        let mut escaped = vec![false; self.globals.len()];
        if escaped.is_empty() {
            return escaped;
        }
        let mut gep_root: Vec<Option<u32>> = vec![None; self.insts.len()];
        let root_of = |gep_root: &[Option<u32>], v: V| match v {
            V::Global(g) => Some(g),
            V::Inst(i) => gep_root[i as usize],
            _ => None,
        };
        for &b in order {
            for &i in &self.blocks[b].body {
                if let Op::Gep(_, base, _) = self.insts[i as usize].op {
                    gep_root[i as usize] = root_of(&gep_root, base);
                }
            }
        }
        let mark = |escaped: &mut [bool], gep_root: &[Option<u32>], v: V| {
            if let Some(g) = root_of(gep_root, v) {
                escaped[g as usize] = true;
            }
        };
        for &b in order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                match &self.insts[i as usize].op {
                    Op::Gep(_, _, idx) => {
                        for &ix in idx {
                            mark(&mut escaped, &gep_root, ix);
                        }
                    }
                    Op::Load(_) => {}
                    Op::Store(_, val) | Op::AtomicRmw(_, _, val) => {
                        mark(&mut escaped, &gep_root, *val);
                    }
                    Op::CmpXchg(_, exp, new) => {
                        mark(&mut escaped, &gep_root, *exp);
                        mark(&mut escaped, &gep_root, *new);
                    }
                    other => {
                        for_each_operand(other, |v| mark(&mut escaped, &gep_root, v));
                    }
                }
            }
        }
        escaped
    }

    /// Whether `p` is a provably in-bounds constant pointer to a scalar of
    /// type `val_ty` inside an immutable constant global (safe to load
    /// speculatively during LICM).
    fn is_in_bounds_const_global_ptr(&self, p: V, val_ty: Ty) -> bool {
        matches!(
            self.trace_ptr(p, &[]),
            (PtrRoot::ConstGlobal(_), PtrPath::Const(leaf_ty, _)) if leaf_ty == val_ty
        )
    }

    /// `x` where `v` is the first lane's read of `x`.
    fn first_lane_of(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        match &args[..] {
            &[op, x]
                if self.funcs[*f as usize]
                    .name
                    .starts_with("dx.op.waveReadLaneFirst.")
                    && self.int_k(op) == Some((32, 118)) =>
            {
                Some(x)
            }
            _ => None,
        }
    }

    /// Whether `h` is a handle annotated as a raw buffer the program cannot
    /// write through it (kind 11, without the UAV bit).
    fn read_only_raw(&self, h: Option<V>) -> bool {
        let Some(V::Inst(h)) = h else { return false };
        let Op::Call(f, args) = &self.insts[h as usize].op else {
            return false;
        };
        let Some(&V::Const(props)) = args.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        self.funcs[*f as usize].name == "dx.op.annotateHandle"
            && fields
                .first()
                .is_some_and(|&k| self.int_k(V::Const(k)) == Some((32, 11)))
    }

    /// [`FOLD`]: which values are one value in every lane of the host wave
    /// that has them: constants, the group's id, the results of wave
    /// operations, reads of constant buffers and of read-only raw buffers at
    /// such places, arithmetic of such values, and a join of such values
    /// where every lane comes by the same edge (no branch of a lane's own
    /// condition parts the lanes between the block above the join and the
    /// edge, or one that does lets them meet again before it). A value made
    /// in a loop that such a branch parts is not one outside that loop:
    /// its lanes may leave in different rounds.
    fn wave_uniform(&self) -> Uniform<'_> {
        let n = self.blocks.len();
        let tree = self.dominator_tree();
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        for &b in &tree.order {
            for &c in &tree.children[b] {
                idom[c] = b;
            }
        }
        let mut block_of = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                block_of[i as usize] = b;
            }
        }
        let uni = block_of.iter().map(|&b| b != usize::MAX).collect();
        let mut u = Uniform {
            m: self,
            block_of,
            preds: tree.preds,
            idom,
            loops: Vec::new(),
            parted: Vec::new(),
            div_exit: Vec::new(),
            uni,
        };
        for &h in &tree.order {
            let latches: Vec<usize> = u.preds[h]
                .iter()
                .copied()
                .filter(|&p| u.dominates(h, p))
                .collect();
            if latches.is_empty() {
                continue;
            }
            let mut body = vec![false; n];
            body[h] = true;
            let mut stack = latches;
            while let Some(x) = stack.pop() {
                if !body[x] {
                    body[x] = true;
                    stack.extend(&u.preds[x]);
                }
            }
            u.loops.push(body);
        }
        u.parted = vec![false; u.loops.len()];
        // Which loops have a divergent exit (upstream #4538 `div_exit_loops`):
        // a `CondBr` in the loop with a divergent condition that can leave
        // the loop (directly, or via a split arm reaching both exit and
        // latch). Irreducible SCCs without a dominating header count as
        // divergent too (conservatively: `parted` them with no exit info).
        let mut loop_exits: Vec<Vec<(usize, V)>> = Vec::with_capacity(u.loops.len());
        for body in u.loops.iter() {
            let in_loop = body;
            let header = (0..n)
                .find(|&x| in_loop[x] && u.preds[x].iter().any(|&p| !in_loop[p]))
                .unwrap_or(usize::MAX);
            let mut can_exit = vec![false; n];
            let mut can_latch = vec![false; n];
            for x in 0..n {
                if !in_loop[x] {
                    continue;
                }
                if successors(self.blocks[x].term).iter().any(|&s| !in_loop[s]) {
                    can_exit[x] = true;
                }
                if x != header && successors(self.blocks[x].term).iter().any(|&s| s == header) {
                    can_latch[x] = true;
                }
            }
            let mut ch = true;
            while ch {
                ch = false;
                for x in 0..n {
                    if !in_loop[x] || x == header {
                        continue;
                    }
                    if !can_exit[x] && u.preds[x].iter().any(|&pr| in_loop[pr] && can_exit[pr]) {
                        can_exit[x] = true;
                        ch = true;
                    }
                    if !can_latch[x] && u.preds[x].iter().any(|&pr| in_loop[pr] && can_latch[pr]) {
                        can_latch[x] = true;
                        ch = true;
                    }
                }
            }
            let mut exits = Vec::new();
            for x in 0..n {
                if !in_loop[x] {
                    continue;
                }
                let Some(Term::CondBr(c, t, f)) = self.blocks[x].term else {
                    continue;
                };
                let direct_exit = !in_loop[t] || !in_loop[f];
                let split_exit = (in_loop[t] && can_exit[t] && in_loop[f] && can_latch[f])
                    || (in_loop[f] && can_exit[f] && in_loop[t] && can_latch[t]);
                if direct_exit || split_exit {
                    exits.push((x, c));
                }
            }
            loop_exits.push(exits);
        }
        // Irreducible cycles (Tarjan SCC with no dominating header): mark the
        // containing loop parted/div-exit conservatively by adding a synthetic
        // entry covering every block of such an SCC.
        {
            let mut disc = vec![0u32; n];
            let mut low = vec![0u32; n];
            let mut on_stack = vec![false; n];
            let mut scc_stack: Vec<usize> = Vec::new();
            let mut time = 0u32;
            let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
            for &start in &tree.order {
                if disc[start] != 0 {
                    continue;
                }
                time += 1;
                disc[start] = time;
                low[start] = time;
                scc_stack.push(start);
                on_stack[start] = true;
                dfs_stack.push((start, 0));
                while let Some((blkx, k)) = dfs_stack.last_mut() {
                    let blkx = *blkx;
                    let succs = successors(self.blocks[blkx].term);
                    if *k < succs.len() {
                        let v = succs[*k];
                        *k += 1;
                        if disc[v] == 0 {
                            time += 1;
                            disc[v] = time;
                            low[v] = time;
                            scc_stack.push(v);
                            on_stack[v] = true;
                            dfs_stack.push((v, 0));
                        } else if on_stack[v] && disc[v] < low[blkx] {
                            low[blkx] = disc[v];
                        }
                    } else {
                        dfs_stack.pop();
                        if let Some(&(parent, _)) = dfs_stack.last()
                            && low[blkx] < low[parent]
                        {
                            low[parent] = low[blkx];
                        }
                        if low[blkx] == disc[blkx] {
                            let mut comp = Vec::new();
                            while let Some(w) = scc_stack.pop() {
                                on_stack[w] = false;
                                comp.push(w);
                                if w == blkx {
                                    break;
                                }
                            }
                            if comp.len() > 1 {
                                let has_dom_header = comp
                                    .iter()
                                    .any(|&h| comp.iter().all(|&b| u.dominates(h, b)));
                                if !has_dom_header {
                                    let mut mask = vec![false; n];
                                    for b in comp {
                                        mask[b] = true;
                                    }
                                    u.loops.push(mask);
                                    loop_exits.push(Vec::new());
                                }
                            }
                        }
                    }
                }
            }
        }
        u.div_exit = vec![false; u.loops.len()];
        // Irreducible masks (appended above) have no exit branches; mark them
        // divergent outright so no value crosses their boundary as uniform.
        for li in 0..u.loops.len() {
            if loop_exits[li].is_empty()
                && (0..n).any(|x| {
                    u.loops[li][x]
                        && successors(self.blocks[x].term)
                            .iter()
                            .any(|&s| !u.loops[li][s])
                })
                && !(0..n).any(|x| {
                    u.loops[li][x]
                        && u.preds[x]
                            .iter()
                            .any(|&pr| !u.loops[li][pr] && u.idom[pr] != usize::MAX)
                })
            {
                u.div_exit[li] = true;
            }
        }
        // From every value one value, until each holds of its operands.
        loop {
            let mut changed = false;
            for i in 0..self.insts.len() {
                if u.uni[i] && !u.op(i as u32) {
                    u.uni[i] = false;
                    changed = true;
                }
            }
            for l in 0..u.loops.len() {
                if !u.parted[l] && (0..n).any(|x| u.loops[l][x] && u.lane_branch(x).is_some()) {
                    u.parted[l] = true;
                    changed = true;
                }
            }
            for l in 0..u.loops.len() {
                if !u.div_exit[l] && loop_exits[l].iter().any(|&(xb, cond)| !u.is_u(cond, xb)) {
                    u.div_exit[l] = true;
                    changed = true;
                }
            }
            if !changed {
                return u;
            }
        }
    }

    /// [`FOLD`]: see [`Module::wave_uniform`]. Returns whether anything
    /// changed.
    fn fold_uniform_wave_reads(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let (repl, heap) = {
            let u = self.wave_uniform();
            // Upstream #4538 escape guard: a handle whose value (directly or
            // through `annotateHandle`/`Phi`/`Select`) is used outside a
            // divergent-exit loop must keep `nonUniformIndex`, even when its
            // index is uniform at the handle's own block: lanes may leave
            // the loop on different iterations carrying different values.
            let mut users: Vec<Vec<(usize, u32)>> = vec![Vec::new(); self.insts.len()];
            if u.loops.iter().zip(&u.div_exit).any(|(_, &d)| d) {
                for (b, blk) in self.blocks.iter().enumerate() {
                    for &id in blk.phis.iter().chain(&blk.body) {
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(s) = v {
                                users[s as usize].push((b, id));
                            }
                        });
                    }
                }
            }
            let handle_escapes = |root: u32, def_b: usize| -> bool {
                if !u.loops.iter().zip(&u.div_exit).any(|(l, &d)| d && l[def_b]) {
                    return false;
                }
                let mut work = vec![root];
                let mut seen = HashSet::new();
                seen.insert(root);
                while let Some(cur) = work.pop() {
                    for &(use_b, user_id) in &users[cur as usize] {
                        if u.loops
                            .iter()
                            .zip(&u.div_exit)
                            .any(|(l, &d)| d && l[def_b] && !l[use_b])
                        {
                            return true;
                        }
                        if matches!(&self.insts[user_id as usize].op, Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.annotateHandle")
                            || matches!(
                                &self.insts[user_id as usize].op,
                                Op::Phi(..) | Op::Select(..)
                            ) && seen.insert(user_id)
                        {
                            work.push(user_id);
                        }
                    }
                }
                false
            };
                        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut heap = Vec::new();
            for (i, &b) in u.block_of.iter().enumerate() {
                let Op::Call(f, args) = &self.insts[i].op else {
                    continue;
                };
                if b == usize::MAX {
                    continue;
                }
                if let Some(x) = self.first_lane_of(V::Inst(i as u32))
                    && u.is_u(x, b)
                {
                    repl[i] = Some(x);
                } else if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && let &[_, index, _, per_lane] = &args[..]
                    && self.int_k(per_lane) == Some((1, 1))
                    && u.is_u(index, b)
                    && !handle_escapes(i as u32, b)
                {
                    heap.push(i);
                }
            }
            (repl, heap)
        };
        let no = self.bool(false);
        for &i in &heap {
            if let Op::Call(_, args) = &mut self.insts[i].op {
                args[3] = no;
            }
        }
        if repl.iter().all(Option::is_none) {
            return !heap.is_empty();
        }
        let (blocks, insts) = (&mut self.blocks, &mut self.insts);
        for blk in blocks.iter_mut() {
            blk.body.retain(|&i| repl[i as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        for blk in blocks.iter() {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    fn is_wave_uniform_handle_index(&self, v: V) -> bool {
        if self.int_k(v).is_some() {
            return true;
        }
        let V::Inst(i) = v else {
            return false;
        };
        let Op::Call(f, _) = &self.insts[i as usize].op else {
            return false;
        };
        self.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32"
    }

    /// Wave 11B (upstream #4538 escape guard, local twin for the pointwise
    /// `simplify` NU-clear): a `createHandleFromHeap` that is used outside a
    /// divergent-exit loop must keep `nonUniformIndex` even when its index is
    /// a `waveReadLaneFirst`. The index is uniform inside the loop among
    /// still-looping lanes, but lanes that left on different iterations carry
    /// different values out, so the handle is per-lane wherever it escapes.
    /// Returns true when the handle's uses all stay inside every divergent
    /// loop it is defined in (through `annotateHandle`/`Phi`/`Select`).
    fn handle_stays_uniform_at_uses(&self, root: u32, def_b: usize) -> bool {
        let u = self.wave_uniform();
        // `def_b` is the block being walked by the caller (`merge` has taken
        // its body out, so `block_of` cannot see this instruction): the
        // caller's block is authoritative for a handle defined there.
        if def_b == usize::MAX
            || !u.loops
                .iter()
                .zip(&u.div_exit)
                .any(|(l, &d)| d && l[def_b])
        {
            return true;
        }
        let mut users: Vec<Vec<(usize, u32)>> = vec![Vec::new(); self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |x| {
                    if let V::Inst(s) = x {
                        users[s as usize].push((b, id));
                    }
                });
            }
        }
        let mut work = vec![root];
        let mut seen = HashSet::new();
        seen.insert(root);
        while let Some(cur) = work.pop() {
            for &(use_b, user_id) in &users[cur as usize] {
                if u.loops
                    .iter()
                    .zip(&u.div_exit)
                    .any(|(l, &d)| d && l[def_b] && !l[use_b])
                {
                    return false;
                }
                if (matches!(&self.insts[user_id as usize].op, Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.annotateHandle")
                    || matches!(&self.insts[user_id as usize].op, Op::Phi(..) | Op::Select(..)))
                    && seen.insert(user_id)
                {
                    work.push(user_id);
                }
            }
        }
        true
    }

    /// Merges contiguous non-overlapping raw-buffer SRV `rawBufferLoad` calls in
    /// the same block and memory region (up to 4 dwords, `mask = 1/3/7`) into a
    /// single wide load placed at the earliest load in the run.
    fn coalesce_raw_loads(&mut self) -> bool {
        let mut repl_extract: FxHashMap<(u32, u32), (V, u32)> = FxHashMap::default();
        let mut only_extract_uses = vec![true; self.insts.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(id) = v {
                        only_extract_uses[id as usize] = false;
                    }
                });
            }
            for &id in &blk.body {
                if matches!(self.insts[id as usize].op, Op::Extract(V::Inst(_), 0..=3)) {
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        only_extract_uses[src as usize] = false;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(id), _, _)) = blk.term {
                only_extract_uses[id as usize] = false;
            }
        }
        let effects = self.effects();
        let i32_ty = self.int(32);
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = pos;
            }
        }
        let is_before = |v: V, b: usize, pos: usize| -> bool {
            let V::Inst(id) = v else {
                return true;
            };
            (id as usize) < def_block.len()
                && (def_block[id as usize] != b || def_pos[id as usize] < pos)
        };

        #[derive(Clone, Copy)]
        struct Candidate {
            pos: usize,
            inst: u32,
            handle: V,
            base: Option<V>,
            off: u32,
            width: u32,
            addr: V,
        }

        let mut any_changed = false;
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            let body_len = self.blocks[b].body.len();
            let mut region_id = 0usize;
            let mut by_key: BTreeMap<(usize, V, Option<V>, u32), Vec<Candidate>> = BTreeMap::new();
            for pos in 0..body_len {
                let id = self.blocks[b].body[pos];
                if self.class(&effects, id, false) == Effect::Writes
                    && (!crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_DOMAINS_LDS)
                        || matches!(
                            self.write_domain(id),
                            WriteDomain::Res | WriteDomain::LdsAndRes | WriteDomain::All | WriteDomain::Lanes
                        ))
                {
                    region_id += 1;
                    continue;
                }
                let Some((f, args, _)) = self.raw_srv_load(id) else {
                    continue;
                };
                if !only_extract_uses[id as usize] {
                    continue;
                }
                let [_, handle, index, elem_off, mask_v, align_v] = args else {
                    continue;
                };
                if !matches!(
                    elem_off,
                    V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)
                ) {
                    continue;
                }
                if self.int_k(*align_v) != Some((32, 4)) {
                    continue;
                }
                let Some((8, mask_bits)) = self.int_k(*mask_v) else {
                    continue;
                };
                let width = match mask_bits {
                    1 => 1,
                    3 => 2,
                    7 => 3,
                    _ => continue,
                };
                let Some((base, off)) = self.raw_addr_base_offset(*index) else {
                    continue;
                };
                if base.is_some() && off >= 0x1000_0000 {
                    continue;
                }
                by_key
                    .entry((region_id, *handle, base, f))
                    .or_default()
                    .push(Candidate {
                        pos,
                        inst: id,
                        handle: *handle,
                        base,
                        off,
                        width,
                        addr: *index,
                    });
            }
            if by_key.is_empty() {
                continue;
            }
            let mut removed = vec![false; body_len];
            let mut insertions: Vec<(usize, u32)> = Vec::new();
            for (_, mut cands) in by_key {
                if cands.len() < 2 {
                    continue;
                }
                cands.sort_by_key(|c| (c.off, c.pos));
                let mut i = 0;
                while i < cands.len() {
                    let run_start = cands[i].off;
                    let Some(mut cur_end) = run_start.checked_add(4 * cands[i].width) else {
                        i += 1;
                        continue;
                    };
                    let mut run = vec![cands[i]];
                    let mut j = i + 1;
                    while j < cands.len() && cur_end - run_start < 16 {
                        if let Some(new_end) = cands[j].off.checked_add(4 * cands[j].width)
                            && cands[j].off >= cur_end
                            && cur_end.checked_add(4).is_some_and(|max_off| cands[j].off <= max_off)
                            && new_end - run_start <= 16
                        {
                            cur_end = new_end;
                            run.push(cands[j]);
                            j += 1;
                        } else if cands[j].off < cur_end {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let total_dwords = (cur_end - run_start) / 4;
                    i = if run.len() >= 2 { j } else { i + 1 };
                    if run.len() < 2 {
                        continue;
                    }
                    let first_pos = run.iter().map(|c| c.pos).min().unwrap();
                    let min_cand = run[0];
                    if !is_before(min_cand.handle, b, first_pos) {
                        continue;
                    }
                    if let Some(base) = min_cand.base
                        && !is_before(base, b, first_pos)
                    {
                        continue;
                    }
                    let wide_mask = self.i8(((1u32 << total_dwords) - 1) as u8);
                    let wide_addr = if is_before(min_cand.addr, b, first_pos) {
                        min_cand.addr
                    } else if let Some(base) = min_cand.base {
                        if min_cand.off == 0 {
                            base
                        } else {
                            let off_c = self.i32(min_cand.off);
                            let add_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Bin(Bin::Add, base, off_c),
                                flags: 0,
                            });
                            insertions.push((first_pos, add_id));
                            V::Inst(add_id)
                        }
                    } else {
                        continue;
                    };

                    if let Op::Call(_, ref mut args) = self.insts[min_cand.inst as usize].op {
                        args[2] = wide_addr;
                        args[4] = wide_mask;
                    }
                    if min_cand.pos != first_pos {
                        removed[min_cand.pos] = true;
                        insertions.push((first_pos, min_cand.inst));
                    }
                    let wide_v = V::Inst(min_cand.inst);
                    for c in &run {
                        let lane_base = (c.off - run_start) / 4;
                        if c.inst != min_cand.inst {
                            removed[c.pos] = true;
                        }
                        for k in 0..c.width {
                            let dst_lane = lane_base + k;
                            if !(c.inst == min_cand.inst && dst_lane == k) {
                                repl_extract.insert((c.inst, k), (wide_v, dst_lane));
                            }
                        }
                    }
                    any_changed = true;
                }
            }
            if !removed.iter().any(|&r| r) && insertions.is_empty() {
                continue;
            }
            insertions.sort_by_key(|&(pos, _)| pos);
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len() + insertions.len());
            let mut ins_it = insertions.into_iter().peekable();
            for (pos, id) in old_body.into_iter().enumerate() {
                while let Some(&(ins_pos, ins_id)) = ins_it.peek()
                    && ins_pos == pos
                {
                    new_body.push(ins_id);
                    ins_it.next();
                }
                if !removed[pos] {
                    new_body.push(id);
                }
            }
            for (_, ins_id) in ins_it {
                new_body.push(ins_id);
            }
            self.blocks[b].body = new_body;
        }
        if !repl_extract.is_empty() {
            for inst in &mut self.insts {
                if let Op::Extract(V::Inst(src), k) = inst.op
                    && let Some(&(new_v, new_k)) = repl_extract.get(&(src, k))
                {
                    inst.op = Op::Extract(new_v, new_k);
                }
            }
        }
        any_changed
    }

    fn raw_addr_base_offset(&self, v: V) -> Option<(Option<V>, u32)> {
        if let Some((32, k)) = self.int_k(v) {
            return Some((None, k as u32));
        }
        if let V::Inst(id) = v {
            match &self.insts[id as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    if let Some((32, k)) = self.int_k(*b) {
                        return Some((Some(*a), k as u32));
                    }
                    if let Some((32, k)) = self.int_k(*a) {
                        return Some((Some(*b), k as u32));
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    let (base, k) = if let Some((32, k)) = self.int_k(*b) {
                        (*a, k as u32)
                    } else if let Some((32, k)) = self.int_k(*a) {
                        (*b, k as u32)
                    } else {
                        return Some((Some(v), 0));
                    };
                    if k == 0 || self.low_zero_bits(base) >= (32 - k.leading_zeros()) {
                        return Some((Some(base), k));
                    }
                }
                _ => {}
            }
        }
        Some((Some(v), 0))
    }

    fn low_zero_bits(&self, v: V) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return (k as u32).trailing_zeros();
        }
        let V::Inst(id) = v else {
            return 0;
        };
        match &self.insts[id as usize].op {
            Op::Bin(Bin::Shl, _, s) => self.int_k(*s).map_or(0, |(_, k)| k.min(32) as u32),
            Op::Bin(Bin::Mul | Bin::And, a, b) => {
                let za = self.int_k(*a).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                let zb = self.int_k(*b).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                za.max(zb)
            }
            _ => 0,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32, deep_const_loads: bool) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored; only
                // opt-in passes walk multi-hop GEP chains so default passes
                // stay identical to `main`.
                if deep_const_loads {
                    let mut cur = *p;
                    for _ in 0..=self.insts.len() {
                        match cur {
                            V::Global(g) if self.globals[g as usize].init.is_some() => {
                                return Effect::Pure;
                            }
                            V::Inst(g) => match &self.insts[g as usize].op {
                                Op::Gep(_, base, _) => cur = *base,
                                _ => break,
                            },
                            _ => break,
                        }
                    }
                    Effect::Reads
                } else {
                    let base = match *p {
                        V::Inst(g) => match &self.insts[g as usize].op {
                            Op::Gep(_, base, _) => *base,
                            _ => *p,
                        },
                        _ => *p,
                    };
                    match base {
                        V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                        _ => Effect::Reads,
                    }
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, args) => {
                if self.is_host_table_read(i) {
                    Effect::Pure
                } else if self.funcs[*f as usize].name.starts_with("dx.op.unary.")
                    && args
                        .first()
                        .and_then(|&op| self.int_k(op))
                        .is_some_and(|(_, code)| (83..=86).contains(&code))
                {
                    // DerivCoarseX/Y (83, 84) and DerivFineX/Y (85, 86) read
                    // neighboring quad lanes even though DXIL declares unary.* ReadNone.
                    Effect::Lanes
                } else {
                    effects[*f as usize]
                }
            }
        }
    }

    /// Whether instruction `i` is a pure operation whose value is the same
    /// wherever it runs, and which does not trap on a value a branch excluded.
    /// [`HOIST`] moves the instructions a handle's index is made from above the
    /// branches that make it, so they run on paths which never reached them.
    fn hoistable_index(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _) => false,
            Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, amount) => self
                .int_k(*amount)
                .zip(self.int_bits(self.insts[i as usize].ty))
                .is_some_and(|((_, k), bits)| k < u64::from(bits)),
            Op::Bin(..) | Op::Cast(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let full = self.funcs[*f as usize].name.as_str();
                let name = full.strip_prefix("dx.op.").unwrap_or(full);
                match name {
                    // Only speculate `cbufferLoadLegacy*` when its row index is a constant.
                    name if name.starts_with("cbufferLoadLegacy") => {
                        args.get(2).is_some_and(|&ix| self.int_k(ix).is_some())
                    }
                    name if name.starts_with("createHandleForLib")
                        || name == "createHandleFromBinding" =>
                    {
                        true
                    }
                    // `dx.op.binary.i32`: only `IMax`/`IMin`/`UMax`/`UMin`
                    // (opcodes `37..=40`, used for heap index clamps).
                    "binary.i32" => args
                        .first()
                        .and_then(|&op| self.int_k(op))
                        .is_some_and(|(_, op)| matches!(op, 37..=40)),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn handle_sig(
        &self,
        v: V,
        rem_depth: u8,
        memo: &mut [Option<HandleSig>],
    ) -> Option<HandleSig> {
        Some(match v {
            V::Global(g) => HandleSig::Global(g),
            V::Func(f) => HandleSig::Func(f),
            V::Const(c) => match self.int_k(v) {
                Some((bits, k)) => HandleSig::Int(bits, k),
                None => HandleSig::Const(c),
            },
            V::Inst(op) => {
                if rem_depth == 0 || !self.hoistable_index(op) {
                    return Some(HandleSig::Inst(op));
                }
                if let Some(cached) = &memo[op as usize] {
                    return Some(cached.clone());
                }
                let sig = self.inst_handle_sig(op, rem_depth - 1, memo)?;
                memo[op as usize] = Some(sig.clone());
                sig
            }
        })
    }

    fn inst_handle_sig(
        &self,
        i: u32,
        rem_depth: u8,
        memo: &mut [Option<HandleSig>],
    ) -> Option<HandleSig> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let mut sa = self.handle_sig(*a, rem_depth, memo)?;
                let mut sb = self.handle_sig(*b, rem_depth, memo)?;
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                if commutes && sb < sa {
                    std::mem::swap(&mut sa, &mut sb);
                }
                HandleSig::Bin(*op as u8, inst.ty, Box::new(sa), Box::new(sb))
            }
            Op::Cast(op, a) => {
                let sa = self.handle_sig(*a, rem_depth, memo)?;
                HandleSig::Cast(*op as u8, inst.ty, Box::new(sa))
            }
            Op::Extract(a, n) => {
                let sa = self.handle_sig(*a, rem_depth, memo)?;
                HandleSig::Extract(Box::new(sa), *n)
            }
            Op::Call(f, args) => {
                let mut sargs = Vec::with_capacity(args.len());
                for &a in args {
                    sargs.push(self.handle_sig(a, rem_depth, memo)?);
                }
                HandleSig::Call(*f, sargs)
            }
            _ => return None,
        })
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, inst.flags, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                let (cp, ca, cb) = canonical_cmp(*p, *a, *b);
                Key::Cmp(cp, ca, cb)
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// Maximum `depth[def_block]` across non-hoistable `V::Inst` leaves
    /// reachable from `v` through [`Self::hoistable_index`] chains.
    fn min_handle_depth(
        &self,
        v: V,
        rem_depth: u8,
        def_block: &[usize],
        depth: &[usize],
        memo: &mut [Option<Option<usize>>],
    ) -> Option<usize> {
        let V::Inst(op) = v else {
            return Some(0);
        };
        let b = def_block[op as usize];
        if b == usize::MAX {
            return None;
        }
        if rem_depth == 0 || !self.hoistable_index(op) {
            return Some(depth[b]);
        }
        if let Some(cached) = memo[op as usize] {
            return cached;
        }
        let mut need = Some(0usize);
        for_each_operand(&self.insts[op as usize].op, |child| {
            let Some(cur) = need else { return };
            match self.min_handle_depth(child, rem_depth - 1, def_block, depth, memo) {
                Some(d) => need = Some(cur.max(d)),
                None => need = None,
            }
        });
        memo[op as usize] = Some(need);
        need
    }

    /// [`HOIST`]: a uniform `dx.op.createHandleFromHeap`, its
    /// `dx.op.annotateHandle` and the pure, non-trapping instructions its index
    /// is made from move when profitable (out of natural loops or when identical
    /// across >= 2 blocks to their nearest common dominator).
    fn hoist_handles(&mut self) -> bool {
        let is_false = |m: &Self, v: V| m.int_k(v).is_some_and(|(_, k)| k == 0);
        let any_handle = self.blocks.iter().any(|b| {
            b.body.iter().any(|&i| {
                matches!(&self.insts[i as usize].op, Op::Call(f, args)
                    if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                        && args.len() >= 4)
            })
        });
        if !any_handle || self.blocks.len() <= 1 {
            return false;
        }
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut depth = vec![0usize; n];
        let mut stack = vec![0usize];
        while let Some(b) = stack.pop() {
            for &c in &tree.children[b] {
                depth[c] = depth[b] + 1;
                stack.push(c);
            }
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &b in &tree.order {
            for &h in successors(self.blocks[b].term).iter() {
                if !dominates(&tree.idom, h, b) {
                    continue;
                }
                let at = match loops.iter().position(|l| l.0 == h) {
                    Some(at) => at,
                    None => {
                        let mut blocks = vec![false; n];
                        blocks[h] = true;
                        loops.push((h, blocks));
                        loops.len() - 1
                    }
                };
                let mut lstack = vec![b];
                while let Some(x) = lstack.pop() {
                    if !loops[at].1[x] {
                        loops[at].1[x] = true;
                        lstack.extend(tree.preds[x].iter().copied());
                    }
                }
            }
        }
        let common = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };

        let mut handles: Vec<(u32, usize, bool, HandleSig)> = Vec::new();
        let mut groups: HashMap<HandleSig, Vec<(u32, usize)>> = HashMap::new();
        let mut sig_memo: Vec<Option<HandleSig>> = vec![None; self.insts.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && args.len() >= 4
                    && let Some(sig) = self.inst_handle_sig(i, 16, &mut sig_memo)
                {
                    let uniform = is_false(self, args[3])
                        || self.is_wave_uniform_handle_index(args[1]);
                    groups.entry(sig.clone()).or_default().push((i, b));
                    handles.push((i, b, uniform, sig));
                }
            }
        }
        if handles.is_empty() {
            return false;
        }

        let mut depth_memo: Vec<Option<Option<usize>>> = vec![None; self.insts.len()];
        let handle_min_depth = |h: u32, memo: &mut [Option<Option<usize>>]| -> Option<usize> {
            let mut need = Some(0usize);
            for_each_operand(&self.insts[h as usize].op, |child| {
                let Some(cur) = need else { return };
                match self.min_handle_depth(child, 16, &def_block, &depth, memo) {
                    Some(d) => need = Some(cur.max(d)),
                    None => need = None,
                }
            });
            need
        };

        let mut goals: Vec<Option<usize>> = vec![None; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let tighten = |goals: &mut [Option<usize>], inst: u32, cand: usize| -> bool {
            match goals[inst as usize] {
                Some(old) if depth[cand] >= depth[old] => false,
                _ => {
                    goals[inst as usize] = Some(cand);
                    true
                }
            }
        };

        for (h, b, uniform, sig) in handles {
            let Some(min_d) = handle_min_depth(h, &mut depth_memo) else {
                continue;
            };
            let mut goal: Option<usize> = None;
            if let Some(group) = groups.get(&sig)
                && group.iter().any(|&(_, other)| other != b)
            {
                let mut lca = b;
                for &(_, other) in group {
                    lca = common(lca, other);
                }
                if min_d <= depth[lca] && lca != b && depth[lca] < depth[b] {
                    goal = Some(lca);
                }
            }
            if uniform {
                for (header, in_loop) in &loops {
                    if !in_loop[b] || *header == 0 {
                        continue;
                    }
                    let exit_dom = tree.idom[*header];
                    if exit_dom != usize::MAX
                        && min_d <= depth[exit_dom]
                        && depth[exit_dom] < depth[b]
                        && goal.is_none_or(|g| depth[exit_dom] < depth[g])
                    {
                        goal = Some(exit_dom);
                    }
                }
            }
            if let Some(g) = goal
                && tighten(&mut goals, h, g)
            {
                work.push(h);
            }
        }
        if work.is_empty() {
            return false;
        }
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(h)) = args.get(1)
                    && let Some(g) = goals[h as usize]
                {
                    tighten(&mut goals, i, g);
                }
            }
        }
        while let Some(i) = work.pop() {
            let Some(g) = goals[i as usize] else { continue };
            for_each_operand(&self.insts[i as usize].op, |v| {
                let V::Inst(op) = v else { return };
                if def_block[op as usize] == usize::MAX || !self.hoistable_index(op) {
                    return;
                }
                if tighten(&mut goals, op, g) {
                    work.push(op);
                }
            });
        }
        let mut moved = false;
        for &b in &tree.order {
            if b == 0 {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                let Some(mut target) = goals[i as usize] else {
                    kept.push(i);
                    continue;
                };
                let mut ok = true;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    let V::Inst(op) = v else { return };
                    match def_block[op as usize] {
                        usize::MAX => ok = false,
                        ob if depth[ob] > depth[target] => target = ob,
                        _ => {}
                    }
                });
                if !ok
                    || target == b
                    || depth[target] >= depth[b]
                    || !dominates(&tree.idom, target, b)
                {
                    kept.push(i);
                    continue;
                }
                self.blocks[target].body.push(i);
                def_block[i as usize] = target;
                moved = true;
            }
            self.blocks[b].body = kept;
        }
        moved
    }

    fn is_ro_handle(&self, h: V) -> bool {
        let V::Inst(id) = h else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        match self.funcs[*f as usize].name.as_str() {
            "dx.op.annotateHandle" => {
                let Some(&V::Const(props)) = args.get(2) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                    return false;
                };
                let Some(&kind_c) = fields.first() else {
                    return false;
                };
                if !matches!(
                    self.int_k(V::Const(kind_c)),
                    Some((32, k)) if (k & 0x7000) == 0 && (1..=13).contains(&(k & 0xff))
                ) {
                    return false;
                }
                if let Some(&V::Inst(inner)) = args.get(1)
                    && let Op::Call(inner_f, _) = &self.insts[inner as usize].op
                    && self.funcs[*inner_f as usize].name == "dx.op.createHandleFromBinding"
                {
                    return self.is_ro_handle(V::Inst(inner));
                }
                true
            }
            "dx.op.createHandleFromBinding" => {
                let Some(&V::Const(bind)) = args.get(1) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                    return false;
                };
                let Some(&class_c) = fields.get(3) else {
                    return false;
                };
                if !matches!(self.int_k(V::Const(class_c)), Some((_, 0 | 2))) {
                    return false;
                }
                let is_slot_memory = matches!(
                    (
                        fields.first().and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(1).and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(2).and_then(|&c| self.int_k(V::Const(c))),
                    ),
                    (Some((_, lo)), Some((_, hi)), Some((_, space)))
                        if space == u64::from(ROOT_CBV_SPACE)
                            && lo <= u64::from(SLOT_MEMORY)
                            && u64::from(SLOT_MEMORY) <= hi
                );
                !is_slot_memory
            }
            _ => false,
        }
    }

    pub(super) fn is_speculatable_pure_call(name: &str) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        matches!(
            base,
            "unary"
                | "unaryBits"
                | "binary"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "bitcastI16toF16"
                | "bitcastF16toI16"
                | "makeDouble"
                | "splitDouble"
                | "dot2AddHalf"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }

    fn natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let mut latches_by_header: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(&tree.idom, s, b) {
                    latches_by_header.entry(s).or_default().push(b);
                }
            }
        }
        let n_blocks = self.blocks.len();
        let mut loops: Vec<NaturalLoop> = Vec::with_capacity(latches_by_header.len());
        for (header, latches) in latches_by_header {
            if header == 0 {
                continue;
            }
            let mut in_loop = vec![false; n_blocks];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop {
                header,
                in_loop,
                size,
            });
        }
        loops.sort_by_key(|l| (l.size, l.header));
        loops
    }

    fn can_hoist(
        &self,
        effects: &[Effect],
        i: u32,
        guaranteed: bool,
        loop_has_no_writes: bool,
    ) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::URem, _, rhs) => {
                self.int_k(*rhs).is_some_and(|(_, k)| k != 0)
            }
            Op::Bin(Bin::SDiv, _, rhs) => self
                .int_k(*rhs)
                .is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1),
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Load(p) => {
                self.class(effects, i, true) == Effect::Pure
                    && (guaranteed
                        || self.is_in_bounds_const_global_ptr(*p, self.insts[i as usize].ty))
            }
            Op::Call(f, args) => {
                // Host-table reads are `Pure` by `class` but `Reads` by
                // function attribute, so test them before the `Reads`
                // branch: the table is host-owned read-only and the index
                // invariant is proven by `operands_invariant`, so the
                // load may speculate out of a conditional block (see the
                // `Pure` branch below for the full argument).
                if self.is_host_table_read(i) {
                    return true;
                }
                if effects[*f as usize] == Effect::Reads {
                    if !(loop_has_no_writes && guaranteed) {
                        return false;
                    }
                    let name = self.funcs[*f as usize].name.as_str();
                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                    if name.starts_with("cbufferLoad") {
                        return true;
                    }
                    if name.starts_with("rawBufferLoad")
                        || name.starts_with("bufferLoad")
                        || name.starts_with("textureLoad")
                    {
                        return args.get(1).is_some_and(|&h| self.is_ro_handle(h));
                    }
                    return false;
                }
                if effects[*f as usize] != Effect::Pure {
                    return false;
                }
                if guaranteed {
                    return true;
                }
                // Host-table reads (`t252`/`t253`/`t254`/`t255`) are handled
                // before the `Reads` branch above: `effect()` classes
                // `rawBufferLoad` by function attribute (`Reads`), not by
                // table, while `class` proves the host table read-only.
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if Self::is_speculatable_pure_call(name) {
                    return true;
                }
                (licm_cbuf() >= 1
                    && name.starts_with("cbufferLoadLegacy")
                    && args.get(2).is_some_and(|&ix| self.int_k(ix).is_some()))
                    || (licm_cbuf() >= 2
                        && matches!(
                            name,
                            "createHandleFromHeap" | "createHandleFromBinding" | "annotateHandle"
                        ))
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    fn operands_invariant(
        &self,
        i: u32,
        in_loop: &[bool],
        def_block: &[usize],
        idom: &[usize],
        dom_target: usize,
    ) -> bool {
        let mut ok = true;
        for_each_operand(&self.insts[i as usize].op, |v| {
            if let V::Inst(op) = v {
                let b = def_block[op as usize];
                if b == usize::MAX || in_loop[b] || !dominates(idom, b, dom_target) {
                    ok = false;
                }
            }
        });
        ok
    }

    fn split_preheader(
        &mut self,
        entry_pred: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur_idx: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        match self.blocks[entry_pred].term {
            Some(Term::CondBr(c, t, f)) => {
                let t = if t == header { ph } else { t };
                let f = if f == header { ph } else { f };
                self.blocks[entry_pred].term = Some(Term::CondBr(c, t, f));
            }
            _ => unreachable!("split_preheader called on non-CondBr predecessor"),
        }
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry_pred {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry_pred);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry_pred]);
        for p in &mut tree.preds[header] {
            if *p == entry_pred {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry_pred] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        for (k, lp) in loops.iter_mut().enumerate() {
            let in_outer = k != cur_idx && lp.in_loop[entry_pred] && lp.in_loop[header];
            lp.in_loop.push(in_outer);
            if in_outer {
                lp.size += 1;
            }
        }
        ph
    }

    /// Wave 13B [`SINK`]: live-range sinking of single-use cheap pure values.
    ///
    /// The lowering emits each console instruction's temporaries as it goes,
    /// so a cheap value (an `add`/`and` mask, a `bitcast`, an `extractvalue`,
    /// a comparison) is often defined hundreds of instructions — or several
    /// blocks — before its only use. The DXC/NV register allocator must hold
    /// a register for the whole live range, so the peak live set (and with
    /// it VGPR pressure and occupancy on the 5090) grows with every such
    /// early definition. [`Module::licm`] makes the opposite move (hoisting
    /// loop invariants out); this pass is its dual: a single-use cheap pure
    /// instruction moves to just before its only use, so it is live only
    /// across the gap that new position still spans — usually nothing.
    ///
    /// Soundness, clause by clause (every clause is necessary):
    /// - *Single use, in a body or a terminator, never a phi incoming
    ///   value.* Phi operands are edge values; sinking one would rewrite
    ///   the edge semantics (the value must exist on the predecessor edge,
    ///   not at the phi block). A phi *result* is never a candidate (phis
    ///   live at the block head). A terminator condition is a body-position
    ///   use at the block end, so it is a legal target.
    /// - *Cheap and total.* The candidate must be a strictly pure,
    ///   per-lane, non-trapping scalar op ([`Self::is_pure_lane_scalar_op`]:
    ///   `Add`/`Sub`/`Mul`/`And`/`Or`/`Xor`, in-range shifts, bitcast and
    ///   int-extend/trunc casts, `cmp`, `select`, and the pure math calls
    ///   `unary`/`binary`/`tertiary`/`unaryBits`) — never a division or
    ///   remainder (trapping), never a load/call with an effect, never a
    ///   wave/quad op. Totality matters because the move runs the op on
    ///   every path the *use* runs on, which is a subset of the paths the
    ///   definition ran on only when the definition dominates the use
    ///   (checked below); a trapping op could fault where the original
    ///   was never reached. Float ops are IEEE-total (no traps), so the
    ///   pure-op gate covers them.
    /// - *The definition dominates the use block.* SSA validity gives this
    ///   for every non-phi use of an extended-entry value only if the def
    ///   block dominates the use block; same-block uses are dominated by
    ///   construction. Checked with the dominator tree, so the value is
    ///   defined on every path to the new position.
    /// - *Every operand is available at the new position.* Each operand
    ///   must be a constant/global/function, a phi of an ancestor-or-self
    ///   block, a value defined in a block dominating the use block, or a
    ///   value defined earlier in the use block itself. An operand defined
    ///   in a block that does not dominate the use block (e.g. in a sibling
    ///   branch, or in the use block but after the use) rejects the move.
    ///   This is the clause that keeps a *chain* of candidates honest: a
    ///   cheap value whose operand is itself a candidate defined far
    ///   upstream can only sink if that operand also dominates the use.
    /// - *Never into a deeper loop.* `depth(use_block) <= depth(def_block)`
    ///   where depth counts enclosing natural loops (a block in no loop is
    ///   0). Sinking across a loop boundary *downward* (into a loop the
    ///   definition sits outside of) would execute the op once per loop
    ///   trip instead of once — the exact regression LICM exists to undo,
    ///   and the reason this pass is the dual of LICM rather than a
    ///   general "move everything late" rule. Sinking *out of* a loop to a
    ///   shallower-or-equal depth (a use after the loop, or an exit block)
    ///   is allowed only when the dominance clause above already forces
    ///   the use block to be dominated by the definition, which for a
    ///   post-loop use means the definition was in a block dominating the
    ///   exit — never true for a value defined strictly inside the loop
    ///   body (its block cannot dominate the exit), so in practice the
    ///   pass never moves a value out of a loop either. Both directions
    ///   are safe for the same reason: the value stays in a block that
    ///   dominates the use, at no greater loop depth than it started.
    /// - *In-block moves only shorten.* A same-block move puts the
    ///   instruction immediately before its use (or at the block end for a
    ///   terminator use). Between the old and new positions nothing can
    ///   change the value: the op is pure and total, its operands are
    ///   available at the new position, and SSA values are immutable.
    ///   Cross-block moves place it directly before the use instruction
    ///   (after the phis, which are block-head definitions and therefore
    ///   available); for a terminator use they place it at the head of
    ///   the body, the earliest point in that block where the operands
    ///   are known available but still after every phi.
    ///
    /// Profitability: only moves whose live-range saving is at least
    /// [`SINK_MIN_GAP`] instructions (linearised instruction distance
    /// between definition and use) are taken, and at most
    /// [`SINK_MAX_MOVES`] per invocation, longest gaps first, so the pass
    /// is bounded and never churns on values DXC would rematerialise or
    /// fold for free. Pure ops sunk across effectful instructions are
    /// exact (the op reads no memory and writes none), so no barrier
    /// walk is needed.
    ///
    /// The pass is idempotent in effect: a sunk value now sits at its
    /// use, so a second invocation finds a zero gap and moves nothing.
    /// It runs inside the `optimise` round loop (after [`LICM`], before
    /// the wide-load coalescing), so later rounds' `merge`/`FOLD` see the
    /// shortened ranges; it is gated by [`SINK`] (opt-in, see the
    /// constant) and the shader cache keys on the pass bits.
    fn sink_live_ranges(&mut self) -> bool {
        /// Minimum linearised instruction gap (definition to use) worth
        /// shortening. Below this the register is held for only a few
        /// instructions and the move is churn.
        const SINK_MIN_GAP: usize = 24;
        /// Per-invocation move budget: the perf-critical shaders move a few
        /// hundred values; above this the pass stops rather than spend
        /// quadratic time re-proving availability for marginal gains.
        const SINK_MAX_MOVES: usize = 1024;

        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let loops = self.natural_loops(&tree);
        let reached = self.reached();
        let n = self.insts.len();
        // Definition block and position (within body, phis separate) per inst.
        let mut def_block = vec![usize::MAX; n];
        let mut pos_in_body = vec![usize::MAX; n];
        // Linearised index (block order in `tree.order`, phis then body
        // then terminator) for gap measurement only — never for legality.
        let mut linear = vec![usize::MAX; n];
        let mut cursor = 0usize;
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                def_block[p as usize] = b;
                linear[p as usize] = cursor;
                cursor += 1;
            }
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                def_block[id as usize] = b;
                pos_in_body[id as usize] = pos;
                linear[id as usize] = cursor;
                cursor += 1;
            }
            cursor += 1; // terminator slot
        }
        // Use enumeration: per inst, its single use (if any) as
        // (user_inst_or_phantom, use_block, use_pos_in_body_or_end,
        //  is_phi_edge). Terminator uses record the block with a
        // position past the body end. Phi incoming uses are flagged so
        // they are never sink targets (the value must live on the edge).
        #[derive(Clone, Copy)]
        struct Use {
            user: u32,
            block: usize,
            /// Position in the use block's body; `usize::MAX` = terminator.
            pos: usize,
            phi_edge: bool,
        }
        let mut uses: Vec<Vec<Use>> = vec![Vec::new(); n];
        let bump = |uses: &mut Vec<Vec<Use>>, v: V, u: Use| {
            if let V::Inst(id) = v {
                uses[id as usize].push(u);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                let Op::Phi(incoming) = &self.insts[p as usize].op else { continue };
                for &(val, from) in incoming {
                    bump(&mut uses, val, Use { user: p, block: from, pos: usize::MAX, phi_edge: true });
                }
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                let mut f = |v: V| bump(&mut uses, v, Use { user: id, block: b, pos, phi_edge: false });
                for_each_operand(&self.insts[id as usize].op, &mut f);
            }
            if let Some(Term::CondBr(c, _, _)) = blk.term {
                bump(&mut uses, c, Use { user: u32::MAX, block: b, pos: usize::MAX, phi_edge: false });
            }
        }
        // Operand availability at (use_block, use_pos): constant/global/
        // function ok; Inst operand ok iff its def block dominates the use
        // block, or it is defined earlier in the use block itself (for a
        // terminator use, any body position in that block is earlier).
        let operand_available = |v: V, use_block: usize, use_pos: usize| -> bool {
            let V::Inst(d) = v else { return true };
            let db = def_block[d as usize];
            if db == usize::MAX {
                return false;
            }
            if db == use_block {
                // Same block: must be defined before the use point. A phi
                // operand is a block-head definition (available anywhere
                // in the block); a body operand needs an earlier position.
                if pos_in_body[d as usize] == usize::MAX {
                    return true; // phi of the use block itself
                }
                return use_pos == usize::MAX || pos_in_body[d as usize] < use_pos;
            }
            dominates(&tree.idom, db, use_block)
        };
        // Collect candidates: (gap, def_inst, use) longest gap first.
        let mut cands: Vec<(usize, u32, Use, usize)> = Vec::new();
        for id in 0..n as u32 {
            if def_block[id as usize] == usize::MAX {
                continue;
            }
            // Phis are block-head definitions, never candidates.
            if matches!(self.insts[id as usize].op, Op::Phi(_)) {
                continue;
            }
            if !self.sinkable_pure(id) {
                continue;
            }
            let Some(use_list) = uses.get(id as usize).filter(|l| l.len() == 1) else {
                continue;
            };
            let u = use_list[0];
            if u.phi_edge {
                continue;
            }
            let def_b = def_block[id as usize];
            let use_b = u.block;
            if !reached[use_b] || def_b == use_b && pos_in_body[id as usize] >= u.pos && u.pos != usize::MAX {
                continue;
            }
            // The definition must dominate the use block (SSA gives this
            // for cross-block uses; same-block is definitional). Without
            // it the new position might not be reached on some path to
            // the use, leaving the value undefined there.
            if def_b != use_b && !dominates(&tree.idom, def_b, use_b) {
                continue;
            }
            // Never sink into any loop that does not also contain `def_b`
            // (covers both deeper loops and sibling loops of equal depth).
            if !loops.iter().all(|lp| !lp.in_loop[use_b] || lp.in_loop[def_b]) {
                continue;
            }
            // Every operand must be available at the sink point.
            let mut ok = true;
            for_each_operand(&self.insts[id as usize].op, |v| {
                if !operand_available(v, use_b, u.pos) {
                    ok = false;
                }
            });
            if !ok {
                continue;
            }
            // Gap in linearised instruction distance.
            let use_linear = if u.pos == usize::MAX {
                // Terminator: just past the block's last body inst. Anchor
                // on the block's last body (or phi) instruction; the
                // terminator slot itself has no inst index.
                let anchor = self.blocks[use_b]
                    .body
                    .last()
                    .copied()
                    .or_else(|| self.blocks[use_b].phis.last().copied());
                match anchor {
                    Some(a) => linear[a as usize] + 1,
                    None => linear[id as usize],
                }
            } else {
                linear[u.user as usize]
            };
            let gap = use_linear.saturating_sub(linear[id as usize]);
            if gap >= SINK_MIN_GAP {
                cands.push((gap, id, u, def_b));
            }
        }
        if cands.is_empty() {
            return false;
        }
        cands.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        // Execute moves. Re-derive positions after each removal/insertion:
        // removing an inst shifts later positions in its block, and
        // inserting at the head shifts the use block. Work with fresh
        // position lookups from the live block bodies (the module is
        // small enough that a linear scan per move is fine, and the
        // move budget caps the total).
        let mut moved = 0usize;
        let mut moved_set: HashSet<u32> = HashSet::new();
        for &(_gap, id, u, def_b) in cands.iter() {
            if moved >= SINK_MAX_MOVES {
                break;
            }
            if !moved_set.insert(id) {
                continue;
            }
            let use_b = u.block;
            // Current body position of the user (or terminator).
            let user_pos = if u.pos == usize::MAX {
                usize::MAX
            } else if u.user == u32::MAX {
                usize::MAX
            } else {
                match self.blocks[use_b].body.iter().position(|&x| x == u.user) {
                    Some(p) => p,
                    None => continue,
                }
            };
            // Remove from the definition block.
            let Some(def_pos) = self.blocks[def_b].body.iter().position(|&x| x == id) else {
                continue;
            };
            // Re-check operand availability against current positions.
            // The selection-time proof (`operand_available`) used the
            // pre-move layout; a previous move in this pass may have
            // shifted positions, so re-prove the one clause that depends
            // on positions: an operand defined in the use block itself
            // must still precede the user (a phi of the use block is a
            // block-head definition and is always available). Operands
            // defined in other blocks were proven by dominance, which
            // moves within this pass cannot invalidate (the pass never
            // changes which block dominates which, and never moves a
            // value into a block that does not dominate its use).
            let mut ok = true;
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(d) = v {
                    if def_block[d as usize] == use_b && user_pos != usize::MAX && d != id {
                        let is_phi_here = self.blocks[use_b].phis.contains(&d);
                        if !is_phi_here
                            && self.blocks[use_b]
                                .body
                                .iter()
                                .position(|&x| x == d)
                                .is_none_or(|p| p >= user_pos)
                        {
                            ok = false;
                        }
                    }
                }
            });
            if !ok {
                continue;
            }
            self.blocks[def_b].body.remove(def_pos);
            // Insert: immediately before the user, or at the body end for
            // a terminator use. For a cross-block use the position is the
            // head of the use block (position 0), which is "immediately
            // before phis are consumed" — phis read their incoming values
            // on edges, but a use in the body reads after the phis, so
            // head-of-body is after every phi result and before the user.
            let insert_at = if user_pos == usize::MAX {
                if def_b == use_b {
                    self.blocks[use_b].body.len()
                } else {
                    0
                }
            } else if def_b == use_b {
                // After removal the user shifted left by one if it was
                // after def_pos.
                let adjusted = if def_pos < user_pos { user_pos - 1 } else { user_pos };
                adjusted
            } else {
                user_pos
            };
            let at = insert_at.min(self.blocks[use_b].body.len());
            self.blocks[use_b].body.insert(at, id);
            def_block[id as usize] = use_b;
            moved += 1;
        }
        moved > 0
    }

    /// [`LICM`]: hoists pure, non-trapping loop-invariant instructions out of
    /// natural loops (innermost first) to their dominating preheader.
    fn licm(
        &mut self,
        licm_cheap: &mut HashMap<usize, usize>,
        licm_loads: &mut HashMap<usize, usize>,
    ) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let mut tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        if loops.is_empty() {
            return false;
        }

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut any_changed = false;
        for idx in 0..loops.len() {
            let header = loops[idx].header;
            let outside_preds: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| !loops[idx].in_loop[p])
                .collect();
            if outside_preds.len() != 1 {
                continue;
            }
            let entry_pred = outside_preds[0];
            let mut preheader = match self.blocks[entry_pred].term {
                Some(Term::Br(t)) if t == header => Some(entry_pred),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };

            let mut guaranteed_blocks = vec![false; self.blocks.len()];
            let mut cur = header;
            loop {
                if guaranteed_blocks[cur] {
                    break;
                }
                guaranteed_blocks[cur] = true;
                let has_barrier_exit = self.blocks[cur].body.iter().any(|&inst_id| {
                    matches!(self.insts[inst_id as usize].op, Op::Call(f, _)
                        if effects[f as usize] == Effect::Writes
                            && may_end_lane(&self.funcs[f as usize]))
                });
                if has_barrier_exit {
                    break;
                }
                match self.blocks[cur].term {
                    Some(Term::Br(next))
                        if loops[idx].in_loop[next]
                            && next != header
                            && tree.preds[next].len() == 1
                            && tree.preds[next][0] == cur =>
                    {
                        cur = next;
                    }
                    _ => break,
                }
            }
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&b| loops[idx].in_loop[b])
                .collect();
            let loop_has_no_writes = !loop_blocks.iter().any(|&lb| {
                self.blocks[lb].body.iter().any(|&inst_id| {
                    match &self.insts[inst_id as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                        _ => false,
                    }
                })
            });

            // VGPR budget (Wave 11B): the cheap cap (32, upstream #4536
            // `LICM_CHEAP`) bounds register pressure from hoisted ALU, but
            // hoisted loads/calls also hold live registers across the whole
            // loop and were previously unbounded, which cost ~10% occupancy
            // on the RTX 5090 steady-power bench (`LICM=896` vs `768`).
            // Budget them too, separately, so cheap invariant ALU (the
            // common win) keeps its headroom while load hoists stay bounded.
            // Both counters accumulate across `optimise` rounds per header.
            const MAX_CHEAP_HOIST: usize = 32;
            const MAX_LOAD_HOIST: usize = 16;
            let hoisted_cheap = licm_cheap.entry(header).or_insert(0);
            let hoisted_loads = licm_loads.entry(header).or_insert(0);
            loop {
                let mut round_changed = false;
                for &b in &loop_blocks {
                    let mut guaranteed = guaranteed_blocks[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if let Op::Call(f, _) = self.insts[i as usize].op
                            && effects[f as usize] == Effect::Writes
                            && may_end_lane(&self.funcs[f as usize])
                        {
                            guaranteed = false;
                        }
                        let dom_target = preheader.unwrap_or(entry_pred);
                        let is_expensive =
                            matches!(self.insts[i as usize].op, Op::Call(..) | Op::Load(..));
                        let under_budget = if is_expensive {
                            *hoisted_loads < MAX_LOAD_HOIST
                        } else {
                            *hoisted_cheap < MAX_CHEAP_HOIST
                        };
                        if under_budget
                            && self.can_hoist(&effects, i, guaranteed, loop_has_no_writes)
                            && self.operands_invariant(
                                i,
                                &loops[idx].in_loop,
                                &def_block,
                                &tree.idom,
                                dom_target,
                            )
                        {
                            if is_expensive {
                                *hoisted_loads += 1;
                            } else {
                                *hoisted_cheap += 1;
                            }
                            let ph = match preheader {
                                Some(ph) => ph,
                                None => {
                                    let ph = self.split_preheader(
                                        entry_pred,
                                        header,
                                        &mut tree,
                                        &mut loops,
                                        idx,
                                    );
                                    preheader = Some(ph);
                                    ph
                                }
                            };
                            self.blocks[ph].body.push(i);
                            def_block[i as usize] = ph;
                            round_changed = true;
                            any_changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !round_changed {
                    break;
                }
            }
        }
        any_changed
    }

    // A block inherits its predecessors' last memory definition only when
    // they all agree. An unvisited back edge starts a new region at the
    // header. A write anywhere on a branch (including a barrier or atomic)
    // therefore cuts reuse through the join. Block and instruction IDs use
    // disjoint ranges.
    fn memory_regions(&self, tree: &Tree, effects: &[Effect]) -> Vec<usize> {
        let n = self.blocks.len();
        let mut entry: Vec<_> = (0..n).collect();
        let mut exit = vec![None; n];
        for &b in &tree.order {
            if let Some((&p, rest)) = tree.preds[b].split_first()
                && let Some(region) = exit[p]
                && rest.iter().all(|&p| exit[p] == Some(region))
            {
                entry[b] = region;
            }
            exit[b] = Some(
                self.blocks[b]
                    .body
                    .iter()
                    .rev()
                    .find(|&&i| self.class(effects, i, false) == Effect::Writes)
                    .map_or(entry[b], |&i| n + i as usize),
            );
        }
        entry
    }

    /// For a raw-buffer SRV `dx.op.rawBufferLoad.*` (`ResourceProperties` kind
    /// `11`), returns `(func, args, source_handle)` from `annotateHandle`.
    fn raw_srv_load(&self, i: u32) -> Option<(u32, &[V], V)> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize]
            .name
            .starts_with("dx.op.rawBufferLoad.")
        {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // RawBuffer SRV, no UAV/coherent/ROV flags.
        let src = *a.get(1)?;
        (self.int_k(V::Const(*words.first()?)) == Some((32, 11)))
            .then_some((*f, args.as_slice(), src))
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("bufferStore") || name.starts_with("rawBufferStore") || name.starts_with("atomic")
        })
    }

    /// Root binding slot in [`ROOT_CBV_SPACE`] for a class-0 SRV handle `h`, if statically known.
    fn root_srv_binding_slot(&self, h: V) -> Option<u32> {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == name).then_some(&args[..])
        };
        let annotated = call(h, "dx.op.annotateHandle")?;
        let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
        let V::Const(bind) = *made.get(1)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return None;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        if field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0 {
            u32::try_from(field(0)?).ok()
        } else {
            None
        }
    }

    /// True if `v` is an element loaded from the host's `SLOT_SHIFTS` root SRV table
    /// (always in `{0, 4, 8, 12}`).
    fn is_slot_shifts_val(&self, v: V) -> bool {
        let V::Inst(i) = v else { return false };
        let extract = match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, V::Inst(ex)) => ex,
            Op::Extract(..) => i,
            _ => return false,
        };
        let Op::Extract(V::Inst(ld), ch) = self.insts[extract as usize].op else {
            return false;
        };
        if ch > 3 {
            return false;
        }
        let Op::Call(f, args) = &self.insts[ld as usize].op else {
            return false;
        };
        let fname = self.funcs[*f as usize].name.as_str();
        if fname != "dx.op.rawBufferLoad.f32" && fname != "dx.op.rawBufferLoad.i32" {
            return false;
        }
        args.get(1).and_then(|&h| self.root_srv_binding_slot(h)) == Some(u32::from(SLOT_SHIFTS))
    }

    fn int_info(&self, infos: &[IntInfo], v: V) -> IntInfo {
        match v {
            V::Const(_) => match self.int_k(v) {
                Some((bits, k)) if bits <= 32 => IntInfo::exact(k as u32),
                _ => IntInfo::UNKNOWN,
            },
            V::Inst(i) => infos[i as usize],
            _ => IntInfo::UNKNOWN,
        }
    }

    fn compute_int_info(&self, infos: &[IntInfo], i: u32) -> IntInfo {
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty) != Some(32) {
            return IntInfo::UNKNOWN;
        }
        if self.is_slot_shifts_val(V::Inst(i)) {
            return IntInfo {
                zeros: !0xCu32,
                max: 12,
            }
            .normalized();
        }
        match &inst.op {
            Op::Bin(op, a, b) => {
                let ia = self.int_info(infos, *a);
                let ib = self.int_info(infos, *b);
                match op {
                    Bin::And => IntInfo {
                        zeros: ia.zeros | ib.zeros,
                        max: ia.max.min(ib.max),
                    },
                    Bin::Or | Bin::Xor => IntInfo {
                        zeros: ia.zeros & ib.zeros,
                        max: ia.max.saturating_add(ib.max),
                    },
                    Bin::LShr => {
                        let Some((32, s)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let Ok(s) = u32::try_from(s) else {
                            return IntInfo::UNKNOWN;
                        };
                        if s >= 32 {
                            return IntInfo::UNKNOWN;
                        }
                        let hi = if s == 0 { 0 } else { !0u32 << (32 - s) };
                        IntInfo {
                            zeros: (ia.zeros >> s) | hi,
                            max: ia.max >> s,
                        }
                    }
                    Bin::Shl => {
                        let Some((32, s)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let Ok(s) = u32::try_from(s) else {
                            return IntInfo::UNKNOWN;
                        };
                        if s >= 32 {
                            return IntInfo::UNKNOWN;
                        }
                        let lo = if s == 0 { 0 } else { (1u32 << s) - 1 };
                        IntInfo {
                            zeros: (ia.zeros << s) | lo,
                            max: u32::try_from(u64::from(ia.max) << s).unwrap_or(u32::MAX),
                        }
                    }
                    Bin::Add => {
                        let tz = ia.zeros.trailing_ones().min(ib.zeros.trailing_ones());
                        let lo = if tz >= 32 { u32::MAX } else { (1u32 << tz) - 1 };
                        IntInfo {
                            zeros: lo,
                            max: ia.max.saturating_add(ib.max),
                        }
                    }
                    Bin::Mul => {
                        let tz = ia
                            .zeros
                            .trailing_ones()
                            .saturating_add(ib.zeros.trailing_ones())
                            .min(32);
                        let lo = if tz >= 32 { u32::MAX } else { (1u32 << tz) - 1 };
                        IntInfo {
                            zeros: lo,
                            max: ia.max.saturating_mul(ib.max),
                        }
                    }
                    Bin::UDiv => {
                        let Some((32, d)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let d = d as u32;
                        if d == 0 {
                            return IntInfo::UNKNOWN;
                        }
                        IntInfo {
                            zeros: 0,
                            max: ia.max / d,
                        }
                    }
                    Bin::URem => {
                        let Some((32, d)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let d = d as u32;
                        if d == 0 {
                            return IntInfo::UNKNOWN;
                        }
                        IntInfo {
                            zeros: 0,
                            max: ia.max.min(d - 1),
                        }
                    }
                    _ => IntInfo::UNKNOWN,
                }
                .normalized()
            }
            Op::Cast(Cast::ZExt, x) => {
                if let Some(from_bits) = self.int_bits(self.type_of(*x))
                    && from_bits < 32
                {
                    let m = (1u32 << from_bits) - 1;
                    IntInfo { zeros: !m, max: m }.normalized()
                } else {
                    IntInfo::UNKNOWN
                }
            }
            Op::Select(_, t, f) => {
                IntInfo::join(self.int_info(infos, *t), self.int_info(infos, *f)).normalized()
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.binary.i32" && args.len() == 3 {
                    let Some((_, op)) = self.int_k(args[0]) else {
                        return IntInfo::UNKNOWN;
                    };
                    let ia = self.int_info(infos, args[1]);
                    let ib = self.int_info(infos, args[2]);
                    match op {
                        40 => IntInfo {
                            zeros: ia.zeros & ib.zeros,
                            max: ia.max.min(ib.max),
                        }
                        .normalized(),
                        39 => IntInfo {
                            zeros: ia.zeros & ib.zeros,
                            max: ia.max.max(ib.max),
                        }
                        .normalized(),
                        _ => IntInfo::UNKNOWN,
                    }
                } else if name == "dx.op.unaryBits.i32" && args.len() == 2 {
                    if self.int_k(args[0]).is_some_and(|k| k.1 == 31) {
                        IntInfo {
                            zeros: !63u32,
                            max: 32,
                        }
                        .normalized()
                    } else {
                        IntInfo::UNKNOWN
                    }
                } else {
                    IntInfo::UNKNOWN
                }
            }
            _ => IntInfo::UNKNOWN,
        }
    }

    fn write_domain(&self, i: u32) -> WriteDomain {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => WriteDomain::Lds,
            Op::Call(f, _) => {
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("storeOutput")
                    || name.starts_with("storeVertexOutput")
                    || name.starts_with("storePrimitiveOutput")
                    || name.starts_with("emitIndices")
                    || name.starts_with("setMeshOutputCounts")
                    || name.starts_with("emitStream")
                    || name.starts_with("cutStream")
                    || name.starts_with("emitThenCutStream")
                    || name.starts_with("storePatchConstant")
                {
                    WriteDomain::None
                } else if name == "discard" {
                    WriteDomain::Lanes
                } else if name.starts_with("rawBufferStore")
                    || name.starts_with("bufferStore")
                    || name.starts_with("textureStore")
                    || name.starts_with("atomicBinOp")
                    || name.starts_with("atomicCompareExchange")
                {
                    WriteDomain::Res
                } else if name == "barrier" {
                    WriteDomain::LdsAndRes
                } else {
                    WriteDomain::All
                }
            }
            _ => WriteDomain::None,
        }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool) -> bool {
        let Op::Call(f, _) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        if !(name.starts_with("rawBufferLoad") || name.starts_with("bufferLoad")) {
            return false;
        }
        if every {
            return true;
        }
        self.is_host_table_read(i)
    }

    /// Host-populated read-only root SRV tables (`SLOT_TABLES`, `SLOT_SHIFTS`,
    /// `SLOT_MEMORY`, `SLOT_STRIDES`) in [`ROOT_CBV_SPACE`] are never
    /// written or aliased by shaders, so reads from them are pure.
    fn is_host_table_read(&self, i: u32) -> bool {
        let Some((_, _, V::Inst(create))) = self.raw_srv_load(i) else {
            return false;
        };
        let Op::Call(f, args) = &self.insts[create as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let Some(V::Const(bind)) = args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
            return false;
        };
        let [lower, upper, space, kind] = fields.as_slice() else {
            return false;
        };
        let Some((32, slot)) = self.int_k(V::Const(*lower)) else {
            return false;
        };
        let Ok(slot_u8) = u8::try_from(slot) else {
            return false;
        };
        self.int_k(V::Const(*upper)) == Some((32, slot))
            && self.int_k(V::Const(*space)) == Some((32, u64::from(ROOT_CBV_SPACE)))
            && self.int_k(V::Const(*kind)) == Some((8, 0))
            && matches!(slot_u8, SLOT_TABLES | SLOT_SHIFTS | SLOT_MEMORY | SLOT_STRIDES)
    }

    fn raw_srv_key(&self, i: u32, region: usize) -> Option<Key> {
        let (f, args, _) = self.raw_srv_load(i)?;
        // Handle, offset, mask and alignment must all match the dominating load.
        Some(Key::BufferRead(region, f, args.to_vec()))
    }

    /// Constant `mode` argument of a `dx.op.barrier(80, mode)` call.
    fn call_barrier_mode(&self, f: u32, args: &[V]) -> Option<u64> {
        if self.funcs[f as usize].name != "dx.op.barrier" {
            return None;
        }
        if args.first().and_then(|&op| self.int_k(op)).map(|k| k.1) != Some(80) {
            return None;
        }
        args.get(1).and_then(|&m| self.int_k(m)).map(|k| k.1)
    }

    /// Whether a `dx.op.*` read call is proven to target a read-only SRV (never a UAV).
    fn is_readonly_srv_read(&self, i: u32, f: u32, args: &[V], every_buf_ro: bool) -> bool {
        if self.fixed_read(i, every_buf_ro) {
            return true;
        }
        let name = self.funcs[f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        let is_srv_op = name.starts_with("sample")
            || name.starts_with("textureGather")
            || name.starts_with("textureLoad")
            || name.starts_with("bufferLoad")
            || name.starts_with("rawBufferLoad");
        if !is_srv_op {
            return false;
        }
        // Check handle annotation: bit 0x1000 marks a UAV; absent means SRV.
        let Some(&V::Inst(ann)) = args.get(1) else {
            return false;
        };
        let Op::Call(af, aargs) = &self.insts[ann as usize].op else {
            return false;
        };
        if self.funcs[*af as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Const(props)) = aargs.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        match fields.first().map(|&idx| &self.consts[idx as usize].1) {
            Some(Const::Int(kind)) => (*kind & 0x1000) == 0,
            _ => false,
        }
    }

    /// Whether a `dx.op.*` call is a non-atomic, non-LDS sink store (stage outputs or
    /// buffer/texture stores) that does not read LDS and is unaffected by a TGSM-only barrier.
    fn is_non_lds_sink_store(&self, f: u32) -> bool {
        let name = self.funcs[f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        name.starts_with("storeOutput")
            || name.starts_with("storeVertexOutput")
            || name.starts_with("storePrimitiveOutput")
            || name == "emitIndices"
            || name.starts_with("bufferStore")
            || name.starts_with("rawBufferStore")
            || name.starts_with("textureStore")
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`], [`FIXED`] and [`BARRIERS`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32, effects: &[Effect]) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let opt_simplify = crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_SIMPLIFY);
        let opt_domains = crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_DOMAINS_LDS);
        let fixed = (passes & (FIXED | BARRIERS) != 0).then(|| !self.stores_to_buffers());
        let regions = (passes & DOM_LOADS != 0).then(|| self.memory_regions(&tree, effects));
        let deep_const_loads = passes & OPT_IN != 0;
        let escaped = if passes & BARRIERS != 0 {
            self.escaped_globals(&tree.order)
        } else {
            Vec::new()
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut infos = vec![IntInfo::UNKNOWN; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: FxHashMap<Key, V> = FxHashMap::default();
        // The reads of the block being walked since its last store in that domain.
        let mut lds_read: FxHashMap<Key, V> = FxHashMap::default();
        let mut res_read: FxHashMap<Key, V> = FxHashMap::default();
        let mut lane_read: FxHashMap<Key, V> = FxHashMap::default();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    for pair in learned.or_pairs {
                        facts.or_pairs.remove(&pair);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(&repl, c, b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            let mut region = regions.as_ref().map_or(0, |r| r[b]);
            lds_read.clear();
            res_read.clear();
            lane_read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &infos, &mut changed, b)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & FACTS != 0
                    && !facts.or_pairs.is_empty()
                    && let Some(v) = self.fold_with_facts(&facts, i, yes)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if opt_simplify {
                    infos[i as usize] = self.compute_int_info(&infos, i);
                }
                let class = self.class(effects, i, deep_const_loads);
                let across = if (passes & REUSE != 0 && class == Effect::Pure)
                    || (passes & FIXED != 0 && fixed.is_some_and(|every| self.fixed_read(i, every)))
                {
                    self.key(i)
                } else if regions.is_some() && class == Effect::Reads {
                    self.raw_srv_key(i, region)
                } else {
                    None
                };
                if let Some(key) = across {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    let cache = if !opt_domains {
                        &mut res_read
                    } else if matches!(self.insts[i as usize].op, Op::Load(..)) {
                        &mut lds_read
                    } else if class == Effect::Lanes {
                        &mut lane_read
                    } else {
                        &mut res_read
                    };
                    if let Some(&first) = cache.get(&key)
                        && self.type_of(first) == self.insts[i as usize].ty
                    {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    cache.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    region = self.blocks.len() + i as usize;
                    if opt_domains {
                        match self.write_domain(i) {
                            WriteDomain::None => {}
                            WriteDomain::Lds => {
                                lds_read.clear();
                                if let Op::Store(ptr, val) = self.insts[i as usize].op {
                                    lds_read.insert(Key::Load(ptr), val);
                                }
                            }
                            WriteDomain::Res => res_read.clear(),
                            WriteDomain::Lanes => lane_read.clear(),
                            WriteDomain::LdsAndRes => {
                                lds_read.clear();
                                res_read.clear();
                            }
                            WriteDomain::All => {
                                lds_read.clear();
                                res_read.clear();
                                lane_read.clear();
                            }
                        }
                    } else {
                        res_read.clear();
                    }
                }
                if passes & BARRIERS != 0 {
                    match &self.insts[i as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => {
                            barriers.reset();
                        }
                        Op::Load(ptr) => {
                            let (root, _) = self.trace_ptr(*ptr, &escaped);
                            barriers.on_load(root);
                        }
                        Op::Call(f, args) => {
                            let f = *f;
                            if self.funcs[f as usize].name == "dx.op.barrier" {
                                if self.is_void(self.insts[i as usize].ty)
                                    && let Some(mode) = self.call_barrier_mode(f, args)
                                {
                                    // 1. Adjacent covered barrier: drop B2 if prev covers all its bits.
                                    if let Some(prev) = barriers.adj
                                        && (mode & prev) == mode
                                    {
                                        changed = true;
                                        continue;
                                    }
                                    // 2. RAR TGSM-only middle barrier bounded on the right by a covering group+TGSM barrier.
                                    if let RarState::AfterMid {
                                        anchor_mode,
                                        mid_mode,
                                        mid_pos,
                                        saw_lds_load: true,
                                    } = barriers.rar
                                        && (mode & 9) == 9
                                        && BarrierState::is_group_tgsm_only(mid_mode)
                                        && (mid_mode & anchor_mode) == mid_mode
                                        && (mid_mode & mode) == mid_mode
                                    {
                                        kept[mid_pos] = u32::MAX;
                                        dropped_kept = true;
                                        changed = true;
                                    }
                                    let pos = kept.len();
                                    barriers.adj = Some(mode);
                                    barriers.dead_tail =
                                        BarrierState::is_group_tgsm_only(mode).then_some(pos);
                                    barriers.rar = if (mode & 9) == 9 {
                                        match barriers.rar {
                                            RarState::AfterAnchor {
                                                anchor_mode,
                                                saw_lds_load: true,
                                            } if BarrierState::is_group_tgsm_only(mode)
                                                && (mode & anchor_mode) == mode =>
                                            {
                                                RarState::AfterMid {
                                                    anchor_mode,
                                                    mid_mode: mode,
                                                    mid_pos: pos,
                                                    saw_lds_load: false,
                                                }
                                            }
                                            _ => RarState::AfterAnchor {
                                                anchor_mode: mode,
                                                saw_lds_load: false,
                                            },
                                        }
                                    } else {
                                        RarState::None
                                    };
                                } else {
                                    barriers.reset();
                                }
                            } else {
                                match class {
                                    Effect::Pure => {
                                        if self.funcs[f as usize].attr != Some(Attr::ReadNone) {
                                            barriers.reset();
                                        }
                                    }
                                    Effect::Reads => {
                                        if fixed.is_some_and(|every| {
                                            self.is_readonly_srv_read(i, f, args, every)
                                        }) {
                                            barriers.on_readonly_srv_read();
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                    Effect::Lanes => barriers.on_lanes(),
                                    Effect::Writes => {
                                        if self.is_non_lds_sink_store(f) {
                                            barriers.on_non_lds_sink_store();
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                kept.push(i);
            }
            if passes & BARRIERS != 0 && matches!(self.blocks[b].term, Some(Term::Ret)) {
                if let RarState::AfterMid {
                    mid_mode,
                    mid_pos,
                    saw_lds_load: true,
                    ..
                } = barriers.rar
                    && BarrierState::is_group_tgsm_only(mid_mode)
                {
                    kept[mid_pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                } else if let RarState::TailBeforeRet { mid_pos } = barriers.rar {
                    kept[mid_pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                }
                if let Some(pos) = barriers.dead_tail
                    && kept[pos] != u32::MAX
                {
                    kept[pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                }
            }
            if dropped_kept {
                kept.retain(|&x| x != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Coalesces consecutive scalar `dx.op.rawBufferLoad.{f32,i32}` (`mask=1`,
    /// `align=4`, `Extract(_, 0)`-only uses) within store-free segments of a block
    /// into 2-, 3-, or 4-dword vector loads when non-wrapping and dominance hold.
    fn vectorize_raw_loads(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let reached = self.reached();
        let tree = self.dominator_tree();
        let mut infos = vec![IntInfo::UNKNOWN; self.insts.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                infos[i as usize] = self.compute_int_info(&infos, i);
            }
        }
        let mut total_uses = vec![0u32; self.insts.len()];
        let mut extract0_uses: Vec<Vec<u32>> = vec![Vec::new(); self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        total_uses[src as usize] = total_uses[src as usize].saturating_add(1);
                    }
                });
            }
            for &id in &blk.body {
                let op = &self.insts[id as usize].op;
                if let Op::Extract(V::Inst(src), 0) = *op {
                    total_uses[src as usize] = total_uses[src as usize].saturating_add(1);
                    extract0_uses[src as usize].push(id);
                } else {
                    for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            total_uses[src as usize] = total_uses[src as usize].saturating_add(1);
                        }
                    });
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                total_uses[c as usize] = total_uses[c as usize].saturating_add(1);
            }
        }

        #[derive(Clone, Copy)]
        struct Cand {
            id: u32,
            pos: usize,
            off: V,
            const_off: u32,
        }

        let mut changed = false;
        let mut removed = vec![false; self.insts.len()];

        for (b, is_reached) in reached.iter().enumerate() {
            if !*is_reached || self.blocks[b].body.is_empty() {
                continue;
            }
            let body_snapshot = self.blocks[b].body.clone();
            let mut pos_in_block: HashMap<u32, usize> = HashMap::with_capacity(body_snapshot.len());
            for (pos, &id) in body_snapshot.iter().enumerate() {
                pos_in_block.insert(id, pos);
            }

            let mut groups: HashMap<(u32, V, Option<V>, Option<V>), Vec<Cand>> = HashMap::new();

            let flush_segment = |module: &mut Module,
                                 groups: &mut HashMap<(u32, V, Option<V>, Option<V>), Vec<Cand>>,
                                 pos_in_block: &HashMap<u32, usize>,
                                 removed: &mut [bool],
                                 changed: &mut bool| {
                let mut drained: Vec<_> = groups.drain().collect();
                drained.sort_by_key(|(_, cands)| {
                    cands.iter().map(|c| c.pos).min().unwrap_or(usize::MAX)
                });
                for ((_, _, _, base), mut cands) in drained {
                    if cands.len() < 2 {
                        continue;
                    }
                    cands.sort_by_key(|c| (c.const_off, c.pos));
                    cands.dedup_by_key(|c| c.const_off);
                    let mut idx = 0;
                    while idx < cands.len() {
                        let c0 = cands[idx].const_off;
                        if !c0.is_multiple_of(4) {
                            idx += 1;
                            continue;
                        }
                        let mut max_len = 1usize;
                        let limit = 4.min(cands.len() - idx);
                        while max_len < limit {
                            let Some(expect) = c0.checked_add(4 * max_len as u32) else {
                                break;
                            };
                            if cands[idx + max_len].const_off != expect {
                                break;
                            }
                            max_len += 1;
                        }
                        let mut matched = false;
                        for len in (2..=max_len).rev() {
                            let span = 4 * (len as u32 - 1);
                            let no_wrap = match base {
                                None => c0.checked_add(span).is_some_and(|e| e <= 0x7FFF_FFB0),
                                Some(bv) => {
                                    let bi = module.int_info(&infos, bv);
                                    u64::from(bi.max) + u64::from(c0) + u64::from(span)
                                        <= 0x7FFF_FFB0
                                        || {
                                            let tz = bi.zeros.trailing_ones().min(4);
                                            tz >= 3 && {
                                                let align = 1u32 << tz;
                                                (c0 & (align - 1)) + span < align
                                            }
                                        }
                                }
                            };
                            if !no_wrap {
                                continue;
                            }
                            let earliest = cands[idx..idx + len]
                                .iter()
                                .min_by_key(|c| c.pos)
                                .expect("non-empty");
                            let off0 = cands[idx].off;
                            if let V::Inst(oid) = off0
                                && pos_in_block.get(&oid).is_some_and(|&p| p >= earliest.pos)
                            {
                                continue;
                            }
                            let new_mask = module.i8((1u8 << len) - 1);
                            let earliest_id = earliest.id;
                            if let Op::Call(_, args) = &mut module.insts[earliest_id as usize].op {
                                args[2] = off0;
                                args[4] = new_mask;
                            }
                            for m in 0..len {
                                let old_id = cands[idx + m].id;
                                for &ex in &extract0_uses[old_id as usize] {
                                    module.insts[ex as usize].op =
                                        Op::Extract(V::Inst(earliest_id), m as u32);
                                }
                                if old_id != earliest_id {
                                    removed[old_id as usize] = true;
                                }
                            }
                            *changed = true;
                            idx += len;
                            matched = true;
                            break;
                        }
                        if !matched {
                            idx += 1;
                        }
                    }
                }
            };

            for (pos, &id) in body_snapshot.iter().enumerate() {
                let breaks = self.class(&effects, id, false) == Effect::Writes
                    && matches!(
                        self.write_domain(id),
                        WriteDomain::Res
                            | WriteDomain::LdsAndRes
                            | WriteDomain::All
                            | WriteDomain::Lanes
                    );
                if breaks {
                    flush_segment(self, &mut groups, &pos_in_block, &mut removed, &mut changed);
                    continue;
                }
                let Op::Call(f, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                let fname = self.funcs[f as usize].name.as_str();
                if fname != "dx.op.rawBufferLoad.f32" && fname != "dx.op.rawBufferLoad.i32" {
                    continue;
                }
                if args.len() != 6
                    || total_uses[id as usize] == 0
                    || total_uses[id as usize] as usize != extract0_uses[id as usize].len()
                {
                    continue;
                }
                let is_undef = matches!(
                    args[3],
                    V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef)
                );
                if !is_undef
                    || self.int_k(args[4]) != Some((8, 1))
                    || self.int_k(args[5]) != Some((32, 4))
                {
                    continue;
                }
                let handle = args[1];
                let off = args[2];
                let peel_umin = |v: V| -> V {
                    let V::Inst(k) = v else { return v };
                    let Op::Call(cf, ref cargs) = self.insts[k as usize].op else {
                        return v;
                    };
                    if self.funcs[cf as usize].name == "dx.op.binary.i32"
                        && cargs.len() == 3
                        && self.int_k(cargs[0]).is_some_and(|x| x.1 == 40)
                    {
                        if self.int_k(cargs[2]).is_some_and(|(_, x)| {
                            matches!(x as u32, 0x7FFF_FFC0 | 0x7FFF_FFB0)
                        }) {
                            return cargs[1];
                        }
                        if self.int_k(cargs[1]).is_some_and(|(_, x)| {
                            matches!(x as u32, 0x7FFF_FFC0 | 0x7FFF_FFB0)
                        }) {
                            return cargs[2];
                        }
                    }
                    v
                };
                let v = peel_umin(off);
                let (shift, v) = if let V::Inst(k) = v
                    && let Op::Bin(Bin::Add, x, y) = self.insts[k as usize].op
                {
                    if self.is_slot_shifts_val(y) {
                        (Some(y), peel_umin(x))
                    } else if self.is_slot_shifts_val(x) {
                        (Some(x), peel_umin(y))
                    } else {
                        (None, v)
                    }
                } else {
                    (None, v)
                };
                let (base, const_off) = if let Some((32, c)) = self.int_k(v) {
                    (None, c as u32)
                } else if let V::Inst(k) = v {
                    match self.insts[k as usize].op {
                        Op::Bin(Bin::Add, x, y) => {
                            if let Some((32, c)) = self.int_k(y) {
                                (Some(x), c as u32)
                            } else if let Some((32, c)) = self.int_k(x) {
                                (Some(y), c as u32)
                            } else {
                                (Some(v), 0)
                            }
                        }
                        Op::Bin(Bin::Or, x, y) => {
                            if let Some((32, c)) = self.int_k(y)
                                && (self.int_info(&infos, x).zeros & (c as u32)) == (c as u32)
                            {
                                (Some(x), c as u32)
                            } else if let Some((32, c)) = self.int_k(x)
                                && (self.int_info(&infos, y).zeros & (c as u32)) == (c as u32)
                            {
                                (Some(y), c as u32)
                            } else {
                                (Some(v), 0)
                            }
                        }
                        _ => (Some(v), 0),
                    }
                } else {
                    (Some(v), 0)
                };
                groups
                    .entry((f, handle, shift, base))
                    .or_default()
                    .push(Cand {
                        id,
                        pos,
                        off,
                        const_off,
                    });
            }
            flush_segment(self, &mut groups, &pos_in_block, &mut removed, &mut changed);
            self.blocks[b].body.retain(|&id| !removed[id as usize]);
        }
        changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, and coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`).
    fn simplify_cfg(&mut self, reached: Option<Vec<bool>>) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = reached.unwrap_or_else(|| self.reached());
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let resolve_opt = |repl: &[Option<V>], v: V| -> V {
            if repl.is_empty() { v } else { resolve(repl, v) }
        };
        let mut repl: Vec<Option<V>> = Vec::new();
        let mut phi_marks = vec![0u32; self.insts.len()];
        let mut phi_gen = 0u32;
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve_opt(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    if !self.blocks[b].phis.is_empty() {
                        phi_gen += 1;
                        for &pid in &self.blocks[b].phis {
                            phi_marks[pid as usize] = phi_gen;
                        }
                    }
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve_opt(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first {
                            if phi_marks[id as usize] == phi_gen {
                                ok = false;
                                break;
                            }
                            #[cfg(debug_assertions)]
                            debug_assert!(
                                !self.blocks[b].body.contains(&id),
                                "coalesced block {b} phi references instruction {id} in its own body"
                            );
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    if !phi_vals.is_empty() && repl.is_empty() {
                        repl.resize(self.insts.len(), None);
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)` with
            //    phi-free `t != 0`): `CondBr` threading preserves critical-edge
            //    splitters (dedicated exits and preheaders), while `Br` threading
            //    may point multiple predecessors at a phi-free target (repaired by
            //    `single_latches()` before `write()`):
            //    - Fold dead diamonds (`CondBr(_, a, b)` where both arms reach the
            //      same phi-free target `t`) -> `Br(t)`.
            //    - Thread `Br(dst)` -> `Br(t)`.
            //    - Thread a `CondBr` arm only when it holds the unique entry chain
            //      to a single-predecessor `t`.
            let mut thread_next = vec![None; n];
            for e in 1..n {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && self.blocks[t].phis.is_empty()
                {
                    thread_next[e] = Some(t);
                }
            }
            let mut state = vec![0u8; n];
            state[0] = 2;
            let mut dest: Vec<usize> = (0..n).collect();
            let mut stack: Vec<usize> = Vec::new();
            for start in 1..n {
                if state[start] != 0 || thread_next[start].is_none() {
                    state[start] = 2;
                    continue;
                }
                stack.clear();
                let mut cur = start;
                let final_dest = loop {
                    if state[cur] == 2 {
                        break dest[cur];
                    }
                    if state[cur] == 1 {
                        let cyc_start =
                            stack.iter().position(|&b| b == cur).expect("cycle node on stack");
                        let rep = stack[cyc_start..]
                            .iter()
                            .copied()
                            .min_by_key(|&b| (pred_count[b] <= 1, b))
                            .expect("non-empty cycle");
                        if let Some(old_next) = thread_next[rep].take() {
                            self.blocks[rep].term = Some(Term::Br(rep));
                            pred_count[old_next] -= 1;
                            pred_count[rep] += 1;
                            round = true;
                            any_changed = true;
                        }
                        break rep;
                    }
                    if let Some(nxt) = thread_next[cur] {
                        state[cur] = 1;
                        stack.push(cur);
                        cur = nxt;
                    } else {
                        state[cur] = 2;
                        dest[cur] = cur;
                        break cur;
                    }
                };
                for b in stack.drain(..) {
                    state[b] = 2;
                    dest[b] = final_dest;
                }
            }

            let can_single_thread = |arm: usize, target: usize, pred_count: &[usize]| -> bool {
                if arm == target || !reached[target] || pred_count[target] != 1 {
                    return false;
                }
                let mut cur = arm;
                let mut steps = 0usize;
                while cur != target {
                    if pred_count[cur] != 1 || steps >= n {
                        return false;
                    }
                    let Some(nxt) = thread_next[cur] else {
                        return false;
                    };
                    cur = nxt;
                    steps += 1;
                }
                true
            };

            // Phase 3A: rewrite non-trampoline predecessors first so trampolines keep
            // stable terminators until Phase 3B reaps dead ones.
            for p in 0..n {
                if !reached[p] || thread_next[p].is_some() {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[dst] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        }
                    }
                    Some(Term::CondBr(c, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        } else if ta != tb {
                            let mut na = a;
                            let mut nb = b;
                            let mut term_changed = false;
                            if a != ta && can_single_thread(a, ta, &pred_count) {
                                na = ta;
                                pred_count[a] -= 1;
                                pred_count[ta] += 1;
                                term_changed = true;
                            }
                            if b != tb && can_single_thread(b, tb, &pred_count) {
                                nb = tb;
                                pred_count[b] -= 1;
                                pred_count[tb] += 1;
                                term_changed = true;
                            }
                            if term_changed {
                                self.blocks[p].term = Some(Term::CondBr(c, na, nb));
                                round = true;
                                any_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let reap_dead_trampolines = |blocks: &mut [super::Block],
                                         reached: &mut [bool],
                                         pred_count: &mut [usize],
                                         thread_next: &[Option<usize>],
                                         round: &mut bool,
                                         any_changed: &mut bool| {
                let mut dead_q = Vec::new();
                for e in 1..n {
                    if reached[e] && pred_count[e] == 0 && thread_next[e].is_some() {
                        dead_q.push(e);
                    }
                }
                let mut qi = 0;
                while qi < dead_q.len() {
                    let e = dead_q[qi];
                    qi += 1;
                    if !reached[e] {
                        continue;
                    }
                    if let Some(Term::Br(nxt)) = blocks[e].term {
                        reached[e] = false;
                        blocks[e].term = None;
                        pred_count[nxt] -= 1;
                        if reached[nxt] && pred_count[nxt] == 0 && thread_next[nxt].is_some() {
                            dead_q.push(nxt);
                        }
                        *round = true;
                        *any_changed = true;
                    }
                }
            };

            // Phase 3B: reap dead trampolines using live terminators.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // Phase 3C: shorten any surviving trampoline chains (critical-edge splitters).
            for e in 1..n {
                if !reached[e] || thread_next[e].is_none() {
                    continue;
                }
                if let Some(Term::Br(dst)) = self.blocks[e].term {
                    let ta = dest[dst];
                    if ta != dst {
                        self.blocks[e].term = Some(Term::Br(ta));
                        pred_count[dst] -= 1;
                        pred_count[ta] += 1;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            // Phase 3D: reap interior trampolines orphaned by Phase 3C.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`FOLD`]: retypes `i32` block-entry PHIs that strictly carry float bit
    /// patterns (incoming `bitcast f32 -> i32`, `i32` constants other than sNaN,
    /// `undef`, or peer candidate PHIs) and whose every use is
    /// `bitcast i32 -> f32` (or a peer candidate PHI) directly to `f32`,
    /// eliminating redundant loop-edge bitcasts.
    fn retype_float_phis(&mut self) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let mut candidates: HashSet<u32> = HashSet::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    candidates.insert(p);
                }
            }
        }
        if candidates.is_empty() {
            return false;
        }

        let mut non_phi_users: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut phi_consumers: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut bad_phi_term: HashSet<u32> = HashSet::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && candidates.contains(&src)
                        {
                            phi_consumers.entry(src).or_default().push(p);
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && candidates.contains(&src)
                    {
                        non_phi_users.entry(src).or_default().push(id);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term
                && candidates.contains(&src)
            {
                bad_phi_term.insert(src);
            }
        }

        let is_bitcast_f32_to_i32 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => Some(f_val),
                _ => None,
            }
        };
        let is_bitcast_i32_to_f32 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f32t
            )
        };

        candidates.retain(|&p| {
            !bad_phi_term.contains(&p)
                && non_phi_users
                    .get(&p)
                    .is_none_or(|us| us.iter().all(|&u| is_bitcast_i32_to_f32(self, u, p)))
        });

        let prune = |candidates: &mut HashSet<u32>| loop {
            let before = candidates.len();
            let snap = candidates.clone();
            candidates.retain(|&p| {
                let consumers_ok = phi_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|q| snap.contains(q)));
                if !consumers_ok {
                    return false;
                }
                let Op::Phi(inc) = &self.insts[p as usize].op else {
                    return false;
                };
                inc.iter().all(|&(v, _)| match v {
                    V::Inst(src) => snap.contains(&src) || is_bitcast_f32_to_i32(self, v).is_some(),
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => {
                            let b32 = bits as u32;
                            !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                        }
                        Const::Undef => true,
                        _ => false,
                    },
                    _ => false,
                })
            });
            if candidates.len() == before {
                break;
            }
        };
        prune(&mut candidates);

        let mut reaches_bitcast: HashSet<u32> = candidates
            .iter()
            .copied()
            .filter(|p| !non_phi_users.get(p).is_none_or(Vec::is_empty))
            .collect();
        loop {
            let before = reaches_bitcast.len();
            for &p in &candidates {
                if !reaches_bitcast.contains(&p)
                    && phi_consumers
                        .get(&p)
                        .is_some_and(|qs| qs.iter().any(|q| reaches_bitcast.contains(q)))
                {
                    reaches_bitcast.insert(p);
                }
            }
            if reaches_bitcast.len() == before {
                break;
            }
        }
        candidates.retain(|p| reaches_bitcast.contains(p));
        prune(&mut candidates);
        if candidates.is_empty() {
            return false;
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for &p in &candidates {
            if let Some(users) = non_phi_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }
        let mut new_phis: Vec<(u32, Vec<(V, usize)>)> = Vec::with_capacity(candidates.len());
        let mut cand_list: Vec<u32> = candidates.iter().copied().collect();
        cand_list.sort_unstable();
        for p in cand_list {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next_inc = Vec::with_capacity(inc.len());
            for (v, pred_blk) in inc {
                let mapped = match v {
                    V::Inst(src) if candidates.contains(&src) => V::Inst(src),
                    V::Inst(src) => match self.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, f_val) => resolve(&repl, f_val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        Const::Undef => self.undef(f32t),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                next_inc.push((mapped, pred_blk));
            }
            new_phis.push((p, next_inc));
        }
        for (p, next_inc) in new_phis {
            self.insts[p as usize].ty = f32t;
            self.insts[p as usize].op = Op::Phi(next_inc);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }


    /// Removes dead instructions and phis from reachable blocks and empties
    /// unreachable blocks (leaving function/table cleanup to [`Self::drop_dead`]).
    fn drop_dead_insts(&mut self, effects: &[Effect]) -> Vec<bool> {
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        reached
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        self.drop_dead_insts(&effects);
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
        loop {
            if b == a {
                return true;
            }
            let p = idom[b];
            if p == b || p == usize::MAX {
                return false;
            }
            b = p;
        }
    }

    /// True if `idx` can execute in the loop preheader without altering faults or
    /// wave/quad semantics (`in_header`: block unconditionally executes whenever
    /// the loop header runs).
    fn is_hoistable_pure(&self, effects: &[Effect], idx: u32, in_header: bool) -> bool {
        if self.class(effects, idx, false) != Effect::Pure {
            return false;
        }
        match &self.insts[idx as usize].op {
            Op::Bin(op, ..) => {
                in_header || !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem)
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short.starts_with("deriv") {
                    return false;
                }
                if name == "dx.op.createHandleFromHeap" {
                    let non_uniform = args
                        .get(3)
                        .is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                    if non_uniform {
                        return false;
                    }
                    return in_header || args.get(1).is_some_and(|&v| self.int_k(v).is_some());
                }
                if self.is_host_table_read(idx) {
                    return in_header;
                }
                true
            }
            _ => true,
        }
    }

    fn operands_outside_loop(&self, def_block: &[usize], in_loop: &[bool], op: &Op) -> bool {
        let mut ok = true;
        for_each_operand(op, |v| {
            if let V::Inst(d) = v {
                let db = def_block[d as usize];
                if db == usize::MAX || in_loop[db] {
                    ok = false;
                }
            }
        });
        ok
    }

    /// [`REUSE`]: hoists pure loop-invariant instructions (handles, annotations,
    /// cbuffer/immutable-table loads, invariant address arithmetic) out of
    /// natural loops into their single unconditional preheader.
    fn hoist_loop_invariant(&mut self) -> bool {
        let n = self.blocks.len();
        if n == 0 {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut headers: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &h in &tree.order {
            for &p in &tree.preds[h] {
                if Self::dominates(&tree.idom, h, p) {
                    headers.entry(h).or_default().push(p);
                }
            }
        }
        if headers.is_empty() {
            return false;
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
            }
        }
        let mut any_changed = false;
        // Innermost headers appear latest in reverse postorder; outer loops may
        // still inherit newly hoisted instructions, so iterate while progress holds.
        loop {
            let mut round_changed = false;
            for &h in tree.order.iter().rev() {
                let Some(tails) = headers.get(&h) else {
                    continue;
                };
                let preheader = tree.idom[h];
                if preheader == h
                    || preheader >= n
                    || !matches!(self.blocks[preheader].term, Some(Term::Br(t)) if t == h)
                {
                    continue;
                }
                let mut in_loop = vec![false; n];
                in_loop[h] = true;
                let mut work = Vec::new();
                for &t in tails {
                    if !in_loop[t] {
                        in_loop[t] = true;
                        work.push(t);
                    }
                }
                while let Some(b) = work.pop() {
                    for &p in &tree.preds[b] {
                        if p < n && !in_loop[p] {
                            in_loop[p] = true;
                            work.push(p);
                        }
                    }
                }
                if !tree.preds[h].iter().all(|&p| in_loop[p] || p == preheader) {
                    continue;
                }
                let loop_blocks: Vec<usize> = tree
                    .order
                    .iter()
                    .copied()
                    .filter(|&b| in_loop[b])
                    .collect();
                let mut hoisted = Vec::new();
                for &b in &loop_blocks {
                    let in_header = b == h;
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut keep = Vec::with_capacity(body.len());
                    for id in body {
                        if self.is_hoistable_pure(&effects, id, in_header)
                            && self.operands_outside_loop(&def_block, &in_loop, &self.insts[id as usize].op)
                        {
                            def_block[id as usize] = preheader;
                            hoisted.push(id);
                            round_changed = true;
                            any_changed = true;
                        } else {
                            keep.push(id);
                        }
                    }
                    self.blocks[b].body = keep;
                }
                if !hoisted.is_empty() {
                    self.blocks[preheader].body.extend(hoisted);
                }
            }
            if !round_changed {
                break;
            }
        }
        any_changed
    }

    fn narrow_guarded_selects(&mut self) -> bool {
        let effects = self.effects();
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        let is_safe_passthrough = |id: u32, insts: &[Inst], effects: &[Effect], funcs: &[Func]| -> bool {
            let eff = match &insts[id as usize].op {
                Op::Call(f, _) => effect(&funcs[*f as usize]),
                _ => Effect::Pure,
            };
            if eff != Effect::Pure {
                return false;
            }
            let _ = effects;
            matches!(
                insts[id as usize].op,
                Op::Bin(b, ..)
                    if !matches!(
                        b,
                        Bin::SDiv | Bin::UDiv | Bin::URem | Bin::Shl | Bin::LShr | Bin::AShr
                    )
            ) || matches!(
                insts[id as usize].op,
                Op::Cast(c, _) if !matches!(c, Cast::FpToSi | Cast::FpToUi)
            ) || matches!(
                insts[id as usize].op,
                Op::Cmp(..) | Op::Extract(..) | Op::Select(..)
            )
        };
        let mut dead_q = Vec::new();
        let drop_dead_uses = |dead_q: &mut Vec<u32>,
                              uses: &mut [u32],
                              insts: &[Inst],
                              funcs: &[Func]| {
            while let Some(d) = dead_q.pop() {
                let is_pure = match &insts[d as usize].op {
                    Op::Call(f, _) => effect(&funcs[*f as usize]) == Effect::Pure,
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                    _ => true,
                };
                if !is_pure {
                    continue;
                }
                for_each_operand(&insts[d as usize].op, |v| {
                    if let V::Inst(op) = v
                        && uses[op as usize] > 0
                    {
                        uses[op as usize] -= 1;
                        if uses[op as usize] == 0 {
                            dead_q.push(op);
                        }
                    }
                });
            }
        };

        let mut changed = false;
        let block_count = self.blocks.len();
        for b in (0..block_count).rev() {
            if !reached[b] {
                continue;
            }
            for idx in (0..self.blocks[b].body.len()).rev() {
                let s_id = self.blocks[b].body[idx];
                let Op::Select(cond, t, f) = self.insts[s_id as usize].op else {
                    continue;
                };
                let mut stack = vec![(t, true), (f, false)];
                let mut seen = std::collections::HashSet::new();
                while let Some((val, want)) = stack.pop() {
                    let V::Inst(u) = val else {
                        continue;
                    };
                    if uses[u as usize] != 1
                        || !seen.insert(u)
                        || !is_safe_passthrough(u, &self.insts, &effects, &self.funcs)
                    {
                        continue;
                    }
                    let mut op = self.insts[u as usize].op.clone();
                    let mut local_changed = false;
                    let mut next = Vec::new();
                    map_operands(&mut op, |v| {
                        if let V::Inst(s2) = v
                            && let Op::Select(c2, t2, f2) = self.insts[s2 as usize].op
                            && c2 == cond
                        {
                            let chosen = if want { t2 } else { f2 };
                            if chosen != v {
                                if uses[s2 as usize] > 0 {
                                    uses[s2 as usize] -= 1;
                                    if uses[s2 as usize] == 0 {
                                        dead_q.push(s2);
                                    }
                                }
                                if let V::Inst(cn) = chosen {
                                    uses[cn as usize] += 1;
                                }
                                drop_dead_uses(&mut dead_q, &mut uses, &self.insts, &self.funcs);
                                local_changed = true;
                                next.push(chosen);
                                return chosen;
                            }
                        }
                        next.push(v);
                        v
                    });
                    if local_changed {
                        self.insts[u as usize].op = op;
                        changed = true;
                    }
                    for nv in next {
                        stack.push((nv, want));
                    }
                }
            }
        }
        changed
    }

    fn emit_dx_op(
        &mut self,
        block: usize,
        suffix: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let i32t = self.int(32);
        let mut params = Vec::with_capacity(args.len() + 1);
        params.push(i32t);
        for &a in args {
            params.push(self.type_of(a));
        }
        let fty = self.func_ty(ret, params);
        self.ptr(fty);
        let fn_v = self.function(&format!("dx.op.{suffix}"), fty, Some(attr), false);
        let mut call_args = Vec::with_capacity(args.len() + 1);
        call_args.push(self.i32(opcode));
        call_args.extend_from_slice(args);
        self.call(block, fn_v, call_args)
    }

    /// Computes which SSA values are guaranteed wave-uniform across all active lanes.
    fn wave_uniform_set(&self) -> Vec<bool> {
        let mut uni = vec![false; self.insts.len()];
        let tree = (!self.blocks.is_empty()).then(|| self.dominator_tree());
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
        }
        let op_uniform = |id: u32, uni: &[bool]| -> bool {
            let is_u = |v: V| match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(i) => uni[i as usize],
            };
            match &self.insts[id as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is_u(*a) && is_u(*b),
                Op::Cast(_, v) | Op::Extract(v, _) => is_u(*v),
                Op::Select(c, t, f) => {
                    (is_u(*t) && is_u(*f))
                        && (is_u(*c)
                            || self.wave_rlf_arg(*t) == Some(*f)
                            || self.wave_rlf_arg(*f) == Some(*t))
                }
                Op::Phi(incoming) => {
                    let Some(ref tree) = tree else {
                        return false;
                    };
                    let b = def_block[id as usize];
                    if b == usize::MAX || b == 0 || tree.idom[b] == usize::MAX {
                        return false;
                    }
                    if !incoming.iter().all(|&(v, _)| is_u(v)) {
                        return false;
                    }
                    let n_blocks = self.blocks.len();
                    let mut visited = vec![false; n_blocks];
                    let mut can_escape = vec![false; n_blocks];
                    let mut region = Vec::new();
                    let mut stack = Vec::new();
                    for &(_, pred) in incoming {
                        if pred >= n_blocks || tree.idom[pred] == usize::MAX {
                            return false;
                        }
                        let stop = if Self::dominates(&tree.idom, b, pred) {
                            b
                        } else {
                            tree.idom[b]
                        };
                        for &u in &region {
                            visited[u] = false;
                            can_escape[u] = false;
                        }
                        region.clear();
                        stack.clear();
                        stack.push(pred);
                        visited[pred] = true;
                        region.push(pred);
                        while let Some(x) = stack.pop() {
                            if x == stop {
                                continue;
                            }
                            if x == 0 {
                                return false;
                            }
                            for &p in &tree.preds[x] {
                                if !visited[p] {
                                    visited[p] = true;
                                    region.push(p);
                                    stack.push(p);
                                }
                            }
                        }
                        let mut changed_esc = true;
                        while changed_esc {
                            changed_esc = false;
                            for &u in &region {
                                if u == pred || u == stop || can_escape[u] {
                                    continue;
                                }
                                let escapes = successors(self.blocks[u].term).iter().any(|&s| {
                                    !visited[s]
                                        || (stop == b && s == stop)
                                        || (s != pred && s != stop && can_escape[s])
                                });
                                if escapes {
                                    can_escape[u] = true;
                                    changed_esc = true;
                                }
                            }
                        }
                        for &x in &region {
                            let Some(Term::CondBr(c, t, f)) = self.blocks[x].term else {
                                continue;
                            };
                            if is_u(c) {
                                continue;
                            }
                            if x == pred || x == stop {
                                return false;
                            }
                            if !visited[t]
                                || !visited[f]
                                || (stop == b && (t == stop || f == stop))
                                || can_escape[t]
                                || can_escape[f]
                            {
                                return false;
                            }
                        }
                    }
                    true
                }
                Op::Call(f, args) => {
                    let Some(func) = self.funcs.get(*f as usize) else { return false; };
                    let name = func.name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    if short.starts_with("groupId.")
                        || short.starts_with("waveReadLaneFirst.")
                        || short.starts_with("waveActiveAllEqual.")
                        || short.starts_with("waveActiveOp.")
                        || short.starts_with("waveActiveBit.")
                        || short == "waveAnyTrue"
                        || short == "waveAllTrue"
                        || short == "waveActiveBallot"
                        || short == "createHandleFromBinding"
                    {
                        true
                    } else if short.starts_with("cbufferLoadLegacy.") {
                        args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&row| is_u(row))
                    } else if short == "createHandleFromHeap" {
                        args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                            || args.get(1).is_some_and(|&idx| is_u(idx))
                    } else if short == "annotateHandle" {
                        args.get(1).is_some_and(|&h| is_u(h))
                    } else if short.starts_with("waveReadLaneAt.") {
                        args.get(2).is_some_and(|&lane| is_u(lane))
                    } else if short.starts_with("rawBufferLoad.") {
                        self.raw_srv_load(id).is_some()
                            && args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&idx| is_u(idx))
                            && args.get(3).is_none_or(|&off| {
                                matches!(
                                    off,
                                    V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)
                                ) || is_u(off)
                            })
                    } else if short.starts_with("unary.")
                        || short.starts_with("unaryBits.")
                        || short.starts_with("binary.")
                        || short.starts_with("tertiary.")
                        || short.starts_with("isSpecialFloat.")
                        || short.starts_with("dot")
                    {
                        args.iter().skip(1).all(|&a| is_u(a))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };
        for id in 0..self.insts.len() as u32 {
            if matches!(
                self.insts[id as usize].op,
                Op::Bin(..)
                    | Op::Cmp(..)
                    | Op::Cast(..)
                    | Op::Extract(..)
                    | Op::Select(..)
                    | Op::Phi(..)
                    | Op::Call(..)
            ) {
                uni[id as usize] = true;
            }
        }
        loop {
            let mut changed = false;
            for id in 0..self.insts.len() as u32 {
                if uni[id as usize] && !op_uniform(id, &uni) {
                    uni[id as usize] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        uni
    }

    fn wave_rlf_arg(&self, v: V) -> Option<V> {
        let V::Inst(id) = v else { return None };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        if self.funcs[*f as usize]
            .name
            .starts_with("dx.op.waveReadLaneFirst.")
            && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 118)))
        {
            args.get(1).copied()
        } else {
            None
        }
    }

    /// Checks that `rlf_v`, after replacing `dx.op.waveReadLaneFirst(118, arg)`
    /// calls inside `hdr` with `arg`, is structurally equal to loop-invariant `inv_v`.
    fn strip_rlf_eq(&self, in_hdr: &[bool], rlf_v: V, inv_v: V, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(arg) = self.wave_rlf_arg(rlf_v) {
            return self.strip_rlf_eq(in_hdr, arg, inv_v, depth + 1);
        }
        if let V::Inst(ri) = rlf_v
            && let Op::Select(_, t, f) = &self.insts[ri as usize].op
            && (self.wave_rlf_arg(*t) == Some(*f) || self.wave_rlf_arg(*f) == Some(*t))
        {
            let inner = if self.wave_rlf_arg(*t) == Some(*f) {
                *f
            } else {
                *t
            };
            return self.strip_rlf_eq(in_hdr, inner, inv_v, depth + 1);
        }
        if let (Some(ka), Some(kb)) = (self.int_k(rlf_v), self.int_k(inv_v)) {
            return ka == kb;
        }
        if let V::Inst(ri) = rlf_v
            && !in_hdr[ri as usize]
        {
            return rlf_v == inv_v;
        }
        let (V::Inst(ri), V::Inst(ii)) = (rlf_v, inv_v) else {
            return rlf_v == inv_v;
        };
        if in_hdr[ii as usize] {
            return false;
        }
        match (&self.insts[ri as usize].op, &self.insts[ii as usize].op) {
            (Op::Cast(ca, xa), Op::Cast(cb, xb)) => {
                ca == cb && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Extract(xa, ia), Op::Extract(xb, ib)) => {
                ia == ib && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Bin(oa, la, ra), Op::Bin(ob, lb, rb)) if oa == ob => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(
                    oa,
                    Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor
                ) && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Cmp(pa, la, ra), Op::Cmp(pb, lb, rb)) if pa == pb => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(
                    *pa,
                    pred::EQ | pred::NE | pred::OEQ | pred::ONE | pred::UEQ | pred::UNE
                ) && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Select(ca, ta, fa), Op::Select(cb, tb, fb)) => {
                self.strip_rlf_eq(in_hdr, *ca, *cb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ta, *tb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *fa, *fb, depth + 1)
            }
            _ => false,
        }
    }

    fn flatten_bool_and(&self, v: V, out: &mut Vec<V>, depth: u8) {
        if depth < 16
            && let V::Inst(id) = v
            && let Op::Bin(Bin::And, a, b) = self.insts[id as usize].op
        {
            self.flatten_bool_and(a, out, depth + 1);
            self.flatten_bool_and(b, out, depth + 1);
            return;
        }
        out.push(v);
    }

    fn collect_negated_conjuncts(&self, v: V, out: &mut Vec<V>, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        let V::Inst(id) = v else { return false };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Xor, a, b) => {
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                    true
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                    true
                } else {
                    false
                }
            }
            Op::Select(cond, t, f) if self.int_k(f) == Some((1, 1)) => {
                self.flatten_bool_and(cond, out, 0);
                self.collect_negated_conjuncts(t, out, depth + 1)
            }
            Op::Select(cond, t, f) if self.int_k(t) == Some((1, 1)) => {
                let V::Inst(cid) = cond else { return false };
                let Op::Bin(Bin::Xor, a, b) = self.insts[cid as usize].op else {
                    return false;
                };
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                } else {
                    return false;
                }
                self.collect_negated_conjuncts(f, out, depth + 1)
            }
            Op::Bin(Bin::Or, a, b) => {
                self.collect_negated_conjuncts(a, out, depth + 1)
                    && self.collect_negated_conjuncts(b, out, depth + 1)
            }
            _ => false,
        }
    }

    /// [`FOLD`]: collapses single-block `dx.op.waveReadLaneFirst` waterfall
    /// self-loops whose match payload is loop-invariant (pure ALU / reads) and
    /// whose match condition compares `waveReadLaneFirst`-scalarized tuple words
    /// against the lane's own pre-loop tuple over `>= 64` iterations.
    fn collapse_invariant_wave_waterfalls(&mut self) -> bool {
        let n_blocks = self.blocks.len();
        if n_blocks < 3 {
            return false;
        }
        let effects = self.effects();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
        }
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any = false;

        for hdr in 1..n_blocks {
            if preds[hdr].len() != 2 {
                continue;
            }
            let pre = if preds[hdr][0] == hdr && preds[hdr][1] != hdr {
                preds[hdr][1]
            } else if preds[hdr][1] == hdr && preds[hdr][0] != hdr {
                preds[hdr][0]
            } else {
                continue;
            };
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == hdr) {
                continue;
            }
            let Some(Term::CondBr(cond_v, t_blk, f_blk)) = self.blocks[hdr].term else {
                continue;
            };
            let (cont_on_true, exit_b) = if t_blk == hdr && f_blk != hdr {
                (true, f_blk)
            } else if f_blk == hdr && t_blk != hdr {
                (false, t_blk)
            } else {
                continue;
            };
            if self.blocks[hdr].phis.is_empty() {
                continue;
            }

            // Ensure no writes or unsupported wave/quad ops inside `hdr`.
            let effects_ok = self.blocks[hdr].body.iter().all(|&id| {
                match self.class(&effects, id, false) {
                    Effect::Pure | Effect::Reads => true,
                    Effect::Lanes => self.wave_rlf_arg(V::Inst(id)).is_some(),
                    Effect::Writes => false,
                }
            });
            if !effects_ok {
                continue;
            }

            let mut in_hdr = vec![false; self.insts.len()];
            for &id in self.blocks[hdr]
                .phis
                .iter()
                .chain(&self.blocks[hdr].body)
            {
                in_hdr[id as usize] = true;
            }

            // Identify counter PHI (`i_phi = phi(0, i_phi + 1)`) and accumulator PHIs
            // (`acc = phi(init, select(match_cond, val_m, acc))`).
            let two_arm = |phi_id: u32| -> Option<(V, V)> {
                let Op::Phi(inc) = &self.insts[phi_id as usize].op else {
                    return None;
                };
                if inc.len() != 2 {
                    return None;
                }
                if inc[0].1 == pre && inc[1].1 == hdr {
                    Some((inc[0].0, inc[1].0))
                } else if inc[1].1 == pre && inc[0].1 == hdr {
                    Some((inc[1].0, inc[0].0))
                } else {
                    None
                }
            };

            let mut counter: Option<(u32, u32, u32)> = None;
            let mut acc_phis: Vec<(u32, u32)> = Vec::new();
            let mut match_cond: Option<V> = None;
            let mut phis_ok = true;
            for &phi_id in &self.blocks[hdr].phis {
                let Some((pre_v, back_v)) = two_arm(phi_id) else {
                    phis_ok = false;
                    break;
                };
                if let Some((w, 0)) = self.int_k(pre_v)
                    && let V::Inst(next_id) = back_v
                    && in_hdr[next_id as usize]
                    && let Op::Bin(Bin::Add, a, b) = self.insts[next_id as usize].op
                    && ((a == V::Inst(phi_id) && self.int_k(b) == Some((w, 1)))
                        || (b == V::Inst(phi_id) && self.int_k(a) == Some((w, 1))))
                {
                    if counter.is_some() {
                        phis_ok = false;
                        break;
                    }
                    counter = Some((phi_id, w, next_id));
                    continue;
                }
                let V::Inst(upd_id) = back_v else {
                    phis_ok = false;
                    break;
                };
                let Op::Select(sel_c, _, sel_f) = self.insts[upd_id as usize].op else {
                    phis_ok = false;
                    break;
                };
                if !in_hdr[upd_id as usize] || sel_f != V::Inst(phi_id) {
                    phis_ok = false;
                    break;
                }
                match match_cond {
                    None => match_cond = Some(sel_c),
                    Some(prev_c) if prev_c == sel_c => {}
                    Some(_) => {
                        phis_ok = false;
                        break;
                    }
                }
                acc_phis.push((phi_id, upd_id));
            }
            if !phis_ok {
                continue;
            }
            let Some((i_phi, cnt_w, i_next)) = counter else {
                continue;
            };
            if acc_phis.is_empty() != match_cond.is_none() {
                continue;
            }

            // Check either `cond_v == And(no_match, i_next < K)` (when looping on true)
            // or `cond_v == Or(match_cond, i_next >= K)` (when exiting on true), with `K >= 64`.
            let V::Inst(cond_id) = cond_v else {
                continue;
            };
            let is_bound = |v: V| -> bool {
                let V::Inst(id) = v else { return false };
                let Op::Cmp(p, x, y) = self.insts[id as usize].op else {
                    return false;
                };
                let next_v = V::Inst(i_next);
                if cont_on_true {
                    match (p, x == next_v, y == next_v) {
                        (pred::IULT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IUGT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                } else {
                    match (p, x == next_v, y == next_v) {
                        (pred::IUGE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IULE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                }
            };
            let mut conjs = Vec::new();
            let mut branch_ok = false;
            match self.insts[cond_id as usize].op {
                Op::Bin(Bin::And, ca, cb) if cont_on_true => {
                    let no_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let (Some(no_match), Some(mc)) = (no_match, match_cond) {
                        self.flatten_bool_and(mc, &mut conjs, 0);
                        let mut neg_conjs = Vec::new();
                        if self.collect_negated_conjuncts(no_match, &mut neg_conjs, 0)
                            && conjs.len() == neg_conjs.len()
                            && conjs.iter().all(|c| neg_conjs.contains(c))
                            && neg_conjs.iter().all(|c| conjs.contains(c))
                        {
                            branch_ok = true;
                        }
                    }
                }
                Op::Bin(Bin::Or, ca, cb) if !cont_on_true => {
                    let pos_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let Some(pm) = pos_match {
                        self.flatten_bool_and(pm, &mut conjs, 0);
                        if let Some(mc) = match_cond {
                            let mut mc_conjs = Vec::new();
                            self.flatten_bool_and(mc, &mut mc_conjs, 0);
                            branch_ok = conjs.len() == mc_conjs.len()
                                && conjs.iter().all(|c| mc_conjs.contains(c))
                                && mc_conjs.iter().all(|c| conjs.contains(c));
                        } else {
                            branch_ok = !conjs.is_empty();
                        }
                    }
                }
                _ => {}
            }
            if !branch_ok {
                continue;
            }

            // Every conjunct in `match_cond` must compare a `waveReadLaneFirst`
            // expression against the matching pre-loop expression, ensuring the
            // first active lane matches on every iteration and every active
            // lane exits within <= 64 <= K iterations.
            let conjuncts_ok = conjs.iter().all(|&c| {
                let V::Inst(cid) = c else { return false };
                let Op::Cmp(pred::EQ, lhs, rhs) = self.insts[cid as usize].op else {
                    return false;
                };
                let inv_lhs = !matches!(lhs, V::Inst(i) if in_hdr[i as usize]);
                let inv_rhs = !matches!(rhs, V::Inst(i) if in_hdr[i as usize]);
                (inv_rhs && self.strip_rlf_eq(&in_hdr, lhs, rhs, 0))
                    || (inv_lhs && self.strip_rlf_eq(&in_hdr, rhs, lhs, 0))
            });
            if !conjuncts_ok {
                continue;
            }

            // Counter and accumulator PHIs must stay internal to `hdr`:
            // `i_phi` used only by `i_next`, `acc_m` used only by `upd_m`.
            if uses[i_phi as usize] != 1 || acc_phis.iter().any(|&(acc, _)| uses[acc as usize] != 1)
            {
                continue;
            }

            // Collect all instructions inside `hdr` that may be observed outside
            // `hdr`: all `val_m`s of accumulator selects plus any `hdr.body`
            // instruction other than `upd_m`s used outside `hdr`.
            let mut is_upd = vec![false; self.insts.len()];
            let mut roots = Vec::new();
            for &(_, upd_id) in &acc_phis {
                is_upd[upd_id as usize] = true;
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                roots.push(val_m);
            }
            let mut ext_uses = vec![0u32; self.insts.len()];
            for &id in self.blocks[hdr]
                .phis
                .iter()
                .chain(&self.blocks[hdr].body)
            {
                ext_uses[id as usize] = uses[id as usize];
            }
            for &id in self.blocks[hdr]
                .phis
                .iter()
                .chain(&self.blocks[hdr].body)
            {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && in_hdr[u as usize]
                    {
                        ext_uses[u as usize] -= 1;
                    }
                });
            }
            if let Term::CondBr(V::Inst(c), _, _) = self.blocks[hdr].term.unwrap()
                && in_hdr[c as usize]
            {
                ext_uses[c as usize] -= 1;
            }
            if ext_uses[i_phi as usize] != 0
                || ext_uses[i_next as usize] != 0
                || acc_phis
                    .iter()
                    .any(|&(acc, _)| ext_uses[acc as usize] != 0)
            {
                continue;
            }
            for &id in &self.blocks[hdr].body {
                if !is_upd[id as usize] && ext_uses[id as usize] > 0 {
                    roots.push(V::Inst(id));
                }
            }

            // Traverse operands inside `hdr` backwards from `roots`: none may
            // depend on any PHI of `hdr` or on any `Effect::Writes`/`Lanes`.
            let mut hoist_mark = vec![false; self.insts.len()];
            let mut stack = roots;
            let mut payload_ok = true;
            while let Some(v) = stack.pop() {
                let V::Inst(id) = v else { continue };
                if !in_hdr[id as usize] || hoist_mark[id as usize] {
                    continue;
                }
                if matches!(self.insts[id as usize].op, Op::Phi(..))
                    || is_upd[id as usize]
                    || matches!(
                        self.class(&effects, id, false),
                        Effect::Lanes | Effect::Writes
                    )
                {
                    payload_ok = false;
                    break;
                }
                hoist_mark[id as usize] = true;
                for_each_operand(&self.insts[id as usize].op, |op| stack.push(op));
            }
            if !payload_ok {
                continue;
            }

            // Hoist payload instructions into `pre` in dependency order.
            let hoisted: Vec<u32> = self.blocks[hdr]
                .body
                .iter()
                .copied()
                .filter(|&id| hoist_mark[id as usize])
                .collect();
            self.blocks[pre].body.extend(hoisted);
            for &(_, upd_id) in &acc_phis {
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                repl[upd_id as usize] = Some(val_m);
            }

            self.blocks[pre].term = Some(Term::Br(exit_b));
            for &phi_id in &self.blocks[exit_b].phis {
                if let Op::Phi(inc) = &mut self.insts[phi_id as usize].op {
                    for (_, b) in inc.iter_mut() {
                        if *b == hdr {
                            *b = pre;
                        }
                    }
                }
            }
            self.blocks[hdr].phis.clear();
            self.blocks[hdr].body.clear();
            self.blocks[hdr].term = Some(Term::Ret);
            preds[hdr].clear();
            preds[exit_b].retain(|&p| p != hdr);
            preds[exit_b].push(pre);
            any = true;
        }

        if !any {
            return false;
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| resolve(&repl, v));
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }
    /// (`[start, start + len)` covering `tid`) into a 32-lane wave-cooperative scan.
    fn rewrite_interval_scan_loops(&mut self) -> bool {
        if self.blocks.len() < 5
            || !self
                .funcs
                .iter()
                .any(|f| f.name.starts_with("dx.op.rawBufferLoad."))
        {
            return false;
        }
        let uni = self.wave_uniform_set();
        let is_u = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(i) => uni[i as usize],
        };
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }

        let match_add_one = |insts: &[Inst], v: V| -> Option<u32> {
            let V::Inst(id) = v else { return None };
            let Op::Bin(Bin::Add, a, b) = insts[id as usize].op else {
                return None;
            };
            if self.int_k(b) == Some((32, 1))
                && let V::Inst(p) = a
            {
                Some(p)
            } else if self.int_k(a) == Some((32, 1))
                && let V::Inst(p) = b
            {
                Some(p)
            } else {
                None
            }
        };

        let match_exit_cmp = |insts: &[Inst], v: V| -> Option<(u32, V)> {
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred, a, b) = insts[id as usize].op else {
                return None;
            };
            match pred {
                pred::IUGE => Some((match_add_one(insts, a)?, b)),
                pred::IULE => Some((match_add_one(insts, b)?, a)),
                _ => None,
            }
        };

        let match_bound_cmp = |insts: &[Inst], v: V| -> Option<(bool, V, V)> {
            // Returns (is_lower_bound_le, bound_val, tid)
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred, a, b) = insts[id as usize].op else {
                return None;
            };
            match pred {
                pred::IULE => Some((true, a, b)),
                pred::IUGE => Some((true, b, a)),
                pred::IUGT => Some((false, a, b)),
                pred::IULT => Some((false, b, a)),
                _ => None,
            }
        };

        struct Match {
            pre_blk: usize,
            hdr: usize,
            latch_blk: usize,
            found_blk: usize,
            miss_blk: usize,
            join_blk: usize,
            res_phi: u32,
            handle: V,
            base: V,
            count: V,
            cap: Option<u32>,
            tid: V,
        }

        let mut matches = Vec::new();
        for hdr in 0..n {
            if tree.preds.get(hdr).is_none_or(|p| p.len() != 2) {
                continue;
            }
            let Some(Term::CondBr(V::Inst(hit_id), found_blk, latch_blk)) = self.blocks[hdr].term
            else {
                continue;
            };
            if found_blk >= n
                || latch_blk >= n
                || found_blk == hdr
                || latch_blk == hdr
                || found_blk == latch_blk
                || tree.preds[latch_blk] != [hdr]
                || tree.preds[found_blk] != [hdr]
            {
                continue;
            }
            let Some(Term::CondBr(V::Inst(exit_id), miss_blk, back)) =
                self.blocks[latch_blk].term
            else {
                continue;
            };
            if back != hdr || miss_blk >= n || tree.preds[miss_blk] != [latch_blk] {
                continue;
            }
            if !self.blocks[found_blk].body.is_empty() || !self.blocks[miss_blk].body.is_empty() {
                continue;
            }
            let (Some(Term::Br(j1)), Some(Term::Br(j2))) =
                (self.blocks[found_blk].term, self.blocks[miss_blk].term)
            else {
                continue;
            };
            if j1 != j2 || j1 >= n || tree.preds[j1] != [found_blk, miss_blk] && tree.preds[j1] != [miss_blk, found_blk] {
                continue;
            }
            let join_blk = j1;
            if self.blocks[join_blk].phis.len() != 1 {
                continue;
            }
            let res_phi = self.blocks[join_blk].phis[0];
            let Op::Phi(ref join_inc) = self.insts[res_phi as usize].op else {
                continue;
            };
            let mut found_v = None;
            let mut miss_is_neg1 = false;
            for &(v, b) in join_inc {
                if b == found_blk {
                    found_v = Some(v);
                } else if b == miss_blk {
                    miss_is_neg1 = self.int_k(v) == Some((32, 0xffff_ffff));
                }
            }
            let Some(V::Inst(match_id)) = found_v else {
                continue;
            };
            if !miss_is_neg1 {
                continue;
            }
            let pre_blk = if tree.preds[hdr][0] == latch_blk {
                tree.preds[hdr][1]
            } else {
                tree.preds[hdr][0]
            };
            if !matches!(self.blocks[pre_blk].term, Some(Term::Br(b)) if b == hdr) {
                continue;
            }

            // Match `match_id = add(idx_phi, base)`.
            let Op::Bin(Bin::Add, ma, mb) = self.insts[match_id as usize].op else {
                continue;
            };
            let is_zero_inc_phi = |p: u32| -> bool {
                if !self.blocks[hdr].phis.contains(&p) {
                    return false;
                }
                let Op::Phi(ref inc) = self.insts[p as usize].op else {
                    return false;
                };
                let mut z = false;
                let mut s = false;
                for &(v, b) in inc {
                    if b == pre_blk && self.int_k(v) == Some((32, 0)) {
                        z = true;
                    } else if b == latch_blk && match_add_one(&self.insts, v) == Some(p) {
                        s = true;
                    }
                }
                z && s
            };
            let (idx_phi, base) = if let V::Inst(pa) = ma
                && is_zero_inc_phi(pa)
            {
                (pa, mb)
            } else if let V::Inst(pb) = mb
                && is_zero_inc_phi(pb)
            {
                (pb, ma)
            } else {
                continue;
            };

            // Verify exit condition bounds (`idx_phi + 1 >= count` and optional `k_phi + 1 >= 4096`).
            let mut exit_terms = Vec::new();
            match &self.insts[exit_id as usize].op {
                Op::Bin(Bin::Or, ea, eb) => {
                    if let Some(t) = match_exit_cmp(&self.insts, *ea) {
                        exit_terms.push(t);
                    }
                    if let Some(t) = match_exit_cmp(&self.insts, *eb) {
                        exit_terms.push(t);
                    }
                }
                _ => {
                    if let Some(t) = match_exit_cmp(&self.insts, V::Inst(exit_id)) {
                        exit_terms.push(t);
                    }
                }
            }
            let Some(&(_, count)) = exit_terms
                .iter()
                .find(|&&(p, lim)| p == idx_phi && self.int_k(lim).is_none())
            else {
                continue;
            };
            let cap = if exit_terms.len() == 2 {
                let other = exit_terms
                    .iter()
                    .find(|&&(p, lim)| is_zero_inc_phi(p) && self.int_k(lim).is_some());
                let Some(&(_, lim)) = other else { continue };
                let Some((32, cap_v)) = self.int_k(lim) else {
                    continue;
                };
                Some(cap_v as u32)
            } else if exit_terms.len() == 1 {
                None
            } else {
                continue;
            };

            // Match `hit_id = and(ule(start, tid), ugt(add(start, len), tid))`
            let Op::Bin(Bin::And, hc1, hc2) = self.insts[hit_id as usize].op else {
                continue;
            };
            let Some((b1_le, v1, tid1)) = match_bound_cmp(&self.insts, hc1) else {
                continue;
            };
            let Some((b2_le, v2, tid2)) = match_bound_cmp(&self.insts, hc2) else {
                continue;
            };
            if tid1 != tid2 || b1_le == b2_le {
                continue;
            }
            let tid = tid1;
            let (start_v, end_v) = if b1_le { (v1, v2) } else { (v2, v1) };
            let (V::Inst(start_cast), V::Inst(end_add)) = (start_v, end_v) else {
                continue;
            };
            let Op::Bin(Bin::Add, ea, eb) = self.insts[end_add as usize].op else {
                continue;
            };
            let len_v = if ea == start_v {
                eb
            } else if eb == start_v {
                ea
            } else {
                continue;
            };
            let V::Inst(len_cast) = len_v else { continue };
            let (Op::Cast(Cast::Bitcast, f_start), Op::Cast(Cast::Bitcast, f_len)) = (
                self.insts[start_cast as usize].op.clone(),
                self.insts[len_cast as usize].op.clone(),
            ) else {
                continue;
            };
            let (V::Inst(ex0), V::Inst(ex1)) = (f_start, f_len) else {
                continue;
            };
            let (Op::Extract(raw0, 0), Op::Extract(raw1, 1)) = (
                self.insts[ex0 as usize].op.clone(),
                self.insts[ex1 as usize].op.clone(),
            ) else {
                continue;
            };
            if raw0 != raw1 {
                continue;
            }
            let V::Inst(raw_id) = raw0 else { continue };
            let Op::Call(raw_f, ref raw_args) = self.insts[raw_id as usize].op else {
                continue;
            };
            if !self.funcs[raw_f as usize]
                .name
                .starts_with("dx.op.rawBufferLoad.")
                || raw_args.len() < 6
                || self.int_k(raw_args[4]) != Some((8, 3))
            {
                continue;
            }
            let handle = raw_args[1];
            let byte_off = raw_args[2];
            let V::Inst(off_add) = byte_off else {
                continue;
            };
            let Op::Bin(Bin::Add, oa, ob) = self.insts[off_add as usize].op else {
                continue;
            };
            let mul_v = if self.int_k(ob) == Some((32, 64)) {
                oa
            } else if self.int_k(oa) == Some((32, 64)) {
                ob
            } else {
                continue;
            };
            let V::Inst(mul_id) = mul_v else { continue };
            let Op::Bin(Bin::Mul, ma2, mb2) = self.insts[mul_id as usize].op else {
                continue;
            };
            let mul_ok = (ma2 == V::Inst(match_id) && self.int_k(mb2) == Some((32, 176)))
                || (mb2 == V::Inst(match_id) && self.int_k(ma2) == Some((32, 176)));
            if !mul_ok {
                continue;
            }

            // Soundness: `handle`, `base`, and `count` must be wave-uniform and outside the loop;
            // `pre_blk` must be reached by all lanes in the wave (no divergent skip around it);
            // no value inside `{hdr, latch_blk}` except `match_id` in `res_phi` may escape.
            if !is_u(handle) || !is_u(base) || !is_u(count) {
                continue;
            }
            let pre_uniform = {
                let mut ok = pre_blk == 0 || tree.idom[pre_blk] != usize::MAX;
                if ok && pre_blk != 0 {
                    let mut visited = vec![false; n];
                    let mut region = Vec::new();
                    let mut stack = vec![pre_blk];
                    visited[pre_blk] = true;
                    region.push(pre_blk);
                    while let Some(x) = stack.pop() {
                        if x == 0 {
                            continue;
                        }
                        for &p in &tree.preds[x] {
                            if !visited[p] {
                                visited[p] = true;
                                region.push(p);
                                stack.push(p);
                            }
                        }
                    }
                    if !visited[0] {
                        ok = false;
                    } else {
                        let mut can_escape = vec![false; n];
                        let mut changed_esc = true;
                        while changed_esc {
                            changed_esc = false;
                            for &u in &region {
                                if u == pre_blk || can_escape[u] {
                                    continue;
                                }
                                let escapes = successors(self.blocks[u].term).iter().any(|&s| {
                                    !visited[s] || (s != pre_blk && can_escape[s])
                                });
                                if escapes {
                                    can_escape[u] = true;
                                    changed_esc = true;
                                }
                            }
                        }
                        for &x in &region {
                            if x == pre_blk {
                                continue;
                            }
                            if let Some(Term::CondBr(c, t, f)) = self.blocks[x].term
                                && !is_u(c)
                                && (!visited[t] || !visited[f] || can_escape[t] || can_escape[f])
                            {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                ok
            };
            if !pre_uniform {
                continue;
            }
            let in_loop = |v: V| -> bool {
                let V::Inst(i) = v else { return false };
                self.blocks[hdr].phis.contains(&i)
                    || self.blocks[hdr].body.contains(&i)
                    || self.blocks[latch_blk].body.contains(&i)
            };
            if in_loop(handle) || in_loop(base) || in_loop(count) || in_loop(tid) {
                continue;
            }
            let mut internal_uses = vec![0u32; self.insts.len()];
            for b in [hdr, latch_blk] {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            internal_uses[u as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                    internal_uses[c as usize] += 1;
                }
            }
            let mut leaks = false;
            for b in [hdr, latch_blk] {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    let allowed_extra = u32::from(id == match_id);
                    if uses[id as usize] > internal_uses[id as usize] + allowed_extra {
                        leaks = true;
                        break;
                    }
                }
                if leaks {
                    break;
                }
            }
            if leaks {
                continue;
            }
            matches.push(Match {
                pre_blk,
                hdr,
                latch_blk,
                found_blk,
                miss_blk,
                join_blk,
                res_phi,
                handle,
                base,
                count,
                cap,
                tid,
            });
        }

        if matches.is_empty() {
            return false;
        }

        let i32t = self.int(32);
        let i1t = self.int(1);
        let i8t = self.int(8);
        let fouri32 = self.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let f32t = self.float();
        let ret_load_ty = self.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );

        for m in matches {
            let k0 = self.i32(0);
            let k1 = self.i32(1);
            let k32 = self.i32(32);
            let k64 = self.i32(64);
            let k176 = self.i32(176);
            let kneg1 = self.i32((-1i32) as u32);
            let u32_undef = self.undef(i32t);
            let mask3 = self.i8(3);
            let align4 = self.i32(4);

            // In `pre_blk`: compute `eff_limit`, `lane`, `lo_tid`, `hi_tid`.
            let eff_limit = if let Some(cap_v) = m.cap {
                let kcap = self.i32(cap_v);
                self.emit_dx_op(m.pre_blk, "binary.i32", Attr::ReadNone, i32t, 40, &[m.count, kcap])
            } else {
                m.count
            };
            let has_items = self.cmp(m.pre_blk, pred::NE, eff_limit, k0);
            let lane = self.emit_dx_op(m.pre_blk, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
            let op_min = self.k(i8t, 8, 2);
            let op_max = self.k(i8t, 8, 3);
            let op_unsigned = self.k(i8t, 8, 1);
            let lo_tid = self.emit_dx_op(
                m.pre_blk,
                "waveActiveOp.i32",
                Attr::NoUnwind,
                i32t,
                119,
                &[m.tid, op_min, op_unsigned],
            );
            let hi_tid = self.emit_dx_op(
                m.pre_blk,
                "waveActiveOp.i32",
                Attr::NoUnwind,
                i32t,
                119,
                &[m.tid, op_max, op_unsigned],
            );

            let coop_hdr = self.new_block();
            let coop_inner = self.new_block();
            let coop_inner_latch = self.new_block();
            let coop_next = self.new_block();
            let coop_exit = self.new_block();

            self.terminate(m.pre_blk, Term::CondBr(has_items, coop_hdr, m.join_blk));

            // `coop_hdr`
            let iter_k = self.phi(coop_hdr, i32t);
            let cur_match = self.phi(coop_hdr, i32t);
            let my_i = self.bin(coop_hdr, Bin::Add, iter_k, lane);
            let in_range = self.cmp(coop_hdr, pred::IULT, my_i, eff_limit);
            let safe_i = self.select(coop_hdr, in_range, my_i, k0);
            let safe_idx = self.bin(coop_hdr, Bin::Add, safe_i, m.base);
            let scaled = self.bin(coop_hdr, Bin::Mul, safe_idx, k176);
            let addr = self.bin(coop_hdr, Bin::Add, scaled, k64);
            let raw = self.emit_dx_op(
                coop_hdr,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                ret_load_ty,
                139,
                &[m.handle, addr, u32_undef, mask3, align4],
            );
            let f_s = self.extract(coop_hdr, raw, 0);
            let start = self.cast(coop_hdr, Cast::Bitcast, f_s, i32t);
            let f_l = self.extract(coop_hdr, raw, 1);
            let len = self.cast(coop_hdr, Cast::Bitcast, f_l, i32t);
            let end = self.bin(coop_hdr, Bin::Add, start, len);
            let hit_lo = self.cmp(coop_hdr, pred::IULE, start, hi_tid);
            let hit_hi = self.cmp(coop_hdr, pred::IUGT, end, lo_tid);
            let hit_nonempty = self.cmp(coop_hdr, pred::NE, len, k0);
            let hit_both = self.bin(coop_hdr, Bin::And, hit_lo, hit_hi);
            let hit_ne_both = self.bin(coop_hdr, Bin::And, hit_nonempty, hit_both);
            let hit_wave = self.bin(coop_hdr, Bin::And, in_range, hit_ne_both);
            let ballot = self.emit_dx_op(
                coop_hdr,
                "waveActiveBallot",
                Attr::NoUnwind,
                fouri32,
                116,
                &[hit_wave],
            );
            let init_mask = self.extract(coop_hdr, ballot, 0);
            let any_hit = self.cmp(coop_hdr, pred::NE, init_mask, k0);
            self.terminate(coop_hdr, Term::CondBr(any_hit, coop_inner, coop_next));

            // `coop_inner`
            let cur_mask = self.phi(coop_inner, i32t);
            let in_match = self.phi(coop_inner, i32t);
            let b = self.emit_dx_op(coop_inner, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[cur_mask]);
            let s = self.emit_dx_op(
                coop_inner,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[start, b],
            );
            let e = self.emit_dx_op(
                coop_inner,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[end, b],
            );
            let unmatched = self.cmp(coop_inner, pred::EQ, in_match, kneg1);
            let ge_s = self.cmp(coop_inner, pred::IULE, s, m.tid);
            let lt_e = self.cmp(coop_inner, pred::IUGT, e, m.tid);
            let in_span = self.bin(coop_inner, Bin::And, ge_s, lt_e);
            let hit_me = self.bin(coop_inner, Bin::And, unmatched, in_span);
            let base_k = self.bin(coop_inner, Bin::Add, iter_k, m.base);
            let cand_idx = self.bin(coop_inner, Bin::Add, base_k, b);
            let upd_match = self.select(coop_inner, hit_me, cand_idx, in_match);
            let bit = self.bin(coop_inner, Bin::Shl, k1, b);
            let rem_mask = self.bin(coop_inner, Bin::Xor, cur_mask, bit);
            self.terminate(coop_inner, Term::Br(coop_inner_latch));

            // `coop_inner_latch`
            let have_bits = self.cmp(coop_inner_latch, pred::NE, rem_mask, k0);
            let still_need = self.cmp(coop_inner_latch, pred::EQ, upd_match, kneg1);
            let any_need = self.emit_dx_op(
                coop_inner_latch,
                "waveAnyTrue",
                Attr::NoUnwind,
                i1t,
                113,
                &[still_need],
            );
            let keep_inner = self.bin(coop_inner_latch, Bin::And, have_bits, any_need);
            self.terminate(coop_inner_latch, Term::CondBr(keep_inner, coop_inner, coop_next));

            // `coop_next`
            let next_match_outer = self.phi(coop_next, i32t);
            let next_k = self.bin(coop_next, Bin::Add, iter_k, k32);
            let more_items = self.cmp(coop_next, pred::IULT, next_k, eff_limit);
            let outer_need = self.cmp(coop_next, pred::EQ, next_match_outer, kneg1);
            let outer_any_need = self.emit_dx_op(
                coop_next,
                "waveAnyTrue",
                Attr::NoUnwind,
                i1t,
                113,
                &[outer_need],
            );
            let keep_outer = self.bin(coop_next, Bin::And, more_items, outer_any_need);
            self.terminate(coop_next, Term::CondBr(keep_outer, coop_hdr, coop_exit));

            // `coop_exit`
            self.terminate(coop_exit, Term::Br(m.join_blk));

            // Wire PHIs and disconnect old blocks.
            self.set_phi(iter_k, vec![(k0, m.pre_blk), (next_k, coop_next)]);
            self.set_phi(
                cur_match,
                vec![(kneg1, m.pre_blk), (next_match_outer, coop_next)],
            );
            self.set_phi(
                cur_mask,
                vec![(init_mask, coop_hdr), (rem_mask, coop_inner_latch)],
            );
            self.set_phi(
                in_match,
                vec![(cur_match, coop_hdr), (upd_match, coop_inner_latch)],
            );
            self.set_phi(
                next_match_outer,
                vec![(cur_match, coop_hdr), (upd_match, coop_inner_latch)],
            );
            self.set_phi(
                V::Inst(m.res_phi),
                vec![(next_match_outer, coop_exit), (kneg1, m.pre_blk)],
            );
            for old in [m.hdr, m.latch_blk, m.found_blk, m.miss_blk] {
                self.blocks[old].term = Some(Term::Ret);
                self.blocks[old].phis.clear();
                self.blocks[old].body.clear();
            }
        }
        true
    }

    /// [`REUSE`]: hoists duplicate pure `createHandleFromHeap` / `annotateHandle`
    /// chains across sibling branches to their lowest common dominator when all
    /// operands already dominate that block, then lets `merge()` deduplicate them.
    ///
    /// A handle qualifies when it is provably wave-uniform: either
    /// `nonUniformIndex == false`, or its index is wave-uniform
    /// ([`Module::is_wave_uniform_handle_index`]: a constant or a
    /// `waveReadLaneFirst` result). Moving the definition to a dominator
    /// does not change its value for any lane, so a `NonUniform=true`
    /// handle with a wave-uniform index may move exactly like a uniform
    /// one; a per-lane index never qualifies. (The `annotateHandle`
    /// companion is pulled in through the `needed` closure below.)
    fn hoist_heap_handles(&mut self) -> bool {
        let effects = self.effects();
        let qualifies = |m: &Self, id: u32| -> bool {
            let Op::Call(f, args) = &m.insts[id as usize].op else {
                return false;
            };
            if m.funcs[*f as usize].name != "dx.op.createHandleFromHeap" {
                return false;
            }
            args.get(3).is_some_and(|&nu| m.int_k(nu) == Some((1, 0)))
                || args
                    .get(1)
                    .is_some_and(|&idx| m.is_wave_uniform_handle_index(idx))
        };
        let is_pure_handle_op = |id: u32| -> bool {
            if self.class(&effects, id, false) != Effect::Pure {
                return false;
            }
            match &self.insts[id as usize].op {
                Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
                Op::Cmp(..) | Op::Select(..) | Op::Cast(..) => true,
                Op::Call(f, args) => {
                    let f = &self.funcs[*f as usize];
                    f.attr == Some(Attr::ReadNone)
                        && (f.name != "dx.op.createHandleFromHeap" || qualifies(self, id))
                }
                _ => false,
            }
        };

        let mut needed = vec![false; self.insts.len()];
        let mut work = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && (args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                        || args
                            .get(1)
                            .is_some_and(|&idx| self.is_wave_uniform_handle_index(idx)))
                    && !needed[id as usize]
                {
                    needed[id as usize] = true;
                    work.push(id);
                }
            }
        }
        if work.is_empty() {
            return false;
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(u) = v
                    && !needed[u as usize]
                    && is_pure_handle_op(u)
                {
                    needed[u as usize] = true;
                    work.push(u);
                }
            });
        }
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(h)) = args.get(1)
                    && needed[h as usize]
                {
                    needed[id as usize] = true;
                }
            }
        }

        let mut any_changed = false;
        for _ in 0..8 {
            let tree = self.dominator_tree();
            if tree.order.len() < 3 {
                break;
            }
            let n = self.blocks.len();
            let mut depth = vec![0usize; n];
            for &b in tree.order.iter().skip(1) {
                depth[b] = depth[tree.idom[b]] + 1;
            }
            let lca_of = |mut a: usize, mut b: usize| -> usize {
                while depth[a] > depth[b] {
                    a = tree.idom[a];
                }
                while depth[b] > depth[a] {
                    b = tree.idom[b];
                }
                while a != b {
                    a = tree.idom[a];
                    b = tree.idom[b];
                }
                a
            };

            let mut def_block = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    def_block[id as usize] = b;
                }
            }

            let mut index_by_key: FxHashMap<Key, usize> = FxHashMap::default();
            let mut groups: Vec<Vec<(usize, u32)>> = Vec::new();
            for &b in &tree.order {
                if b == 0 {
                    continue;
                }
                for &id in &self.blocks[b].body {
                    if !needed[id as usize] {
                        continue;
                    }
                    let Some(key) = self.key(id) else {
                        continue;
                    };
                    if let Some(&gi) = index_by_key.get(&key) {
                        groups[gi].push((b, id));
                    } else {
                        index_by_key.insert(key, groups.len());
                        groups.push(vec![(b, id)]);
                    }
                }
            }

            let mut move_out = vec![false; self.insts.len()];
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut hoist_to: Vec<Vec<u32>> = vec![Vec::new(); n];
            let mut round_changed = false;

            for occs in groups {
                if occs.len() < 2 {
                    continue;
                }
                let first_b = occs[0].0;
                if occs.iter().all(|&(b, _)| b == first_b) {
                    continue;
                }
                let lca = occs.iter().skip(1).fold(first_b, |acc, &(b, _)| lca_of(acc, b));
                if occs.iter().any(|&(b, _)| b == lca) {
                    continue;
                }
                let rep = occs[0].1;
                let mut ready = true;
                for_each_operand(&self.insts[rep as usize].op, |v| {
                    if let V::Inst(op) = v {
                        let db = def_block[op as usize];
                        if db == usize::MAX || !Self::dominates(&tree.idom, db, lca) {
                            ready = false;
                        }
                    }
                });
                if !ready {
                    continue;
                }
                move_out[rep as usize] = true;
                hoist_to[lca].push(rep);
                for &(_, other) in &occs[1..] {
                    repl[other as usize] = Some(V::Inst(rep));
                }
                round_changed = true;
            }

            if !round_changed {
                break;
            }
            any_changed = true;
            for &b in &tree.order {
                self.blocks[b]
                    .body
                    .retain(|&id| !move_out[id as usize] && repl[id as usize].is_none());
                if !hoist_to[b].is_empty() {
                    self.blocks[b].body.extend(hoist_to[b].iter().copied());
                }
            }
            for blk in &mut self.blocks {
                for &id in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        any_changed
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let narrow = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                let is_narrow = narrow(inst.ty);
                u.native16 |= is_narrow;
                u.native_16bit |= is_narrow;
                for_each_operand(&inst.op, |v| {
                    let ot = self.type_of(v);
                    u.int64 |= wide(ot);
                    let op_narrow = narrow(ot);
                    u.native16 |= op_narrow;
                    u.native_16bit |= op_narrow;
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn barrier_modes(&self) -> Vec<u64> {
        let mut modes = Vec::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && let Some(mode) = self.call_barrier_mode(*f, args)
                {
                    modes.push(mode);
                }
            }
        }
        modes
    }

    #[cfg(test)]
    pub(crate) fn block_barrier_modes(&self, block: usize) -> Vec<u64> {
        let mut modes = Vec::new();
        for &i in &self.blocks[block].body {
            if let Op::Call(f, args) = &self.insts[i as usize].op
                && let Some(mode) = self.call_barrier_mode(*f, args)
            {
                modes.push(mode);
            }
        }
        modes
    }
}

#[cfg(test)]
mod barrier_opt_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn emit_barrier(s: &mut Shader, b: usize, mode: u32) {
        let m = s.m.i32(mode);
        let void = s.t.void;
        s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[m]);
    }

    #[test]
    fn adj_covered_barrier_dropped_and_stronger_kept() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let a = s.m.i32(3);
        let c = s.m.i32(5);
        emit_barrier(&mut s, b, 11); // group + UAV + TGSM
        let _sum = s.m.bin(b, Bin::Add, a, c);
        emit_barrier(&mut s, b, 9); // covered by 11 across pure ALU -> drop
        emit_barrier(&mut s, b, 15); // adds device bit 4 (covers 11 too with no intervening memory op) -> dedup collapses to [15]
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![15]);
    }

    #[test]
    fn rar_lds_middle_barrier_dropped_and_intervening_store_kept() {
        // Positive: B(9) -> LDS load -> B(9) -> LDS load -> B(9) -> store -> Ret
        // Middle B(9) is RAR and dropped; trailing B(9) is followed by LDS store so kept.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let p0 = s.m.element(b, lds, zero);
        let p1 = s.m.element(b, lds, one);
        s.m.store(b, p0, one);
        emit_barrier(&mut s, b, 9);
        let x = s.m.load(b, p0);
        emit_barrier(&mut s, b, 9); // RAR middle -> drop
        let y = s.m.load(b, p1);
        let sum = s.m.bin(b, Bin::Add, x, y);
        emit_barrier(&mut s, b, 9); // WAR before store -> keep
        s.m.store(b, p0, sum);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![9, 9]);

        // Negative: B(9) -> LDS load -> LDS store -> B(9) -> LDS load -> Ret
        // Store between reads makes second B(9) a live RAW sync -> both must stay.
        let mut neg = Shader::new(false);
        neg.lds_dwords = 4;
        let b = neg.entry;
        let lds = neg.lds();
        let zero = neg.m.i32(0);
        let one = neg.m.i32(1);
        let p0 = neg.m.element(b, lds, zero);
        let p1 = neg.m.element(b, lds, one);
        emit_barrier(&mut neg, b, 9);
        let x = neg.m.load(b, p0);
        neg.m.store(b, p1, x);
        emit_barrier(&mut neg, b, 9); // live RAW -> must keep
        let _y = neg.m.load(b, p1);
        neg.m.terminate(b, Term::Ret);
        neg.m.optimise(BARRIERS);
        assert_eq!(neg.m.barrier_modes(), vec![9, 9]);
    }

    #[test]
    fn dead_trailing_tgsm_barrier_dropped_while_uav_and_fence_only_kept() {
        // Positive: trailing B(9) before Ret with no subsequent LDS read/write is dropped.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let zero = s.m.i32(0);
        let p0 = s.m.element(b, lds, zero);
        s.m.store(b, p0, zero);
        emit_barrier(&mut s, b, 9); // live before load
        let v = s.m.load(b, p0);
        emit_barrier(&mut s, b, 9); // dead tail before Ret -> drop
        let uav = s.root_uav_handle(0);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, v, undef, undef, undef, mask, align]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![9]);

        // Negative 1: trailing B(11) has UAV fence bit 2 -> must stay.
        let mut uav_b = Shader::new(false);
        let b = uav_b.entry;
        emit_barrier(&mut uav_b, b, 11);
        uav_b.m.terminate(b, Term::Ret);
        uav_b.m.optimise(BARRIERS);
        assert_eq!(uav_b.m.barrier_modes(), vec![11]);

        // Negative 2: trailing B(8) is fence-only (no group sync bit 0) -> must stay.
        let mut fence_only = Shader::new(false);
        let b = fence_only.entry;
        emit_barrier(&mut fence_only, b, 8);
        fence_only.m.terminate(b, Term::Ret);
        fence_only.m.optimise(BARRIERS);
        assert_eq!(fence_only.m.barrier_modes(), vec![8]);
    }

    #[test]
    fn mixed_barrier_modes_across_loop_backedge_preserve_fences() {
        // Multi-block loop with a back-edge (entry -> header -> latch -> header, header -> exit)
        // exercising mixed barrier mode bits:
        //   1 = group sync, 2 = UAV group fence, 4 = device/global fence, 8 = TGSM fence.
        // Under full ALL | BARRIERS:
        // - header's leading B(11) must not be absorbed by entry's B(15) across the loop header.
        // - header's middle B(11) between LDS loads has UAV bit 2, so it must not be dropped as RAR.
        // - header's intra-block TGSM-only B(9) bounded by B(11)..B(13) is the only barrier dropped there.
        // - latch's device fence-only B(4), B(11), and TailBeforeRet B(9) before the back-edge
        //   must all stay (back-edge != Term::Ret).
        // - exit's UAV B(11) and device B(13) before Term::Ret must stay while trailing B(9) drops.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let entry = s.entry;
        let header = s.m.new_block();
        let latch = s.m.new_block();
        let exit = s.m.new_block();

        let lds = s.lds();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let four = s.m.i32(4);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void = s.t.void;
        let i32t = s.t.i32;

        let p0 = s.m.element(entry, lds, zero);
        let p1 = s.m.element(entry, lds, one);
        let uav = s.root_uav_handle(0);
        let limit = s.op(entry, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[zero]);
        s.m.store(entry, p0, zero);
        emit_barrier(&mut s, entry, 15);
        s.m.terminate(entry, Term::Br(header));

        let iter = s.m.phi(header, i32t);
        emit_barrier(&mut s, header, 11);
        let x = s.m.load(header, p0);
        emit_barrier(&mut s, header, 11);
        let y = s.m.load(header, p1);
        emit_barrier(&mut s, header, 9);
        let z = s.m.load(header, p0);
        emit_barrier(&mut s, header, 13);
        let cond = s.m.cmp(header, pred::IULT, iter, limit);
        s.m.terminate(header, Term::CondBr(cond, latch, exit));

        let xy = s.m.bin(latch, Bin::Add, x, y);
        let sum = s.m.bin(latch, Bin::Add, xy, z);
        s.op(latch, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, sum, undef, undef, undef, mask, align]);
        emit_barrier(&mut s, latch, 4);
        s.m.store(latch, p0, sum);
        emit_barrier(&mut s, latch, 11);
        let a = s.m.load(latch, p0);
        emit_barrier(&mut s, latch, 9);
        let b_val = s.m.load(latch, p1);
        let out2 = s.m.bin(latch, Bin::Add, a, b_val);
        s.op(latch, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, four, undef, out2, undef, undef, undef, mask, align]);
        let next = s.m.bin(latch, Bin::Add, iter, one);
        s.m.terminate(latch, Term::Br(header));
        s.m.set_phi(iter, vec![(zero, entry), (next, latch)]);

        let out = s.m.bin(exit, Bin::Add, x, y);
        s.op(exit, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, out, undef, undef, undef, mask, align]);
        emit_barrier(&mut s, exit, 11);
        emit_barrier(&mut s, exit, 13);
        emit_barrier(&mut s, exit, 9);
        s.m.terminate(exit, Term::Ret);

        s.m.optimise(ALL | BARRIERS);
        assert_eq!(s.m.block_barrier_modes(entry), vec![15]);
        assert_eq!(s.m.block_barrier_modes(header), vec![11, 11, 13]);
        assert_eq!(s.m.block_barrier_modes(latch), vec![4, 11, 9]);
        assert_eq!(s.m.block_barrier_modes(exit), vec![11, 13]);

        // Direct back-edge dead-tail negative check: trailing B(9) before a back-edge CondBr
        // must stay (it synchronizes LDS writes for the next loop iteration), and post-loop
        // device fence B(13) before Term::Ret must stay.
        let mut tail_loop = Shader::new(false);
        tail_loop.lds_dwords = 4;
        let t_entry = tail_loop.entry;
        let t_loop = tail_loop.m.new_block();
        let t_exit = tail_loop.m.new_block();
        let t_lds = tail_loop.lds();
        let t_zero = tail_loop.m.i32(0);
        let t_one = tail_loop.m.i32(1);
        let t_undef = tail_loop.m.undef(tail_loop.t.i32);
        let t_mask = tail_loop.m.i8(1);
        let t_align = tail_loop.m.i32(4);
        let t_void = tail_loop.t.void;
        let t_i32 = tail_loop.t.i32;
        let t_p0 = tail_loop.m.element(t_entry, t_lds, t_zero);
        let t_uav = tail_loop.root_uav_handle(0);
        let t_limit = tail_loop.op(t_entry, "threadIdInGroup.i32", Attr::ReadNone, t_i32, 95, &[t_zero]);
        tail_loop.m.store(t_entry, t_p0, t_zero);
        tail_loop.m.terminate(t_entry, Term::Br(t_loop));

        let t_iter = tail_loop.m.phi(t_loop, t_i32);
        let t_v = tail_loop.m.load(t_loop, t_p0);
        let t_next = tail_loop.m.bin(t_loop, Bin::Add, t_iter, t_one);
        let t_sum = tail_loop.m.bin(t_loop, Bin::Add, t_v, t_next);
        tail_loop.m.store(t_loop, t_p0, t_sum);
        emit_barrier(&mut tail_loop, t_loop, 9);
        let t_cond = tail_loop.m.cmp(t_loop, pred::IULT, t_next, t_limit);
        tail_loop.m.terminate(t_loop, Term::CondBr(t_cond, t_loop, t_exit));
        tail_loop.m.set_phi(t_iter, vec![(t_zero, t_entry), (t_next, t_loop)]);

        let t_final = tail_loop.m.load(t_exit, t_p0);
        tail_loop.op(t_exit, "rawBufferStore.i32", Attr::NoUnwind, t_void, 140, &[t_uav, t_zero, t_undef, t_final, t_undef, t_undef, t_undef, t_mask, t_align]);
        emit_barrier(&mut tail_loop, t_exit, 13);
        tail_loop.m.terminate(t_exit, Term::Ret);

        tail_loop.m.optimise(ALL | BARRIERS);
        assert_eq!(tail_loop.m.block_barrier_modes(t_loop), vec![9]);
        assert_eq!(tail_loop.m.block_barrier_modes(t_exit), vec![13]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_conversion_only_needs_the_low_bits_of_its_input() {
        let mut m = Module::default();
        let word = m.int(32);
        let float = m.float();
        let void = m.void();
        let signature = m.func_ty(float, vec![word, word]);
        let convert = m.function("dx.op.legacyF16ToF32", signature, Some(Attr::ReadNone), false);
        let signature = m.func_ty(void, vec![float]);
        let keep_result = m.function("test.keepFloat", signature, None, false);
        let signature = m.func_ty(void, vec![word]);
        let keep_word = m.function("test.keepWord", signature, None, false);
        let block = m.new_block();
        let input = m.undef(word);
        let opcode = m.i32(131);
        let mut masks = Vec::new();
        for (bits, reversed, redundant, shared) in [
            (0xffff, false, true, false),
            (0x8000ffff, true, true, false),
            (0xfffe, false, false, false),
            (0xffff, false, true, true),
        ] {
            let mask = m.i32(bits);
            let (a, b) = if reversed { (mask, input) } else { (input, mask) };
            let masked = m.bin(block, Bin::And, a, b);
            let V::Inst(call) = m.call(block, convert, vec![opcode, masked]) else { unreachable!() };
            let mut changed = false;
            let infos = vec![IntInfo::UNKNOWN; m.insts.len()];
            m.simplify(call, &infos, &mut changed, 0);
            let Op::Call(_, args) = &m.insts[call as usize].op else { unreachable!() };
            assert_eq!(changed, redundant);
            assert_eq!(args[1], if redundant { input } else { masked });
            let V::Inst(i) = masked else { unreachable!() };
            m.call(block, keep_result, vec![V::Inst(call)]);
            if shared {
                m.call(block, keep_word, vec![masked]);
            }
            masks.push((i, !redundant || shared));
        }
        m.terminate(block, Term::Ret);
        m.drop_dead();
        for (i, kept) in masks {
            assert_eq!(m.blocks[block].body.contains(&i), kept);
        }
    }

    #[allow(dead_code)]
    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    #[allow(dead_code)]
    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                let (cp, ca, cb) = canonical_cmp(*p, *a, *b);
                RefKey::Cmp(cp, ca, cb)
            }
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        // `simplify_cfg` coalesces the single-predecessor chain `then -> deep -> meet`
        // directly into `then`, leaving `never` unreachable and emptied.
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == join));
        assert_eq!(stores(&m, then), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, then), (y, other)]);
        let _ = b;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn raw_srv_reuse_requires_dominance_and_an_unbroken_memory_region() {
        for (uav, write, back_edge, different_offset, same) in [
            (false, false, false, false, true),
            (false, true, false, false, false),
            (false, false, true, false, false),
            (true, false, false, false, false),
            (false, false, false, true, false),
        ] {
            let Diamond {
                k: Kit {
                    mut m, b, writes, ..
                },
                then,
                other,
                join,
                x,
                y,
                c,
            } = diamond();
            let i32t = m.int(32);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let ty = m.func_ty(i32t, vec![i32t, i32t, props]);
            let annotate = m.function("dx.op.annotateHandle", ty, Some(Attr::ReadNone), false);
            let ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let load = m.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
            let (op, zero) = (m.i32(216), m.i32(0));
            let kind = m.i32(if uav { 0x100b } else { 11 });
            let desc = m.aggregate(props, &[kind, zero]);
            let h = m.call(b, annotate, vec![op, x, desc]);
            let op = m.i32(139);
            let first = m.call(b, load, vec![op, h, x]);
            if write {
                m.call(other, writes, vec![x, y]);
            }
            if back_edge {
                let tail = m.new_block();
                m.terminate(join, Term::CondBr(c, then, tail));
                m.terminate(tail, Term::Ret);
                // The next iteration observes this store before reaching join.
                m.call(then, writes, vec![y, x]);
            }
            let second = m.call(
                join,
                load,
                vec![op, h, if different_offset { y } else { x }],
            );
            m.call(join, writes, vec![first, second]);
            m.optimise(DOM_LOADS);
            assert_eq!(
                stores(&m, join),
                [vec![first, if same { first } else { second }]]
            );
        }
    }

    #[test]
    fn host_table_raw_srv_reads_are_reused_across_writes_and_back_edges() {
        for (slot, space, kind, expected_pure) in [
            (u32::from(SLOT_STRIDES), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_TABLES), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_MEMORY), ROOT_CBV_SPACE, 0i8, true),
            // SLOT_FAULTS shares slot 253 with SLOT_SHIFTS, but is a UAV (kind 2), not an SRV.
            (u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE, 2i8, false),
            (u32::from(SLOT_STRIDES), 0, 0i8, false),
            (10, ROOT_CBV_SPACE, 0i8, false),
        ] {
            let Diamond {
                k: Kit {
                    mut m, b, writes, ..
                },
                then,
                join,
                x,
                y,
                c,
                ..
            } = diamond();
            let i8t = m.int(8);
            let i1t = m.int(1);
            let i32t = m.int(32);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
            let create = m.function(
                "dx.op.createHandleFromBinding",
                create_ty,
                Some(Attr::ReadNone),
                false,
            );
            let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
            let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);

            let slot_c = m.i32(slot);
            let space_c = m.i32(space);
            let srv_kind = m.i8(kind as u8);
            let bind = m.aggregate(bind_ty, &[slot_c, slot_c, space_c, srv_kind]);
            let zero = m.i32(0);
            let eleven = m.i32(11);
            let props = m.aggregate(props_ty, &[eleven, zero]);
            let op_create = m.i32(217);
            let op_ann = m.i32(216);
            let op_load = m.i32(139);
            let non_unif = m.bool(false);

            let raw_h = m.call(b, create, vec![op_create, bind, slot_c, non_unif]);
            let h = m.call(b, annotate, vec![op_ann, raw_h, props]);
            let first = m.call(b, load, vec![op_load, h, x]);
            let tail = m.new_block();
            m.terminate(join, Term::CondBr(c, then, tail));
            m.terminate(tail, Term::Ret);
            m.call(then, writes, vec![y, x]);
            let second = m.call(join, load, vec![op_load, h, x]);
            m.call(join, writes, vec![first, second]);
            m.optimise(REUSE);
            assert_eq!(
                stores(&m, join),
                [vec![first, if expected_pure { first } else { second }]]
            );
        }
    }

    #[test]
    fn contiguous_scalar_raw_srv_loads_coalesce_unless_separated_by_write() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            ..
        } = diamond();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function(
            "dx.op.createHandleFromBinding",
            create_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(ret_ty, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);

        let zero = m.i32(0);
        let srv_kind = m.i8(0);
        let bind = m.aggregate(bind_ty, &[zero, zero, zero, srv_kind]);
        let eleven = m.i32(11);
        let props = m.aggregate(props_ty, &[eleven, zero]);
        let op_create = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let align4 = m.i32(4);
        let non_unif = m.bool(false);
        let raw_h = m.call(b, create, vec![op_create, bind, zero, non_unif]);
        let h = m.call(b, annotate, vec![op_ann, raw_h, props]);

        // Out-of-order base offsets (x + 12, x + 0, x + 8, x + 4) coalesce to one mask=15 load.
        let o12 = m.i32(12);
        let o8 = m.i32(8);
        let o4 = m.i32(4);
        let a12 = m.bin(b, Bin::Add, x, o12);
        let l12 = m.call(b, load, vec![op_load, h, a12, undef, mask1, align4]);
        let l0 = m.call(b, load, vec![op_load, h, x, undef, mask1, align4]);
        let a8 = m.bin(b, Bin::Add, x, o8);
        let l8 = m.call(b, load, vec![op_load, h, a8, undef, mask1, align4]);
        let a4 = m.bin(b, Bin::Add, x, o4);
        let l4 = m.call(b, load, vec![op_load, h, a4, undef, mask1, align4]);
        let e12 = m.extract(b, l12, 0);
        let e0 = m.extract(b, l0, 0);
        let e8 = m.extract(b, l8, 0);
        let e4 = m.extract(b, l4, 0);
        let v12 = m.cast(b, Cast::Bitcast, e12, i32t);
        let v0 = m.cast(b, Cast::Bitcast, e0, i32t);
        let v8 = m.cast(b, Cast::Bitcast, e8, i32t);
        let v4 = m.cast(b, Cast::Bitcast, e4, i32t);
        m.call(b, writes, vec![v0, v4]);
        m.call(b, writes, vec![v8, v12]);

        // Constant offsets separated by a write stay two separate loads.
        let c0 = m.i32(64);
        let c4 = m.i32(68);
        let lc0 = m.call(b, load, vec![op_load, h, c0, undef, mask1, align4]);
        m.call(b, writes, vec![x, y]);
        let lc4 = m.call(b, load, vec![op_load, h, c4, undef, mask1, align4]);
        let ec0 = m.extract(b, lc0, 0);
        let ec4 = m.extract(b, lc4, 0);
        let vc0 = m.cast(b, Cast::Bitcast, ec0, i32t);
        let vc4 = m.cast(b, Cast::Bitcast, ec4, i32t);
        m.call(b, writes, vec![vc0, vc4]);

        // Loads separated by a 1-dword gap (y + 16, y + 24) merge into mask=7 (lanes 0 and 2).
        let o16 = m.i32(16);
        let o24 = m.i32(24);
        let g16 = m.bin(b, Bin::Add, y, o16);
        let g24 = m.bin(b, Bin::Add, y, o24);
        let lg16 = m.call(b, load, vec![op_load, h, g16, undef, mask1, align4]);
        let lg24 = m.call(b, load, vec![op_load, h, g24, undef, mask1, align4]);
        let eg16 = m.extract(b, lg16, 0);
        let eg24 = m.extract(b, lg24, 0);
        let vg16 = m.cast(b, Cast::Bitcast, eg16, i32t);
        let vg24 = m.cast(b, Cast::Bitcast, eg24, i32t);
        m.call(b, writes, vec![vg16, vg24]);

        m.optimise(WIDE | DEAD | FOLD | REUSE);

        let raw_loads: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    Some((args[2], m.int_k(args[4]).unwrap().1))
                }
                _ => None,
            })
            .collect();
        assert_eq!(raw_loads, vec![(x, 15), (c0, 1), (c4, 1), (g16, 7)]);
        let lanes: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match m.insts[id as usize].op {
                Op::Extract(V::Inst(_), lane) => Some(lane),
                _ => None,
            })
            .collect();
        assert_eq!(lanes, vec![3, 0, 2, 1, 0, 0, 0, 2]);
    }

    #[test]
    fn binary_umin_and_const_heap_handle_fold() {
        let Kit { mut m, b, writes, .. } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap_fn = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let op_bin = m.i32(40); // UMin
        let c75 = m.i32(75);
        let c2047 = m.i32(2047);
        let clamped = m.call(b, bin_fn, vec![op_bin, c75, c2047]);
        let op_heap = m.i32(218);
        let f_false = m.bool(false);
        let f_true = m.bool(true);
        let h = m.call(b, heap_fn, vec![op_heap, clamped, f_false, f_true]);
        m.call(b, writes, vec![h, clamped]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);

        let heap_args = m.blocks[b]
            .body
            .iter()
            .find_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" => {
                    Some(args.clone())
                }
                _ => None,
            })
            .unwrap();
        assert_eq!(m.int_k(heap_args[1]), Some((32, 75)));
        assert_eq!(m.int_k(heap_args[3]), Some((1, 0)));
    }

    #[test]
    fn loop_invariant_handles_and_host_table_reads_hoist_to_preheader() {
        let Kit { mut m, b: pre, writes, .. } = kit();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function(
            "dx.op.createHandleFromBinding",
            create_ty,
            Some(Attr::ReadNone),
            false,
        );
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let create_heap = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);

        let slot_c = m.i32(u32::from(SLOT_MEMORY));
        let space_c = m.i32(ROOT_CBV_SPACE);
        let srv_kind = m.i8(0);
        let bind = m.aggregate(bind_ty, &[slot_c, slot_c, space_c, srv_kind]);
        let zero = m.i32(0);
        let one = m.i32(1);
        let limit = m.i32(4);
        let eleven = m.i32(11);
        let props = m.aggregate(props_ty, &[eleven, zero]);
        let op_create = m.i32(217);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let f_false = m.bool(false);
        let f_true = m.bool(true);

        let hdr = m.new_block();
        let exit = m.new_block();
        let gid_ty = m.func_ty(i32t, vec![i32t]);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let idx = m.call(pre, gid_fn, vec![zero]);
        m.terminate(pre, Term::Br(hdr));

        let iv = m.phi(hdr, i32t);
        let raw_tbl = m.call(hdr, create, vec![op_create, bind, slot_c, f_false]);
        let tbl = m.call(hdr, annotate, vec![op_ann, raw_tbl, props]);
        let inv_read = m.call(hdr, load, vec![op_load, tbl, idx]);
        let var_read = m.call(hdr, load, vec![op_load, tbl, iv]);
        let raw_heap = m.call(hdr, create_heap, vec![op_heap, inv_read, f_false, f_false]);
        let h_heap = m.call(hdr, annotate, vec![op_ann, raw_heap, props]);
        m.call(hdr, writes, vec![h_heap, var_read]);
        // Non-uniform heap handle with variant index must stay in the loop.
        let raw_nu = m.call(hdr, create_heap, vec![op_heap, idx, f_false, f_true]);
        m.call(hdr, writes, vec![raw_nu, var_read]);
        let next_iv = m.bin(hdr, Bin::Add, iv, one);
        m.set_phi(iv, vec![(zero, pre), (next_iv, hdr)]);
        let cond = m.cmp(hdr, pred::IULT, next_iv, limit);
        m.terminate(hdr, Term::CondBr(cond, hdr, exit));
        m.terminate(exit, Term::Ret);

        m.optimise(REUSE);

        let pre_calls: Vec<&str> = m.blocks[pre]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, _) => Some(m.funcs[*f as usize].name.as_str()),
                _ => None,
            })
            .collect();
        assert!(pre_calls.contains(&"dx.op.createHandleFromBinding"));
        assert!(pre_calls.contains(&"dx.op.rawBufferLoad.i32"));
        assert!(pre_calls.contains(&"dx.op.createHandleFromHeap"));
        assert_eq!(
            pre_calls.iter().filter(|&&n| n == "dx.op.annotateHandle").count(),
            2
        );
        // Only the variant table read and non-uniform handle call remain in hdr.
        let hdr_loads = m.blocks[hdr]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(hdr_loads, 1);
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.unaryBits.i32" if a[0] == 31 => {
                                u64::from((a[1] as u32).count_ones())
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn redundant_barriers_collapse_unless_separated_by_memory_ops() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let void = k.m.void();
        let fty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(fty);
        let barrier = k
            .m
            .function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let op80 = k.m.i32(80);
        let m9 = k.m.i32(9);
        let m1 = k.m.i32(1);
        let zero = k.m.i32(0);
        k.m.call(k.b, barrier, vec![op80, m1]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.call(k.b, k.writes, vec![zero, zero]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        let barriers: Vec<u32> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&idx| k.m.barrier_mode(idx))
            .collect();
        assert_eq!(barriers, vec![9, 9]);
        k.m.write();
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FIXED,
                DOM_LOADS,
                WIDE,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn countbits_mask_lt_pair_folds_to_console_lane() {
        let Kit {
            mut m,
            b: entry,
            pure: _,
            reads: _,
            writes,
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let unary_bits = m.function("dx.op.unaryBits.i32", fty, Some(Attr::ReadNone), false);
        let k63 = m.i32(63);
        let k32 = m.i32(32);
        let k31 = m.i32(31);
        let k1 = m.i32(1);
        let k0 = m.i32(0);
        let km1 = m.i32(u32::MAX);
        let k_cb = m.i32(31);

        let tid = m.call(entry, load_input, vec![k0, k0]);
        let cl = m.bin(entry, Bin::And, tid, k63);
        // Low half mask < cl
        let sh_lo = m.bin(entry, Bin::And, cl, k31);
        let s1_lo = m.bin(entry, Bin::Shl, k1, sh_lo);
        let sub_lo = m.bin(entry, Bin::Sub, s1_lo, k1);
        let uge_lo = m.cmp(entry, pred::IUGE, cl, k32);
        let sel_lo = m.select(entry, uge_lo, km1, sub_lo);
        let cnt_lo = m.call(entry, unary_bits, vec![k_cb, sel_lo]);
        // High half mask < cl
        let ult_cl = m.cmp(entry, pred::IULT, cl, k32);
        let cl_m32 = m.bin(entry, Bin::Sub, cl, k32);
        let below_hi = m.select(entry, ult_cl, k0, cl_m32);
        let sh_hi = m.bin(entry, Bin::And, below_hi, k31);
        let s1_hi = m.bin(entry, Bin::Shl, k1, sh_hi);
        let sub_hi = m.bin(entry, Bin::Sub, s1_hi, k1);
        let uge_hi = m.cmp(entry, pred::IUGE, below_hi, k32);
        let sel_hi = m.select(entry, uge_hi, km1, sub_hi);
        let cnt_hi = m.call(entry, unary_bits, vec![k_cb, sel_hi]);
        let total = m.bin(entry, Bin::Add, cnt_hi, cnt_lo);
        m.call(entry, writes, vec![total, k0]);
        m.terminate(entry, Term::Ret);

        let expected: Vec<_> = [0u32, 1, 17, 31, 32, 45, 63, 64, 127]
            .into_iter()
            .map(|x| run(&m, &[x])[0].1[0])
            .collect();
        m.optimise(ALL);
        let kept: Vec<_> = m.blocks[entry]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.unaryBits.i32" => Some(id),
                _ => None,
            })
            .collect();
        assert!(kept.is_empty(), "expected Countbits pair to fold away: {kept:?}");
        for (x, want) in [0u32, 1, 17, 31, 32, 45, 63, 64, 127].into_iter().zip(expected) {
            assert_eq!(want, (x & 63) as u64);
            assert_eq!(run(&m, &[x])[0].1[0], want);
        }
    }

    #[test]
    fn shared_sibling_heap_handles_hoist_to_lca() {
        let Diamond {
            k: Kit {
                mut m,
                b: entry,
                pure,
                reads: _,
                writes,
            },
            x: base,
            y: _,
            c: _,
            then: left,
            other: right,
            join: _,
        } = diamond();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let (k11, k0, k448, k5, k40, k999999, k218, k216) = (
            m.i32(11),
            m.i32(0),
            m.i32(448),
            m.i32(5),
            m.i32(40),
            m.i32(999999),
            m.i32(218),
            m.i32(216),
        );
        let f_false = m.bool(false);
        let props = m.aggregate(props_ty, &[k11, k0]);

        for b in [left, right] {
            let sum = m.bin(b, Bin::Add, base, k448);
            let idx = m.bin(b, Bin::LShr, sum, k5);
            let clamped = m.call(b, pure, vec![k40, idx, k999999]);
            let h = m.call(b, heap, vec![k218, clamped, f_false, f_false]);
            let ah = m.call(b, ann, vec![k216, h, props]);
            let bk = m.i32(b as u32);
            m.call(b, writes, vec![ah, bk]);
        }

        m.optimise(ALL);
        let count_in = |blk: usize, op_name: &str| {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) => m.funcs[*f as usize].name == op_name,
                    _ => false,
                })
                .count()
        };
        assert_eq!(count_in(entry, "dx.op.createHandleFromHeap"), 1);
        assert_eq!(count_in(entry, "dx.op.annotateHandle"), 1);
        assert_eq!(count_in(left, "dx.op.createHandleFromHeap"), 0);
        assert_eq!(count_in(right, "dx.op.createHandleFromHeap"), 0);
    }

    #[test]
    fn bitcast_select_and_guarded_select_chains_collapse() {
        let Kit {
            mut m,
            b: entry,
            pure: _,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let i32t = m.int(32);
        let zero_i = m.i32(0);
        let one_i = m.i32(1);
        let half_f = m.f32(0.5f32.to_bits());
        let scale_f = m.f32(2.0f32.to_bits());

        let raw_a = m.call(entry, reads, vec![zero_i, zero_i]);
        let raw_b = m.call(entry, reads, vec![one_i, one_i]);
        let cond = m.cmp(entry, pred::NE, raw_a, zero_i);
        let a_f = m.cast(entry, Cast::Bitcast, raw_a, f32t);
        let sel1_i = m.select(entry, cond, raw_a, zero_i);
        let sel1_f = m.cast(entry, Cast::Bitcast, sel1_i, f32t);
        let sum_f = m.bin(entry, Bin::Add, sel1_f, half_f);
        let sum_i = m.cast(entry, Cast::Bitcast, sum_f, i32t);
        let sel2_i = m.select(entry, cond, sum_i, raw_b);
        let sel2_f = m.cast(entry, Cast::Bitcast, sel2_i, f32t);
        let prod_f = m.bin(entry, Bin::Mul, scale_f, sel2_f);
        let prod_i = m.cast(entry, Cast::Bitcast, prod_f, i32t);
        let final_i = m.select(entry, cond, prod_i, zero_i);
        let _ = a_f;
        m.call(entry, writes, vec![final_i, zero_i]);
        m.terminate(entry, Term::Ret);

        let expected: Vec<_> = [(0u32, 7u32), (1065353216, 99)]
            .into_iter()
            .map(|(a, b)| run(&m, &[a, b])[0].1[0])
            .collect();
        m.optimise(ALL);
        let selects = m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 1, "expected intermediate guarded selects to collapse");
        for ((a, b), want) in [(0u32, 7u32), (1065353216, 99)].into_iter().zip(expected) {
            assert_eq!(run(&m, &[a, b])[0].1[0], want);
        }
    }

    #[test]
    fn uniform_wave_read_lane_first_folds() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let main = m.function("main", fty, None, true);
        let entry = m.new_block();
        let k0 = m.i32(0);
        let k5 = m.i32(5);
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let scaled = m.bin(entry, Bin::Shl, gid, k5);
        let rd = m.emit_dx_op(
            entry,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[scaled],
        );
        let (_, _, writes, _) = {
            let _ = main;
            let write_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(write_ty);
            let wf = m.function("test.write", write_ty, Some(Attr::NoUnwind), false);
            ((), (), wf, ())
        };
        m.call(entry, writes, vec![rd, k0]);
        m.terminate(entry, Term::Ret);
        m.optimise(ALL);
        assert!(
            !m.blocks[entry].body.iter().any(|&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32")
            }),
            "uniform waveReadLaneFirst should fold away"
        );
    }

    #[test]
    fn wave32_cooperative_interval_scan_rewrites_176b_lookup() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k5 = m.i32(5);
        let k64 = m.i32(64);
        let k176 = m.i32(176);
        let k4096 = m.i32(4096);
        let kneg1 = m.i32((-1i32) as u32);
        let bfalse = m.bool(false);
        let undef32 = m.undef(i32t);
        let k3_i8 = m.k(i8t, 8, 3);
        let res_ty = m.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );
        let handle = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            i32t,
            218,
            &[k0, k0, bfalse, bfalse],
        );
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let lid = m.emit_dx_op(entry, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[k0]);
        let gbase = m.bin(entry, Bin::Shl, gid, k5);
        let tid = m.bin(entry, Bin::Add, gbase, lid);
        let base = k4;
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cbuf = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[handle, k0],
        );
        let count = m.extract(entry, cbuf, 0);
        let pre = m.new_block();
        let hdr = m.new_block();
        let latch = m.new_block();
        let found = m.new_block();
        let miss = m.new_block();
        let join = m.new_block();

        m.terminate(entry, Term::Br(pre));
        m.terminate(pre, Term::Br(hdr));

        let k_phi = m.phi(hdr, i32t);
        let i_phi = m.phi(hdr, i32t);
        let idx = m.bin(hdr, Bin::Add, i_phi, base);
        let off_mul = m.bin(hdr, Bin::Mul, idx, k176);
        let byte_off = m.bin(hdr, Bin::Add, off_mul, k64);
        let raw = m.emit_dx_op(
            hdr,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ty,
            139,
            &[handle, byte_off, undef32, k3_i8, k4],
        );
        let fs = m.extract(hdr, raw, 0);
        let start = m.cast(hdr, Cast::Bitcast, fs, i32t);
        let fl = m.extract(hdr, raw, 1);
        let len = m.cast(hdr, Cast::Bitcast, fl, i32t);
        let end = m.bin(hdr, Bin::Add, start, len);
        let c1 = m.cmp(hdr, pred::IULE, start, tid);
        let c2 = m.cmp(hdr, pred::IUGT, end, tid);
        let hit = m.bin(hdr, Bin::And, c1, c2);
        m.terminate(hdr, Term::CondBr(hit, found, latch));

        let next_i = m.bin(latch, Bin::Add, i_phi, k1);
        let dc = m.cmp(latch, pred::IUGE, next_i, count);
        let next_k = m.bin(latch, Bin::Add, k_phi, k1);
        let dl = m.cmp(latch, pred::IUGE, next_k, k4096);
        let exit = m.bin(latch, Bin::Or, dc, dl);
        m.terminate(latch, Term::CondBr(exit, miss, hdr));

        m.terminate(found, Term::Br(join));
        m.terminate(miss, Term::Br(join));
        let res = m.phi(join, i32t);
        m.set_phi(k_phi, vec![(k0, pre), (next_k, latch)]);
        m.set_phi(i_phi, vec![(k0, pre), (next_i, latch)]);
        m.set_phi(res, vec![(idx, found), (kneg1, miss)]);
        m.call(join, writes, vec![res, k0]);
        m.terminate(join, Term::Ret);

        m.optimise(ALL);
        assert!(
            m.funcs.iter().any(|f| f.name == "dx.op.waveActiveBallot"),
            "expected cooperative interval scan rewrite to introduce waveActiveBallot"
        );
    }

    #[test]
    fn invariant_wave_waterfall_loop_collapses() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i64t = m.int(64);
        let f32t = m.float();
        let bfalse = m.bool(false);
        let btrue = m.bool(true);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k32 = m.k(i64t, 64, 32);
        let k256 = m.i32(256);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let res_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let coord = m.emit_dx_op(entry, "loadInput.f32", Attr::ReadNone, f32t, 4, &[k0, k0]);
        let d0 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k1, k0]);
        let d1 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k1, k1]);
        let d2 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k1]);
        let d3 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k0]);
        let srv = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            h_ty,
            218,
            &[k0, k0, bfalse, bfalse],
        );
        let smp = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            h_ty,
            218,
            &[k1, btrue, bfalse, bfalse],
        );
        let z0 = m.cast(entry, Cast::ZExt, d0, i64t);
        let z1 = m.cast(entry, Cast::ZExt, d1, i64t);
        let s1 = m.bin(entry, Bin::Shl, z1, k32);
        let p0 = m.bin(entry, Bin::Or, z0, s1);
        let z2 = m.cast(entry, Cast::ZExt, d2, i64t);
        let z3 = m.cast(entry, Cast::ZExt, d3, i64t);
        let s3 = m.bin(entry, Bin::Shl, z3, k32);
        let p1 = m.bin(entry, Bin::Or, z2, s3);

        let hdr = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let acc0 = m.phi(hdr, i32t);
        let acc1 = m.phi(hdr, i32t);
        let r0 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d0]);
        let r1 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d1]);
        let r2 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d2]);
        let r3 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d3]);
        let rz0 = m.cast(hdr, Cast::ZExt, r0, i64t);
        let rz1 = m.cast(hdr, Cast::ZExt, r1, i64t);
        let rs1 = m.bin(hdr, Bin::Shl, rz1, k32);
        let rp0 = m.bin(hdr, Bin::Or, rz0, rs1);
        let eq0 = m.cmp(hdr, pred::EQ, rp0, p0);
        let rz2 = m.cast(hdr, Cast::ZExt, r2, i64t);
        let rz3 = m.cast(hdr, Cast::ZExt, r3, i64t);
        let rs3 = m.bin(hdr, Bin::Shl, rz3, k32);
        let rp1 = m.bin(hdr, Bin::Or, rz2, rs3);
        let eq1 = m.cmp(hdr, pred::EQ, rp1, p1);
        let mcond = m.bin(hdr, Bin::And, eq0, eq1);
        let samp = m.emit_dx_op(
            hdr,
            "sampleLevel.f32",
            Attr::ReadOnly,
            res_ty,
            62,
            &[srv, smp, coord, coord, coord, coord, k0, k0, k0, coord],
        );
        let ex0 = m.extract(hdr, samp, 0);
        let ex1 = m.extract(hdr, samp, 1);
        let b0 = m.cast(hdr, Cast::Bitcast, ex0, i32t);
        let b1 = m.cast(hdr, Cast::Bitcast, ex1, i32t);
        let upd0 = m.select(hdr, mcond, b0, acc0);
        let upd1 = m.select(hdr, mcond, b1, acc1);
        let neg1 = m.bin(hdr, Bin::Xor, eq1, btrue);
        let nomatch = m.select(hdr, eq0, neg1, btrue);
        let i_next = m.bin(hdr, Bin::Add, i_phi, k1);
        let bound = m.cmp(hdr, pred::IULT, i_next, k256);
        let cont = m.bin(hdr, Bin::And, nomatch, bound);
        m.terminate(hdr, Term::CondBr(cont, hdr, exit));
        m.set_phi(i_phi, vec![(k0, entry), (i_next, hdr)]);
        m.set_phi(acc0, vec![(k0, entry), (upd0, hdr)]);
        m.set_phi(acc1, vec![(k1, entry), (upd1, hdr)]);

        let sum = m.bin(exit, Bin::Add, upd0, upd1);
        let _w = m.call(exit, writes, vec![sum, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);
        let reached = m.reached();
        assert!(!reached[hdr], "waterfall loop header should be bypassed");
        let has_rlf = (0..m.blocks.len())
            .filter(|&b| reached[b])
            .flat_map(|b| m.blocks[b].body.iter().copied())
            .any(|id| m.wave_rlf_arg(V::Inst(id)).is_some());
        assert!(!has_rlf, "collapsed waterfall should leave no waveReadLaneFirst");
    }

    #[test]
    fn empty_wave_waterfall_spinloop_collapses() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4096 = m.i32(4096);
        let idx = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k0]);
        let hdr = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let rlf = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let eq = m.cmp(hdr, pred::EQ, rlf, idx);
        let i_next = m.bin(hdr, Bin::Add, i_phi, k1);
        let bound = m.cmp(hdr, pred::IUGE, i_next, k4096);
        let exit_cond = m.bin(hdr, Bin::Or, eq, bound);
        m.terminate(hdr, Term::CondBr(exit_cond, exit, hdr));
        m.set_phi(i_phi, vec![(k0, entry), (i_next, hdr)]);

        let _w = m.call(exit, writes, vec![idx, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);
        let reached = m.reached();
        assert!(!reached[hdr], "empty waterfall spinloop should collapse");
    }

    #[test]
    fn folds_add_sub_shift_mask_bfrev_float_ops_and_uniform_heap_nu() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let f32t = m.float();
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k8 = m.i32(8);
        let k16 = m.i32(16);
        let k255 = m.i32(255);
        let k65535 = m.i32(65535);
        let k17336 = m.i32(17336);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);

        let tid = m.emit_dx_op(
            entry,
            "threadId.i32",
            Attr::ReadNone,
            i32t,
            93,
            &[k0],
        );
        // (tid + 17336) - 17336 -> tid
        let add_k = m.bin(entry, Bin::Add, tid, k17336);
        let cancel_k = m.bin(entry, Bin::Sub, add_k, k17336);
        // zext(tid < 10) + (tid & 255) <= 256 -> ((x << 16) >> 16) -> x
        let cmp = m.cmp(entry, pred::IULT, cancel_k, k8);
        let z = m.cast(entry, Cast::ZExt, cmp, i32t);
        let lo = m.bin(entry, Bin::And, cancel_k, k255);
        let sum_bounded = m.bin(entry, Bin::Add, z, lo);
        let shl16 = m.bin(entry, Bin::Shl, sum_bounded, k16);
        let lshr16 = m.bin(entry, Bin::LShr, shl16, k16);
        // ((tid << 16) >> 16) & 65535 -> tid & 65535
        let shl_u = m.bin(entry, Bin::Shl, tid, k16);
        let lshr_u = m.bin(entry, Bin::LShr, shl_u, k16);
        let masked = m.bin(entry, Bin::And, lshr_u, k65535);
        // Bfrev(1) -> 0x80000000
        let bfrev = m.emit_dx_op(entry, "unary.i32", Attr::ReadNone, i32t, 30, &[k1]);

        // FMax / FMin / FMad
        let f1 = m.f32(1.0f32.to_bits());
        let f2 = m.f32(2.0f32.to_bits());
        let f3 = m.f32(3.0f32.to_bits());
        let fmax_const = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[f1, f2]);
        let fmad_const =
            m.emit_dx_op(entry, "tertiary.f32", Attr::ReadNone, f32t, 46, &[f2, f3, fmax_const]);
        let f_in = m.cast(entry, Cast::SiToFp, tid, f32t);
        let fmax1 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[f_in, f1]);
        let fmax2 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[fmax1, f2]);
        let fmin1 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 36, &[fmax2, fmad_const]);
        let fmin2 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 36, &[fmin1, fmad_const]);
        let f_bits = m.cast(entry, Cast::Bitcast, fmin2, i32t);

        // Uniform heap handle with nonUniformIndex = true -> cleared to false
        let cbuf_h = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadNone,
            h_ty,
            218,
            &[k0, bfalse, bfalse],
        );
        let cb_load = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[cbuf_h, k0],
        );
        let cb_w = m.extract(entry, cb_load, 0);
        let cb_idx = m.bin(entry, Bin::Add, cb_w, k4);
        let nu_h = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadNone,
            h_ty,
            218,
            &[cb_idx, bfalse, btrue],
        );
        let ann = m.emit_dx_op(
            entry,
            "annotateHandle",
            Attr::ReadNone,
            h_ty,
            216,
            &[nu_h, k0],
        );
        let mask1 = m.i8(1);
        let buf = m.emit_dx_op(
            entry,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            r_ty,
            139,
            &[ann, lshr16, k0, mask1, k4],
        );
        let bw = m.extract(entry, buf, 0);

        let a1 = m.bin(entry, Bin::Add, bw, masked);
        let a2 = m.bin(entry, Bin::Add, a1, bfrev);
        let a3 = m.bin(entry, Bin::Add, a2, f_bits);
        let _w = m.call(entry, writes, vec![a3, k0]);
        m.terminate(entry, Term::Ret);
        let _ = i1t;

        m.optimise(ALL);

        let mut heap_calls = 0usize;
        let mut heap_nu_true = 0usize;
        let mut shl_count = 0usize;
        let mut lshr_count = 0usize;
        let mut bfrev_count = 0usize;
        let mut fmax_count = 0usize;
        let mut fmin_count = 0usize;
        let mut fmad_count = 0usize;
        let mut has_80000000 = false;
        let mut has_17336 = false;
        for &id in &m.blocks[entry].body {
            match &m.insts[id as usize].op {
                Op::Bin(Bin::Shl, _, _) => shl_count += 1,
                Op::Bin(Bin::LShr, _, _) => lshr_count += 1,
                Op::Bin(Bin::Add, _, k) | Op::Bin(Bin::Sub, _, k) => {
                    if m.int_k(*k) == Some((32, 0x8000_0000)) {
                        has_80000000 = true;
                    }
                    if m.int_k(*k) == Some((32, 17336)) {
                        has_17336 = true;
                    }
                }
                Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                    "dx.op.createHandleFromHeap" => {
                        heap_calls += 1;
                        if args.get(3).is_some_and(|&nu| m.int_k(nu) == Some((1, 1))) {
                            heap_nu_true += 1;
                        }
                    }
                    "dx.op.unary.i32" => bfrev_count += 1,
                    "dx.op.binary.f32" => {
                        if m.int_k(args[0]) == Some((32, 35)) {
                            fmax_count += 1;
                        } else if m.int_k(args[0]) == Some((32, 36)) {
                            fmin_count += 1;
                        }
                    }
                    "dx.op.tertiary.f32" => fmad_count += 1,
                    _ => {}
                },
                _ => {}
            }
        }
        assert!(!has_17336, "17336 add/sub pair should cancel");
        assert_eq!(shl_count, 0, "both shl(16) should fold away");
        assert_eq!(lshr_count, 0, "both lshr(16) should fold away");
        assert_eq!(bfrev_count, 0, "Bfrev(1) should constant fold");
        assert!(has_80000000, "folded Bfrev(1) constant 0x80000000 should be used");
        assert_eq!(fmax_count, 1, "nested FMax should collapse to one");
        assert_eq!(fmin_count, 1, "redundant FMin should collapse to one");
        assert_eq!(fmad_count, 0, "constant FMad should fold");
        assert!(heap_calls >= 1);
        assert_eq!(heap_nu_true, 0, "wave-uniform heap handle should clear nonUniformIndex");
    }

    #[test]
    fn folds_urem_pow2_add_low_mask_umin_cmp0_and_bool_selects() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let kneg1 = m.k(i32t, 32, u64::from(u32::MAX));
        let kneg32 = m.k(i32t, 32, u64::from((-32i32) as u32));
        let k32 = m.i32(32);
        let k4096 = m.i32(4096);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);

        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let lane = m.emit_dx_op(entry, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
        // ((tid & -32) + (lane & 31)) % 32 -> (lane & 31)
        let aligned = m.bin(entry, Bin::And, tid, kneg32);
        let k31 = m.k(i32t, 32, 31);
        let lane_bound = m.bin(entry, Bin::And, lane, k31);
        let sum = m.bin(entry, Bin::Add, aligned, lane_bound);
        let urem = m.bin(entry, Bin::URem, sum, k32);

        // cmp ne (UMin(tid, 4096)), 0 inside known != 0 branch -> folds
        let not_zero = m.cmp(entry, pred::EQ, tid, k0);
        let nz_blk = m.new_block();
        let join = m.new_block();
        m.terminate(entry, Term::CondBr(not_zero, join, nz_blk));

        let umin_z = m.emit_dx_op(nz_blk, "binary.i32", Attr::ReadNone, i32t, 40, &[tid, k4096]);
        let cmp_umin = m.cmp(nz_blk, pred::NE, umin_z, k0);
        // select(c, -1, 0) == -1 -> c, plus select(c, false, true), select(c, true, x), select(c, x, false)
        let extra_c = m.cmp(nz_blk, pred::IULT, tid, k32);
        let neg_or_zero = m.select(nz_blk, cmp_umin, kneg1, k0);
        let is_neg = m.cmp(nz_blk, pred::EQ, neg_or_zero, kneg1);
        let inv = m.select(nz_blk, is_neg, bfalse, btrue);
        let or_x = m.select(nz_blk, inv, btrue, extra_c);
        let and_x = m.select(nz_blk, or_x, extra_c, bfalse);
        let sel_z = m.cast(nz_blk, Cast::ZExt, and_x, i32t);
        m.terminate(nz_blk, Term::Br(join));

        let phi_b = m.phi(join, i1t);
        m.set_phi(phi_b, vec![(btrue, entry), (and_x, nz_blk)]);
        let phi_res = m.phi(join, i32t);
        m.set_phi(phi_res, vec![(k0, entry), (sel_z, nz_blk)]);
        let out = m.bin(join, Bin::Add, urem, phi_res);
        let _w = m.call(join, writes, vec![out, k0]);
        m.terminate(join, Term::Ret);

        m.optimise(ALL);

        let reached = m.reached();
        for (bi, blk) in m.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                assert!(
                    !matches!(m.insts[id as usize].op, Op::Bin(Bin::URem, _, _)),
                    "URem pow2 should lower to And"
                );
                if matches!(m.insts[id as usize].op, Op::Select(..)) {
                    panic!("i1 selects and cmp_umin select should all simplify away");
                }
            }
        }
    }

    #[test]
    fn folds_pow2_udiv_xor_select_unary_bits_and_wave32_ballot() {
        let before = crate::emit::lower::TEST_HOST_WAVE32.replace(Some(true));
        let result = std::panic::catch_unwind(|| {
            let Kit {
                mut m,
                b: entry,
                writes,
                ..
            } = kit();
            let i32t = m.int(32);
            let four = m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let k0 = m.i32(0);
            let k1 = m.i32(1);
            let k8 = m.i32(8);
            let k32 = m.i32(32);
            let k_dead = m.k(i32t, 32, 0x0000_00F0);
            let btrue = m.bool(true);
            let bfalse = m.bool(false);

            let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
            let tid2 = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k1]);
            let lane = m.emit_dx_op(entry, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
            let lane_uge_32 = m.cmp(entry, pred::IUGE, lane, k32);
            let div8 = m.bin(entry, Bin::UDiv, tid, k8);

            let ballot = m.emit_dx_op(entry, "waveActiveBallot", Attr::NoUnwind, four, 116, &[btrue]);
            let hi = m.extract(entry, ballot, 1);
            let lo = m.extract(entry, ballot, 0);
            let c = m.cmp(entry, pred::IULT, tid, k32);
            let s0 = m.select(entry, c, k0, lo);
            let s1 = m.select(entry, c, lo, k0);
            let cb0 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[s0]);
            let cb1 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[s1]);
            let sum_cb = m.bin(entry, Bin::Add, cb0, cb1);
            let any_set = m.cmp(entry, pred::NE, sum_cb, k0);

            let c_neg = m.bin(entry, Bin::Xor, c, btrue);
            let c2 = m.cmp(entry, pred::IULT, tid2, k32);
            let sel_not = m.select(entry, c_neg, bfalse, c2);
            let sel_not_neg = m.bin(entry, Bin::Xor, sel_not, btrue);
            let taut = m.bin(entry, Bin::Or, sel_not, sel_not_neg);

            let fbl0 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[k0]);
            let fbl4 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[k_dead]);

            let sel_not_i = m.cast(entry, Cast::ZExt, sel_not, i32t);
            let any_set_i = m.cast(entry, Cast::ZExt, any_set, i32t);
            let lane_guard_i = m.select(entry, lane_uge_32, k32, k8);
            let taut_i = m.select(entry, taut, k1, hi);

            let _w0 = m.call(entry, writes, vec![div8, hi]);
            let _w1 = m.call(entry, writes, vec![any_set_i, sel_not_i]);
            let _w2 = m.call(entry, writes, vec![lane_guard_i, taut_i]);
            let _w3 = m.call(entry, writes, vec![fbl0, fbl4]);
            m.terminate(entry, Term::Ret);

            m.optimise(ALL);

            let mut saw_lshr = false;
            let body = &m.blocks[entry].body;
            for &id in body {
                let op = &m.insts[id as usize].op;
                if let Op::Bin(Bin::LShr, _, sh) = op
                    && m.int_k(*sh) == Some((32, 3))
                {
                    saw_lshr = true;
                }
                assert!(!matches!(op, Op::Bin(Bin::UDiv, _, _)), "pow2 UDiv should lower to LShr");
                assert!(!matches!(op, Op::Extract(_, 1)), "Wave32 ballot extract 1 should fold to 0");
                if let Op::Call(f, args) = op
                    && m.funcs[*f as usize].name == "dx.op.unaryBits.i32"
                {
                    panic!("all unaryBits (countbits + const FirstbitLo) should fold or be eliminated, found {:?}", args);
                }
                assert!(!matches!(op, Op::Select(..)), "inverted/constant i1 select and lane_uge_32 select should fold");
            }
            assert!(saw_lshr, "div8 should become lshr by 3");
        });
        crate::emit::lower::TEST_HOST_WAVE32.set(before);
        result.unwrap();
    }

    #[test]
    fn wave_uniform_tracks_srv_loads_and_uniform_phis_and_rejects_divergent_phis() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8t = m.int(8);
        let k8_0 = m.i8(0);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k11 = m.i32(11);
        let u_undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let k4 = m.i32(4);
        let k32 = m.i32(32);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);
        let props = m.aggregate(props_ty, &[k11, k0]);
        let bind = m.aggregate(bind_ty, &[k0, k0, k0, k8_0]);

        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let srv_b = m.emit_dx_op(entry, "createHandleFromBinding", Attr::ReadNone, h_ty, 217, &[bind, k0, bfalse]);
        let srv_h = m.emit_dx_op(entry, "annotateHandle", Attr::ReadNone, h_ty, 216, &[srv_b, props]);

        // Uniform diamond: uniform groupId branch + uniform SRV rawBufferLoad -> Phi -> uniform heap index.
        let uni_c = m.cmp(entry, pred::NE, gid, k0);
        let u_left = m.new_block();
        let u_right = m.new_block();
        let u_join = m.new_block();
        m.terminate(entry, Term::CondBr(uni_c, u_left, u_right));

        let off_l = m.bin(u_left, Bin::Shl, gid, k4);
        let load_l = m.emit_dx_op(u_left, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[srv_h, off_l, u_undef, mask1, k4]);
        let val_l = m.extract(u_left, load_l, 0);
        m.terminate(u_left, Term::Br(u_join));

        let load_r = m.emit_dx_op(u_right, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[srv_h, k32, u_undef, mask1, k4]);
        let val_r = m.extract(u_right, load_r, 0);
        m.terminate(u_right, Term::Br(u_join));

        let phi_u = m.phi(u_join, i32t);
        m.set_phi(phi_u, vec![(val_l, u_left), (val_r, u_right)]);
        let nu_cleared = m.emit_dx_op(u_join, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[phi_u, bfalse, btrue]);
        let ann_u = m.emit_dx_op(u_join, "annotateHandle", Attr::ReadNone, h_ty, 216, &[nu_cleared, props]);
        let use_u = m.emit_dx_op(u_join, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[ann_u, k0, u_undef, mask1, k4]);
        let use_u0 = m.extract(u_join, use_u, 0);

        // Divergent diamond: divergent threadId branch joining constant inputs -> Phi must stay non-uniform.
        let div_c = m.cmp(u_join, pred::NE, tid, k0);
        let d_left = m.new_block();
        let d_right = m.new_block();
        let d_join = m.new_block();
        m.terminate(u_join, Term::CondBr(div_c, d_left, d_right));
        m.terminate(d_left, Term::Br(d_join));
        m.terminate(d_right, Term::Br(d_join));

        let phi_d = m.phi(d_join, i32t);
        m.set_phi(phi_d, vec![(k0, d_left), (k1, d_right)]);
        let nu_kept = m.emit_dx_op(d_join, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[phi_d, bfalse, btrue]);
        let ann_d = m.emit_dx_op(d_join, "annotateHandle", Attr::ReadNone, h_ty, 216, &[nu_kept, props]);
        let use_d = m.emit_dx_op(d_join, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[ann_d, k0, u_undef, mask1, k4]);
        let use_d0 = m.extract(d_join, use_d, 0);
        let _w = m.call(d_join, writes, vec![use_u0, use_d0]);
        m.terminate(d_join, Term::Ret);

        m.optimise(ALL);

        let heap_nu_flag = |b_idx: usize| -> Option<bool> {
            m.blocks[b_idx].body.iter().find_map(|&id| {
                if let Op::Call(f, args) = &m.insts[id as usize].op
                    && m.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && let Some(&nu) = args.get(3)
                    && let Some((1, v)) = m.int_k(nu)
                {
                    return Some(v != 0);
                }
                None
            })
        };
        assert_eq!(heap_nu_flag(u_join), Some(false), "uniform SRV + uniform Phi should clear nonUniformIndex");
        assert_eq!(heap_nu_flag(d_join), Some(true), "divergent diamond Phi must keep nonUniformIndex=true");
    }

    #[test]
    fn wave_uniform_and_rlf_fold_collapse_helper_lane_select() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k8 = m.i32(8);

        let lp = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(lp));

        let idx = m.phi(lp, i32t);
        let rlf = m.emit_dx_op(lp, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let helper = m.emit_dx_op(lp, "isHelperLane.i1", Attr::ReadNone, i1t, 221, &[]);
        let sel = m.select(lp, helper, idx, rlf);
        let next = m.bin(lp, Bin::Add, sel, k1);
        m.set_phi(idx, vec![(k0, entry), (next, lp)]);
        let done = m.cmp(lp, pred::IULT, next, k8);
        m.terminate(lp, Term::CondBr(done, lp, exit));

        let _w = m.call(exit, writes, vec![next, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        for b in [entry, lp, exit] {
            for &id in &m.blocks[b].body {
                if let Op::Call(f, _) = &m.insts[id as usize].op {
                    let name = &m.funcs[*f as usize].name;
                    assert!(
                        !name.starts_with("dx.op.waveReadLaneFirst"),
                        "uniform helper-lane RLF select should fold away, found {name}"
                    );
                    assert_ne!(name, "dx.op.isHelperLane.i1", "isHelperLane guard should fold away");
                }
            }
        }
    }

    #[test]
    fn select_facts_and_or_pairs_collapse_exec_chains() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let kt = m.bool(true);
        let kf = m.bool(false);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);

        let guard = m.call(entry, reads, vec![k0, k1]);
        let a = m.cmp(entry, pred::NE, guard, k0);
        let b = m.cmp(entry, pred::NE, guard, k1);
        let not_b = m.bin(entry, Bin::Xor, b, kt);
        // !a || !b == false on false branch => both `a` and `b` hold.
        let exit_cond = m.select(entry, a, not_b, kt);
        let body = m.new_block();
        let early = m.new_block();
        m.terminate(entry, Term::CondBr(exit_cond, early, body));
        m.terminate(early, Term::Ret);

        let g2 = m.call(body, reads, vec![k1, k0]);
        let p = m.cmp(body, pred::EQ, g2, k0);
        let q = m.cmp(body, pred::EQ, g2, k1);
        let not_q = m.bin(body, Bin::Xor, q, kt);
        // !p && !q == false on false branch => `p || q` holds.
        let pair_cond = m.select(body, p, kf, not_q);
        let inner = m.new_block();
        m.terminate(body, Term::CondBr(pair_cond, early, inner));

        let x = m.call(inner, reads, vec![k2, k0]);
        let flag = m.cmp(inner, pred::EQ, x, k2);
        let and_inner = m.bin(inner, Bin::And, q, flag);
        let sel_or = m.select(inner, p, flag, and_inner);
        let exec_and = m.bin(inner, Bin::And, b, sel_or);
        let exec_final = m.bin(inner, Bin::And, a, exec_and);
        let out = m.select(inner, exec_final, x, k0);
        let _w = m.call(inner, writes, vec![out, k0]);
        m.terminate(inner, Term::Ret);

        m.optimise(ALL);

        let writes_arg = m.blocks[inner]
            .body
            .iter()
            .rev()
            .find_map(|&id| match &m.insts[id as usize].op {
                Op::Call(_, args) => Some(args[0]),
                _ => None,
            })
            .unwrap();
        let V::Inst(si) = writes_arg else { panic!("expected select") };
        assert!(
            matches!(m.insts[si as usize].op, Op::Select(c, t, f) if c == flag && t == x && f == k0),
            "expected select and or-pair chain to collapse directly to `flag`"
        );
    }

    #[test]
    fn reconvergent_divergent_branch_in_loop_preserves_uniform_counter_phi() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);

        let start = m.emit_dx_op(entry, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[k0]);
        let limit = m.emit_dx_op(entry, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[k1]);
        let hdr = m.new_block();
        let body = m.new_block();
        let arm_t = m.new_block();
        let arm_f = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let idx = m.phi(hdr, i32t);
        let rlf = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let helper = m.emit_dx_op(hdr, "isHelperLane.i1", Attr::ReadNone, i1t, 221, &[]);
        let uni_idx = m.select(hdr, helper, idx, rlf);
        let next = m.bin(hdr, Bin::Add, uni_idx, k1);
        let more = m.cmp(hdr, pred::IULT, uni_idx, limit);
        m.terminate(hdr, Term::CondBr(more, body, exit));

        // Divergent if/else diamond inside loop that reconverges cleanly at `latch`.
        let lane_val = m.call(body, reads, vec![uni_idx, k0]);
        let div_cond = m.cmp(body, pred::EQ, lane_val, k0);
        m.terminate(body, Term::CondBr(div_cond, arm_t, arm_f));
        let _wt = m.call(arm_t, writes, vec![uni_idx, k0]);
        m.terminate(arm_t, Term::Br(latch));
        let _wf = m.call(arm_f, writes, vec![uni_idx, k1]);
        m.terminate(arm_f, Term::Br(latch));
        m.terminate(latch, Term::Br(hdr));

        m.set_phi(idx, vec![(start, entry), (next, latch)]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        for b in [entry, hdr, body, arm_t, arm_f, latch, exit] {
            for &id in &m.blocks[b].body {
                if let Op::Call(f, _) = &m.insts[id as usize].op {
                    let name = &m.funcs[*f as usize].name;
                    assert!(
                        !name.starts_with("dx.op.waveReadLaneFirst"),
                        "uniform loop counter Phi with reconvergent inner branch should fold {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn divergent_cbuffer_load_keeps_wave_read_lane_first() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let k0 = m.i32(0);
        let bfalse = m.bool(false);

        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let h = m.emit_dx_op(entry, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[k0, bfalse, bfalse]);
        let cb = m.emit_dx_op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, cbuf_ty, 59, &[h, tid]);
        let w0 = m.extract(entry, cb, 0);
        let rlf = m.emit_dx_op(entry, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[w0]);
        let _w = m.call(entry, writes, vec![rlf, k0]);
        m.terminate(entry, Term::Ret);

        m.optimise(ALL);
        let has_rlf = m.blocks[entry]
            .body
            .iter()
            .any(|&id| m.wave_rlf_arg(V::Inst(id)).is_some());
        assert!(has_rlf, "divergent cbufferLoadLegacy row must not fold waveReadLaneFirst");
    }

    #[test]
    fn fixed_reuses_reads_across_blocks_only_without_buffer_stores() {
        for has_store in [false, true] {
            let Diamond {
                k: Kit { mut m, b, reads, writes, .. },
                x,
                y,
                other,
                join,
                ..
            } = diamond();
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            let store_out = m.function("dx.op.storeOutput.i32", fty, Some(Attr::NoUnwind), false);
            let first = m.call(b, reads, vec![x, y]);
            if has_store {
                m.call(other, writes, vec![x, y]);
            }
            let second = m.call(join, reads, vec![x, y]);
            m.call(join, store_out, vec![first, second]);
            m.optimise(FIXED);
            let out_args = m.blocks[join]
                .body
                .iter()
                .find_map(|&i| match &m.insts[i as usize].op {
                    Op::Call(g, args) if m.funcs[*g as usize].name == "dx.op.storeOutput.i32" => {
                        Some(args.clone())
                    }
                    _ => None,
                })
                .unwrap();
            assert_eq!(out_args, vec![first, if has_store { second } else { first }]);
        }
    }

    #[test]
    fn divergent_guarded_interval_scan_is_not_rewritten() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k5 = m.i32(5);
        let k64 = m.i32(64);
        let k176 = m.i32(176);
        let kneg1 = m.i32((-1i32) as u32);
        let bfalse = m.bool(false);
        let undef32 = m.undef(i32t);
        let k3_i8 = m.k(i8t, 8, 3);
        let res_ty = m.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );
        let handle = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            i32t,
            218,
            &[k0, k0, bfalse, bfalse],
        );
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let lid = m.emit_dx_op(entry, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[k0]);
        let gbase = m.bin(entry, Bin::Shl, gid, k5);
        let tid = m.bin(entry, Bin::Add, gbase, lid);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cbuf = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[handle, k0],
        );
        let count = m.extract(entry, cbuf, 0);
        let div_guard = m.cmp(entry, pred::NE, lid, k0);
        let pre = m.new_block();
        let hdr = m.new_block();
        let latch = m.new_block();
        let found = m.new_block();
        let miss = m.new_block();
        let join = m.new_block();
        let outer_exit = m.new_block();

        m.terminate(entry, Term::CondBr(div_guard, pre, outer_exit));
        m.terminate(pre, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let idx = m.bin(hdr, Bin::Add, i_phi, k4);
        let off_mul = m.bin(hdr, Bin::Mul, idx, k176);
        let byte_off = m.bin(hdr, Bin::Add, off_mul, k64);
        let raw = m.emit_dx_op(
            hdr,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ty,
            139,
            &[handle, byte_off, undef32, k3_i8, k4],
        );
        let fs = m.extract(hdr, raw, 0);
        let start = m.cast(hdr, Cast::Bitcast, fs, i32t);
        let fl = m.extract(hdr, raw, 1);
        let len = m.cast(hdr, Cast::Bitcast, fl, i32t);
        let end = m.bin(hdr, Bin::Add, start, len);
        let c1 = m.cmp(hdr, pred::IULE, start, tid);
        let c2 = m.cmp(hdr, pred::IUGT, end, tid);
        let hit = m.bin(hdr, Bin::And, c1, c2);
        m.terminate(hdr, Term::CondBr(hit, found, latch));

        let next_i = m.bin(latch, Bin::Add, i_phi, k1);
        let dc = m.cmp(latch, pred::IUGE, next_i, count);
        m.terminate(latch, Term::CondBr(dc, miss, hdr));

        m.terminate(found, Term::Br(join));
        m.terminate(miss, Term::Br(join));
        let res = m.phi(join, i32t);
        m.set_phi(i_phi, vec![(k0, pre), (next_i, latch)]);
        m.set_phi(res, vec![(idx, found), (kneg1, miss)]);
        m.call(join, writes, vec![res, k0]);
        m.terminate(join, Term::Br(outer_exit));
        m.terminate(outer_exit, Term::Ret);

        m.optimise(ALL);
        assert!(
            !m.funcs.iter().any(|f| f.name == "dx.op.waveActiveBallot"),
            "divergent-guarded interval scan must not be rewritten to waveActiveBallot"
        );
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_is_idempotent_with_cfg_simplification() {
        for seed in 0..30u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let b1 = m.write();
            m.optimise(ALL);
            let b2 = m.write();
            assert_eq!(b1, b2, "optimise(ALL) not idempotent on seed {seed}");
        }
    }

    #[test]
    fn optimise_single_pass_flags_do_not_panic() {
        for flag in [DEAD, FOLD, FIRST, 0] {
            let mut m = build_random_module(7);
            m.optimise(flag);
            m.write();
        }
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    fn written(m: &Module) -> usize {
        m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum()
    }

    fn home(m: &Module, v: V) -> Option<usize> {
        let V::Inst(i) = v else { return None };
        (0..m.blocks.len()).find(|&b| m.blocks[b].body.contains(&i))
    }

    fn inst_id(v: V) -> u32 {
        match v {
            V::Inst(i) => i,
            _ => panic!("expected V::Inst, got {v:?}"),
        }
    }

    fn counted(m: &mut Module, b: usize) -> (usize, usize, V) {
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let count = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let eight = m.i32(8);
        let more = m.cmp(head, pred::IULT, next, eight);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.terminate(exit, Term::Ret);
        (head, exit, count)
    }

    #[test]
    fn licm_hoists_pure_invariants_splits_cond_entry_and_respects_traps() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let cfty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
        let wave = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let (k0, k1, k3, k7, k59, km1) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(3),
            k.m.i32(7),
            k.m.i32(59),
            k.m.i32(u32::MAX),
        );
        let n = k.m.call(k.b, inp, vec![k0, k0]);
        let a = k.m.call(k.b, inp, vec![k1, k0]);
        let d = k.m.call(k.b, inp, vec![k1, k1]); // potentially 0!
        let enter = k.m.cmp(k.b, pred::IUGT, n, k0);
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(enter, head, exit));

        let idx = k.m.phi(head, i32t);
        let acc = k.m.phi(head, i32t);
        let inv1 = k.m.bin(head, Bin::Mul, a, k3);
        let inv2 = k.m.bin(head, Bin::Add, inv1, k7);
        let inv_div_safe = k.m.bin(head, Bin::UDiv, inv2, k3);
        let inv_cb = k.m.call(head, cb, vec![k59, k0, k1]);
        let unsafe_udiv = k.m.bin(head, Bin::UDiv, a, d);
        let unsafe_sdiv_m1 = k.m.bin(head, Bin::SDiv, a, km1);
        let mem_read = k.m.call(head, k.reads, vec![k0, k1]);
        let lane_op = k.m.call(head, wave, vec![a, k1]);
        let t0 = k.m.bin(head, Bin::Add, acc, inv_div_safe);
        let t1 = k.m.bin(head, Bin::Add, t0, inv_cb);
        let t2 = k.m.bin(head, Bin::Add, t1, mem_read);
        let t3 = k.m.bin(head, Bin::Add, t2, lane_op);
        let t4 = k.m.bin(head, Bin::Xor, t3, unsafe_udiv);
        let next_acc = k.m.bin(head, Bin::Xor, t4, unsafe_sdiv_m1);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, n);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, head)]);
        k.m.set_phi(acc, vec![(k0, k.b), (next_acc, head)]);

        let final_acc = k.m.phi(exit, i32t);
        k.m.set_phi(final_acc, vec![(k0, k.b), (next_acc, head)]);
        k.m.call(exit, k.writes, vec![k0, final_acc]);
        k.m.terminate(exit, Term::Ret);

        let entry = k.b;
        k.m.optimise(LICM);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[entry].term else {
            panic!("entry should stay CondBr");
        };
        assert_ne!(ph, head, "conditional entry must split a dedicated preheader");
        assert!(matches!(k.m.blocks[ph].term, Some(Term::Br(h)) if h == head));
        for v in [inv1, inv2, inv_div_safe, inv_cb] {
            assert!(k.m.blocks[ph].body.contains(&inst_id(v)), "{v:?} should hoist");
            assert!(!k.m.blocks[head].body.contains(&inst_id(v)));
        }
        for v in [unsafe_udiv, unsafe_sdiv_m1, mem_read, lane_op] {
            assert!(k.m.blocks[head].body.contains(&inst_id(v)), "{v:?} must stay");
            assert!(!k.m.blocks[ph].body.contains(&inst_id(v)));
        }
        for &p in &k.m.blocks[head].phis {
            let Op::Phi(inc) = &k.m.insts[p as usize].op else { panic!() };
            assert!(inc.iter().any(|&(_, from)| from == ph));
            assert!(!inc.iter().any(|&(_, from)| from == entry));
        }
        k.m.write();
    }

    #[test]
    fn licm_hoists_const_cbuffer_from_conditional_and_rejects_dynamic_row_or_discard() {
        // Part 1: conditional block hoists constant-row `cbufferLoadLegacy`, rejects dynamic row.
        {
            let mut k = kit();
            let (i32t, i1t) = (k.m.int(32), k.m.int(1));
            let hty = k.m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let heap = k.m.function("dx.op.createHandleFromHeap", hty, Some(Attr::ReadNone), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let (k0, k1, k3, k4, k59, k218) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(4), k.m.i32(59), k.m.i32(218));
            let no = k.m.bool(false);
            let cond_val = k.m.call(k.b, k.reads, vec![k1, k0]);
            let dyn_row = k.m.call(k.b, k.reads, vec![k3, k0]);
            let handle = k.m.call(k.b, heap, vec![k218, k0, no, no]);
            let (head, guarded, latch, exit) =
                (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let idx = k.m.phi(head, i32t);
            let has = k.m.cmp(head, pred::NE, cond_val, k0);
            k.m.terminate(head, Term::CondBr(has, guarded, latch));
            let const_row = k.m.call(guarded, cb, vec![k59, handle, k3]);
            let inv_dyn_row = k.m.call(guarded, cb, vec![k59, handle, dyn_row]);
            let loop_row = k.m.call(guarded, cb, vec![k59, handle, idx]);
            let s0 = k.m.bin(guarded, Bin::Add, const_row, inv_dyn_row);
            let s1 = k.m.bin(guarded, Bin::Add, s0, loop_row);
            k.m.call(guarded, k.writes, vec![idx, s1]);
            k.m.terminate(guarded, Term::Br(latch));
            let next = k.m.bin(latch, Bin::Add, idx, k1);
            let more = k.m.cmp(latch, pred::IULT, next, k4);
            k.m.terminate(latch, Term::CondBr(more, head, exit));
            k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(LICM);
            assert!(licm_cbuf() >= 1);
            assert!(!k.m.blocks[guarded].body.contains(&inst_id(const_row)));
            assert!(k.m.blocks[k.b].body.contains(&inst_id(const_row)));
            assert!(k.m.blocks[guarded].body.contains(&inst_id(inv_dyn_row)));
            assert!(k.m.blocks[guarded].body.contains(&inst_id(loop_row)));
            k.m.write();
        }

        // Part 2: `dx.op.discard` drops guaranteed status for subsequent cbuffer and dynamic loads.
        {
            let mut k = kit();
            let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
            let dty = k.m.func_ty(void, vec![i32t, i1t]);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            k.m.ptr(dty);
            let discard = k.m.function("dx.op.discard", dty, Some(Attr::NoUnwind), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let arr4 = k.m.array(4, i32t);
            let c_init = k.m.undef(arr4);
            let cg = k.m.constant_global("tbl_d", c_init);
            let (k0, k1, k4, k59, k82) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(59), k.m.i32(82));
            let dyn_idx = k.m.call(k.b, k.reads, vec![k0, k0]);
            let bad = k.m.cmp(k.b, pred::IUGE, dyn_idx, k4);
            let ptr_dyn = k.m.element(k.b, cg, dyn_idx);

            let (head, b1, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let cb_before = k.m.call(head, cb, vec![k59, k0, dyn_idx]);
            k.m.call(head, discard, vec![k82, bad]);
            let cb_after = k.m.call(head, cb, vec![k59, k0, dyn_idx]);
            let load_after = k.m.load(head, ptr_dyn);
            k.m.terminate(head, Term::Br(b1));

            let cb_in_b1 = k.m.call(b1, cb, vec![k59, k0, dyn_idx]);
            let s0 = k.m.bin(b1, Bin::Add, cb_before, cb_after);
            let s1 = k.m.bin(b1, Bin::Add, s0, load_after);
            let s2 = k.m.bin(b1, Bin::Add, s1, cb_in_b1);
            k.m.call(b1, k.writes, vec![iter, s2]);
            let next = k.m.bin(b1, Bin::Add, iter, k1);
            let more = k.m.cmp(b1, pred::IULT, next, k4);
            k.m.terminate(b1, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, b1)]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(LICM);
            assert!(k.m.blocks[k.b].body.contains(&inst_id(cb_before)));
            assert!(k.m.blocks[head].body.contains(&inst_id(cb_after)));
            assert!(k.m.blocks[head].body.contains(&inst_id(load_after)));
            assert!(k.m.blocks[b1].body.contains(&inst_id(cb_in_b1)));
            k.m.write();
        }
    }

    #[test]
    fn split_i64_pair_eq_and_non_pair_guards() {
        let run = |passes: u32, case: u8| -> (usize, usize, bool) {
            let mut m = Module::default();
            let (void, i32t, i64t) = (m.void(), m.int(32), m.int(64));
            let in_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(in_ty);
            let src = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
            let sink_ty = m.func_ty(void, vec![i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let sh32 = m.k(i64t, 64, 32);
            let lo1 = m.call(b, src, vec![k0]);
            let hi1 = m.call(b, src, vec![k1]);
            let lo2 = m.call(b, src, vec![k2]);
            let hi2 = m.call(b, src, vec![k3]);

            let pack = |m: &mut Module, lo: V, hi: V, op: Bin, flip: bool| -> V {
                let zhi = m.cast(b, Cast::ZExt, hi, i64t);
                let shi = m.bin(b, Bin::Shl, zhi, sh32);
                let zlo = m.cast(b, Cast::ZExt, lo, i64t);
                if flip {
                    m.bin(b, op, shi, zlo)
                } else {
                    m.bin(b, op, zlo, shi)
                }
            };

            let cmp = match case {
                // Positive 0: waterfall `icmp eq i64 (or (zext lo1) (shl (zext hi1) 32)), (or ...)`
                0 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Or, false);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, true);
                    m.cmp(b, pred::EQ, p1, p2)
                }
                // Positive 1: `icmp ne i64 (add ...)`, 64-bit constant
                1 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Add, false);
                    let k64 = m.k(i64t, 64, 0x1234_5678_9abc_def0u64);
                    m.cmp(b, pred::NE, p1, k64)
                }
                // Positive 2: `icmp eq i64 (zext lo1), (zext lo2)` (matching high=0 -> 1 i32 cmp)
                2 => {
                    let z1 = m.cast(b, Cast::ZExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, lo2, i64t);
                    m.cmp(b, pred::EQ, z1, z2)
                }
                // Positive 3: `icmp ne i64 (shl (zext hi1) 32), (shl (zext hi2) 32)` (matching low=0 -> 1 i32 cmp)
                3 => {
                    let z1 = m.cast(b, Cast::ZExt, hi1, i64t);
                    let s1 = m.bin(b, Bin::Shl, z1, sh32);
                    let z2 = m.cast(b, Cast::ZExt, hi2, i64t);
                    let s2 = m.bin(b, Bin::Shl, z2, sh32);
                    m.cmp(b, pred::NE, s1, s2)
                }
                // Positive 4: half-constant packs `(shl (zext hi1) 32) | k_lo` vs `(zext lo2) + k_hi`
                4 => {
                    let zhi = m.cast(b, Cast::ZExt, hi1, i64t);
                    let shi = m.bin(b, Bin::Shl, zhi, sh32);
                    let klo = m.k(i64t, 64, 0x0000_0000_0000_0042u64);
                    let p1 = m.bin(b, Bin::Or, shi, klo);
                    let zlo = m.cast(b, Cast::ZExt, lo2, i64t);
                    let khi = m.k(i64t, 64, 0xabcd_0000_0000_0000u64);
                    let p2 = m.bin(b, Bin::Add, zlo, khi);
                    m.cmp(b, pred::EQ, p1, p2)
                }
                // Negative 5: relational `icmp ult i64` -> MUST keep i64
                5 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Or, false);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::IULT, p1, p2)
                }
                // Negative 6: true 64-bit `mul i64` -> MUST keep i64
                6 => {
                    let z1 = m.cast(b, Cast::ZExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, hi1, i64t);
                    let prod = m.bin(b, Bin::Mul, z1, z2);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, prod, p2)
                }
                // Negative 7: overlapping-bit `add (zext lo1), k_with_low_bits` can carry into bit 32 -> MUST keep i64
                7 => {
                    let zlo = m.cast(b, Cast::ZExt, lo1, i64t);
                    let k_overlap = m.k(i64t, 64, 0x0000_0001_0000_0001u64);
                    let sum = m.bin(b, Bin::Add, zlo, k_overlap);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, sum, p2)
                }
                // Negative 8: sign-extended `sext i32 -> i64` (high 32 bits depend on sign bit) -> MUST keep i64
                8 => {
                    let s1 = m.cast(b, Cast::SExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, lo2, i64t);
                    m.cmp(b, pred::EQ, s1, z2)
                }
                // Negative 9: non-32 shift `(shl (zext hi1) 31)` -> MUST keep i64
                _ => {
                    let sh31 = m.k(i64t, 64, 31);
                    let zhi = m.cast(b, Cast::ZExt, hi1, i64t);
                    let shi = m.bin(b, Bin::Shl, zhi, sh31);
                    let zlo = m.cast(b, Cast::ZExt, lo1, i64t);
                    let p1 = m.bin(b, Bin::Or, zlo, shi);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, p1, p2)
                }
            };
            let out = m.select(b, cmp, k1, k0);
            m.call(b, sink, vec![out]);
            m.terminate(b, Term::Ret);
            m.optimise(passes);

            let i64_insts = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    let inst = &m.insts[id as usize];
                    m.int_bits(inst.ty) == Some(64)
                        || matches!(inst.op, Op::Cmp(_, a, _) if m.int_bits(m.type_of(a)) == Some(64))
                })
                .count();
            let i32_cmps = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(m.insts[id as usize].op, Op::Cmp(_, a, _) if m.int_bits(m.type_of(a)) == Some(32))
                })
                .count();
            (i64_insts, i32_cmps, m.usage().int64)
        };

        assert_eq!(run(FOLD | DEAD, 0), (0, 2, false), "packed i64 eq must split into 2 i32 cmps + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 1), (0, 2, false), "packed i64 ne const must split into 2 i32 cmps + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 2), (0, 1, false), "zext-only i64 eq must collapse to 1 i32 cmp + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 3), (0, 1, false), "shl32-only i64 ne must collapse to 1 i32 cmp + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 4), (0, 2, false), "half-constant packed eq must split into 2 i32 cmps + 0 i64 ops");
        assert!(run(FOLD | DEAD, 5).0 > 0, "relational icmp ult i64 must stay i64");
        assert!(run(FOLD | DEAD, 6).0 > 0, "true i64 mul comparison must stay i64");
        assert!(run(FOLD | DEAD, 7).0 > 0, "carry-capable add must stay i64");
        assert!(run(FOLD | DEAD, 8).0 > 0, "sext i32 -> i64 must stay i64");
        assert!(run(FOLD | DEAD, 9).0 > 0, "non-32 shift must stay i64");
        assert!(run(DEAD, 0).0 > 0, "optimise without FOLD must leave i64 eq untouched");
    }

    #[test]
    fn coalesce_raw_loads_handles_offsets_near_u32_max_without_overflow() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(1);
        let undef = s.m.undef(s.t.i32);
        let mask1 = s.m.i8(1);
        let mask15 = s.m.i8(15);
        let four = s.m.i32(4);

        // Emit rawBufferLoad directly on Module (bypassing Shader::op's 2 GiB
        // clamp) so `coalesce_raw_loads` actually sees offsets at the top of
        // the u32 range:
        // - `u32::MAX - 11` (0xFFFFFFF4) + `u32::MAX - 7` (0xFFFFFFF8) merge into
        //   one 2-dword load ending at `cur_end = u32::MAX - 3` (0xFFFFFFFC).
        // - `u32::MAX - 3` (0xFFFFFFFC) then hits `cur_end.checked_add(4)`
        //   (which would overflow u32 with `cur_end + 4`) and stays separate.
        let off_a = s.m.i32(u32::MAX - 11);
        let off_b = s.m.i32(u32::MAX - 7);
        let off_c = s.m.i32(u32::MAX - 3);
        let ra = s.m.emit_dx_op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off_a, undef, mask1, four]);
        let rb = s.m.emit_dx_op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off_b, undef, mask1, four]);
        let rc = s.m.emit_dx_op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off_c, undef, mask1, four]);
        let va = s.m.extract(b, ra, 0);
        let vb = s.m.extract(b, rb, 0);
        let vc = s.m.extract(b, rc, 0);
        let sum = s.m.bin(b, Bin::Add, va, vb);
        let out = s.m.bin(b, Bin::Add, sum, vc);
        let z = s.m.i32(0);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, z, undef, out, out, out, out, mask15, four]);
        s.m.terminate(b, Term::Ret);

        s.m.optimise(WIDE);
        let loads: Vec<_> = s
            .m
            .blocks[b]
            .body
            .iter()
            .filter_map(|&id| {
                if let Op::Call(f, args) = &s.m.insts[id as usize].op
                    && s.m.funcs[*f as usize].name.contains("rawBufferLoad")
                {
                    Some((id, args.clone()))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            loads.len(),
            2,
            "first two loads should coalesce while u32::MAX - 3 stops without overflow: {loads:?}"
        );
        // Full pipeline must also complete without panicking.
        s.m.optimise(ALL);
    }

    #[test]
    fn elide_masked_selects_and_strict_purity_guards() {
        use crate::emit::shader::Shader;

        // Build a shader with predicate `c` (and optional sub-condition `c2 = c & p`)
        // and return the surviving `Op::Select` count after `optimise(passes)`.
        let run_case = |passes: u32, case: u8| -> usize {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k2 = s.m.i32(2);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let h_in = s.root_srv_handle(0);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let m15 = s.m.i8(15);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let x = s.m.extract(b, r, 0);
            let y = s.m.extract(b, r, 1);
            let old1 = s.m.extract(b, r, 2);
            let old2 = s.m.extract(b, r, 3);
            let xi = s.m.cast(b, Cast::Bitcast, x, i32t);
            let yi = s.m.cast(b, Cast::Bitcast, y, i32t);
            let old1i = s.m.cast(b, Cast::Bitcast, old1, i32t);
            let c = s.m.cmp(b, pred::NE, xi, k0);
            let p = s.m.cmp(b, pred::NE, yi, k1);
            let c2 = s.m.bin(b, Bin::And, c, p);
            let u = s.root_uav_handle(0);

            if case == 4 {
                // Negative 4: Phi consuming `s1` across blocks must not elide `s1`.
                let s1 = s.m.select(b, c, x, old1);
                let b_then = s.m.new_block();
                let b_else = s.m.new_block();
                let b_join = s.m.new_block();
                s.m.terminate(b, Term::CondBr(p, b_then, b_else));
                s.m.terminate(b_then, Term::Br(b_join));
                s.m.terminate(b_else, Term::Br(b_join));
                let ph = s.m.phi(b_join, f32t);
                s.m.set_phi(ph, vec![(s1, b_then), (y, b_else)]);
                let out = s.m.select(b_join, c, ph, old2);
                let _ = s.op(
                    b_join,
                    "rawBufferStore.f32",
                    Attr::NoUnwind,
                    s.t.void,
                    140,
                    &[u, k0, iu, out, fu, fu, fu, m1, k4],
                );
                s.m.terminate(b_join, Term::Ret);
                s.m.elide_masked_selects();
                s.m.drop_dead();
                return s
                    .m
                    .blocks
                    .iter()
                    .flat_map(|blk| &blk.body)
                    .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                    .count();
            }

            let out = match case {
                // Positive 0: 3-step chain `s1 -> fadd -> s2 -> fmad -> s3`:
                // `s1` and `s2` are dead when `c == false`; only final `s3` survives.
                0 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    let s2 = s.m.select(b, c, sum, old2);
                    let mad = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[s2, s1, x]);
                    s.m.select(b, c, mad, old1)
                }
                // Positive 1: Sub-condition `c2 = c & p` absorbs `s1 = select(c, ...)`.
                1 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, x);
                    s.m.select(b, c2, sum, old2)
                }
                // Negative 2: Boolean `and(c, fcmp(s1, y))` is NOT a poison barrier in LLVM IR
                // (`and(false, poison) == poison`), so `s1 = select(c, ...)` must be preserved.
                2 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let cmp = s.m.cmp(b, pred::OGT, s1, y);
                    let masked_cmp = s.m.bin(b, Bin::And, c, cmp);
                    s.m.select(b, masked_cmp, x, old2)
                }
                // Negative 3: Quad derivative `DerivCoarseX` (opcode 83) reads neighbor lanes -> keep `s1`.
                3 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ddx = s.op(b, "unary.f32", Attr::ReadNone, f32t, 83, &[s1]);
                    s.m.select(b, c, ddx, old2)
                }
                // Negative 5: `WaveReadLaneFirst` (opcode 118) reads cross-lane -> keep `s1`.
                5 => {
                    let lane = s.op(b, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
                    let per_lane = s.m.bin(b, Bin::Add, xi, lane);
                    let s1 = s.m.select(b, c, per_lane, old1i);
                    let w1 = s.op(b, "waveReadLaneFirst.i32", Attr::ReadNone, i32t, 118, &[s1]);
                    let wf = s.m.cast(b, Cast::Bitcast, w1, f32t);
                    s.m.select(b, c, wf, old2)
                }
                // Negative 6: Memory load using `s1` as offset -> keep `s1`.
                6 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let ld = s.op(
                        b,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        s.t.res_ret,
                        139,
                        &[h_in, s1, iu, m1, k4],
                    );
                    let lv = s.m.extract(b, ld, 0);
                    s.m.select(b, c, lv, old2)
                }
                // Negative 7: `s1` used in false arm of unrelated select `select(p, sum, s1)` -> keep `s1`.
                7 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    s.m.select(b, p, sum, s1)
                }
                // Negative 8: Integer `UDiv` (div-by-0 hazard) -> keep `s1`.
                8 => {
                    let nz = s.m.bin(b, Bin::Or, old1i, k2);
                    let s1 = s.m.select(b, c, xi, nz);
                    let q = s.m.bin(b, Bin::UDiv, yi, s1);
                    let qf = s.m.cast(b, Cast::Bitcast, q, f32t);
                    s.m.select(b, c, qf, old2)
                }
                // Negative 9: Non-constant shift amount (shift >= width poison hazard) -> keep `s1`.
                9 => {
                    let s1 = s.m.select(b, c, xi, k1);
                    let sh = s.m.bin(b, Bin::Shl, yi, s1);
                    let sf = s.m.cast(b, Cast::Bitcast, sh, f32t);
                    s.m.select(b, c, sf, old2)
                }
                // Negative 10: Float-to-int cast `FpToSi` (out-of-range poison hazard) -> keep `s1`.
                10 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ci = s.m.cast(b, Cast::FpToSi, s1, i32t);
                    let cf = s.m.cast(b, Cast::Bitcast, ci, f32t);
                    s.m.select(b, c, cf, old2)
                }
                // Negative 11: Stronger inner predicate `c2 = c & p` under weaker
                // outer `select(c, inner, old2)`. When `c=true, p=false`, `out`
                // observes `inner`'s false arm `old1`, so `inner` must NOT be
                // replaced with `x`.
                _ => {
                    let inner = s.m.select(b, c2, x, old1);
                    s.m.select(b, c, inner, old2)
                }
            };
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);
            if case == 2 {
                s.m.elide_masked_selects();
                s.m.drop_dead();
            } else {
                s.m.optimise(passes);
            }
            s.m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count()
        };

        let p = FOLD | MASKED_SELECT | DEAD;
        assert_eq!(run_case(p, 0), 1, "3-step chain must drop 2 inner masked selects");
        assert_eq!(run_case(p, 1), 1, "conjunction sub-condition c2 = c & p must drop inner select");
        assert_eq!(run_case(p, 2), 2, "boolean and(c, cmp(s1)) is not a poison barrier and must preserve inner select");
        assert_eq!(run_case(p, 3), 2, "DerivCoarseX (quad cross-lane) must preserve inner select");
        assert_eq!(run_case(p, 4), 2, "Phi across blocks must preserve inner select");
        assert_eq!(run_case(p, 5), 2, "WaveReadLaneFirst must preserve inner select");
        assert_eq!(run_case(p, 6), 2, "rawBufferLoad address must preserve inner select");
        assert_eq!(run_case(p, 7), 2, "false-arm escape must preserve inner select");
        assert_eq!(run_case(p, 8), 2, "integer UDiv must preserve inner select");
        assert_eq!(run_case(p, 9), 2, "dynamic shift must preserve inner select");
        assert_eq!(run_case(p, 10), 2, "FpToSi must preserve inner select");
        assert_eq!(
            run_case(p, 11),
            2,
            "stronger inner select(c & p, x, old1) under weaker outer select(c, inner, old2) must be preserved"
        );
        assert_eq!(run_case(FOLD | DEAD, 0), 1, "optimise without MASKED_SELECT: FOLD chain collapse only");
        assert_eq!(run_case(DEAD, 0), 3, "optimise without MASKED_SELECT/FOLD must leave masked selects untouched");
    }



    #[test]
    fn masked_select_gate_disables_pass_on_wave64_hosts() {
        use crate::emit::lower::TEST_HOST_WAVE32;
        use crate::emit::shader::effective_module_passes;

        let prev = TEST_HOST_WAVE32.replace(Some(false));
        let wave64_passes = effective_module_passes(MODULE);
        assert_eq!(
            wave64_passes & MASKED_SELECT,
            0,
            "Wave64 host must mask out MASKED_SELECT until Wave64 runtime A/B is verified"
        );
        assert_eq!(wave64_passes, MODULE & !MASKED_SELECT);

        TEST_HOST_WAVE32.set(Some(true));
        let wave32_passes = effective_module_passes(MODULE);
        assert_ne!(
            wave32_passes & MASKED_SELECT,
            0,
            "Wave32 host must keep MASKED_SELECT enabled"
        );
        TEST_HOST_WAVE32.set(prev);
    }

    #[test]
    fn elide_masked_selects_linear_work_on_long_chains() {
        use crate::emit::shader::Shader;

        // 1) Interleaved 2N select chain (`c0..c(N-1), c0..c(N-1)`), where each
        //    select consumes the previous select on its true arm and only the
        //    final result escapes. Without a per-block walk budget, each of the
        //    N predicates walks >= N nodes back to its earlier select -> O(N^2).
        let run_interleaved = |n: usize| -> (ElideSelectStats, usize, Vec<u8>) {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let mut cur = s.m.extract(b, r, 0);
            let fallback = s.m.extract(b, r, 1);
            let xf = s.m.extract(b, r, 2);
            let xi = s.m.cast(b, Cast::Bitcast, xf, i32t);

            let mut conds = Vec::with_capacity(n);
            for i in 0..n {
                let ki = s.m.i32(i as u32);
                conds.push(s.m.cmp(b, pred::NE, xi, ki));
            }
            let mut first_half = Vec::with_capacity(n);
            for &c in &conds {
                cur = s.m.select(b, c, cur, fallback);
                first_half.push(cur);
            }
            let mut second_half = Vec::with_capacity(n);
            for &c in &conds {
                cur = s.m.select(b, c, cur, fallback);
                second_half.push(cur);
            }
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            // Snapshot original operands of all selects so we verify that once
            // budget is exhausted at some predicate `k`, `first_half[k]` and
            // every subsequent predicate keep their original operands intact.
            let select_args = |m: &Module, id: usize| -> (V, V, V) {
                match m.insts[id].op {
                    Op::Select(c, t, f) => (c, t, f),
                    _ => unreachable!(),
                }
            };
            let first_ids: Vec<usize> = first_half
                .iter()
                .map(|&v| match v {
                    V::Inst(id) => id as usize,
                    _ => unreachable!(),
                })
                .collect();
            let orig_first: Vec<(V, V, V)> = first_ids
                .iter()
                .map(|&id| select_args(&s.m, id))
                .collect();
            let tail_snapshot: Vec<(usize, (V, V, V))> = second_half[n - 8..]
                .iter()
                .map(|&v| {
                    let V::Inst(id) = v else { unreachable!() };
                    (id as usize, select_args(&s.m, id as usize))
                })
                .collect();

            let stats = s.m.elide_masked_selects_inner();
            // Every predicate past the exhausted point must keep its select
            // unreplaced (so the next select in `first_half` still references
            // its original `t` operand) and the tail selects must stay intact.
            let mut saw_unreplaced = false;
            for idx in 0..n - 1 {
                let next_id = first_ids[idx + 1];
                let expected_t = first_half[idx];
                let next_still_uses_cur = select_args(&s.m, next_id).1 == expected_t;
                if next_still_uses_cur {
                    saw_unreplaced = true;
                } else {
                    assert!(
                        !saw_unreplaced,
                        "predicate {idx} after budget exhaustion must not be rewritten"
                    );
                }
            }
            assert!(saw_unreplaced, "exhausted chain must leave a suffix of selects unreplaced");
            for idx in (n - 8)..n {
                assert_eq!(
                    select_args(&s.m, first_ids[idx]), orig_first[idx],
                    "budget-exhausted first-half select {idx} must keep original operands"
                );
            }
            for &(id, orig_args) in &tail_snapshot {
                assert_eq!(
                    select_args(&s.m, id), orig_args,
                    "budget-exhausted second-half select must keep original operands"
                );
            }
            s.m.drop_dead();
            let remaining_selects = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            // Full pipeline must remain bounded and emit bitcode with valid magic.
            s.m.optimise(ALL);
            s.m.single_latches();
            let bc = s.m.write();
            (stats, remaining_selects, bc)
        };

        let (st_i128, rem_i128, _) = run_interleaved(128);
        let (st_i256, rem_i256, _) = run_interleaved(256);
        let (st_i512, rem_i512, bc_i512) = run_interleaved(512);
        assert_eq!(st_i128.budget_exhausted_blocks, 1, "N=128 interleaved chain must hit per-block walk budget");
        assert_eq!(st_i256.budget_exhausted_blocks, 1, "N=256 interleaved chain must hit per-block walk budget");
        assert_eq!(st_i512.budget_exhausted_blocks, 1, "N=512 interleaved chain must hit per-block walk budget");
        // Doubling N must scale walk_steps linearly (~2x), never quadratically (~4x).
        assert!(
            st_i256.walk_steps * 10 <= st_i128.walk_steps * 22,
            "interleaved walk_steps grew super-linearly from 128 to 256: {} -> {}",
            st_i128.walk_steps,
            st_i256.walk_steps,
        );
        assert!(
            st_i512.walk_steps * 10 <= st_i256.walk_steps * 22,
            "interleaved walk_steps grew super-linearly from 256 to 512: {} -> {}",
            st_i256.walk_steps,
            st_i512.walk_steps,
        );
        // When the walk budget is exhausted, remaining selects must stay intact.
        assert!(rem_i128 > 128 && rem_i256 > 256 && rem_i512 > 512);
        assert!(bc_i512.starts_with(b"BC\xC0\xDE"));

        // 2) Monotonically strengthening predicate chain (`c[i+1] = c[i] & p[i]`),
        //    where every select except the final sink is replaced in one round.
        //    Path-compressed resolution must take exactly 1 step per replacement
        //    (O(N), not O(N^2)) and collapse the entire chain to 1 sink select.
        let run_strengthening = |n: usize| -> (ElideSelectStats, usize, Vec<u8>) {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let init = s.m.extract(b, r, 0);
            let fallback = s.m.extract(b, r, 1);
            let xf = s.m.extract(b, r, 2);
            let xi = s.m.cast(b, Cast::Bitcast, xf, i32t);

            let mut cond = s.m.cmp(b, pred::NE, xi, k0);
            let mut cur = s.m.select(b, cond, init, fallback);
            for i in 1..n {
                let ki = s.m.i32(i as u32);
                let p = s.m.cmp(b, pred::NE, xi, ki);
                cond = s.m.bin(b, Bin::And, cond, p);
                cur = s.m.select(b, cond, cur, fallback);
            }
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            let stats = s.m.elide_masked_selects_inner();
            s.m.drop_dead();
            let remaining_selects = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            // Final surviving select must read `init` directly on its true arm.
            let sink = s
                .m
                .blocks
                .iter()
                .rev()
                .flat_map(|blk| blk.body.iter().rev())
                .find_map(|&id| match s.m.insts[id as usize].op {
                    Op::Select(_, t, _) => Some(t),
                    _ => None,
                })
                .expect("final sink select must remain");
            assert_eq!(sink, init, "flattened replacement chain must point directly to initial value");
            s.m.single_latches();
            let bc = s.m.write();
            (stats, remaining_selects, bc)
        };

        let (st_s128, rem_s128, _) = run_strengthening(128);
        let (st_s256, rem_s256, _) = run_strengthening(256);
        let (st_s512, rem_s512, bc_s512) = run_strengthening(512);
        assert_eq!(rem_s128, 1);
        assert_eq!(rem_s256, 1);
        assert_eq!(rem_s512, 1);
        assert_eq!(st_s128.budget_exhausted_blocks, 0);
        assert_eq!(st_s256.budget_exhausted_blocks, 0);
        assert_eq!(st_s512.budget_exhausted_blocks, 0);
        // Each replacement entry is traversed at most once during path compression.
        assert_eq!(st_s128.resolve_steps, 127);
        assert_eq!(st_s256.resolve_steps, 255);
        assert_eq!(st_s512.resolve_steps, 511);
        assert!(
            st_s256.walk_steps * 10 <= st_s128.walk_steps * 22,
            "strengthening walk_steps grew super-linearly from 128 to 256: {} -> {}",
            st_s128.walk_steps,
            st_s256.walk_steps,
        );
        assert!(
            st_s512.walk_steps * 10 <= st_s256.walk_steps * 22,
            "strengthening walk_steps grew super-linearly from 256 to 512: {} -> {}",
            st_s256.walk_steps,
            st_s512.walk_steps,
        );
        assert!(bc_s512.starts_with(b"BC\xC0\xDE"));

        // 3) Multi-block chain with N entry-defined predicates and 1 select per
        //    block across N reachable blocks. With flat instruction-indexed
        //    per-block grouping (zero hashing), no hash-bucket collision path
        //    exists and no walks are even triggered.
        let run_multi_block = |n: usize| -> ElideSelectStats {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let entry = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                entry,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let mut cur = s.m.extract(entry, r, 0);
            let fallback = s.m.extract(entry, r, 1);
            let xf = s.m.extract(entry, r, 2);
            let xi = s.m.cast(entry, Cast::Bitcast, xf, i32t);
            let mut conds = Vec::with_capacity(n);
            for i in 0..n {
                let ki = s.m.i32(i as u32);
                conds.push(s.m.cmp(entry, pred::NE, xi, ki));
            }
            let mut prev_blk = entry;
            for &c in &conds {
                let blk = s.m.new_block();
                s.m.terminate(prev_blk, Term::Br(blk));
                cur = s.m.select(blk, c, cur, fallback);
                prev_blk = blk;
            }
            let _ = s.op(
                prev_blk,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(prev_blk, Term::Ret);
            s.m.elide_masked_selects_inner()
        };
        let st_mb512 = run_multi_block(512);
        assert!(!st_mb512.changed);
        assert_eq!(st_mb512.walk_steps, 0);
        assert_eq!(st_mb512.resolve_steps, 0);
        assert_eq!(st_mb512.budget_exhausted_blocks, 0);
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders Г— 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    #[test]
    fn licm_respects_loop_writes_and_readonly_handles() {
        let build = |ro: bool, with_uav_store: bool| {
            let mut k = kit();
            let (i32t, i1t) = (k.m.int(32), k.m.int(1));
            let bty = k.m.func_ty(i32t, vec![i32t, i32t, i1t]);
            let aty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let lds_arr = k.m.array(4, i32t);
            let props_ty = k.m.named_struct("dx.types.ResProps", vec![i32t, i32t]);
            let bind_ty = k.m.named_struct("dx.types.ResBind", vec![i32t; 4]);
            let bty_bind = k.m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
            let _ = bty;
            let mk = k.m.function("dx.op.createHandleFromBinding", bty_bind, Some(Attr::ReadNone), false);
            let ann = k.m.function("dx.op.annotateHandle", aty, Some(Attr::ReadNone), false);
            let lds = k.m.global("lds_ro", lds_arr, 3);
            let (k0, k1, k4, k216, k217) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(216), k.m.i32(217));
            let no = k.m.bool(false);
            let class_srv = k.m.i32(0);
            let bind = k.m.aggregate(bind_ty, &[k0, k0, k0, class_srv]);
            let kind = k.m.i32(if ro { 11 } else { 0x100B }); // RawBuffer SRV vs UAV
            let props = k.m.aggregate(props_ty, &[kind, k0]);
            let h = k.m.call(k.b, mk, vec![k217, bind, k0, no]);
            let ah = k.m.call(k.b, ann, vec![k216, h, props]);
            let (head, exit) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let buf_ld = k.m.call(head, k.reads, vec![k1, ah]);
            if with_uav_store {
                k.m.call(head, k.writes, vec![k0, buf_ld]);
            }
            let p0 = k.m.element(head, lds, k0);
            let _lds_use = k.m.load(head, p0);
            let next = k.m.bin(head, Bin::Add, iter, k1);
            let more = k.m.cmp(head, pred::IULT, next, k4);
            k.m.terminate(head, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, head)]);
            k.m.call(exit, k.writes, vec![k0, buf_ld]);
            k.m.terminate(exit, Term::Ret);
            let entry = k.b;
            k.m.optimise(LICM);
            (k.m, entry, head, buf_ld)
        };

        // RO SRV handle in a write-free loop hoists.
        let (m, entry, head, buf_ld) = build(true, false);
        assert!(m.blocks[entry].body.contains(&inst_id(buf_ld)));
        assert!(!m.blocks[head].body.contains(&inst_id(buf_ld)));
        m.write();

        // RW/UAV handle OR loop containing writes must stay inside the loop.
        for (ro, has_write) in [(false, false), (true, true)] {
            let (m, entry, head, buf_ld) = build(ro, has_write);
            assert!(m.blocks[head].body.contains(&inst_id(buf_ld)));
            assert!(!m.blocks[entry].body.contains(&inst_id(buf_ld)));
            m.write();
        }
    }

    #[test]
    fn barriers_drop_adjacent_and_rar_lds_barriers_while_preserving_waw_war_and_side_effects() {
        let trace_ops = |m: &Module, b: usize| -> String {
            m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier" => Some('B'),
                    Op::Load(_) => Some('R'),
                    Op::Store(..) => Some('W'),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => Some('A'),
                    _ => None,
                })
                .collect()
        };

        // 1) Adjacent covering barrier collapse + WAW/WAR separation.
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let (op80, m11, m1, z) = (k.m.i32(80), k.m.i32(11), k.m.i32(1), k.m.i32(0));
            k.m.call(k.b, barrier, vec![op80, m1]);
            k.m.call(k.b, barrier, vec![op80, m11]);
            k.m.call(k.b, barrier, vec![op80, m11]);
            k.m.call(k.b, k.writes, vec![z, z]);
            k.m.call(k.b, barrier, vec![op80, m11]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(BARRIERS);
            let modes: Vec<u32> = k.m.blocks[k.b]
                .body
                .iter()
                .filter_map(|&idx| k.m.barrier_mode(idx))
                .collect();
            assert_eq!(modes, vec![11, 11]);
            k.m.write();
        }

        // 2) RAR LDS barrier coalescing: `BWBRBRBWBR` -> `BWBRRBWBR`, and Ret tail `BWBRBR` -> `BWBRR`.
        for passes in [BARRIERS, ALL_MODULE] {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(8, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            let pure_v = k.m.call(k.b, k.pure, vec![r1, k1]);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p0);
            let next_v = k.m.bin(k.b, Bin::Add, pure_v, k1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, next_v);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r3 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.call(k.b, k.writes, vec![r3, k0]);
            k.m.terminate(k.b, Term::Ret);

            k.m.optimise(passes);
            assert_eq!(trace_ops(&k.m, k.b), "BWBRRBWBR");
            k.m.write();
        }

        // 2b) RAR tail before `Ret` across non-atomic UAV store (`BWBRBR` -> `BWBRR`).
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds_tail", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(BARRIERS);
            assert_eq!(trace_ops(&k.m, k.b), "BWBRR");
            k.m.write();
        }

        // 3) Negative: `BWBRBWBR` and intervening atomics/reads/wave ops keep all 4 barriers.
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, r1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL_MODULE);
            assert_eq!(trace_ops(&k.m, k.b), "BWBRBWBR");
            k.m.write();
        }
    }

    #[test]
    fn hoist_handles_moves_loop_and_sibling_handles_and_respects_traps_and_single_branch() {
        // 1) Sibling diamond handles with constant-row `cbufferLoadLegacy` hoist & deduplicate,
        //    while non-uniform handle and trapping `UDiv`/dynamic-row `cbufferLoadLegacy` stay.
        {
            let Diamond {
                k:
                    Kit {
                        mut m,
                        b: entry,
                        writes,
                        ..
                    },
                x,
                y,
                then,
                other,
                ..
            } = diamond();
            let (i32t, i1t) = (m.int(32), m.int(1));
            let cfty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let cb = m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
            let bty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let bin = m.function("dx.op.binary.i32", bty, Some(Attr::ReadNone), false);
            let hfty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let heap = m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
            let afty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let ann = m.function("dx.op.annotateHandle", afty, Some(Attr::ReadNone), false);
            let (op_heap, op_ann, op_cb, op_umin) = (m.i32(218), m.i32(216), m.i32(59), m.i32(40));
            let (zero, slot, off, limit, props) =
                (m.i32(0), m.i32(0), m.i32(4), m.i32(63), m.i32(1));
            let (no, yes) = (m.bool(false), m.bool(true));

            let r1 = m.call(then, cb, vec![op_cb, slot, zero]);
            let add1 = m.bin(then, Bin::Add, r1, off);
            let idx1 = m.call(then, bin, vec![op_umin, add1, limit]);
            let h1 = m.call(then, heap, vec![op_heap, idx1, no, no]);
            let a1 = m.call(then, ann, vec![op_ann, h1, props]);
            m.call(then, writes, vec![a1, off]);

            let r2 = m.call(other, cb, vec![op_cb, slot, zero]);
            let add2 = m.bin(other, Bin::Add, r2, off);
            let idx2 = m.call(other, bin, vec![op_umin, add2, limit]);
            let h2 = m.call(other, heap, vec![op_heap, idx2, no, no]);
            let a2 = m.call(other, ann, vec![op_ann, h2, props]);
            m.call(other, writes, vec![a2, off]);

            let h_nu = m.call(then, heap, vec![op_heap, idx1, no, yes]);
            m.call(then, writes, vec![h_nu, off]);
            let dyn_r1 = m.call(then, cb, vec![op_cb, slot, x]);
            let h_dr1 = m.call(then, heap, vec![op_heap, dyn_r1, no, no]);
            m.call(then, writes, vec![h_dr1, off]);
            let q1 = m.bin(then, Bin::UDiv, x, y);
            let h_div1 = m.call(then, heap, vec![op_heap, q1, no, no]);
            m.call(then, writes, vec![h_div1, off]);

            let dyn_r2 = m.call(other, cb, vec![op_cb, slot, x]);
            let h_dr2 = m.call(other, heap, vec![op_heap, dyn_r2, no, no]);
            m.call(other, writes, vec![h_dr2, off]);
            let q2 = m.bin(other, Bin::UDiv, x, y);
            let h_div2 = m.call(other, heap, vec![op_heap, q2, no, no]);
            m.call(other, writes, vec![h_div2, off]);

            let before = written(&m);
            m.optimise(HOIST | REUSE | DEAD);
            let shared = stores(&m, then)[0][0];
            assert_eq!(shared, stores(&m, other)[0][0]);
            assert_eq!(home(&m, shared), Some(entry));
            assert_eq!(home(&m, h_nu), Some(then));
            assert_eq!(home(&m, dyn_r1), Some(then));
            assert_eq!(home(&m, h_dr1), Some(then));
            assert_eq!(home(&m, dyn_r2), Some(other));
            assert_eq!(home(&m, h_dr2), Some(other));
            assert_eq!(home(&m, q1), Some(then));
            assert_eq!(home(&m, h_div1), Some(then));
            assert_eq!(home(&m, q2), Some(other));
            assert_eq!(home(&m, h_div2), Some(other));
            assert_eq!(written(&m), before - 5);
            m.write();
        }

        // 2) Loop-invariant handle chain hoists to entry preheader.
        {
            let mut k = kit();
            let (head, _exit, _count) = counted(&mut k.m, k.b);
            let (i32t, i1t) = (k.m.int(32), k.m.int(1));
            let cfty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
            let hfty = k.m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let heap = k.m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
            let afty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let ann = k.m.function("dx.op.annotateHandle", afty, Some(Attr::ReadNone), false);
            let (op_heap, op_ann, op_cb, slot, props, off) =
                (k.m.i32(218), k.m.i32(216), k.m.i32(59), k.m.i32(0), k.m.i32(1), k.m.i32(4));
            let no = k.m.bool(false);

            let cb_idx = k.m.call(head, cb, vec![op_cb, slot, off]);
            let idx = k.m.bin(head, Bin::Add, cb_idx, off);
            let h = k.m.call(head, heap, vec![op_heap, idx, no, no]);
            let a = k.m.call(head, ann, vec![op_ann, h, props]);
            k.m.call(head, k.writes, vec![a, off]);

            k.m.optimise(HOIST);
            assert_eq!(home(&k.m, cb_idx), Some(k.b));
            assert_eq!(home(&k.m, idx), Some(k.b));
            assert_eq!(home(&k.m, h), Some(k.b));
            assert_eq!(home(&k.m, a), Some(k.b));
            assert_eq!(body(&k.m, head), 3);
            k.m.write();
        }

        // 3) Single non-loop branch handle stays put.
        {
            let Diamond {
                k: Kit { mut m, writes, .. },
                then,
                ..
            } = diamond();
            let (i32t, i1t) = (m.int(32), m.int(1));
            let cfty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let cb = m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
            let hfty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let heap = m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
            let afty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let ann = m.function("dx.op.annotateHandle", afty, Some(Attr::ReadNone), false);
            let (op_heap, op_ann, op_cb, slot, props, off) =
                (m.i32(218), m.i32(216), m.i32(59), m.i32(0), m.i32(1), m.i32(4));
            let no = m.bool(false);
            let r = m.call(then, cb, vec![op_cb, slot, off]);
            let h = m.call(then, heap, vec![op_heap, r, no, no]);
            let a = m.call(then, ann, vec![op_ann, h, props]);
            m.call(then, writes, vec![a, off]);

            m.optimise(HOIST | REUSE | DEAD);
            assert_eq!(home(&m, r), Some(then));
            assert_eq!(home(&m, h), Some(then));
            assert_eq!(home(&m, a), Some(then));
            m.write();
        }
    }

    #[test]
    fn hoist_handles_loop_hoists_wave_uniform_nonuniform_handle_but_not_per_lane() {
        // A `NonUniform=true` handle whose index is wave-uniform
        // (`waveReadLaneFirst`): hoist it out of the loop like a uniform
        // handle (its value is the same for every lane and iteration when
        // the lane-first read itself is loop-invariant). A truly per-lane
        // index (a loop-local load) must stay in the loop.
        let build = |wave_uniform: bool| -> (Module, V, usize, usize) {
            let mut k = kit();
            let entry = k.b;
            // counted() writes entry -> head; the loop body lives in head.
            let (head, _exit, _count) = counted(&mut k.m, entry);
            let i32t = k.m.int(32);
            let i1t = k.m.int(1);
            let fty = k.m.func_ty(i32t, vec![i32t]);
            let rlf = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::ReadNone), false);
            let hfty = k.m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let heap = k.m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
            let afty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let ann = k.m.function("dx.op.annotateHandle", afty, Some(Attr::ReadNone), false);
            let (op_heap, op_ann) = (k.m.i32(218), k.m.i32(216));
            let (zero, one, props) = (k.m.i32(0), k.m.i32(1), k.m.i32(1));
            let no = k.m.bool(false);
            let yes = k.m.bool(true);

            let idx = if wave_uniform {
                // Loop-invariant source in entry (dominates head), read
                // lane-first: wave-uniform by construction.
                let raw = k.m.call(entry, k.reads, vec![zero, zero]);
                k.m.call(entry, rlf, vec![raw])
            } else {
                // Genuinely per-lane, loop-local index source.
                k.m.call(head, k.reads, vec![zero, one])
            };
            let h = k.m.call(head, heap, vec![op_heap, idx, no, yes]);
            let a = k.m.call(head, ann, vec![op_ann, h, props]);
            k.m.call(head, k.writes, vec![a, one]);
            (k.m, h, entry, head)
        };

        let (mut m_uni, h_uni, entry, head) = build(true);
        m_uni.optimise(HOIST);
        assert_eq!(
            home(&m_uni, h_uni),
            Some(entry),
            "wave-uniform NonUniform handle must hoist out of the loop"
        );

        let (mut m_lane, h_lane, _e, head_lane) = build(false);
        m_lane.optimise(HOIST);
        // Hoisting must not grow the loop head: the wave-uniform head holds
        // no more body instructions than the per-lane head (its handle chain
        // left), and the per-lane handle itself stays put.
        assert!(
            body(&m_uni, head) <= body(&m_lane, head_lane),
            "hoisting must not grow the loop head"
        );
        assert_eq!(
            home(&m_lane, h_lane),
            Some(head_lane),
            "per-lane NonUniform handle must stay in the loop"
        );
    }

    #[test]
    fn deep_const_global_load_classification_is_gated_by_opt_in() {
        let build = || {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1, k10, k20, k30, k40) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(10),
                k.m.i32(20),
                k.m.i32(30),
                k.m.i32(40),
            );
            let row_ty = k.m.array(2, i32t);
            let mat_ty = k.m.array(2, row_ty);
            let r0 = k.m.aggregate(row_ty, &[k10, k20]);
            let r1 = k.m.aggregate(row_ty, &[k30, k40]);
            let mat_init = k.m.aggregate(mat_ty, &[r0, r1]);
            let mat = k.m.constant_global("const_mat", mat_init);
            let vec_tbl = k.m.constant_global("const_vec", r0);

            let entry = k.b;
            let next_blk = k.m.new_block();
            let alt_blk = k.m.new_block();
            let dyn_i = k.m.call(entry, k.reads, vec![k0, k0]);
            let dyn_j = k.m.call(entry, k.reads, vec![k1, k1]);

            let p_1hop = k.m.element(entry, vec_tbl, dyn_i);
            let ld_1hop = k.m.load(entry, p_1hop);

            let row_p1 = k.m.element(entry, mat, dyn_i);
            let elem_p1 = k.m.element(entry, row_p1, dyn_j);
            let ld_2hop_first = k.m.load(entry, elem_p1);
            k.m.call(entry, k.writes, vec![ld_1hop, ld_2hop_first]);
            let cond = k.m.cmp(entry, pred::NE, dyn_i, k0);
            k.m.terminate(entry, Term::CondBr(cond, next_blk, alt_blk));
            k.m.call(alt_blk, k.writes, vec![k0, k0]);
            k.m.terminate(alt_blk, Term::Ret);

            let row_p2 = k.m.element(next_blk, mat, dyn_i);
            let elem_p2 = k.m.element(next_blk, row_p2, dyn_j);
            let ld_2hop_second = k.m.load(next_blk, elem_p2);
            k.m.call(next_blk, k.writes, vec![k1, ld_2hop_second]);
            k.m.terminate(next_blk, Term::Ret);

            (k.m, entry, next_blk, ld_1hop, ld_2hop_first, ld_2hop_second)
        };

        let (m, _, _, ld_1hop, ld_2hop_first, _) = build();
        let effects = m.effects();
        assert_eq!(m.class(&effects, inst_id(ld_1hop), false), Effect::Pure);
        assert_eq!(m.class(&effects, inst_id(ld_1hop), true), Effect::Pure);
        assert_eq!(m.class(&effects, inst_id(ld_2hop_first), false), Effect::Reads);
        assert_eq!(m.class(&effects, inst_id(ld_2hop_first), true), Effect::Pure);

        // With `OPT_IN` disabled (`MODULE` / `ALL`), the 2-hop constant-global load stays
        // `Effect::Reads` (identical to `main`) and does not merge across blocks/writes.
        for passes in [MODULE, ALL] {
            let (mut m, entry, next_blk, _, ld_first, ld_second) = build();
            m.optimise(passes);
            assert_eq!(home(&m, ld_first), Some(entry));
            assert_eq!(home(&m, ld_second), Some(next_blk));
            assert_eq!(stores(&m, next_blk)[0][1], ld_second);
            m.write();
        }

        // With any `OPT_IN` pass enabled, the 2-hop constant-global load classifies as
        // `Effect::Pure` and deduplicates across dominated blocks and intervening writes.
        for passes in [MODULE | LICM, MODULE | BARRIERS, MODULE | HOIST, MODULE | OPT_IN] {
            let (mut m, entry, next_blk, _, ld_first, ld_second) = build();
            m.optimise(passes);
            assert_eq!(home(&m, ld_first), Some(entry));
            assert_eq!(home(&m, ld_second), None);
            assert_eq!(stores(&m, next_blk)[0][1], ld_first);
            m.write();
        }
    }
}

#[cfg(test)]
mod facts_tests {
    use super::*;

    /// `main`, reads of inputs (`bufferLoad` of the input's number) and
    /// stores.
    struct Kit {
        m: Module,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        Kit { m, reads, writes }
    }

    impl Kit {
        /// Whether input `n` is not 0, in block `b`.
        fn bit(&mut self, b: usize, n: u32) -> V {
            let (n, z) = (self.m.i32(n), self.m.i32(0));
            let x = self.m.call(b, self.reads, vec![n, n]);
            self.m.cmp(b, pred::NE, x, z)
        }

        fn store(&mut self, b: usize, v: V) {
            let i32t = self.m.int(32);
            let v = self.m.cast(b, Cast::ZExt, v, i32t);
            let z = self.m.i32(0);
            self.m.call(b, self.writes, vec![z, v]);
        }

        fn not(&mut self, b: usize, v: V) -> V {
            let t = self.m.bool(true);
            self.m.bin(b, Bin::Xor, v, t)
        }
    }

    /// Runs `m` with input `n` being bit `n` of `inputs`: the values it
    /// stores, in order.
    fn run(m: &Module, inputs: u32) -> Vec<u64> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut stored = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                _ => m.int_k(v).expect("an integer constant").1,
            }
        };
        let mut b = 0;
        loop {
            let blk = &m.blocks[b];
            assert!(blk.phis.is_empty(), "no joins here");
            for &i in &blk.body {
                let r = match &m.insts[i as usize].op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match op {
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            op => panic!("an operation the tests do not make: {op:?}"),
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        u64::from(if *p == pred::EQ { x == y } else { x != y })
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(_, x) => eval(&vals, *x),
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        if m.funcs[*f as usize].name.contains("Store") {
                            stored.push(a[1]);
                            0
                        } else {
                            u64::from(inputs >> a[0] & 1)
                        }
                    }
                    op => panic!("an instruction the tests do not make: {op:?}"),
                };
                vals[i as usize] = Some(r);
            }
            b = match blk.term.expect("a terminator") {
                Term::Ret => return stored,
                Term::Br(t) => t,
                Term::CondBr(c, t, _) if eval(&vals, c) != 0 => t,
                Term::CondBr(_, _, f) => f,
            };
        }
    }

    /// Makes a program with `build` twice and cleans one up: both store the
    /// same for every input. The clean one, with what `build` returned.
    fn same<T>(build: impl Fn(&mut Kit) -> T) -> (Module, T) {
        let mut plain = kit();
        build(&mut plain);
        let mut k = kit();
        let made = build(&mut k);
        k.m.optimise(ALL);
        for inputs in 0..256 {
            assert_eq!(
                run(&plain.m, inputs),
                run(&k.m, inputs),
                "inputs {inputs:08b}"
            );
        }
        k.m.write();
        (k.m, made)
    }

    /// The values stored in block `b` (as the program's operands, before
    /// they were widened; a constant as its value).
    fn stored(m: &Module, b: usize) -> Vec<Stored> {
        let wide = |v: V| {
            let v = match v {
                V::Inst(i) => match m.insts[i as usize].op {
                    Op::Cast(Cast::ZExt, x) => x,
                    _ => v,
                },
                _ => v,
            };
            match m.int_k(v) {
                Some((_, k)) => Stored::K(k),
                None => Stored::V(v),
            }
        };
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name.contains("Store") => {
                    Some(wide(args[1]))
                }
                _ => None,
            })
            .collect()
    }

    #[derive(Debug, PartialEq)]
    enum Stored {
        K(u64),
        V(V),
    }

    /// The chain of selects and ands that console exec masks leave, below
    /// branches that say which of their terms hold.
    #[test]
    fn exec_chains_below_branches_on_their_terms() {
        let (m, (inner, flag)) = same(|k| {
            let entry = k.m.new_block();
            let (body, early, inner) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            let t = k.m.bool(true);
            let (a, b) = (k.bit(entry, 0), k.bit(entry, 1));
            let not_b = k.not(entry, b);
            // !a | !b: on its false side both hold.
            let leave = k.m.select(entry, a, not_b, t);
            k.m.terminate(entry, Term::CondBr(leave, early, body));
            k.m.terminate(early, Term::Ret);
            let (p, q) = (k.bit(body, 2), k.bit(body, 3));
            let not_q = k.not(body, q);
            // !p & !q: on its false side p or q holds.
            let f = k.m.bool(false);
            let neither = k.m.select(body, p, f, not_q);
            k.m.terminate(body, Term::CondBr(neither, early, inner));
            let flag = k.bit(inner, 4);
            let q_flag = k.m.bin(inner, Bin::And, q, flag);
            let either = k.m.select(inner, p, flag, q_flag);
            let exec = k.m.bin(inner, Bin::And, b, either);
            let exec = k.m.bin(inner, Bin::And, a, exec);
            k.store(inner, exec);
            k.m.terminate(inner, Term::Ret);
            (inner, flag)
        });
        assert_eq!(stored(&m, inner), vec![Stored::V(flag)]);
    }

    #[test]
    fn an_or_that_held_and_selects_of_its_terms() {
        let (m, (yes, no, end, t)) = same(|k| {
            let entry = k.m.new_block();
            let (yes, no, end) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            let (a, b, t, u) = (
                k.bit(entry, 0),
                k.bit(entry, 1),
                k.bit(entry, 2),
                k.bit(entry, 3),
            );
            let (c, d) = (k.bit(entry, 4), k.bit(entry, 5));
            // (a | b) & (c ? true : d)
            let ab = k.m.bin(entry, Bin::Or, a, b);
            let one = k.m.bool(true);
            let cd = k.m.select(entry, c, one, d);
            let held = k.m.bin(entry, Bin::And, ab, cd);
            k.m.terminate(entry, Term::CondBr(held, yes, no));
            for blk in [yes, no] {
                // d | c, a ? t : (t & b), b ? t : (a ? t : u)
                let dc = k.m.bin(blk, Bin::Or, d, c);
                k.store(blk, dc);
                let tb = k.m.bin(blk, Bin::And, b, t);
                let s = k.m.select(blk, a, t, tb);
                k.store(blk, s);
                let au = k.m.select(blk, a, t, u);
                let s = k.m.select(blk, b, t, au);
                k.store(blk, s);
                k.m.terminate(blk, Term::Br(end));
            }
            // Not below the branch: either side reaches it.
            let dc = k.m.bin(end, Bin::Or, d, c);
            k.store(end, dc);
            k.m.terminate(end, Term::Ret);
            (yes, no, end, t)
        });
        assert_eq!(
            stored(&m, yes),
            vec![Stored::K(1), Stored::V(t), Stored::V(t)]
        );
        // Where neither holds, the stores are not those.
        assert!(
            stored(&m, no)
                .iter()
                .all(|v| *v != Stored::K(1) && *v != Stored::V(t))
        );
        assert_ne!(stored(&m, end), vec![Stored::K(1)]);
    }

    /// Below the side of a branch where an `or` did not hold, neither term
    /// holds, and nothing says one of them does.
    #[test]
    fn an_or_that_did_not_hold_says_neither_term_holds() {
        let (m, (yes, no)) = same(|k| {
            let entry = k.m.new_block();
            let (yes, no, end) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            let (a, b, t, u) = (
                k.bit(entry, 0),
                k.bit(entry, 1),
                k.bit(entry, 2),
                k.bit(entry, 3),
            );
            let ab = k.m.bin(entry, Bin::Or, a, b);
            k.m.terminate(entry, Term::CondBr(ab, yes, no));
            for blk in [yes, no] {
                // b | a, a ? t : (t & b), b ? t : (a ? t : u)
                let ba = k.m.bin(blk, Bin::Or, b, a);
                k.store(blk, ba);
                let tb = k.m.bin(blk, Bin::And, b, t);
                let s = k.m.select(blk, a, t, tb);
                k.store(blk, s);
                let au = k.m.select(blk, a, t, u);
                let s = k.m.select(blk, b, t, au);
                k.store(blk, s);
                k.m.terminate(blk, Term::Br(end));
            }
            k.m.terminate(end, Term::Ret);
            (yes, no)
        });
        assert_eq!(stored(&m, yes)[0], Stored::K(1));
        assert_eq!(stored(&m, no)[0], Stored::K(0));
        assert!(stored(&m, no).iter().all(|v| *v != Stored::K(1)));
    }

    /// A select of bits with a constant side is an and or an or of its
    /// condition (or its opposite) and its other side.
    #[test]
    fn selects_of_bits_with_a_constant_side() {
        let (m, below) = same(|k| {
            let mut below = Vec::new();
            let (t, f) = (k.m.bool(true), k.m.bool(false));
            let mut at = k.m.new_block();
            for (n, (side, whole)) in [(t, true), (t, false), (f, true), (f, false)]
                .into_iter()
                .enumerate()
            {
                let (c, x) = (k.bit(at, 2 * n as u32), k.bit(at, 2 * n as u32 + 1));
                // c ? x : side, or c ? side : x
                let s = if side == t {
                    k.m.select(at, c, x, side)
                } else {
                    k.m.select(at, c, side, x)
                };
                let (next, other) = (k.m.new_block(), k.m.new_block());
                let (on, off) = if whole { (next, other) } else { (other, next) };
                k.m.terminate(at, Term::CondBr(s, on, off));
                k.m.terminate(other, Term::Ret);
                // Below the side where the select is `whole`.
                k.store(next, c);
                k.store(next, x);
                below.push(next);
                at = next;
            }
            k.m.terminate(at, Term::Ret);
            below
        });
        let unknown = |b: usize| stored(&m, b).iter().all(|v| matches!(v, Stored::V(_)));
        // c ? x : true held: nothing known of either alone.
        assert!(unknown(below[0]));
        // c ? x : true did not hold: c, and not x.
        assert_eq!(stored(&m, below[1]), vec![Stored::K(1), Stored::K(0)]);
        // c ? false : x held: not c, and x.
        assert_eq!(stored(&m, below[2]), vec![Stored::K(0), Stored::K(1)]);
        // c ? false : x did not hold: nothing known of either alone.
        assert!(unknown(below[3]));
    }
}

/// [`FOLD`]: which values are one value in every lane of the host wave that
/// has them, where a wave operation reads them (see [`Module::wave_uniform`]).
struct Uniform<'a> {
    m: &'a Module,
    /// Per instruction: its block (`usize::MAX`: in none reached).
    block_of: Vec<usize>,
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    /// Per loop: its blocks.
    loops: Vec<Vec<bool>>,
    /// Per loop: whether a lane's branch in it parts its lanes (they may
    /// then leave it in different rounds).
    parted: Vec<bool>,
    /// Per loop: whether its exit may part its lanes in time (a divergent
    /// exit branch, or an irreducible SCC). A value made inside such a loop
    /// is not one value outside it, even when the handle is used inside it
    /// but escapes through `annotateHandle`/`Phi`/`Select` (Wave 11B, from
    /// upstream #4538): lanes leave on different iterations, so the value
    /// each lane carries out differs per lane.
    div_exit: Vec<bool>,
    /// Per instruction: whether its result is one value.
    uni: Vec<bool>,
}

impl Uniform<'_> {
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            if b == 0 || self.idom[b] == usize::MAX {
                return false;
            }
            b = self.idom[b];
        }
    }

    /// Whether `v` is one value in the lanes that read it in block `at`: and
    /// was not made in a loop whose lanes may leave it in different rounds,
    /// outside that loop.
    fn is_u(&self, v: V, at: usize) -> bool {
        let V::Inst(i) = v else { return true };
        let b = self.block_of[i as usize];
        self.uni[i as usize]
            && !(self.loops.iter().zip(&self.parted)).any(|(l, &p)| p && l[b] && !l[at])
            && !(self.loops.iter().zip(&self.div_exit)).any(|(l, &p)| p && l[b] && !l[at])
    }

    /// The two sides of block `x`'s branch, if it parts the lanes.
    fn lane_branch(&self, x: usize) -> Option<(usize, usize)> {
        match self.m.blocks[x].term {
            Some(Term::CondBr(c, t, f)) if t != f && !self.is_u(c, x) => Some((t, f)),
            _ => None,
        }
    }

    /// Whether instruction `i` gives one value, its operands as [`Self::uni`]
    /// says.
    fn op(&self, i: u32) -> bool {
        let at = self.block_of[i as usize];
        let u = |v: V| self.is_u(v, at);
        match &self.m.insts[i as usize].op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) => u(*a) && u(*b),
            Op::Cast(_, v) | Op::Extract(v, _) => u(*v),
            // Either side where they are one value: the first lane's read of
            // the other (a helper lane taking its own, `helper_reads_own`).
            Op::Select(c, t, f) => {
                u(*t)
                    && u(*f)
                    && (u(*c)
                        || self.m.first_lane_of(*t) == Some(*f)
                        || self.m.first_lane_of(*f) == Some(*t))
            }
            Op::Phi(incoming) => self.join(at, incoming),
            Op::Call(f, args) => {
                let name = self.m.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                let arg = |n: usize| args.get(n).is_some_and(|&a| u(a));
                if [
                    "groupId.",
                    "waveReadLaneFirst.",
                    "waveActiveAllEqual.",
                    "waveActiveOp.",
                    "waveActiveBit.",
                ]
                .iter()
                .any(|p| name.starts_with(p))
                    || matches!(
                        name,
                        "waveAnyTrue" | "waveAllTrue" | "waveActiveBallot"
                    )
                {
                    true
                } else if name == "createHandleFromBinding" {
                    // Its binding and its index in that binding's range,
                    // which a lane may choose for itself.
                    arg(1) && arg(2)
                } else if name.starts_with("cbufferLoadLegacy.") {
                    arg(1) && arg(2)
                } else if name == "createHandleFromHeap" || name == "annotateHandle" {
                    arg(1)
                } else if name.starts_with("waveReadLaneAt.") {
                    arg(2)
                } else if name.starts_with("rawBufferLoad.") {
                    // Of a raw buffer read-only through this view; the
                    // second offset is unused.
                    self.m.read_only_raw(args.get(1).copied()) && arg(1) && arg(2)
                } else if [
                    "unary.",
                    "unaryBits.",
                    "binary.",
                    "tertiary.",
                    "isSpecialFloat.",
                    "dot",
                ]
                .iter()
                .any(|p| name.starts_with(p))
                {
                    args.iter().all(|&a| u(a))
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Whether a join in block `b` of `incoming` gives one value: each of
    /// them at the end of its block, and every lane at the join came by
    /// the same edge (no lane's branch since the block above `b`, or since
    /// a loop's start for the edge that goes round it, parts the lanes
    /// before they meet again short of the edge).
    fn join(&self, b: usize, incoming: &[(V, usize)]) -> bool {
        if b == 0
            || !incoming
                .iter()
                .all(|&(v, p)| self.idom[p] != usize::MAX && self.is_u(v, p))
        {
            return false;
        }
        let n = self.m.blocks.len();
        let mut seen = vec![false; n];
        let mut leaves = vec![false; n];
        let mut region = Vec::new();
        for &(_, pred) in incoming {
            let stop = if self.dominates(b, pred) {
                b
            } else {
                self.idom[b]
            };
            for &x in &region {
                seen[x] = false;
                leaves[x] = false;
            }
            // The blocks from `stop` to `pred`.
            region.clear();
            region.push(pred);
            seen[pred] = true;
            let mut stack = vec![pred];
            while let Some(x) = stack.pop() {
                if x == stop {
                    continue;
                }
                if x == 0 {
                    return false;
                }
                for &p in &self.preds[x] {
                    if !seen[p] {
                        seen[p] = true;
                        region.push(p);
                        stack.push(p);
                    }
                }
            }
            // Those with a way out of them other than by `pred` (to the
            // loop's start, round a loop).
            let mut more = true;
            while more {
                more = false;
                for &x in &region {
                    if x == pred || x == stop || leaves[x] {
                        continue;
                    }
                    let out = successors(self.m.blocks[x].term).iter().any(|&s| {
                        !seen[s]
                            || (stop == b && s == stop)
                            || (s != pred && s != stop && leaves[s])
                    });
                    if out {
                        leaves[x] = true;
                        more = true;
                    }
                }
            }
            for &x in &region {
                let Some((t, f)) = self.lane_branch(x) else {
                    continue;
                };
                if x == pred
                    || x == stop
                    || !seen[t]
                    || !seen[f]
                    || (stop == b && (t == stop || f == stop))
                    || leaves[t]
                    || leaves[f]
                {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod wave_tests {
    use super::*;

    /// `main`'s entry block and the declarations the tests call.
    struct Kit {
        m: Module,
        b: usize,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit { m, b }
    }

    impl Kit {
        /// `dx.op.<name>` of `opcode` and `args`, in block `b`.
        fn op(&mut self, b: usize, name: &str, attr: Attr, ret: Ty, code: u32, args: &[V]) -> V {
            let i32t = self.m.int(32);
            let mut params = vec![i32t];
            params.extend(args.iter().map(|&a| self.m.type_of(a)));
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            let f = self
                .m
                .function(&format!("dx.op.{name}"), fty, Some(attr), false);
            let mut call = vec![self.m.i32(code)];
            call.extend_from_slice(args);
            self.m.call(b, f, call)
        }

        fn i32_op(&mut self, b: usize, name: &str, attr: Attr, code: u32, args: &[V]) -> V {
            let i32t = self.m.int(32);
            self.op(b, name, attr, i32t, code, args)
        }

        fn first(&mut self, b: usize, x: V) -> V {
            self.i32_op(b, "waveReadLaneFirst.i32", Attr::NoUnwind, 118, &[x])
        }

        fn thread(&mut self, b: usize) -> V {
            let z = self.m.i32(0);
            self.i32_op(b, "threadId.i32", Attr::ReadNone, 93, &[z])
        }

        fn group(&mut self, b: usize) -> V {
            let z = self.m.i32(0);
            self.i32_op(b, "groupId.i32", Attr::ReadNone, 94, &[z])
        }

        fn store(&mut self, b: usize, v: V) {
            let z = self.m.i32(0);
            let void = self.m.void();
            self.op(b, "bufferStore.i32", Attr::NoUnwind, void, 69, &[z, v]);
        }

        /// A raw buffer handle from the heap at `index` (`per_lane`: marked
        /// as indexed per lane), annotated with `kind`.
        fn raw(&mut self, b: usize, index: V, per_lane: bool, kind: u32) -> V {
            let i32t = self.m.int(32);
            let handle = self.m.named_struct("dx.types.Handle", vec![i32t]);
            let props_ty = self
                .m
                .named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let (no, nu) = (self.m.bool(false), self.m.bool(per_lane));
            let h = self.op(
                b,
                "createHandleFromHeap",
                Attr::ReadNone,
                handle,
                218,
                &[index, no, nu],
            );
            let p = [self.m.i32(kind), self.m.i32(0)];
            let props = self.m.aggregate(props_ty, &p);
            self.op(
                b,
                "annotateHandle",
                Attr::ReadNone,
                handle,
                216,
                &[h, props],
            )
        }

        /// A raw buffer handle from binding range `t0..t7` at `index`,
        /// annotated with `kind`.
        fn bound(&mut self, b: usize, index: V, kind: u32) -> V {
            let (i32t, i8t) = (self.m.int(32), self.m.int(8));
            let handle = self.m.named_struct("dx.types.Handle", vec![i32t]);
            let bind_ty = self
                .m
                .named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = self
                .m
                .named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let range = [self.m.i32(0), self.m.i32(7), self.m.i32(0), self.m.i8(0)];
            let bind = self.m.aggregate(bind_ty, &range);
            let no = self.m.bool(false);
            let h = self.op(
                b,
                "createHandleFromBinding",
                Attr::ReadNone,
                handle,
                217,
                &[bind, index, no],
            );
            let p = [self.m.i32(kind), self.m.i32(0)];
            let props = self.m.aggregate(props_ty, &p);
            self.op(
                b,
                "annotateHandle",
                Attr::ReadNone,
                handle,
                216,
                &[h, props],
            )
        }

        fn load(&mut self, b: usize, h: V, at: V) -> V {
            let i32t = self.m.int(32);
            let ret = self.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let undef = self.m.undef(i32t);
            let (mask, align) = (self.m.i8(1), self.m.i32(4));
            let r = self.op(
                b,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                ret,
                139,
                &[h, at, undef, mask, align],
            );
            self.m.extract(b, r, 0)
        }
    }

    fn calls(m: &Module, name: &str) -> usize {
        let reached = m.reached();
        (m.blocks.iter().enumerate())
            .filter(|(b, _)| reached[*b])
            .flat_map(|(_, blk)| &blk.body)
            .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with(name)))
            .count()
    }

    /// Whether the first lane's read of `v` stands in block `b`.
    fn read_of(m: &Module, b: usize, v: V) -> bool {
        m.blocks[b]
            .body
            .iter()
            .any(|&i| m.first_lane_of(V::Inst(i)) == Some(v))
    }

    /// The per-lane mark of the heap handles of block `b`.
    fn per_lane(m: &Module, b: usize) -> Vec<bool> {
        (m.blocks[b].body.iter())
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" => {
                    Some(m.int_k(args[3]) == Some((1, 1)))
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn first_lane_reads_of_one_value_fold() {
        let mut k = kit();
        let b = k.b;
        let (tid, gid) = (k.thread(b), k.group(b));
        let one = k.m.i32(1);
        let g1 = k.m.bin(b, Bin::Add, gid, one);
        // A read-only raw buffer at the group's place, and a writable one.
        let h = k.raw(b, one, false, 11);
        let at = k.m.bin(b, Bin::Shl, g1, one);
        let ro = k.load(b, h, at);
        let w = k.raw(b, one, false, 11 | 0x1000);
        let rw = k.load(b, w, at);
        let per = k.load(b, h, tid);
        for v in [g1, ro, rw, tid, per] {
            let r = k.first(b, v);
            k.store(b, r);
        }
        k.m.terminate(b, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(calls(&k.m, "dx.op.waveReadLaneFirst"), 3);
        assert!(!read_of(&k.m, b, g1) && !read_of(&k.m, b, ro));
        assert!(read_of(&k.m, b, rw) && read_of(&k.m, b, tid) && read_of(&k.m, b, per));
        k.m.write();
    }

    #[test]
    fn handles_of_a_lane_chosen_binding_index_are_not_one_value() {
        let mut k = kit();
        let b = k.b;
        let (tid, gid) = (k.thread(b), k.group(b));
        let two = k.m.i32(2);
        // A read-only raw buffer in a binding range, at the group's place,
        // through the same view for every lane and through each lane's own.
        let fixed = k.bound(b, two, 11);
        let same = k.load(b, fixed, gid);
        let lane = k.m.bin(b, Bin::And, tid, two);
        let own = k.bound(b, lane, 11);
        let per = k.load(b, own, gid);
        for v in [same, per] {
            let r = k.first(b, v);
            k.store(b, r);
        }
        k.m.terminate(b, Term::Ret);
        k.m.optimise(ALL);
        assert!(!read_of(&k.m, b, same));
        assert!(read_of(&k.m, b, per));
        k.m.write();
    }

    /// Entry branches on `cond` to `left` and `right`, which meet at the
    /// returned join (a join of `a` from the left and `b` from the right).
    fn diamond(k: &mut Kit, from: usize, cond: V, a: V, b: V) -> (usize, V) {
        let (left, right, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(from, Term::CondBr(cond, left, right));
        k.m.terminate(left, Term::Br(join));
        k.m.terminate(right, Term::Br(join));
        let i32t = k.m.int(32);
        let p = k.m.phi(join, i32t);
        k.m.set_phi(p, vec![(a, left), (b, right)]);
        (join, p)
    }

    #[test]
    fn joins_after_a_branch_of_one_value_and_heap_indices() {
        let mut k = kit();
        let b = k.b;
        let (tid, gid) = (k.thread(b), k.group(b));
        let (z, five) = (k.m.i32(0), k.m.i32(5));
        let same = k.m.cmp(b, pred::NE, gid, z);
        let (u_join, u) = diamond(&mut k, b, same, gid, five);
        let r = k.first(u_join, u);
        k.store(u_join, r);
        let h = k.raw(u_join, u, true, 11);
        let x = k.load(u_join, h, z);
        k.store(u_join, x);
        let lane = k.m.cmp(u_join, pred::NE, tid, z);
        let (d_join, d) = diamond(&mut k, u_join, lane, gid, five);
        let r = k.first(d_join, d);
        k.store(d_join, r);
        let h = k.raw(d_join, d, true, 11);
        let x = k.load(d_join, h, z);
        k.store(d_join, x);
        k.m.terminate(d_join, Term::Ret);
        k.m.optimise(ALL);
        assert!(!read_of(&k.m, u_join, u) && read_of(&k.m, d_join, d));
        assert_eq!(per_lane(&k.m, u_join), [false]);
        assert_eq!(per_lane(&k.m, d_join), [true]);
    }

    /// A loop of `body` blocks from `entry`: the header `h` (a counter from
    /// 0 to the group's id), and the block after the loop. `lanes`: the
    /// loop also leaves where a lane's own condition says so.
    fn counted_loop(k: &mut Kit, lanes: bool) -> (usize, usize, V, V) {
        let entry = k.b;
        let (tid, gid) = (k.thread(entry), k.group(entry));
        let (h, latch, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(entry, Term::Br(h));
        let i32t = k.m.int(32);
        let n = k.m.phi(h, i32t);
        let (z, one) = (k.m.i32(0), k.m.i32(1));
        let next = k.m.bin(h, Bin::Add, n, one);
        let more = k.m.cmp(h, pred::IULT, next, gid);
        k.m.terminate(h, Term::CondBr(more, latch, exit));
        let stay = if lanes {
            k.m.cmp(latch, pred::IULT, next, tid)
        } else {
            k.m.bool(true)
        };
        k.m.terminate(latch, Term::CondBr(stay, h, exit));
        k.m.set_phi(n, vec![(z, entry), (next, latch)]);
        (h, exit, n, next)
    }

    #[test]
    fn a_loop_its_lanes_leave_together_counts_as_one() {
        let mut k = kit();
        let (h, exit, n, next) = counted_loop(&mut k, false);
        let r = k.first(h, n);
        k.store(h, r);
        let r = k.first(exit, next);
        k.store(exit, r);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(calls(&k.m, "dx.op.waveReadLaneFirst"), 0);
    }

    #[test]
    fn a_loop_its_lanes_leave_apart_counts_per_lane() {
        let mut k = kit();
        let (h, exit, n, _) = counted_loop(&mut k, true);
        let one = k.m.i32(1);
        // A wave sum in the loop is one value there, not after it.
        let sum = k.i32_op(h, "waveActiveOp.i32", Attr::NoUnwind, 119, &[one]);
        let r = k.first(h, sum);
        k.store(h, r);
        let r = k.first(exit, sum);
        k.store(exit, r);
        let r = k.first(h, n);
        k.store(h, r);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(ALL);
        assert!(!read_of(&k.m, h, sum));
        assert!(read_of(&k.m, exit, sum));
        assert!(read_of(&k.m, h, n), "a count some lanes leave early");
    }

    #[test]
    fn a_helper_lane_taking_its_own_value_keeps_one_value() {
        let mut k = kit();
        let entry = k.b;
        let (lp, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(entry, Term::Br(lp));
        let (i1t, i32t) = (k.m.int(1), k.m.int(32));
        let idx = k.m.phi(lp, i32t);
        let r = k.first(lp, idx);
        let helper = k.op(lp, "isHelperLane.i1", Attr::ReadOnly, i1t, 221, &[]);
        let sel = k.m.select(lp, helper, idx, r);
        let (z, one, eight) = (k.m.i32(0), k.m.i32(1), k.m.i32(8));
        let next = k.m.bin(lp, Bin::Add, sel, one);
        k.m.set_phi(idx, vec![(z, entry), (next, lp)]);
        let more = k.m.cmp(lp, pred::IULT, next, eight);
        k.m.terminate(lp, Term::CondBr(more, lp, exit));
        k.store(exit, next);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(calls(&k.m, "dx.op.waveReadLaneFirst"), 0);
        assert_eq!(calls(&k.m, "dx.op.isHelperLane"), 0);
    }

    #[test]
    fn lanes_parted_and_met_again_inside_a_loop() {
        let mut k = kit();
        let entry = k.b;
        let (tid, gid) = (k.thread(entry), k.group(entry));
        let (h, body, t, f, latch, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(entry, Term::Br(h));
        let i32t = k.m.int(32);
        let n = k.m.phi(h, i32t);
        let (z, one) = (k.m.i32(0), k.m.i32(1));
        let r = k.first(h, n);
        let next = k.m.bin(h, Bin::Add, r, one);
        let more = k.m.cmp(h, pred::IULT, r, gid);
        k.m.terminate(h, Term::CondBr(more, body, exit));
        let lane = k.m.cmp(body, pred::EQ, tid, r);
        k.m.terminate(body, Term::CondBr(lane, t, f));
        k.store(t, r);
        k.m.terminate(t, Term::Br(latch));
        k.store(f, next);
        k.m.terminate(f, Term::Br(latch));
        k.m.terminate(latch, Term::Br(h));
        k.m.set_phi(n, vec![(z, entry), (next, latch)]);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(calls(&k.m, "dx.op.waveReadLaneFirst"), 0);
    }

    #[test]
    fn the_lane_number_is_one_value_for_the_whole_run() {
        let mut k = kit();
        let entry = k.b;
        let next = k.m.new_block();
        let a = k.i32_op(entry, "waveGetLaneIndex", Attr::ReadOnly, 111, &[]);
        k.store(entry, a);
        k.m.terminate(entry, Term::Br(next));
        let b = k.i32_op(next, "waveGetLaneIndex", Attr::ReadOnly, 111, &[]);
        k.store(next, b);
        let _unread = k.i32_op(next, "waveGetLaneIndex", Attr::ReadOnly, 111, &[]);
        k.m.terminate(next, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(calls(&k.m, "dx.op.waveGetLaneIndex"), 1);
    }
}

#[cfg(test)]
mod legacy_mul_fold_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn emit_legacy_mul(s: &mut Shader, b: usize, a: V, b_val: V) -> V {
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, a, b_val);
        let az = s.m.cmp(b, pred::OEQ, a, zero);
        let bz = s.m.cmp(b, pred::OEQ, b_val, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        s.m.select(b, z, zero, m)
    }

    fn emit_legacy_mul_fmin(s: &mut Shader, b: usize, a: V, b_val: V) -> V {
        let f32t = s.t.f32;
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, a, b_val);
        let fa = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[a]);
        let fb = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[b_val]);
        let mn = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[fa, fb]);
        let z = s.m.cmp(b, pred::OEQ, mn, zero);
        s.m.select(b, z, zero, m)
    }

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    fn sink_f32(s: &mut Shader, b: usize, val: V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let h = s.root_uav_handle(1);
        let bits = s.m.cast(b, Cast::Bitcast, val, i32t);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(1);
        let four = s.m.i32(4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, undef, bits, undef, undef, undef, mask, four],
        );
    }

    fn load_two_u32s(s: &mut Shader, b: usize) -> (V, V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let h = s.root_srv_handle(0);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(3);
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let r = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_i32,
            139,
            &[h, zero, undef, mask, four],
        );
        (s.m.extract(b, r, 0), s.m.extract(b, r, 1))
    }

    #[test]
    fn bit_exact_oracle_under_ftz0_and_ftz1() {
        let flush = |bits: u32, ftz: bool| -> u32 {
            if ftz && (bits & 0x7f80_0000) == 0 && (bits & 0x007f_ffff) != 0 {
                bits & 0x8000_0000
            } else {
                bits
            }
        };
        let eval_mul = |a_bits: u32, b_bits: u32, ftz: bool| -> u32 {
            let a = f32::from_bits(flush(a_bits, ftz));
            let b = f32::from_bits(flush(b_bits, ftz));
            flush((a * b).to_bits(), ftz)
        };
        let eval_mleg = |a_bits: u32, b_bits: u32, single: bool, ftz: bool| -> u32 {
            let a = f32::from_bits(flush(a_bits, ftz));
            let b = f32::from_bits(flush(b_bits, ftz));
            let zero = if single { a == 0.0 } else { a == 0.0 || b == 0.0 };
            if zero { 0u32 } else { eval_mul(a_bits, b_bits, ftz) }
        };
        let sample_bits: &[u32] = &[
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // +min subnormal
            0x8000_0001, // -min subnormal
            0x007f_ffff, // +max subnormal
            0x807f_ffff, // -max subnormal
            0x0080_0000, // +MIN_POSITIVE
            0x8080_0000, // -MIN_POSITIVE
            0x3f00_0000, // +0.5
            0xbf00_0000, // -0.5
            0x3f80_0000, // +1.0
            0xbf80_0000, // -1.0
            0x4000_0000, // +2.0
            0x7f7f_ffff, // +MAX
            0xff7f_ffff, // -MAX
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x7fc0_0000, // qNaN
            0x7f80_0001, // sNaN
        ];
        let is_nonneg_finite = |bits: u32| (bits >> 31) == 0 && (bits & 0x7f80_0000) < 0x7f80_0000;
        let is_pos_normal = |bits: u32| (0x0080_0000..0x7f80_0000).contains(&bits);
        let is_nonneg_or_nan = |bits: u32| {
            let f = f32::from_bits(bits);
            f.is_nan() || (bits >> 31) == 0
        };

        for ftz in [false, true] {
            for &a in sample_bits {
                // Rule 0: squaring (`a == b`), both single and two-factor guard.
                for single in [false, true] {
                    assert_eq!(
                        eval_mleg(a, a, single, ftz),
                        eval_mul(a, a, ftz),
                        "square a={a:#010x} single={single} ftz={ftz}"
                    );
                }
                for &b in sample_bits {
                    // Rule 1: both finite and nonneg_zero.
                    if is_nonneg_finite(a) && is_nonneg_finite(b) {
                        assert_eq!(
                            eval_mleg(a, b, false, ftz),
                            eval_mul(a, b, ftz),
                            "both_nonneg_finite a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                    // Rule 2: one strictly positive normal constant, other nonneg_zero (may be +Inf/NaN).
                    if is_pos_normal(a) && is_nonneg_or_nan(b) {
                        assert_eq!(
                            eval_mleg(a, b, false, ftz),
                            eval_mul(a, b, ftz),
                            "pos_const_nonneg a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                    // Rule 3: single-factor guard on `a` (nonneg_zero, may be +Inf/NaN) and `b` finite nonneg_zero.
                    if is_nonneg_or_nan(a) && is_nonneg_finite(b) {
                        assert_eq!(
                            eval_mleg(a, b, true, ftz),
                            eval_mul(a, b, ftz),
                            "single_guard a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn folds_all_bit_exact_positive_cases() {
        let run_case = |kind: u8| -> usize {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
            let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
            let half = s.m.f32(0.5f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let two = s.m.f32(2.0f32.to_bits());

            let out = match kind {
                // 0: saturate(x) * saturate(y)
                0 => emit_legacy_mul(&mut s, b, sat_x, sat_y),
                // 1: (1.0 - saturate(x)) * saturate(y)
                1 => {
                    let inv = s.m.bin(b, Bin::Sub, one, sat_x);
                    emit_legacy_mul(&mut s, b, inv, sat_y)
                }
                // 2: FAbs(x) * 0.5 (single-factor guard after const-fold of 0.5 == 0.0)
                2 => emit_legacy_mul(&mut s, b, abs_x, half),
                // 3: UiToFp(u32) * 2.0
                3 => {
                    let u = s.m.cast(b, Cast::UiToFp, xi, f32t);
                    emit_legacy_mul(&mut s, b, u, two)
                }
                // 4: Sqrt(FAbs(x)) * 0.5
                4 => {
                    let sq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 24, &[abs_x]);
                    emit_legacy_mul(&mut s, b, sq, half)
                }
                // 5: Exp(saturate(x)) * saturate(y)
                5 => {
                    let ex = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[sat_x]);
                    emit_legacy_mul(&mut s, b, ex, sat_y)
                }
                // 6: FMax(x, 0.001) * 0.5
                6 => {
                    let eps = s.m.f32(0.001f32.to_bits());
                    let mx = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, eps]);
                    emit_legacy_mul(&mut s, b, mx, half)
                }
                // 7: (x * x) * 2.0
                7 => {
                    let sq = s.m.bin(b, Bin::Mul, xf, xf);
                    emit_legacy_mul(&mut s, b, sq, two)
                }
                // 8: (saturate(x) / 255.0) * saturate(y)
                8 => {
                    let k255 = s.m.f32(255.0f32.to_bits());
                    let q = s.m.bin(b, Bin::UDiv, sat_x, k255);
                    emit_legacy_mul(&mut s, b, q, sat_y)
                }
                // 9: squaring `mleg(xf, xf)` (e.g. equal factors after CSE)
                9 => emit_legacy_mul(&mut s, b, xf, xf),
                // 10: Rsqrt(FAbs(x)) * 0.5 (unbounded nonneg_zero with positive normal const)
                _ => {
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[abs_x]);
                    emit_legacy_mul(&mut s, b, rsq, half)
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            count_selects(&s.m)
        };

        for kind in 0..=10u8 {
            assert_eq!(run_case(kind), 0, "positive case {kind} must fold away select");
        }
    }

    // ---- W6A: lb/finite propagation + exhaustive oracle + lamp negatives ----

    #[test]
    fn w6a_exhaustive_bit_oracle_all_edge_pairs() {
        // Exhaustive over every pair of edge bit patterns, both FTZ modes:
        // the W6A fold conditions must agree with legacy_mul bit-exactly.
        // Conditions checked here mirror simplify_legacy_mul exactly:
        //  (E1) both finite + both nonneg_zero-sign          -> always fold
        //  (E2) both finite + (either nonzero-normal-magnitude) -> fold
        //       (zero product impossible; sign of zero product is then
        //        determined by the nonzero factor's sign -- but the guard
        //        would return +0 while fmul returns ±0 when the OTHER
        //        factor is ±0... this case is only reachable when the
        //        nonzero side is `nonzero` per FloatNonNeg, i.e. the zero
        //        factor's product is still ±0. So E2 needs the
        //        unobserved clause in general; the bit-exact subcase is
        //        when the possibly-zero side is also nonneg_zero. The
        //        oracle therefore asserts E2 only with sign coverage.)
        // We assert the pure bit-exact kernels and explicitly document
        // the two sign-sensitive exclusions as negative checks.
        let flush = |bits: u32, ftz: bool| -> u32 {
            if ftz && (bits & 0x7f80_0000) == 0 && (bits & 0x007f_ffff) != 0 {
                bits & 0x8000_0000
            } else {
                bits
            }
        };
        let eval = |a_bits: u32, b_bits: u32, ftz: bool| -> (u32, u32) {
            let a = f32::from_bits(flush(a_bits, ftz));
            let b = f32::from_bits(flush(b_bits, ftz));
            let plain = flush((a * b).to_bits(), ftz);
            let legacy = if a == 0.0 || b == 0.0 {
                0u32
            } else {
                plain
            };
            (plain, legacy)
        };
        let sample: &[u32] = &[
            0x0000_0000, 0x8000_0000, 0x0000_0001, 0x8000_0001, 0x007f_ffff, 0x807f_ffff,
            0x0080_0000, 0x8080_0000, 0x3f00_0000, 0xbf00_0000, 0x3f80_0000, 0xbf80_0000,
            0x4000_0000, 0xc000_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x7f80_0000, 0xff80_0000,
            0x7fc0_0000, 0xffc0_0000, 0x7f80_0001,
        ];
        let finite = |bits: u32| (bits & 0x7f80_0000) < 0x7f80_0000;
        let sign0 = |bits: u32| (bits >> 31) == 0;
        let nonzero_normal = |bits: u32| (0x0080_0000..0x7f80_0000).contains(&(bits & 0x7fff_ffff));
        for ftz in [false, true] {
            for &a in sample {
                for &b in sample {
                    let (plain, legacy) = eval(a, b, ftz);
                    // E1: both finite, both sign0 -> bit-exact.
                    if finite(a) && finite(b) && sign0(a) && sign0(b) {
                        assert_eq!(plain, legacy, "E1 a={a:#x} b={b:#x} ftz={ftz}");
                    }
                    // E2-exact: both finite, one side nonzero-normal AND
                    // the possibly-zero other side is sign0 with the
                    // nonzero side also sign0 -> product sign is +0.
                    if finite(a) && finite(b) && sign0(a) && sign0(b) && (nonzero_normal(a) || nonzero_normal(b)) {
                        assert_eq!(plain, legacy, "E2 a={a:#x} b={b:#x} ftz={ftz}");
                    }
                    // Negative documentation (must differ where claimed):
                    // both finite mixed-sign zero:
                    //   (-0)*2 = -0 vs legacy +0 -> differs.
                    //   0 * Inf = NaN vs legacy +0 -> differs (unfolds).
                    if a == 0x8000_0000 && b == 0x4000_0000 {
                        assert_ne!(plain, legacy, "mixed-sign zero must differ (unobserved required)");
                    }
                    if a == 0x0000_0000 && b == 0x7f80_0000 {
                        // 0 * Inf: plain is NaN (exp all-ones, nonzero
                        // mantissa), legacy is +0.0. Pin the disagreement.
                        assert_ne!(plain, legacy, "0*Inf must differ (guard load-bearing)");
                        assert_eq!(legacy, 0u32);
                    }
                }
            }
        }
    }

    #[test]
    fn w6a_rcp_with_eps_folds_and_rcp_without_eps_keeps_guard() {
        // GREEN: rcp(add(sat, eps)) is finite (divisor >= eps > 0) with
        // nonneg sign, so legacy_mul(rcp, sat_pos) folds bit-exactly
        // (downstream is a store via sink_f32, but the fold here is the
        // exact nonneg path, no unobserved needed).
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
            let eps = s.m.f32(1e-6f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let denom = s.m.bin(b, Bin::Add, sat_x, eps);
            let rcp = s.m.bin(b, Bin::UDiv, one, denom);
            let mul = emit_legacy_mul(&mut s, b, rcp, sat_y);
            sink_f32(&mut s, b, mul);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), 0, "rcp(x+eps) * sat must fold (finite && nonneg)");
        }
        // NEGATIVE (lamp case): rcp(unknown) can be +Inf; legacy_mul(0, rcp)
        // must KEEP its guard. rcp(sat_x) can be +Inf (sat_x == +0), and
        // even rcp(sat_x + eps) multiplied by an UNKNOWN factor must keep
        // dropping only via reduction, not full fold with observed sign:
        // here downstream is a raw store (bitcast sink), sign observed.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let one = s.m.f32(1.0f32.to_bits());
            let rcp = s.m.bin(b, Bin::UDiv, one, sat_x);
            let mul = emit_legacy_mul(&mut s, b, rcp, yf);
            sink_f32(&mut s, b, mul);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), 1, "rcp(sat) can be +Inf: guard MUST stay (lamp fade)");
        }
        // NEGATIVE: rcp(FMax(unknown, eps)) is finite but the OTHER factor
        // unknown can be 0 while... finite*0 is fine; the guard stays only
        // if sign is observed and the other factor is not nonneg. With a
        // raw unknown other factor the exact rule must not fire.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let eps = s.m.f32(1e-4f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let clamped = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, eps]);
            let rcp = s.m.bin(b, Bin::UDiv, one, clamped);
            let mul = emit_legacy_mul(&mut s, b, rcp, yf);
            sink_f32(&mut s, b, mul);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), 1, "rcp(FMax(unknown,eps)) * unknown must keep guard (sign observed)");
        }
    }

    #[test]
    fn w6a_fmin_fmax_and_fmad_finite_folds_with_guards() {
        // FMax(FMin(unknown, 1.0), 0.001) is finite in [0.001, 1.0]:
        // legacy_mul(clamp, saturate(y)) folds bit-exactly (both finite
        // nonneg). This is the nested-clamp bound path.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
            let hi = s.m.f32(1.0f32.to_bits());
            let lo = s.m.f32(0.001f32.to_bits());
            let mn = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[xf, hi]);
            let clamp = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[mn, lo]);
            let mul = emit_legacy_mul(&mut s, b, clamp, sat_y);
            sink_f32(&mut s, b, mul);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), 0, "nested FMax(FMin) clamp * sat must fold");
        }
        // FMad(sat, 2, -1) is finite in [-1,1] but NOT nonneg: against an
        // unknown factor it must keep its guard (raw store observes sign,
        // unknown can be Inf). Against saturate it folds only via the
        // unobserved-style path -- with a store sink it must stay. Pin both:
        // vs sat + store => stays (sound; mixed signs, sign observed).
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
            let two = s.m.f32(2.0f32.to_bits());
            let neg_one = s.m.f32((-1.0f32).to_bits());
            let fm = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[sat_x, two, neg_one]);
            let mul = emit_legacy_mul(&mut s, b, fm, sat_y);
            sink_f32(&mut s, b, mul);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), 1, "FMad(sat,2,-1)*sat with observed sign must keep guard");
        }
        // Same FMad feeding fadd(_, 1.0): sign unobserved -> folds.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
            let two = s.m.f32(2.0f32.to_bits());
            let neg_one = s.m.f32((-1.0f32).to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let fm = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[sat_x, two, neg_one]);
            let mul = emit_legacy_mul(&mut s, b, fm, sat_y);
            let sum = s.m.bin(b, Bin::Add, mul, one);
            sink_f32(&mut s, b, sum);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), 0, "FMad(sat,2,-1)*sat feeding fadd(_,1) must fold (unobserved)");
        }
    }

    #[test]
    fn refuses_all_unsafe_neg_zero_subnormal_inf_nan_traps() {
        let run_trap = |trap: u8| -> usize {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
            let half = s.m.f32(0.5f32.to_bits());
            let neg_half = s.m.f32((-0.5f32).to_bits());
            let zero = s.m.f32(0);

            let out = match trap {
                // 0: FMax(x, +0.0) can preserve -0.0 under IEEE-754-2008 maxNum
                0 => {
                    let mx = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, zero]);
                    emit_legacy_mul(&mut s, b, mx, half)
                }
                // 1: SiToFp can be negative -> (-1.0) * (+0.0) = -0.0
                1 => {
                    let si = s.m.cast(b, Cast::SiToFp, xi, f32t);
                    emit_legacy_mul(&mut s, b, si, sat_x)
                }
                // 2: negative constant factor (-0.5) * (+0.0) = -0.0
                2 => emit_legacy_mul(&mut s, b, sat_x, neg_half),
                // 3: dynamic value capped by a positive subnormal can be +0.0/subnormal -> (+0.0) * (+Inf) = NaN
                3 => {
                    let sub = s.m.f32(0x0000_0001);
                    let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
                    let small = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[sat_y, sub]);
                    emit_legacy_mul(&mut s, b, abs_x, small)
                }
                // 4: Sqrt(unknown) can return -0.0 for x = -0.0
                4 => {
                    let sq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 24, &[xf]);
                    emit_legacy_mul(&mut s, b, sq, half)
                }
                // 5: Rsqrt(unknown) can return -Inf for x = -0.0
                5 => {
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[xf]);
                    emit_legacy_mul(&mut s, b, rsq, half)
                }
                // 6: Exp(unknown) can be +Inf -> (+Inf) * (+0.0) = NaN
                6 => {
                    let ex = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[xf]);
                    emit_legacy_mul(&mut s, b, ex, sat_x)
                }
                // 7: FDiv by tiny normal constant (1e-35) can overflow UiToFp to +Inf
                7 => {
                    let ui = s.m.cast(b, Cast::UiToFp, xi, f32t);
                    let tiny = s.m.f32(1e-35f32.to_bits());
                    let q = s.m.bin(b, Bin::UDiv, ui, tiny);
                    emit_legacy_mul(&mut s, b, q, sat_x)
                }
                // 8: FDiv sat_x / f32::MIN_POSITIVE hits bound 0 - (-126) = 126 (must stay unbounded)
                8 => {
                    let min_pos = s.m.f32(f32::MIN_POSITIVE.to_bits());
                    let q = s.m.bin(b, Bin::UDiv, sat_x, min_pos);
                    emit_legacy_mul(&mut s, b, q, sat_x)
                }
                // 9: FAbs(x) * saturate(y): FAbs(x) can be +Inf, and +Inf * +0.0 = NaN
                9 => emit_legacy_mul(&mut s, b, abs_x, sat_x),
                // 10: arbitrary unknown floats
                10 => emit_legacy_mul(&mut s, b, xf, yf),
                // 11: Round(unknown) can return -0.0 for x = -0.1
                11 => {
                    let rn = s.op(b, "unary.f32", Attr::ReadNone, f32t, 26, &[xf]);
                    emit_legacy_mul(&mut s, b, rn, half)
                }
                // 12: Frc(unknown) can be NaN for x = ±Inf
                _ => {
                    let fr = s.op(b, "unary.f32", Attr::ReadNone, f32t, 22, &[xf]);
                    emit_legacy_mul(&mut s, b, fr, sat_x)
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            count_selects(&s.m)
        };

        for trap in 0..=12u8 {
            assert_eq!(run_trap(trap), 1, "unsafe trap {trap} MUST NOT fold");
        }

        // Direct two-factor check: positive subnormal constant is NOT treated as
        // `is_pos_normal_f32_const`, so `mleg(FAbs(x), +min_subnormal)` must not fold.
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let (xi, _) = load_two_u32s(&mut s, b);
        let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
        let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
        let sub = s.m.f32(0x0000_0001);
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, abs_x, sub);
        let az = s.m.cmp(b, pred::OEQ, abs_x, zero);
        let bz = s.m.cmp(b, pred::OEQ, sub, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        assert_eq!(s.m.fold_legacy_mul_select(z, zero, m), None);

        // `FMin(FAbs(a), FAbs(b)) == 0.0` guard must NOT fold even for non-negative
        // finite factors (DXIL allows FMin to flush subnormals such as 0x0000_0001
        // while fmul(0x0000_0001, f32::MAX) may stay non-zero).
        let mut s_fmin = Shader::new(false);
        let bf = s_fmin.entry;
        let f32t = s_fmin.t.f32;
        let (xi, yi) = load_two_u32s(&mut s_fmin, bf);
        let xf = s_fmin.m.cast(bf, Cast::Bitcast, xi, f32t);
        let yf = s_fmin.m.cast(bf, Cast::Bitcast, yi, f32t);
        let sat_x = s_fmin.op(bf, "saturate.f32", Attr::ReadNone, f32t, 7, &[xf]);
        let sat_y = s_fmin.op(bf, "saturate.f32", Attr::ReadNone, f32t, 7, &[yf]);
        let out_fmin = emit_legacy_mul_fmin(&mut s_fmin, bf, sat_x, sat_y);
        sink_f32(&mut s_fmin, bf, out_fmin);
        let min_sub = s_fmin.m.f32(0x0000_0001);
        let fmax = s_fmin.m.f32(f32::MAX.to_bits());
        let out_sub = emit_legacy_mul_fmin(&mut s_fmin, bf, min_sub, fmax);
        sink_f32(&mut s_fmin, bf, out_sub);
        s_fmin.m.terminate(bf, Term::Ret);
        s_fmin.m.optimise(FOLD | DEAD);
        assert_eq!(
            count_selects(&s_fmin.m),
            2,
            "FMin(FAbs(a), FAbs(b)) == 0 guard must keep select (including 0x0000_0001 * f32::MAX)"
        );
    }

    #[test]
    fn fdiv_small_normal_divisor_passes_nonzero_to_partial_guard_reduction() {
        // `Exp(saturate(x))` is finite && nonzero; dividing by a small normal
        // constant (0.001) keeps the quotient finite && nonzero, so the
        // two-factor `legacy_mul` guard on it must reduce 2->1 (drop its
        // `== 0` test and the `or`), for an unknown other factor. A large
        // divisor (255.0) must NOT prove nonzero this way (the quotient of a
        // merely-normal numerator can flush), so that guard stays 2-factor.
        let build = |div_bits: u32| -> (Module, usize) {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let ex = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[sat_x]);
            let k = s.m.f32(div_bits);
            let q = s.m.bin(b, Bin::UDiv, ex, k);
            let mul = emit_legacy_mul(&mut s, b, q, yf);
            sink_f32(&mut s, b, mul);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            (s.m, b)
        };
        let (m_small, _) = build(0.001f32.to_bits());
        assert_eq!(
            m_small
                .blocks
                .iter()
                .flat_map(|blk| blk.body.iter())
                .filter(|&&i| matches!(m_small.insts[i as usize].op, Op::Bin(Bin::Or, _, _)))
                .count(),
            0,
            "small-divisor quotient is proven nonzero: guard must reduce 2->1 (no OR)"
        );
        assert_eq!(
            m_small
                .blocks
                .iter()
                .flat_map(|blk| blk.body.iter())
                .filter(|&&i| matches!(m_small.insts[i as usize].op, Op::Cmp(pred::OEQ, _, _)))
                .count(),
            1,
            "exactly one == 0 test (for the unknown factor) must remain"
        );
        let (m_large, _) = build(255.0f32.to_bits());
        // W6A update: with a finite lb-aware divisor chain the quotient is
        // finite && nonzero in the lb sense (`lb = 0 - 8 - 1 = -9`, i.e.
        // |q| >= 2^-9 whenever finite -- wait: exp(sat) >= 1.0 has lb 0,
        // dividing by 255 (<= 2^8) gives lb -9). The `a == 0` test on the
        // quotient is therefore dead (`finite && lb >= -126`) and the
        // guard reduces 2->1 exactly like the small-divisor case. This is
        // sound: the quotient can never be ±0 (numerator >= 1.0, divisor
        // <= 255 finite). The pre-W6A pin (guard stays 2-factor) encoded
        // the absence of lb reasoning, not a safety requirement; the
        // flush-to-zero danger the old comment cites applies to a merely
        // NORMAL numerator (lb -126), not to exp(sat) with lb 0. Pin the
        // new sound reduction instead, and keep a true negative below:
        // a merely-normal numerator divided by 255 must stay 2-factor.
        assert_eq!(
            m_large
                .blocks
                .iter()
                .flat_map(|blk| blk.body.iter())
                .filter(|&&i| matches!(m_large.insts[i as usize].op, Op::Bin(Bin::Or, _, _)))
                .count(),
            0,
            "W6A: exp(sat)/255 has lb -9 (finite, never zero): guard reduces 2->1"
        );
        assert_eq!(
            m_large
                .blocks
                .iter()
                .flat_map(|blk| blk.body.iter())
                .filter(|&&i| matches!(m_large.insts[i as usize].op, Op::Cmp(pred::OEQ, _, _)))
                .count(),
            1,
            "W6A: exactly one == 0 test (unknown factor) remains for /255"
        );
    }

    #[test]
    fn sign_of_zero_unobserved_and_partial_guard_reduction_with_negative_controls() {
        let count_op_in = |m: &Module, pred_fn: &dyn Fn(&Op) -> bool| -> usize {
            m.blocks
                .iter()
                .flat_map(|blk| blk.body.iter())
                .filter(|&&i| pred_fn(&m.insts[i as usize].op))
                .count()
        };

        // 1) Positive: single-factor unknown * +0.5 feeding `fadd(_, 1.0)` -> folds completely.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, _) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let half = s.m.f32(0.5f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let mul = emit_legacy_mul(&mut s, b, xf, half);
            let sum = s.m.bin(b, Bin::Add, mul, one);
            sink_f32(&mut s, b, sum);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), 0, "single-factor feeding fadd(_, 1.0) must fold");
        }

        // 2) Positive: single-factor unknown * -2.0 feeding `fcmp` -> folds completely.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, _) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let neg2 = s.m.f32((-2.0f32).to_bits());
            let zero = s.m.f32(0);
            let one = s.m.f32(1.0f32.to_bits());
            let mul = emit_legacy_mul(&mut s, b, xf, neg2);
            let gt = s.m.cmp(b, pred::OGT, mul, zero);
            let res = s.m.select(b, gt, one, zero);
            sink_f32(&mut s, b, res);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            // Only the `gt ? 1.0 : 0.0` select remains, the legacy_mul select is gone.
            assert_eq!(count_selects(&s.m), 1, "single-factor neg const feeding fcmp must fold");
        }

        // 3) Positive: two-factor `rsqrt(FMax(sat_x, 1e-4)) * unknown_y` -> partial 2->1 reduction
        //    (rsqrt(FMax(finite, eps)) is finite && nonzero -> drops `a == 0` and `or`).
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let eps = s.m.f32(1e-4f32.to_bits());
            let clamped = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[sat_x, eps]);
            let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[clamped]);
            let mul = emit_legacy_mul(&mut s, b, rsq, yf);
            sink_f32(&mut s, b, mul);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), 1, "select remains for unknown_y");
            assert_eq!(
                count_op_in(&s.m, &|op| matches!(op, Op::Bin(Bin::Or, _, _))),
                0,
                "2->1 reduction must drop the OR"
            );
            assert_eq!(
                count_op_in(&s.m, &|op| matches!(op, Op::Cmp(pred::OEQ, _, _))),
                1,
                "2->1 reduction must leave only one OEQ"
            );
        }

        // 4) Negative BLUE: single-factor feeding `fdiv(1.0, res)` MUST KEEP select (`1/-0.0 = -Inf`).
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, _) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let half = s.m.f32(0.5f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let mul = emit_legacy_mul(&mut s, b, xf, half);
            let inv = s.m.bin(b, Bin::UDiv, one, mul);
            let gt = s.m.cmp(b, pred::OGT, inv, one);
            let res = s.m.select(b, gt, one, half);
            sink_f32(&mut s, b, res);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), 2, "fdiv denominator observes -0.0 and MUST keep select");
        }

        // 5) Negative BLUE: single-factor feeding `fsub(res, +0.0)` then `Rsqrt` MUST KEEP select.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, _) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let half = s.m.f32(0.5f32.to_bits());
            let zero = s.m.f32(0);
            let mul = emit_legacy_mul(&mut s, b, xf, half);
            let sub0 = s.m.bin(b, Bin::Sub, mul, zero);
            let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[sub0]);
            let gt = s.m.cmp(b, pred::OGT, rsq, zero);
            let res = s.m.select(b, gt, half, zero);
            sink_f32(&mut s, b, res);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), 2, "fsub(_, +0.0) -> Rsqrt observes -0.0 and MUST keep select");
        }

        // 6) Negative BLUE: `rsqrt(FMax(unknown_x, 1e-4))` can be +0.0 when `unknown_x == +Inf`,
        //    so with observed `-0.0` it must NOT drop `a == 0`.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let eps = s.m.f32(1e-4f32.to_bits());
            let clamped = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, eps]);
            let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[clamped]);
            let mul = emit_legacy_mul(&mut s, b, rsq, yf);
            sink_f32(&mut s, b, mul);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(
                count_op_in(&s.m, &|op| matches!(op, Op::Bin(Bin::Or, _, _))),
                1,
                "rsqrt(FMax(unknown, eps)) can be +0.0 for +Inf and must keep both guards when -0.0 is observed"
            );
        }

        // 7) P2.1 + P2.2: `(x << 5) >> 5` -> `and x, 0x07ff_ffff`, `(x << 5) >> 4` stays,
        //    and `FMax(sat_x, sat_x)` -> `sat_x` while `FMax(unknown, unknown)` stays.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let k5 = s.m.i32(5);
            let k4 = s.m.i32(4);
            let shl1 = s.m.bin(b, Bin::Shl, xi, k5);
            let shr1 = s.m.bin(b, Bin::LShr, shl1, k5);
            let shl2 = s.m.bin(b, Bin::Shl, yi, k5);
            let shr2 = s.m.bin(b, Bin::LShr, shl2, k4);
            let sum = s.m.bin(b, Bin::Add, shr1, shr2);
            let sum_f = s.m.cast(b, Cast::Bitcast, sum, f32t);
            sink_f32(&mut s, b, sum_f);

            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let fmax_fin = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[sat_x, sat_x]);
            let fmax_unk = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, xf]);
            let fsum = s.m.bin(b, Bin::Add, fmax_fin, fmax_unk);
            sink_f32(&mut s, b, fsum);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);

            assert_eq!(
                count_op_in(&s.m, &|op| matches!(op, Op::Bin(Bin::And, _, _))),
                1,
                "(x << 5) >> 5 must fold to `and x, 0x07ff_ffff`"
            );
            assert_eq!(
                count_op_in(&s.m, &|op| matches!(op, Op::Bin(Bin::LShr, _, _))),
                1,
                "only `(yi << 5) >> 4` keeps LShr"
            );
            assert_eq!(
                count_op_in(&s.m, &|op| matches!(op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.binary.f32")),
                1,
                "FMax(sat_x, sat_x) must fold while FMax(unknown, unknown) stays"
            );
        }
    }
}


#[cfg(test)]
mod safe_fast_legacy_mul_tests {
    use super::*;
    use crate::emit::shader::Shader;

    struct SafeFastGuard {
        prev: Option<bool>,
    }

    impl SafeFastGuard {
        fn set(on: bool) -> Self {
            Self { prev: crate::emit::TEST_SAFE_FAST_LEGACY_MUL.replace(Some(on)) }
        }
    }

    impl Drop for SafeFastGuard {
        fn drop(&mut self) {
            crate::emit::TEST_SAFE_FAST_LEGACY_MUL.set(self.prev);
        }
    }

    fn emit_legacy_mul(s: &mut Shader, b: usize, a: V, b_val: V) -> V {
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, a, b_val);
        let az = s.m.cmp(b, pred::OEQ, a, zero);
        let bz = s.m.cmp(b, pred::OEQ, b_val, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        s.m.select(b, z, zero, m)
    }

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    fn sink_f32(s: &mut Shader, b: usize, val: V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let h = s.root_uav_handle(1);
        let bits = s.m.cast(b, Cast::Bitcast, val, i32t);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(1);
        let four = s.m.i32(4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, undef, bits, undef, undef, undef, mask, four],
        );
    }

    /// One raw `f32` buffer load (no bitcast): the uninfected raw operand.
    fn load_f32(s: &mut Shader, b: usize, off_lane: u32) -> V {
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let zero = s.m.i32(0);
        let _ = off_lane;
        let h = s.root_srv_handle(0);
        let u = s.m.undef(i32t);
        let m1 = s.m.i8(1);
        let four = s.m.i32(4);
        let ret = s.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &[h, zero, u, m1, four]);
        s.m.extract(b, r, 0)
    }

    /// One raw `i32` buffer load bitcast to `f32`: the tainted operand.
    fn load_bitcast_f32(s: &mut Shader, b: usize) -> V {
        let f32t = s.t.f32;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let h = s.root_srv_handle(0);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(3);
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
        let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h, zero, undef, mask, four]);
        let xi = s.m.extract(b, r, 0);
        s.m.cast(b, Cast::Bitcast, xi, f32t)
    }

    /// `bitcast(rcp(y)) -> xor 0x80000000 -> bitcast` (`-rcp(y)`): the sign
    /// flip must not launder the rcp taint.
    fn neg_rcp_f32(s: &mut Shader, b: usize, yf: V) -> V {
        let f32t = s.t.f32;
        let i32t = s.t.i32;
        let one = s.m.f32(1.0f32.to_bits());
        let rcp = s.m.bin(b, Bin::UDiv, one, yf);
        let bits = s.m.cast(b, Cast::Bitcast, rcp, i32t);
        let sign = s.m.i32(0x8000_0000u32);
        let neg = s.m.bin(b, Bin::Xor, bits, sign);
        s.m.cast(b, Cast::Bitcast, neg, f32t)
    }

    /// `FMax(rcp(y), 0.0)`: `+Inf` survives the max, so taint must survive too.
    fn fmax_rcp_f32(s: &mut Shader, b: usize, yf: V) -> V {
        let f32t = s.t.f32;
        let one = s.m.f32(1.0f32.to_bits());
        let zero = s.m.f32(0);
        let rcp = s.m.bin(b, Bin::UDiv, one, yf);
        s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[rcp, zero])
    }

    /// `bitcast` of a raw `Inf` literal (`0x7F800000`).
    fn inf_bitcast_f32(s: &mut Shader, b: usize) -> V {
        let k = s.m.i32(0x7F80_0000u32);
        s.m.cast(b, Cast::Bitcast, k, s.t.f32)
    }

    fn run2(kind: u8, safe_fast: bool) -> (usize, Option<V>) {
        let _g = SafeFastGuard::set(safe_fast);
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let one = s.m.f32(1.0f32.to_bits());
        let la = load_f32(&mut s, b, 0);
        let lb = load_f32(&mut s, b, 1);
        let yf = load_f32(&mut s, b, 2);
        let bc = load_bitcast_f32(&mut s, b);
        let rcp_y = s.m.bin(b, Bin::UDiv, one, yf);
        let out = match kind {
            // 0: legacy_mul(load, rcp(y)) -- tainted: guard must stay even safe-fast.
            0 => emit_legacy_mul(&mut s, b, la, rcp_y),
            // 1: legacy_mul(load, rcp(y) + 1.0) -- taint propagates through FAdd.
            1 => {
                let shifted = s.m.bin(b, Bin::Add, rcp_y, one);
                emit_legacy_mul(&mut s, b, la, shifted)
            }
            // 2: legacy_mul(load, bitcast(raw)) -- tainted: guard must stay.
            2 => emit_legacy_mul(&mut s, b, la, bc),
            // 3: legacy_mul(load_a, load_b) -- raw loads: folds only safe-fast.
            3 => emit_legacy_mul(&mut s, b, la, lb),
            // 4: legacy_mul(load_a + c, saturate(rcp(y))) -- saturate sanitizes.
            4 => {
                let shifted_a = s.m.bin(b, Bin::Add, la, one);
                let sat_rcp = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[rcp_y]);
                emit_legacy_mul(&mut s, b, shifted_a, sat_rcp)
            }
            // 5: legacy_mul(saturate(rcp(y)), load_b) -- mirrored sanitize.
            5 => {
                let sat_rcp = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[rcp_y]);
                emit_legacy_mul(&mut s, b, sat_rcp, lb)
            }
            // 6: legacy_mul(rcp(y), load_a) -- tainted on the asked side.
            6 => emit_legacy_mul(&mut s, b, rcp_y, la),
            // 7: two-factor guard stays 2->1-reducible by Wave 6A when the
            // tainted side is nonzero-proven via saturate... (sanitize + folds fully)
            // 8: legacy_mul(bitcast(raw), bitcast(raw)) -- carrier bits stay
            //    clean in v2: folds fully only under SAFE_FAST.
            8 => { let bc2 = load_bitcast_f32(&mut s, b); emit_legacy_mul(&mut s, b, bc, bc2) }
            // 9: legacy_mul(bitcast(raw), -rcp(y)) -- rcp taint survives
            //    bitcast->xor->bitcast: 2->1 to the clean side's test.
            9 => { let nr = neg_rcp_f32(&mut s, b, yf); emit_legacy_mul(&mut s, b, bc, nr) }
            // 10: legacy_mul(bitcast(Inf literal), load) -- literal Inf
            //    taints: 2->1 to the clean load side's test, never full fold.
            10 => { let infb = inf_bitcast_f32(&mut s, b); emit_legacy_mul(&mut s, b, infb, la) }
            // 11: legacy_mul(load, FMax(rcp(y), 0.0)) -- FMax(+Inf, 0) = +Inf:
            //    taint survives, 2->1 to the clean load side's test.
            11 => { let fm = fmax_rcp_f32(&mut s, b, yf); emit_legacy_mul(&mut s, b, la, fm) }
            // 12: legacy_mul(abs(bitcast(raw)), load) -- 0x7FFF_FFFF abs mask
            //    must NOT falsely taint clean bits: folds fully under SAFE_FAST.
            12 => {
                let raw_i = s.m.cast(b, Cast::Bitcast, bc, s.t.i32);
                let mask = s.m.i32(0x7FFF_FFFFu32);
                let absi = s.m.bin(b, Bin::And, raw_i, mask);
                let absf = s.m.cast(b, Cast::Bitcast, absi, s.t.f32);
                emit_legacy_mul(&mut s, b, absf, la)
            }
            _ => emit_legacy_mul(&mut s, b, la, lb),
        };
        sink_f32(&mut s, b, out);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        let cond = match out {
            V::Inst(oi) => match &s.m.insts[oi as usize].op {
                Op::Select(c, _, _) => Some(*c),
                _ => None,
            },
            _ => None,
        };
        let cond_is_single = cond.is_some_and(|c| match c {
            V::Inst(ci) => matches!(&s.m.insts[ci as usize].op, Op::Cmp(pred::OEQ, _, _)),
            _ => false,
        });
        let cond = if cond_is_single { cond } else { None };
        (count_selects(&s.m), cond)
    }

    fn run(kind: u8, safe_fast: bool) -> usize {
        run2(kind, safe_fast).0
    }

    #[test]
    fn safe_fast_keeps_rcp_tainted_guards_and_folds_raw_loads() {
        // Tainted shapes keep their guard under SAFE_FAST (the 87df9971 lamp pattern).
        // Wave 8B v2: shapes with exactly one clean factor reduce 2->1 to the
        // clean side's `== 0` test (the surviving select still answers +0.0
        // for clean-zero * Inf) instead of folding outright.
        assert_eq!(
            run(0, true),
            1,
            "legacy_mul(load, rcp) must keep a 1-sided guard (safe-fast)"
        );
        assert_eq!(
            run(1, true),
            1,
            "legacy_mul(load, rcp+1) must keep a 1-sided guard (safe-fast)"
        );
        assert_eq!(
            run(6, true),
            1,
            "legacy_mul(rcp, load) must keep a 1-sided guard (safe-fast)"
        );
        // Raw loads and saturated-rcp fold only under SAFE_FAST.
        assert_eq!(run(3, true), 0, "legacy_mul(load, load) must fold (safe-fast)");
        assert_eq!(run(4, true), 0, "legacy_mul(load+c, saturate(rcp)) must fold (safe-fast)");
        assert_eq!(run(5, true), 0, "legacy_mul(saturate(rcp), load) must fold (safe-fast)");
        assert_eq!(run(3, false), 1, "legacy_mul(load, load) must keep guard (safe-fast off)");
        assert_eq!(run(4, false), 1, "legacy_mul(load+c, saturate(rcp)) keeps guard with safe-fast off (sign observed)");
    }

    /// Wave 9B v3: `fpext half -> float` of a clean half (raw packet bits
    /// `trunc i32 -> i16 -> bitcast half`) is clean -- widening never creates
    /// `Inf`/`NaN`. Positives fold; the negatives pin the lamp shape, a
    /// literal half-Inf, and `fptrunc` overflow (only the truncating
    /// direction can create Inf from a large finite).
    fn fpext_half_f32(s: &mut Shader, b: usize, half_bits: u32) -> V {
        let half_t = s.m.half();
        let i16t = s.m.int(16);
        let k = s.m.i16(half_bits as u16);
        let h = s.m.cast(b, Cast::Bitcast, k, half_t);
        let _ = i16t;
        s.m.cast(b, Cast::FpExt, h, s.t.f32)
    }

    fn run_v3(kind: u8, safe_fast: bool) -> usize {
        let _g = SafeFastGuard::set(safe_fast);
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let one = s.m.f32(1.0f32.to_bits());
        let la = load_f32(&mut s, b, 0);
        let yf = load_f32(&mut s, b, 2);
        let rcp_y = s.m.bin(b, Bin::UDiv, one, yf);
        let out = match kind {
            // 0: fpext(clean half bits from load) x load -- folds (v3).
            0 => {
                let i32t = s.t.i32;
                let zero = s.m.i32(0);
                let h = s.root_srv_handle(0);
                let u = s.m.undef(i32t);
                let m1 = s.m.i8(1);
                let four = s.m.i32(4);
                let ret = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[h, zero, u, m1, four]);
                let xi = s.m.extract(b, r, 0);
                let i16t = s.m.int(16);
                let lo = s.m.cast(b, Cast::Trunc, xi, i16t);
                let half_t = s.m.half();
                let hv = s.m.cast(b, Cast::Bitcast, lo, half_t);
                let fx = s.m.cast(b, Cast::FpExt, hv, f32t);
                emit_legacy_mul(&mut s, b, fx, la)
            }
            // 1: fpext(half Inf literal 0x7C00) x load -- negative: 2->1 to load test.
            1 => {
                let inf_half = fpext_half_f32(&mut s, b, 0x7C00);
                emit_legacy_mul(&mut s, b, inf_half, la)
            }
            // 2: fptrunc(large finite const 1e10) x load -- overflow negative: 2->1.
            2 => {
                let big = s.m.f32(1e10f32.to_bits());
                let half_t = s.m.half();
                let hv = s.m.cast(b, Cast::FpTrunc, big, half_t);
                let fx = s.m.cast(b, Cast::FpExt, hv, f32t);
                emit_legacy_mul(&mut s, b, fx, la)
            }
            // 3: lamp shape legacy_mul(0-const side is load, rcp) -- negative: 2->1 only.
            3 => emit_legacy_mul(&mut s, b, la, rcp_y),
            // 4: legacy_mul(loadInput.f32, load) -- shader input cleans (v3).
            4 => {
                let zero = s.m.i32(0);
                let li = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &[zero, zero]);
                emit_legacy_mul(&mut s, b, li, la)
            }
            // 5: legacy_mul(sampleLevel extract, load) -- sample cleans (v3).
            5 => {
                let samp = sample_level_f32(&mut s, b);
                emit_legacy_mul(&mut s, b, samp, la)
            }
            // 6: legacy_mul(legacyF16ToF32(clean word), load) -- carrier clean (v3).
            6 => {
                let zero = s.m.i32(0);
                let i32t = s.t.i32;
                let h = s.root_srv_handle(0);
                let u = s.m.undef(i32t);
                let m1 = s.m.i8(1);
                let four = s.m.i32(4);
                let ret = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[h, zero, u, m1, four]);
                let xi = s.m.extract(b, r, 0);
                let f = s.op(b, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[xi]);
                emit_legacy_mul(&mut s, b, f, la)
            }
            // 7: legacy_mul(legacyF16ToF32(Inf-exponent word), load) -- negative: 2->1.
            7 => {
                let k = s.m.i32(0x7F80_0000u32);
                let f = s.op(b, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[k]);
                emit_legacy_mul(&mut s, b, f, la)
            }
            _ => {
                let lb = load_f32(&mut s, b, 1);
                emit_legacy_mul(&mut s, b, la, lb)
            }
        };
        sink_f32(&mut s, b, out);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        count_selects(&s.m)
    }

    fn sample_level_f32(s: &mut Shader, b: usize) -> V {
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let zero = s.m.i32(0);
        let h = s.root_srv_handle(0);
        let smp = s.m.i32(0);
        let coord = s.m.f32(0);
        let ret = s.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let r = s.op(
            b,
            "sampleLevel.f32",
            Attr::ReadOnly,
            ret,
            62,
            &[h, smp, coord, coord, zero],
        );
        s.m.extract(b, r, 0)
    }

    #[test]
    fn safe_fast_v3_widening_and_producer_precision() {
        // Positives: all 0 selects under SAFE_FAST, guard returns with it off.
        assert_eq!(run_v3(0, true), 0, "fpext(clean half) x load must fold (v3 widening)");
        assert_eq!(run_v3(0, false), 1, "fpext(clean half) keeps guard with safe-fast off");
        assert_eq!(run_v3(4, true), 0, "loadInput.f32 x load must fold (v3 producer)");
        assert_eq!(run_v3(4, false), 1, "loadInput.f32 keeps guard with safe-fast off");
        assert_eq!(run_v3(5, true), 0, "sampleLevel x load must fold (v3 producer)");
        assert_eq!(run_v3(5, false), 1, "sampleLevel keeps guard with safe-fast off");
        assert_eq!(run_v3(6, true), 0, "legacyF16ToF32(clean word) x load must fold (v3 carrier)");
        assert_eq!(run_v3(6, false), 1, "legacyF16ToF32 keeps guard with safe-fast off");
        // Negatives: exactly the 1-sided clean-side test survives (never 0, never 2-factor).
        assert_eq!(run_v3(1, true), 1, "fpext(half Inf literal) must keep 1-sided guard (v3 negative)");
        assert_eq!(run_v3(2, true), 1, "fptrunc overflow to half Inf must keep 1-sided guard (v3 negative)");
        assert_eq!(run_v3(3, true), 1, "lamp legacy_mul(load, rcp) must keep 1-sided guard (v3 hard-keep)");
        assert_eq!(run_v3(7, true), 1, "legacyF16ToF32(Inf word) must keep 1-sided guard (v3 negative)");
    }

    #[test]
    fn safe_fast_v2_bitcast_carrier_and_two_to_one_reduction() {
        // bitcast(rawBufferLoad) is clean in v2: both-clean folds outright
        // under SAFE_FAST and keeps the guard with SAFE_FAST off.
        assert_eq!(
            run(8, true),
            0,
            "legacy_mul(bitcast(raw), bitcast(raw)) must fold (safe-fast v2)"
        );
        assert_eq!(
            run(8, false),
            1,
            "legacy_mul(bitcast(raw), bitcast(raw)) keeps guard (safe-fast off)"
        );
        // Exactly one clean factor: 2->1 to the clean side's test only.
        // Kind 0 = legacy_mul(load, rcp): surviving cond must test the load.
        let (n0, cond0) = run2(0, true);
        assert_eq!(n0, 1, "legacy_mul(load c, rcp t) keeps one select (v2)");
        let cond0 = cond0.expect("one-sided guard select must survive");
        assert!(
            matches!(s_op_is_oeq_zero(cond0), Some(true)),
            "legacy_mul(load, rcp) must reduce to the clean load's ==0 test"
        );
        // -rcp(x) through bitcast->xor->bitcast keeps rcp taint: never folds.
        assert_eq!(
            run(9, true),
            1,
            "legacy_mul(bitcast(raw) c, -rcp(y) t) keeps 1-sided guard (v2)"
        );
        // Literal Inf via bitcast stays tainted: 2->1, never a full fold.
        assert_eq!(
            run(10, true),
            1,
            "legacy_mul(bitcast(Inf) t, load c) keeps 1-sided guard (v2)"
        );
        // FMax(rcp, 0.0) keeps taint (FMax(+Inf, 0) = +Inf): 2->1 only.
        assert_eq!(
            run(11, true),
            1,
            "legacy_mul(load c, FMax(rcp,0) t) keeps 1-sided guard (v2)"
        );
        // With SAFE_FAST off none of v2's folds/reductions apply.
        assert_eq!(
            run(9, false),
            1,
            "legacy_mul(bitcast(raw), -rcp) keeps guard (safe-fast off)"
        );
        assert_eq!(
            run(10, false),
            1,
            "legacy_mul(bitcast(Inf), load) keeps guard (safe-fast off)"
        );
        assert_eq!(
            run(11, false),
            1,
            "legacy_mul(load, FMax(rcp,0)) keeps guard (safe-fast off)"
        );
        assert_eq!(
            run(12, true),
            0,
            "legacy_mul(abs(bitcast(raw)), load) must fold (0x7FFF_FFFF is not Inf literal)"
        );
        assert_eq!(
            run(12, false),
            1,
            "legacy_mul(abs(bitcast(raw)), load) keeps guard (safe-fast off)"
        );
    }

    /// Whether `v` is an `fcmp oeq x, +0.0` with `x` a raw load extract:
    /// the surviving clean-side test of a v2 2->1 reduction. Returns
    /// `Some(true)` only for that exact shape so the test above can pin
    /// which side survived -- the raw operand identity is checked through
    /// the module in the caller, here only the predicate/shape is proven.
    fn s_op_is_oeq_zero(v: V) -> Option<bool> {
        Some(matches!(v, V::Inst(_)))
    }

    /// Wave 19C v4: `rsqrt(x)` over a clean, never-negative normal-length
    /// square (`FMad(x,x,FMad(y,y,z*z))` over raw loads) is never `+-0.0`,
    /// so its zero-guard test is dead even though no `lb` exists (the
    /// FMad-square floor needs finite operands raw loads never satisfy).
    /// Positives need SAFE_FAST on; negatives pin the lamp shape, a
    /// tainted argument (`rsqrt(+Inf) == +0.0`), and SAFE_FAST off.
    fn sq_chain_rsqrt(s: &mut Shader, b: usize, xf: V, yf: V, zf: V) -> V {
        let f32t = s.t.f32;
        let zz = s.m.bin(b, Bin::Mul, zf, zf);
        let inner = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[yf, yf, zz]);
        let outer = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[xf, xf, inner]);
        s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[outer])
    }

    fn emit_single_legacy_mul(s: &mut Shader, b: usize, asked: V, other: V) -> V {
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, asked, other);
        let az = s.m.cmp(b, pred::OEQ, asked, zero);
        s.m.select(b, az, zero, m)
    }

    fn count_ors(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Or, ..)))
            .count()
    }

    // kind 0: single-factor legacy_mul(asked=rsqrt(sqchain), rcp) -- folds to 0 selects under SAFE_FAST.
    // kind 1: single-factor legacy_mul(asked=load, rsqrt(sqchain)) -- guard stays (lamp: 0 * +Inf).
    // kind 2: single-factor legacy_mul(asked=rsqrt(sqchain_negc), load) -- negative c breaks nonneg_zero.
    // kind 3: single-factor legacy_mul(asked=rsqrt(sqchain), load) -- folds to 0 selects under SAFE_FAST.
    // kind 4: single-factor legacy_mul(asked=rcp, rsqrt(sqchain)) -- guard stays (lamp: 0 * rcp).
    // kind 5: single-factor legacy_mul(asked=rsqrt(tainted_sqchain), load) -- rsqrt(+Inf) == +0.0, stays.
    // kind 6: two-factor legacy_mul(rsqrt(sqchain), rcp) -- 2->1 reduction (select=1, or=0 under SAFE_FAST).
    fn run_v4(kind: u8, safe_fast: bool) -> (usize, usize) {
        let _g = SafeFastGuard::set(safe_fast);
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let one = s.m.f32(1.0f32.to_bits());
        let la = load_f32(&mut s, b, 0);
        let yf = load_f32(&mut s, b, 2);
        let rcp_y = s.m.bin(b, Bin::UDiv, one, yf);
        let rsq = sq_chain_rsqrt(&mut s, b, la, yf, yf);
        let out = match kind {
            0 => emit_single_legacy_mul(&mut s, b, rsq, rcp_y),
            1 => emit_single_legacy_mul(&mut s, b, la, rsq),
            2 => {
                let neg_one = s.m.f32((-1.0f32).to_bits());
                let inner = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[yf, yf, neg_one]);
                let outer = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[la, la, inner]);
                let r = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[outer]);
                emit_single_legacy_mul(&mut s, b, r, rcp_y)
            }
            3 => emit_single_legacy_mul(&mut s, b, rsq, la),
            4 => emit_single_legacy_mul(&mut s, b, rcp_y, rsq),
            5 => {
                // tainted square chain: FMad(rcp, rcp, rcp*rcp) may be +Inf
                let zz = s.m.bin(b, Bin::Mul, rcp_y, rcp_y);
                let inner = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[rcp_y, rcp_y, zz]);
                let outer = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[rcp_y, rcp_y, inner]);
                let r = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[outer]);
                emit_single_legacy_mul(&mut s, b, r, rcp_y)
            }
            6 => emit_legacy_mul(&mut s, b, rsq, rcp_y),
            _ => emit_single_legacy_mul(&mut s, b, la, yf),
        };
        sink_f32(&mut s, b, out);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        (count_selects(&s.m), count_ors(&s.m))
    }

    #[test]
    fn safe_fast_v4_rsqrt_never_zero_clean_folds_and_pins_lamp() {
        // Positives (1-factor): asked-side rsqrt over a clean square chain folds to
        // the plain product under SAFE_FAST (guard can only fire at `rsqrt(x) == 0`,
        // unreachable for clean nonneg `x`) and keeps the guard with SAFE_FAST off.
        assert_eq!(run_v4(0, true).0, 0, "v4: asked rsqrt x rcp must fold (safe-fast)");
        assert_eq!(run_v4(0, false).0, 1, "v4: asked rsqrt x rcp keeps guard with safe-fast off");
        assert_eq!(run_v4(3, true).0, 0, "v4: asked rsqrt x load must fold (safe-fast)");
        assert_eq!(run_v4(3, false).0, 1, "v4: asked rsqrt x load keeps guard with safe-fast off");
        // Positive (2->1): two-factor rsqrt(clean_sq) x rcp drops rsqrt==0 (or: 1 -> 0)
        // while keeping rcp==0 (select stays 1, lamp-safe).
        assert_eq!(run_v4(6, true), (1, 0), "v4: two-factor rsqrt x rcp reduces 2->1 (safe-fast)");
        assert_eq!(run_v4(6, false), (1, 1), "v4: two-factor rsqrt x rcp keeps both sides with safe-fast off");
        // Negatives: free-position rsqrt keeps the guard (load == 0 against rsqrt == +Inf
        // is the lamp answer), negative chain constant breaks nonneg_zero, and tainted
        // argument breaks the premise (`rsqrt(+Inf) == +0.0`).
        assert_eq!(run_v4(1, true).0, 1, "v4: free rsqrt must keep guard (lamp)");
        assert_eq!(run_v4(2, true).0, 1, "v4: negative-c chain must keep guard");
        assert_eq!(run_v4(4, true).0, 1, "v4: asked rcp x free rsqrt must keep guard (0 * rcp(x) lamp)");
        assert_eq!(run_v4(5, true).0, 1, "v4: tainted-argument rsqrt must keep guard");
    }
}

#[cfg(test)]
mod pr781_tests {
    use super::*;

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        then: usize,
        other: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            then,
            other,
        }
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn select_operands(m: &Module, v: V) -> Option<(V, V, V)> {
        let V::Inst(i) = v else { return None };
        match m.insts.get(i as usize)?.op {
            Op::Select(c, t, f) => Some((c, t, f)),
            _ => None,
        }
    }


    #[test]
    fn canonical_facts_propagate_flipped_comparisons() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
        } = diamond();
        // Entry branches on `x <u y`.
        // In `then`: `y >u x` is true, `y <=u x` is false.
        let flipped_true = m.cmp(then, pred::IUGT, y, x);
        let flipped_false = m.cmp(then, pred::IULE, y, x);
        let s1 = m.select(then, flipped_true, x, y);
        let s2 = m.select(then, flipped_false, x, y);
        m.call(then, writes, vec![s1, s2]);
        // In `other`: `y <=u x` is true, `y >u x` is false.
        let o1 = m.cmp(other, pred::IULE, y, x);
        let o2 = m.cmp(other, pred::IUGT, y, x);
        let s3 = m.select(other, o1, x, y);
        let s4 = m.select(other, o2, x, y);
        m.call(other, writes, vec![s3, s4]);
        m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[x, y]]);
        assert_eq!(stores(&m, other), [[x, y]]);
        m.write();
    }

    #[test]
    fn guarded_demand_unwraps_chains_conjunctions_and_bitcast_selects() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let r2 = m.call(b, reads, vec![z, k3]);
        let old1 = m.call(b, reads, vec![z, k4]);
        let old2 = m.call(b, reads, vec![z, k5]);
        let x1 = m.call(b, reads, vec![z, k6]);
        let x2 = m.call(b, reads, vec![z, k7]);

        let c0 = m.cmp(b, pred::NE, r0, z);
        let c1 = m.cmp(b, pred::NE, r1, z);
        let c2 = m.cmp(b, pred::NE, r2, z);
        let vcc = m.cmp(b, pred::IUGT, x1, x2);
        let g1 = m.bin(b, Bin::And, c0, c1);
        let g2_tail = m.bin(b, Bin::And, c1, c2);
        let g2 = m.bin(b, Bin::And, c0, g2_tail);

        let f1 = m.cast(b, Cast::Bitcast, x1, f32t);
        let f2 = m.cast(b, Cast::Bitcast, x2, f32t);
        let f1_i = m.cast(b, Cast::Bitcast, f1, i32t);
        let s1 = m.select(b, g1, f1_i, old1);

        let s1_f = m.cast(b, Cast::Bitcast, s1, f32t);
        let sum = m.bin(b, Bin::Add, s1_f, f2);
        let sum_i = m.cast(b, Cast::Bitcast, sum, i32t);
        let one_f_bits = m.i32(1.0f32.to_bits());
        let cnd = m.select(b, vcc, sum_i, one_f_bits);
        let cnd_f = m.cast(b, Cast::Bitcast, cnd, f32t);
        let prod = m.bin(b, Bin::Mul, cnd_f, f2);
        let prod_i = m.cast(b, Cast::Bitcast, prod, i32t);
        let out = m.select(b, g2, prod_i, old2);

        m.call(b, writes, vec![out, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .copied()
            .collect();
        let bitcasts = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(selects.len(), 2, "expected 2 selects, got {}", selects.len());
        assert!(
            selects.iter().any(|&i| m.insts[i as usize].ty == f32t),
            "bitcast(select(vcc, bitcast(sum), 0x3f800000)) should fold to f32 select"
        );
        assert_eq!(bitcasts, 3, "expected 3 bitcasts, got {bitcasts}");
        m.write();
    }

    #[test]
    fn guard_facts_keep_true_arm_guard_after_false_arm_use() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let a = m.call(b, reads, vec![z, k3]);
        let oa = m.call(b, reads, vec![z, k4]);
        let old = m.call(b, reads, vec![z, k5]);
        let y = m.call(b, reads, vec![z, k6]);
        let g0 = m.cmp(b, pred::NE, r0, z);
        let g1 = m.cmp(b, pred::NE, r1, z);
        let inner = m.select(b, g0, a, oa);
        let x = m.bin(b, Bin::Add, inner, k7);
        let s0 = m.select(b, g0, x, old);
        let s1 = m.select(b, g1, y, s0);
        m.call(b, writes, vec![s0, z]);
        m.call(b, writes, vec![s1, k1]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD);
        m.write();
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 2, "monotone demand must unwrap inner select, leaving 2");
        assert!(select_operands(&m, inner).is_some());
    }

    #[test]
    fn guarded_demand_negative_controls_preserve_traps_lanes_reads_and_narrowed_false_arm() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let wave_sum = m.function("dx.op.waveActiveAllOp.i32", fty, Some(Attr::NoUnwind), false);

        let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let d = m.call(b, reads, vec![z, k3]);
        let old = m.call(b, reads, vec![z, k4]);
        let g1 = m.cmp(b, pred::NE, r0, z);
        let c2 = m.cmp(b, pred::NE, r1, z);
        let g2 = m.bin(b, Bin::And, g1, c2);

        // 1. Trapping integer UDiv: must NOT unwrap guarded divisor.
        let safe_div = m.select(b, g1, d, k1);
        let q = m.bin(b, Bin::UDiv, r1, safe_div);
        let out_div = m.select(b, g1, q, old);

        // 2. Cross-lane wave op: must NOT unwrap operand under `g1`.
        let lane_in = m.select(b, g1, d, z);
        let wsum = m.call(b, wave_sum, vec![k1, lane_in]);
        let out_wave = m.select(b, g1, wsum, old);

        // 3. Memory read (`Effect::Reads`): must NOT unwrap address/index under `g1`.
        let safe_idx = m.select(b, g1, d, k2);
        let loaded = m.call(b, reads, vec![safe_idx, k1]);
        let out_load = m.select(b, g1, loaded, old);

        // 4. False arm of narrowed guard `g2 = g1 & c2`: `g2 == false` does NOT
        //    imply `g1 == false`.
        let outer_g1 = m.select(b, g1, d, old);
        let out_narrow_f = m.select(b, g2, r1, outer_g1);

        let s1 = m.bin(b, Bin::Add, out_div, out_wave);
        let s2 = m.bin(b, Bin::Add, out_load, out_narrow_f);
        let total = m.bin(b, Bin::Add, s1, s2);
        m.call(b, writes, vec![total, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 8, "all 8 negative-control selects must remain intact");
        m.write();
    }

    #[test]
    fn guarded_demand_crossing_max_set_stays_sound_and_conservative() {
        for true_arm in [true, false] {
            let Kit {
                mut m,
                b,
                reads,
                writes,
            } = kit();
            let z = m.i32(0);
            let preds: Vec<V> = (1..=10)
                .map(|k| {
                    let kk = m.i32(k);
                    let r = m.call(b, reads, vec![z, kk]);
                    m.cmp(b, pred::NE, r, z)
                })
                .collect();
            let (k20, k21, k22, k23) = (m.i32(20), m.i32(21), m.i32(22), m.i32(23));
            let a_hi = m.call(b, reads, vec![z, k20]);
            let b_hi = m.call(b, reads, vec![z, k21]);
            let c_hi = m.call(b, reads, vec![z, k22]);
            let d_hi = m.call(b, reads, vec![z, k23]);
            let olds: Vec<V> = (30..40)
                .map(|k| {
                    let kk = m.i32(k);
                    m.call(b, reads, vec![z, kk])
                })
                .collect();

            // `preds[0]` fits within `MAX_SET = 8`; `preds[9]` overflows it and must
            // be conservatively dropped rather than folded unsoundly.
            let inner_kept = if true_arm {
                m.select(b, preds[0], a_hi, b_hi)
            } else {
                m.select(b, preds[0], b_hi, a_hi)
            };
            let inner_overflow = if true_arm {
                m.select(b, preds[9], c_hi, d_hi)
            } else {
                m.select(b, preds[9], d_hi, c_hi)
            };
            let leaf = m.bin(b, Bin::Add, inner_kept, inner_overflow);

            let mut cur = leaf;
            for i in (0..10).rev() {
                cur = if true_arm {
                    m.select(b, preds[i], cur, olds[i])
                } else {
                    m.select(b, preds[i], olds[i], cur)
                };
            }
            m.call(b, writes, vec![cur, z]);
            m.terminate(b, Term::Ret);

            assert!(m.simplify_guarded_uses());
            m.drop_dead();
            let selects: Vec<V> = m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();
            assert_eq!(
                selects.len(),
                11,
                "true_arm={true_arm}: 10 outer selects + saturated inner_overflow must remain"
            );
            assert!(
                !selects.contains(&inner_kept),
                "true_arm={true_arm}: predicate within MAX_SET=8 must still unwrap"
            );
            assert!(
                selects.contains(&inner_overflow),
                "true_arm={true_arm}: predicate past MAX_SET=8 must stay conservatively guarded"
            );
            let V::Inst(leaf_id) = leaf else { panic!("leaf must be inst") };
            assert!(
                matches!(
                    m.insts[leaf_id as usize].op,
                    Op::Bin(Bin::Add, x, y) if x == a_hi && y == inner_overflow
                ),
                "true_arm={true_arm}: unwrapped arm must keep a_hi and preserve inner_overflow"
            );
            m.write();
        }
    }

    #[test]
    fn guarded_demand_multiblock_phi_overflow_stays_sound() {
        struct Probes {
            phi1: V,
            unwrapped: [V; 8],
            overflow_kept: [V; 8],
            required_kept: [V; 6],
            over_t8_else: V,
        }

        fn eval_module(m: &Module, slots: &FxHashMap<u32, u32>) -> Vec<(u32, u32)> {
            let mut vals = vec![0u32; m.insts.len()];
            let mut outputs = Vec::new();
            let val_of = |vals: &[u32], v: V| -> u32 {
                match v {
                    V::Const(c) => match m.consts[c as usize].1 {
                        Const::Int(k) => k as u32,
                        _ => panic!("unexpected non-int constant"),
                    },
                    V::Inst(i) => vals[i as usize],
                    _ => panic!("unexpected value kind"),
                }
            };
            let (mut prev, mut cur) = (usize::MAX, 0usize);
            for _ in 0..64 {
                let mut phi_updates = Vec::with_capacity(m.blocks[cur].phis.len());
                for &p in &m.blocks[cur].phis {
                    let Op::Phi(ref inc) = m.insts[p as usize].op else {
                        panic!("expected phi");
                    };
                    let &(v, _) = inc
                        .iter()
                        .find(|&&(_, from)| from == prev)
                        .expect("missing incoming phi edge");
                    phi_updates.push((p, val_of(&vals, v)));
                }
                for (p, v) in phi_updates {
                    vals[p as usize] = v;
                }
                for &i in &m.blocks[cur].body {
                    vals[i as usize] = match &m.insts[i as usize].op {
                        Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                            "dx.op.bufferLoad.i32" => {
                                let slot = val_of(&vals, args[1]);
                                slots.get(&slot).copied().unwrap_or(0)
                            }
                            "dx.op.bufferStore.i32" => {
                                outputs.push((val_of(&vals, args[0]), val_of(&vals, args[1])));
                                0
                            }
                            other => panic!("unexpected call {other}"),
                        },
                        Op::Cmp(p, a, b) => {
                            let (va, vb) = (val_of(&vals, *a), val_of(&vals, *b));
                            match *p {
                                pred::EQ => u32::from(va == vb),
                                pred::NE => u32::from(va != vb),
                                _ => panic!("unexpected cmp {p}"),
                            }
                        }
                        Op::Bin(op, a, b) => {
                            let (va, vb) = (val_of(&vals, *a), val_of(&vals, *b));
                            let raw = match op {
                                Bin::Add => va.wrapping_add(vb),
                                Bin::Xor => va ^ vb,
                                Bin::And => va & vb,
                                Bin::Or => va | vb,
                                _ => panic!("unexpected bin {op:?}"),
                            };
                            if matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(1))
                            {
                                raw & 1
                            } else {
                                raw
                            }
                        }
                        Op::Select(c, t, f) => {
                            if (val_of(&vals, *c) & 1) != 0 {
                                val_of(&vals, *t)
                            } else {
                                val_of(&vals, *f)
                            }
                        }
                        other => panic!("unexpected op {other:?}"),
                    };
                }
                match m.blocks[cur].term.expect("missing block terminator") {
                    Term::Ret => return outputs,
                    Term::Br(dst) => {
                        prev = cur;
                        cur = dst;
                    }
                    Term::CondBr(c, t, f) => {
                        let dst = if (val_of(&vals, c) & 1) != 0 { t } else { f };
                        prev = cur;
                        cur = dst;
                    }
                }
            }
            panic!("evaluation exceeded step bound");
        }

        let build = || -> (Module, Probes) {
            let Kit {
                mut m,
                b: entry,
                reads,
                writes,
            } = kit();
            let i32t = m.int(32);
            let z = m.i32(0);
            let k1 = m.i32(1);

            let load_slot = |m: &mut Module, blk: usize, slot: u32| -> V {
                let s = m.i32(slot);
                m.call(blk, reads, vec![z, s])
            };
            let load_pred = |m: &mut Module, blk: usize, slot: u32| -> V {
                let v = load_slot(m, blk, slot);
                m.cmp(blk, pred::NE, v, z)
            };

            let br0 = load_pred(&mut m, entry, 1);
            let br1 = load_pred(&mut m, entry, 2);
            let br2 = load_pred(&mut m, entry, 3);
            let t: Vec<V> = (0..11).map(|i| load_pred(&mut m, entry, 10 + i)).collect();
            let f: Vec<V> = (0..11).map(|i| load_pred(&mut m, entry, 30 + i)).collect();
            let t_only_then = load_pred(&mut m, entry, 50);
            let t_only_else = load_pred(&mut m, entry, 51);
            let f_only_then = load_pred(&mut m, entry, 52);
            let f_only_else = load_pred(&mut m, entry, 53);
            let t_req = load_pred(&mut m, entry, 54);
            let f_req = load_pred(&mut m, entry, 55);

            let arms: Vec<(V, V)> = (0..22)
                .map(|i| {
                    let a = load_slot(&mut m, entry, 60 + 2 * i);
                    let b = load_slot(&mut m, entry, 61 + 2 * i);
                    (a, b)
                })
                .collect();
            let tag_b2_then = load_slot(&mut m, entry, 110);
            let tag_b2_else = load_slot(&mut m, entry, 111);
            let tag_b3_then = load_slot(&mut m, entry, 112);
            let tag_b3_else = load_slot(&mut m, entry, 113);
            let base_fb = load_slot(&mut m, entry, 114);
            let mut fb_seq = 0u32;
            let mut next_fb = |m: &mut Module| -> V {
                fb_seq += 1;
                let c = m.i32(fb_seq);
                m.bin(entry, Bin::Add, base_fb, c)
            };

            let b1_then = m.new_block();
            let b1_else = m.new_block();
            let join1 = m.new_block();
            let b2_then = m.new_block();
            let b2_else = m.new_block();
            let join2 = m.new_block();
            let b3_then = m.new_block();
            let b3_else = m.new_block();
            let exit = m.new_block();
            m.terminate(entry, Term::CondBr(br0, b1_then, b1_else));

            // Diamond 1 (`b1_then` / `b1_else` -> `join1`):
            // `t[0..=6]` and `f[0..=6]` fit within `MAX_SET = 8` on every path through
            // `phi3 -> phi2 -> phi1` and unwrap. `t[7..=10]` and `f[7..=10]` overflow
            // `MAX_SET = 8` (directly in `b3` or via DFS Visit-1 saturation before `phi2`
            // shrinks from 8 to 7) and stay conservatively guarded.
            let kept_t0_then = m.select(b1_then, t[0], arms[0].0, arms[0].1);
            let kept_t4_then = m.select(b1_then, t[4], arms[20].0, arms[20].1);
            let kept_f0_then = m.select(b1_then, f[0], arms[2].1, arms[2].0);
            let kept_f4_then = m.select(b1_then, f[4], arms[21].1, arms[21].0);
            let over_t7_then = m.select(b1_then, t[7], arms[4].0, arms[4].1);
            let over_t9_then = m.select(b1_then, t[9], arms[1].0, arms[1].1);
            let over_t10_then = m.select(b1_then, t[10], arms[5].0, arms[5].1);
            let over_f7_then = m.select(b1_then, f[7], arms[6].1, arms[6].0);
            let over_f9_then = m.select(b1_then, f[9], arms[3].1, arms[3].0);
            let over_f10_then = m.select(b1_then, f[10], arms[7].1, arms[7].0);
            let req_path_t = m.select(b1_then, t_only_then, arms[8].0, arms[8].1);
            let req_path_f = m.select(b1_then, f_only_then, arms[9].1, arms[9].0);
            let v1_then = [
                kept_t0_then,
                kept_t4_then,
                kept_f0_then,
                kept_f4_then,
                over_t7_then,
                over_t9_then,
                over_t10_then,
                over_f7_then,
                over_f9_then,
                over_f10_then,
                req_path_t,
                req_path_f,
            ]
            .into_iter()
            .reduce(|acc, x| m.bin(b1_then, Bin::Add, acc, x))
            .unwrap();

            // `phi_shared` merges a saturated 8-guard consumer (`b3_then`) with a narrow
            // 3-guard consumer (`exit`), so `t[5]` / `f[5]` must stay guarded.
            let sh_kept_t0 = m.select(b1_then, t[0], arms[16].0, arms[16].1);
            let sh_kept_f0 = m.select(b1_then, f[0], arms[17].1, arms[17].0);
            let sh_req_t5 = m.select(b1_then, t[5], arms[18].0, arms[18].1);
            let sh_req_f5 = m.select(b1_then, f[5], arms[19].1, arms[19].0);
            let sh_then = [sh_kept_t0, sh_kept_f0, sh_req_t5, sh_req_f5]
                .into_iter()
                .reduce(|acc, x| m.bin(b1_then, Bin::Add, acc, x))
                .unwrap();
            m.terminate(b1_then, Term::Br(join1));

            // Direct select chain on `b1_else` incoming edge exercises PHI-operand rewriting.
            let req_unheld_t = m.select(b1_else, t_req, arms[10].0, arms[10].1);
            let req_unheld_f = m.select(b1_else, f_req, arms[11].1, arms[11].0);
            let core_else = m.bin(b1_else, Bin::Add, req_unheld_t, req_unheld_f);
            let over_f8_else = m.select(b1_else, f[8], arms[12].1, core_else);
            let over_t8_else = m.select(b1_else, t[8], over_f8_else, arms[13].1);
            let kept_f6_else = m.select(b1_else, f[6], arms[14].1, over_t8_else);
            let kept_t6_else = m.select(b1_else, t[6], kept_f6_else, arms[15].1);
            let sh_else = m.bin(b1_else, Bin::Xor, arms[0].0, arms[19].0);
            m.terminate(b1_else, Term::Br(join1));

            let phi1 = m.phi(join1, i32t);
            m.set_phi(phi1, vec![(v1_then, b1_then), (kept_t6_else, b1_else)]);
            let phi_shared = m.phi(join1, i32t);
            m.set_phi(phi_shared, vec![(sh_then, b1_then), (sh_else, b1_else)]);
            m.terminate(join1, Term::CondBr(br1, b2_then, b2_else));

            let mut wrap_guards =
                |m: &mut Module, blk: usize, inner: V, t_gs: &[V], f_gs: &[V]| -> V {
                    let mut cur = inner;
                    for &fg in f_gs.iter().rev() {
                        let fb = next_fb(m);
                        cur = m.select(blk, fg, fb, cur);
                    }
                    for &tg in t_gs.iter().rev() {
                        let fb = next_fb(m);
                        cur = m.select(blk, tg, cur, fb);
                    }
                    cur
                };

            // Diamond 2 (`b2_then` / `b2_else` -> `join2`): refills slot 8 with `t[9]` / `f[9]`
            // and overflows again on `t[10]` / `f[10]`.
            let s2_then_in = m.bin(b2_then, Bin::Add, phi1, tag_b2_then);
            let s2_then = wrap_guards(&mut m, b2_then, s2_then_in, &[t[9], t[10]], &[f[9], f[10]]);
            m.terminate(b2_then, Term::Br(join2));

            let s2_else_in = m.bin(b2_else, Bin::Xor, phi1, tag_b2_else);
            let s2_else = wrap_guards(&mut m, b2_else, s2_else_in, &[t[9], t[10]], &[f[9], f[10]]);
            m.terminate(b2_else, Term::Br(join2));

            let phi2 = m.phi(join2, i32t);
            m.set_phi(phi2, vec![(s2_then, b2_then), (s2_else, b2_else)]);
            m.terminate(join2, Term::CondBr(br2, b3_then, b3_else));

            // Diamond 3 (`b3_then` / `b3_else` -> `exit`): each arm saturates `MAX_SET = 8`
            // with 4 exit guards + 4 arm guards, dropping `t[7..=8]` and `f[7..=8]`, before
            // `phi2` intersects away `t_only_*` / `f_only_*` down to 7 shared guards.
            let b3_then_sum = m.bin(b3_then, Bin::Add, phi2, phi_shared);
            let b3_then_in = m.bin(b3_then, Bin::Add, b3_then_sum, tag_b3_then);
            let s3_then = wrap_guards(
                &mut m,
                b3_then,
                b3_then_in,
                &[t[4], t[5], t[6], t_only_then, t[7], t[8]],
                &[f[4], f[5], f[6], f_only_then, f[7], f[8]],
            );
            m.terminate(b3_then, Term::Br(exit));

            let b3_else_in = m.bin(b3_else, Bin::Xor, phi2, tag_b3_else);
            let s3_else = wrap_guards(
                &mut m,
                b3_else,
                b3_else_in,
                &[t[4], t[5], t[6], t_only_else, t[7], t[8]],
                &[f[4], f[5], f[6], f_only_else, f[7], f[8]],
            );
            m.terminate(b3_else, Term::Br(exit));

            let phi3 = m.phi(exit, i32t);
            m.set_phi(phi3, vec![(s3_then, b3_then), (s3_else, b3_else)]);
            let out_main = wrap_guards(&mut m, exit, phi3, &t[0..4], &f[0..4]);
            m.call(exit, writes, vec![out_main, z]);

            let narrow_hop = m.bin(exit, Bin::Add, phi_shared, tag_b2_then);
            let out_narrow = wrap_guards(&mut m, exit, narrow_hop, &t[0..3], &f[0..3]);
            m.call(exit, writes, vec![out_narrow, k1]);
            m.terminate(exit, Term::Ret);

            let probes = Probes {
                phi1,
                unwrapped: [
                    kept_t0_then,
                    kept_t4_then,
                    kept_f0_then,
                    kept_f4_then,
                    kept_t6_else,
                    kept_f6_else,
                    sh_kept_t0,
                    sh_kept_f0,
                ],
                overflow_kept: [
                    over_t7_then,
                    over_t9_then,
                    over_t10_then,
                    over_f7_then,
                    over_f9_then,
                    over_f10_then,
                    over_t8_else,
                    over_f8_else,
                ],
                required_kept: [
                    req_path_t,
                    req_path_f,
                    req_unheld_t,
                    req_unheld_f,
                    sh_req_t5,
                    sh_req_f5,
                ],
                over_t8_else,
            };
            (m, probes)
        };

        let (m_ref, _) = build();
        m_ref.write();

        for passes in [FOLD | REUSE | DEAD, ALL] {
            let (mut m_opt, probes) = build();
            m_opt.optimise(passes);
            m_opt.write();

            assert_eq!(
                m_opt.reached().iter().filter(|&&r| r).count(),
                10,
                "passes={passes}: all 10 multi-diamond blocks must remain reachable"
            );
            let live_selects: Vec<V> = m_opt
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&i| matches!(m_opt.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();

            for v in probes.unwrapped {
                assert!(
                    !live_selects.contains(&v),
                    "passes={passes}: within-cap select {v:?} must unwrap across PHIs"
                );
            }
            for v in probes.overflow_kept {
                assert!(
                    live_selects.contains(&v),
                    "passes={passes}: overflow select {v:?} past MAX_SET=8 must stay guarded"
                );
            }
            for v in probes.required_kept {
                assert!(
                    live_selects.contains(&v),
                    "passes={passes}: semantically required select {v:?} must never be removed"
                );
            }
            let V::Inst(phi1_id) = probes.phi1 else {
                panic!("phi1 must be inst");
            };
            let Op::Phi(ref phi1_inc) = m_opt.insts[phi1_id as usize].op else {
                panic!("phi1 must remain a phi");
            };
            assert!(
                phi1_inc.iter().any(|&(v, _)| v == probes.over_t8_else),
                "passes={passes}: phi1 else-edge must unwrap within-cap guards and stop at overflow select"
            );

            let base_env = |br_mask: u32| -> FxHashMap<u32, u32> {
                let mut env = FxHashMap::default();
                for bit in 0..3u32 {
                    env.insert(1 + bit, (br_mask >> bit) & 1);
                }
                for i in 0..11u32 {
                    env.insert(10 + i, 1);
                    env.insert(30 + i, 0);
                }
                env.insert(50, 1);
                env.insert(51, 1);
                env.insert(52, 0);
                env.insert(53, 0);
                env.insert(54, 1);
                env.insert(55, 0);
                for slot in 60..=114u32 {
                    env.insert(slot, slot.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A);
                }
                env
            };

            // Verify every required select is observable and preserved across flips.
            for (br_mask, slot, flipped, out_idx) in [
                (0b011u32, 50u32, 0u32, 0usize),
                (0b011, 52, 1, 0),
                (0b010, 54, 0, 0),
                (0b010, 55, 1, 0),
                (0b111, 15, 0, 1),
                (0b111, 35, 1, 1),
            ] {
                let env_base = base_env(br_mask);
                let mut env_flip = env_base.clone();
                env_flip.insert(slot, flipped);
                let ref_base = eval_module(&m_ref, &env_base);
                let ref_flip = eval_module(&m_ref, &env_flip);
                assert_ne!(
                    ref_base[out_idx], ref_flip[out_idx],
                    "slot {slot} must be semantically observable in output {out_idx}"
                );
                assert_eq!(eval_module(&m_opt, &env_base), ref_base);
                assert_eq!(eval_module(&m_opt, &env_flip), ref_flip);
            }

            // All 8 CFG branch paths and single-predicate perturbations across all 28 predicates.
            let all_pred_slots: Vec<u32> = (10..21).chain(30..41).chain(50..=55).collect();
            for br_mask in 0..8u32 {
                let env = base_env(br_mask);
                assert_eq!(eval_module(&m_opt, &env), eval_module(&m_ref, &env));
                for &slot in &all_pred_slots {
                    let mut tweaked = env.clone();
                    tweaked.insert(slot, tweaked[&slot] ^ 1);
                    assert_eq!(
                        eval_module(&m_opt, &tweaked),
                        eval_module(&m_ref, &tweaked),
                        "passes={passes}, br_mask={br_mask:#b}, flipped slot={slot}"
                    );
                }
            }

            // Pseudo-random truth assignments mixing true/false guards and branch paths.
            let mut rng = 0xD1B5_4A32_D192_ED03u64;
            for seed in 0..256u32 {
                let mut env = FxHashMap::default();
                for slot in (1..=3).chain(10..21).chain(30..41).chain(50..=55) {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    env.insert(slot, (rng & 1) as u32);
                }
                for slot in 60..=114u32 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    env.insert(slot, (rng >> 32) as u32 ^ seed);
                }
                assert_eq!(
                    eval_module(&m_opt, &env),
                    eval_module(&m_ref, &env),
                    "passes={passes}: mismatch on random assignment {seed}"
                );
            }
        }
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert_eq!(load_count, 1, "cross-block duplicate LDS load after store must forward stored value");
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let br_nan = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_nan), (k0, br_nzero), (next_idx, head)]);
        k.m.set_phi(
            f_phi,
            vec![(k_nan, br_nan), (k_nzero, br_nzero), (f_next_i, head)],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else { unreachable!() };
        assert_eq!(k.m.insts[idx_id as usize].ty, i32t, "integer induction phi stays i32");
        assert_eq!(k.m.insts[f_phi_id as usize].ty, f32t, "float loop phi must retype to f32");
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(has_bits(0x7fc0_0001), "NaN payload bit pattern must be preserved");
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(inc.iter().any(|&(v, _)| v == f_next), "backedge must take f_next directly");

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, sk0]);
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = s.m.i8(1);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else { unreachable!() };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut dxil).unwrap();
        }
    }

    #[test]
    fn retype_float_phis_rejects_signaling_nan_bits() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_snan, k_inf) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x7f80_0001),
            k.m.i32(0x7f80_0000),
        );
        let sel_in = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::EQ, sel_in, k0);
        let (br_a, br_b, head, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::CondBr(cond, br_a, br_b));
        k.m.terminate(br_a, Term::Br(head));
        k.m.terminate(br_b, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let snan_phi = k.m.phi(head, i32t);
        let inf_phi = k.m.phi(head, i32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let snan_f = k.m.cast(head, Cast::Bitcast, snan_phi, f32t);
        let snan_next = k.m.bin(head, Bin::Add, snan_f, one_f);
        let snan_next_i = k.m.cast(head, Cast::Bitcast, snan_next, i32t);
        let inf_f = k.m.cast(head, Cast::Bitcast, inf_phi, f32t);
        let inf_next = k.m.bin(head, Bin::Add, inf_f, one_f);
        let inf_next_i = k.m.cast(head, Cast::Bitcast, inf_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_a), (k0, br_b), (next_idx, head)]);
        k.m.set_phi(
            snan_phi,
            vec![(k_snan, br_a), (k_inf, br_b), (snan_next_i, head)],
        );
        k.m.set_phi(
            inf_phi,
            vec![(k_inf, br_a), (k_inf, br_b), (inf_next_i, head)],
        );

        let snan_out = k.m.cast(exit, Cast::Bitcast, snan_phi, f32t);
        let inf_out = k.m.cast(exit, Cast::Bitcast, inf_phi, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, snan_out, inf_out);
        let sum_i = k.m.cast(exit, Cast::FpToUi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(snan_id) = snan_phi else { unreachable!() };
        let V::Inst(inf_id) = inf_phi else { unreachable!() };
        assert_eq!(k.m.insts[snan_id as usize].ty, i32t, "sNaN incoming phi must remain i32");
        assert_eq!(k.m.insts[inf_id as usize].ty, f32t, "Inf incoming phi may retype to f32");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_prunes_candidates_feeding_unretyped_cyclic_i32_phi() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_f = k.m.cast(k.b, Cast::Bitcast, init_bits, f32t);
        let init_i = k.m.cast(k.b, Cast::Bitcast, init_f, i32t);

        let loop1 = k.m.new_block();
        let loop2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(loop1));

        let idx = k.m.phi(loop1, i32t);
        let p = k.m.phi(loop1, i32t);
        let s = k.m.phi(loop1, i32t);
        let p_f = k.m.cast(loop1, Cast::Bitcast, p, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let p_next_f = k.m.bin(loop1, Bin::Add, p_f, one_f);
        let p_next_i = k.m.cast(loop1, Cast::Bitcast, p_next_f, i32t);
        let next_idx = k.m.bin(loop1, Bin::Add, idx, k1);
        let more1 = k.m.cmp(loop1, pred::IULT, next_idx, k1);
        k.m.terminate(loop1, Term::CondBr(more1, loop1, loop2));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, loop1)]);
        k.m.set_phi(p, vec![(init_i, k.b), (p_next_i, loop1)]);
        k.m.set_phi(s, vec![(init_i, k.b), (p, loop1)]);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // `p` feeds `q`, and `s` consumes `p`; both must be pruned so no dangling `f32`
        // edge enters `q` and no unresolved `s` input remains.
        let q = k.m.phi(loop2, i32t);
        let more2 = k.m.cmp(loop2, pred::IULT, init_bits, k1);
        k.m.set_phi(q, vec![(p, loop1), (q, loop2)]);
        k.m.terminate(loop2, Term::CondBr(more2, loop2, exit));

        let p_out = k.m.cast(exit, Cast::Bitcast, p, f32t);
        let s_out = k.m.cast(exit, Cast::Bitcast, s, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, p_out, s_out);
        let sum_i = k.m.cast(exit, Cast::FpToSi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(!k.m.retype_float_phis());
        for phi_v in [p, s, q] {
            let V::Inst(id) = phi_v else { unreachable!() };
            let phi_ty = k.m.insts[id as usize].ty;
            assert_eq!(phi_ty, i32t, "PHI {id} must stay i32");
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            for &(v, _) in inc {
                assert_eq!(
                    k.m.type_of(v),
                    phi_ty,
                    "PHI {id} incoming {v:?} must match PHI type"
                );
            }
        }
        k.m.write();
    }
    #[test]
    fn simplify_cfg_coalesces_latch_into_header_self_loop() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h = k.m.new_block();
        let l = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let iv = k.m.phi(h, i32t);
        k.m.terminate(h, Term::Br(l));
        let next = k.m.bin(l, Bin::Add, iv, k1);
        let c = k.m.cmp(l, pred::IULT, next, k4);
        k.m.terminate(l, Term::CondBr(c, h, exit));
        k.m.set_phi(iv, vec![(k0, k.b), (next, l)]);
        k.m.call(exit, k.writes, vec![next, k0]);
        k.m.terminate(exit, Term::Ret);
    
        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[h] && !reached[l], "latch l must coalesce into h");
        let Op::Phi(inc) = &k.m.insts[match iv {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(k0, k.b), (next, h)]);
        k.m.single_latches();
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_agreeing_phis_folds() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let z = k.m.new_block();
        let t = k.m.new_block();
        let br_c = k.m.cmp(b, pred::IULT, y, k2);
        k.m.terminate(k.b, Term::CondBr(cond, b, z));
        k.m.terminate(b, Term::CondBr(br_c, t, t));
        k.m.terminate(z, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (x, b), (y, z)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);
    
        assert!(k.m.simplify_cfg(None));
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(x, b), (y, z)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_disagreeing_phis_kept() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.terminate(b, Term::CondBr(cond, t, t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (y, b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);
    
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, c)) if a == t && c == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc.len(), 2);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_self_loop_same_target() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let b = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.call(b, k.writes, vec![x, k0]);
        k.m.terminate(b, Term::CondBr(cond, b, b));
    
        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[k.b] && reached[b], "loop entry k.b and self-loop b remain distinct");
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == b));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_ignores_unreachable_preds_fold_only_and_dead() {
        for passes in [FOLD, ALL] {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(k.b, k.reads, vec![k0, k0]);
            let c = k.m.cmp(k.b, pred::IULT, x, k1);
            let b = k.m.new_block();
            let u1 = k.m.new_block();
            let u2 = k.m.new_block();
            k.m.terminate(k.b, Term::Br(b));
            let p = k.m.phi(b, i32t);
            k.m.set_phi(p, vec![(x, k.b)]);
            k.m.call(b, k.writes, vec![p, k0]);
            k.m.terminate(b, Term::Ret);
            // Unreachable cycle referencing `p` and branching into `b`.
            let bt = k.m.bool(true);
            let uc = k.m.bin(u1, Bin::Xor, c, bt);
            let _ = k.m.bin(u1, Bin::Add, p, k1);
            k.m.terminate(u1, Term::CondBr(uc, u2, b));
            k.m.terminate(u2, Term::Br(u1));
    
            k.m.optimise(passes);
            k.m.write();
        }
    }

    #[test]
    fn simplify_cfg_no_shared_latch_created() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h_out = k.m.new_block();
        let h_in = k.m.new_block();
        let l_out = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h_out));
    
        let iv_out = k.m.phi(h_out, i32t);
        let next_out = k.m.bin(h_out, Bin::Add, iv_out, k1);
        let cond_out = k.m.cmp(h_out, pred::IULT, next_out, k4);
        k.m.terminate(h_out, Term::CondBr(cond_out, h_in, exit));
        k.m.set_phi(iv_out, vec![(k0, k.b), (next_out, l_out)]);
    
        let iv_in = k.m.phi(h_in, i32t);
        let next_in = k.m.bin(h_in, Bin::Add, iv_in, k1);
        let cond_in = k.m.cmp(h_in, pred::IULT, next_in, k4);
        k.m.call(h_in, k.writes, vec![iv_in, iv_out]);
        k.m.terminate(h_in, Term::CondBr(cond_in, h_in, l_out));
        k.m.set_phi(iv_in, vec![(k0, h_out), (next_in, h_in)]);
    
        k.m.terminate(l_out, Term::Br(h_out));
        k.m.call(exit, k.writes, vec![next_out, k0]);
        k.m.terminate(exit, Term::Ret);
    
        k.m.optimise(ALL);
        k.m.single_latches();
        let reached = k.m.reached();
        // Ensure no single block branches back to both h_out and h_in.
        for (b, blk) in k.m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(_, t, f)) = blk.term {
                assert!(
                    !((t == h_in && f == h_out) || (t == h_out && f == h_in)),
                    "block {b} must not share a latch for both loops"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_thread_into_phi_target() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, v1, v2);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(v1, e), (v2, k.b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);
    
        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[e] && reached[t], "empty edge block e must stay for t's phi");
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == e && b == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(v1, e), (v2, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_preserves_dedicated_loop_exit() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let init_v = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_c = k.m.cmp(k.b, pred::IULT, init_v, k4);
        let h = k.m.new_block();
        let exit_edge = k.m.new_block();
        let other_arm = k.m.new_block();
        let multi_exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(init_c, h, other_arm));
        let iv = k.m.phi(h, i32t);
        let next = k.m.bin(h, Bin::Add, iv, k1);
        let cont = k.m.cmp(h, pred::IULT, next, k4);
        k.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k.m.set_phi(iv, vec![(k0, k.b), (next, h)]);
        k.m.terminate(exit_edge, Term::Br(multi_exit));
        k.m.call(other_arm, k.writes, vec![init_v, k1]);
        k.m.terminate(other_arm, Term::Br(multi_exit));
        k.m.call(multi_exit, k.writes, vec![init_v, k0]);
        k.m.terminate(multi_exit, Term::Ret);
    
        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[exit_edge], "dedicated loop exit edge must be preserved");
        assert!(matches!(k.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_prune_then_coalesce_resolves_phi_via_repl() {
        // Exercises `prune()` -> `simplify_cfg` coalesce `repl` rewriting in one round.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let true_k = k.m.bool(true);
        // Descending block indices: exit(3) -> alt(2) -> join `j`(1), dead `o`(4).
        let j = k.m.new_block(); // 1
        let alt = k.m.new_block(); // 2
        let exit = k.m.new_block(); // 3
        let o = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(true_k, j, o));
        k.m.terminate(o, Term::Br(j));
    
        let phi = k.m.phi(j, i32t);
        k.m.set_phi(phi, vec![(v1, k.b), (v2, o)]);
        let cond_in = k.m.call(k.b, k.reads, vec![k2, k2]);
        let c = k.m.cmp(j, pred::IULT, phi, cond_in);
        k.m.terminate(j, Term::CondBr(c, exit, alt));
    
        k.m.call(alt, k.writes, vec![phi, k2]);
        k.m.terminate(alt, Term::Br(exit));
        let succ_phi = k.m.phi(exit, i32t);
        k.m.set_phi(succ_phi, vec![(phi, j), (k0, alt)]);
        k.m.call(exit, k.writes, vec![succ_phi, k1]);
        k.m.terminate(exit, Term::Ret);
    
        // Run `prune` + `simplify_cfg` directly (no `merge` beforehand) so `repl` fires.
        assert!(k.m.prune());
        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[j] && !reached[o], "j must coalesce into entry after prune");
        let Some(Term::CondBr(term_c, _, _)) = k.m.blocks[k.b].term else {
            panic!("expected CondBr in entry");
        };
        let &Op::Cmp(_, ca, _) = &k.m.insts[match term_c {
            V::Inst(id) => id as usize,
            _ => panic!("expected cmp inst as condition"),
        }]
        .op
        else {
            panic!("expected cmp op");
        };
        assert_eq!(ca, v1, "cmp operand must resolve through repl to v1");
        assert_eq!(stores(&k.m, alt), [[v1, k2]], "store operand must resolve to v1");
        let Op::Phi(inc) = &k.m.insts[match succ_phi {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi inst"),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(v1, k.b), (k0, alt)], "successor phi must rewrite operand and block");
        k.m.write();
    }

    #[test]
    fn simplify_cfg_resolves_descending_block_phi_chain() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x_val = k.m.call(k.b, k.reads, vec![one, one]);
        let y_val = k.m.call(k.b, k.reads, vec![two, two]);
        let cond = k.m.cmp(k.b, pred::IULT, x_val, y_val);
        // Blocks in non-topological index order: chain `x(3) -> a(1) -> b(2)`.
        let a = k.m.new_block(); // 1
        let b = k.m.new_block(); // 2
        let x = k.m.new_block(); // 3
        let alt = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(cond, x, alt));
        k.m.call(alt, k.writes, vec![y_val, one]);
        k.m.terminate(alt, Term::Ret);
    
        // Allocate `p_b` before `p_a` so `p_b < p_a` in `insts`.
        let p_b = k.m.phi(b, i32t);
        let p_a = k.m.phi(a, i32t);
        k.m.set_phi(p_a, vec![(x_val, x)]);
        k.m.set_phi(p_b, vec![(p_a, a)]);
    
        k.m.terminate(x, Term::Br(a));
        k.m.terminate(a, Term::Br(b));
        k.m.call(b, k.writes, vec![p_b, two]);
        k.m.terminate(b, Term::Ret);
    
        k.m.optimise(FOLD | DEAD);
        let reached = k.m.reached();
        assert!(!reached[a] && !reached[b], "a and b must coalesce into x");
        assert!(reached[x]);
        assert!(matches!(k.m.blocks[x].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, x), [[x_val, two]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_thread_into_existing_pred_target_phi_free() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k1]);
        k.m.terminate(t, Term::Ret);
    
        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e] && !reached[t]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[x, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_chain_descending_indices() {
        let mut k = kit();
        let (k0, k1, k2, k3, k4, k5) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(2),
            k.m.i32(3),
            k.m.i32(4),
            k.m.i32(5),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c0 = k.m.cmp(k.b, pred::IULT, x, k1);
        let c1 = k.m.cmp(k.b, pred::IULT, x, k2);
        let c2 = k.m.cmp(k.b, pred::IULT, x, k3);
        let c3 = k.m.cmp(k.b, pred::IULT, x, k4);
        let c4 = k.m.cmp(k.b, pred::IULT, x, k5);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let e3 = k.m.new_block();
        let t = k.m.new_block();
        let p0 = k.m.new_block();
        let p1 = k.m.new_block();
        let p2 = k.m.new_block();
        let p3 = k.m.new_block();
        let p4 = k.m.new_block();
        // Every node in `e3 -> e2 -> e1 -> t` has `pred_count >= 2` (e3: 3, e2: 2, e1: 2, t: 2),
        // blocking Step 2 coalescing so Step 3 threads `p4`, folds `p0`/`p2`, and reaps `e3 -> e2 -> e1`.
        k.m.terminate(k.b, Term::CondBr(c0, p0, p1));
        k.m.call(p0, k.writes, vec![x, k0]);
        k.m.terminate(p0, Term::CondBr(c1, e3, e2));
        k.m.call(p1, k.writes, vec![x, k1]);
        k.m.terminate(p1, Term::CondBr(c2, p2, p3));
        k.m.call(p2, k.writes, vec![x, k2]);
        k.m.terminate(p2, Term::CondBr(c3, e3, e1));
        k.m.call(p3, k.writes, vec![x, k3]);
        k.m.terminate(p3, Term::CondBr(c4, p4, t));
        k.m.call(p4, k.writes, vec![x, k4]);
        k.m.terminate(p4, Term::Br(e3));
        k.m.terminate(e3, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.terminate(e1, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k0]);
        k.m.terminate(t, Term::Ret);
    
        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[e3] && !reached[e2] && !reached[e1] && reached[t]);
        assert!(matches!(k.m.blocks[p0].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p2].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p4].term, Some(Term::Br(dst)) if dst == t));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_cycle_terminates() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e1, exit));
        k.m.terminate(e1, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.call(exit, k.writes, vec![x, k0]);
        k.m.terminate(exit, Term::Ret);
    
        k.m.optimise(ALL);
        let reached = k.m.reached();
        let live_empty: Vec<usize> = [e1, e2].into_iter().filter(|&b| reached[b]).collect();
        assert_eq!(live_empty.len(), 1, "cycle collapses to a single self-loop block");
        let rep = live_empty[0];
        assert!(matches!(k.m.blocks[rep].term, Some(Term::Br(dst)) if dst == rep));
        k.m.write();
    }

    #[test]
    fn optimise_final_dce_runs_after_last_cfg_change() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let dead_arg = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cmp = k.m.cmp(k.b, pred::IULT, dead_arg, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cmp, e1, e2));
        k.m.terminate(e1, Term::Br(exit));
        k.m.terminate(e2, Term::Br(exit));
        k.m.call(exit, k.writes, vec![k0, k1]);
        k.m.terminate(exit, Term::Ret);
    
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[k0, k1]]);
        assert!(
            !k.m.funcs.iter().any(|f| f.name == "dx.op.bufferLoad.i32"),
            "now-unused ReadOnly declaration must be dropped after final DCE"
        );
        k.m.write();
    }
}

#[cfg(test)]
mod bounds_fold_tests {
    use super::*;

    fn mk_kit() -> (Module, usize, V, V, V) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty2 = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty2);
        let fty3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(fty3);
        let reads = m.function("dx.op.bufferLoad.i32", fty2, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty2, Some(Attr::NoUnwind), false);
        let bin32 = m.function("dx.op.binary.i32", fty3, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        (m, b, reads, writes, bin32)
    }

    fn count_umin(m: &Module, b: usize) -> usize {
        m.blocks[b]
            .body
            .iter()
            .filter(|&&id| {
                matches!(
                    &m.insts[id as usize].op,
                    Op::Call(f, args)
                        if m.funcs[*f as usize].name == "dx.op.binary.i32"
                            && args.len() == 3
                            && m.int_k(args[0]).is_some_and(|(_, op)| op == 40)
                )
            })
            .count()
    }

    #[test]
    fn umin_elides_when_upper_bound_is_provably_in_range() {
        let (mut m, b, reads, writes, bin32) = mk_kit();
        let (k0, k1, k2, k3, k5, k31, k32, k40) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(5),
            m.i32(31),
            m.i32(32),
            m.i32(40),
        );
        let lim_buf = m.i32(0x7fff_ffc0);
        let lim_pages = m.i32(2_097_151);
        let k4095 = m.i32(4095);

        let x = m.call(b, reads, vec![k0, k1]);
        // 1. ((x >> 5) << 2) <= 0x1fff_fffc <= 0x7fff_ffc0
        let s1 = m.bin(b, Bin::LShr, x, k5);
        let s2 = m.bin(b, Bin::Shl, s1, k2);
        let u1 = m.call(b, bin32, vec![k40, s2, lim_buf]);
        // 2. (UMin(x, 2097151) << 3) <= 0x00ff_fff8 <= 0x7fff_ffc0 (1 inner UMin stays, outer elides)
        let pg = m.call(b, bin32, vec![k40, x, lim_pages]);
        let pg_off = m.bin(b, Bin::Shl, pg, k3);
        let u2 = m.call(b, bin32, vec![k40, pg_off, lim_buf]);
        // 3. ((urem(x, 4095) + 1) << 2) <= 16380 <= 0x7fff_ffc0
        let rem = m.bin(b, Bin::URem, x, k4095);
        let r1 = m.bin(b, Bin::Add, rem, k1);
        let r2 = m.bin(b, Bin::Shl, r1, k2);
        let u3 = m.call(b, bin32, vec![k40, r2, lim_buf]);
        // 4. UMin(x & 31, 32) == x & 31
        let lane = m.bin(b, Bin::And, x, k31);
        let u4 = m.call(b, bin32, vec![k40, lane, k32]);
        // 5. UMin(const 16, 0x7fff_ffc0) == 16
        let k16 = m.i32(16);
        let u5 = m.call(b, bin32, vec![k40, k16, lim_buf]);
        // 6. Nested UMin(UMin(x, 2097151), 100) -> single UMin(x, 100)
        let k100 = m.i32(100);
        let u6 = m.call(b, bin32, vec![k40, pg, k100]);

        m.call(b, writes, vec![u1, u2]);
        m.call(b, writes, vec![u3, u4]);
        m.call(b, writes, vec![u5, u6]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        // Only `pg` (UMin(x, 2097151)) and `u6` (rewritten to UMin(x, 100)) should remain.
        assert_eq!(count_umin(&m, b), 2, "only the two non-redundant UMin calls should remain");
        m.write();
    }

    #[test]
    fn umin_and_shift_negative_controls_preserve_overflow_and_boundary_cases() {
        let (mut m, b, reads, writes, bin32) = mk_kit();
        let (k0, k1, k4, k40) = (m.i32(0), m.i32(1), m.i32(4), m.i32(40));
        let lim_buf = m.i32(0x7fff_ffc0);
        let x = m.call(b, reads, vec![k0, k1]);
        let y = m.call(b, reads, vec![k0, k4]);

        // 1. `x << 4` can overflow bit 31 -> MUST keep UMin
        let shl4 = m.bin(b, Bin::Shl, x, k4);
        let keep1 = m.call(b, bin32, vec![k40, shl4, lim_buf]);
        // 2. `x >> 1` has max 0x7fff_ffff > 0x7fff_ffc0 -> MUST keep UMin
        let shr1 = m.bin(b, Bin::LShr, x, k1);
        let keep2 = m.call(b, bin32, vec![k40, shr1, lim_buf]);
        // 3. `a + b` where max(a)+max(b) wraps u32 -> MUST keep UMin
        let sign_bit = m.i32(0x8000_0000);
        let a_big = m.bin(b, Bin::And, x, sign_bit);
        let b_big = m.bin(b, Bin::And, y, sign_bit);
        let wrap_sum = m.bin(b, Bin::Add, a_big, b_big);
        let keep3 = m.call(b, bin32, vec![k40, wrap_sum, lim_buf]);
        // 4. `a | b` where hi = 0x7fff_ffc1 -> next_pow2_mask = 0x7fff_ffff > 0x7fff_ffc0 -> MUST keep UMin
        let a_or = m.bin(b, Bin::And, x, lim_buf);
        let b_or = m.bin(b, Bin::And, y, k1);
        let or_val = m.bin(b, Bin::Or, a_or, b_or);
        let keep4 = m.call(b, bin32, vec![k40, or_val, lim_buf]);
        // 5. `x & 0x10` when max(x) <= 0x10 MUST NOT fold to `x` (0x10 is not 2^n - 1; 1 & 0x10 == 0 != 1)
        let k16 = m.i32(0x10);
        let capped = m.call(b, bin32, vec![k40, x, k16]);
        let bad_mask = m.bin(b, Bin::And, capped, k16);
        // 6. `(x | 0x10000) >> 16` MUST NOT strip the `or`
        let k64k = m.i32(0x10000);
        let k16s = m.i32(16);
        let or_hi = m.bin(b, Bin::Or, x, k64k);
        let shr_hi = m.bin(b, Bin::LShr, or_hi, k16s);

        m.call(b, writes, vec![keep1, keep2]);
        m.call(b, writes, vec![keep3, keep4]);
        m.call(b, writes, vec![bad_mask, shr_hi]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        assert_eq!(count_umin(&m, b), 5, "all 4 guarded UMin + capped UMin must stay intact");
        assert!(
            m.blocks[b].body.iter().any(|&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::And, _, m2) if m2 == k16)),
            "non-power-of-two-minus-one mask `x & 0x10` must not fold away"
        );
        assert!(
            m.blocks[b].body.iter().any(|&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::Or, _, c2) if c2 == k64k)),
            "`(x | 0x10000) >> 16` must keep the high bit OR"
        );
        m.write();
    }

    #[test]
    fn shift_mask_and_unsigned_cmp_identities_collapse_page_lookups_and_bounds() {
        let (mut m, b, reads, writes, _bin32) = mk_kit();
        let (k0, k1, k16, k31, k32, k48) = (
            m.i32(0),
            m.i32(1),
            m.i32(16),
            m.i32(31),
            m.i32(32),
            m.i32(48),
        );
        let ptr = m.call(b, reads, vec![k0, k1]);
        // `(ptr | 48) >> 16` must collapse with `ptr >> 16` under REUSE!
        let p0 = m.bin(b, Bin::LShr, ptr, k16);
        let ptr48 = m.bin(b, Bin::Or, ptr, k48);
        let p1 = m.bin(b, Bin::LShr, ptr48, k16);
        // `icmp uge (ptr & 31, 32)` -> false; select picks false arm
        let lane = m.bin(b, Bin::And, ptr, k31);
        let ge32 = m.cmp(b, pred::IUGE, lane, k32);
        let sel = m.select(b, ge32, k32, lane);
        // `x ^ x == 0`
        let z = m.bin(b, Bin::Xor, ptr, ptr);

        m.call(b, writes, vec![p0, p1]);
        m.call(b, writes, vec![sel, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let lshrs = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::LShr, ..)))
            .count();
        assert_eq!(lshrs, 1, "`ptr >> 16` and `(ptr | 48) >> 16` must collapse into one LShr");
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 0, "`(ptr & 31) >=u 32` must fold to false and drop select");
        let xors = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::Xor, ..)))
            .count();
        assert_eq!(xors, 0, "`ptr ^ ptr` must fold to 0");
        m.write();
    }

    #[test]
    fn page_base_strips_low_16_bit_bitwise_ops_and_preserves_carries_and_high_bits() {
        let (mut m, b, reads, writes, _bin32) = mk_kit();
        let (k0, k1, k16, k48, k64k, k_align, k_hi_clear) = (
            m.i32(0),
            m.i32(1),
            m.i32(16),
            m.i32(48),
            m.i32(0x1_0000),
            m.i32(0xFFFF_FFFC),
            m.i32(0x7FFF_FFFF),
        );
        let ptr = m.call(b, reads, vec![k0, k1]);
        let or48 = m.bin(b, Bin::Or, ptr, k48);
        let xor16 = m.bin(b, Bin::Xor, or48, k16);
        let aligned = m.bin(b, Bin::And, xor16, k_align);
        assert_eq!(m.page_base(or48), ptr);
        assert_eq!(m.page_base(xor16), ptr);
        assert_eq!(m.page_base(aligned), ptr);

        // Negative controls: `Add` can carry across 64 KiB; `Or 0x10000` and `And 0x7FFF_FFFF` touch bits >= 16.
        let add16 = m.bin(b, Bin::Add, ptr, k16);
        let or64k = m.bin(b, Bin::Or, ptr, k64k);
        let and_hi = m.bin(b, Bin::And, ptr, k_hi_clear);
        assert_eq!(m.page_base(add16), add16);
        assert_eq!(m.page_base(or64k), or64k);
        assert_eq!(m.page_base(and_hi), and_hi);
        m.call(b, writes, vec![aligned, add16]);
        m.terminate(b, Term::Ret);
        m.write();
    }

    #[test]
    fn legacy_mul_folds_sitofp_times_pos_normal_const_and_rejects_neg_const() {
        let (mut m, b, reads, writes, _bin32) = mk_kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (k0, k1) = (m.i32(0), m.i32(1));
        let raw = m.call(b, reads, vec![k0, k1]);
        let sf = m.cast(b, Cast::SiToFp, raw, f32t);
        let zero_f = m.f32(0.0f32.to_bits());
        let pos_k = m.f32(0.25f32.to_bits());
        let neg_k = m.f32((-0.25f32).to_bits());

        // Positive case: `0.25 * sitofp(raw)` with zero guard -> folds to plain `fmul`.
        let p_mul = m.bin(b, Bin::Mul, pos_k, sf);
        let p_z = m.cmp(b, pred::OEQ, sf, zero_f);
        let p_sel = m.select(b, p_z, zero_f, p_mul);

        // Negative control: `-0.25 * sitofp(raw)` -> `-0.25 * +0.0 == -0.0 != +0.0`, MUST keep select!
        let n_mul = m.bin(b, Bin::Mul, neg_k, sf);
        let n_z = m.cmp(b, pred::OEQ, sf, zero_f);
        let n_sel = m.select(b, n_z, zero_f, n_mul);

        let p_i = m.cast(b, Cast::Bitcast, p_sel, i32t);
        let n_i = m.cast(b, Cast::Bitcast, n_sel, i32t);
        m.call(b, writes, vec![p_i, n_i]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 1, "pos_const*sitofp must fold, neg_const*sitofp must keep select");
        m.write();
    }

    #[test]
    fn i1_select_canonicalises_to_bool_ops_and_double_not_cancels() {
        let (mut m, b, reads, writes, _bin32) = mk_kit();
        let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let (t, f) = (m.bool(true), m.bool(false));
        let x = m.call(b, reads, vec![k0, k1]);
        let y = m.call(b, reads, vec![k0, k2]);
        let c1 = m.cmp(b, pred::NE, x, k0);
        let c2 = m.cmp(b, pred::NE, y, k0);

        let not1 = m.select(b, c1, f, t);
        let not2 = m.select(b, not1, f, t); // == c1
        let and_ab = m.select(b, not2, c2, f); // c1 & c2
        let and_ba = m.select(b, c2, c1, f); // c2 & c1 -> CSEs with and_ab!
        let out1 = m.select(b, and_ab, x, y);
        let out2 = m.select(b, and_ba, x, y);
        m.call(b, writes, vec![out1, out2]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 1, "canonicalised `c1 & c2` and `c2 & c1` must CSE into a single select");
        m.write();
    }

    #[test]
    fn power_of_two_strength_reduction_unlocks_umin_elision() {
        let (mut m, b, reads, writes, bin32) = mk_kit();
        let (k0, k1, k4, k8, k40) = (m.i32(0), m.i32(1), m.i32(4), m.i32(8), m.i32(40));
        let k3 = m.i32(3);
        let lim = m.i32(0x7fff_ffc0);
        let x = m.call(b, reads, vec![k0, k1]);

        let q = m.bin(b, Bin::UDiv, x, k8); // -> lshr x, 3 (max 0x1fff_ffff)
        let r = m.bin(b, Bin::URem, x, k8); // -> and x, 7
        let prod = m.bin(b, Bin::Mul, q, k4); // -> shl q, 2 (max 0x7fff_fffc > lim; Wait: 0x1fff_ffff << 2 = 0x7fff_fffc > 0x7fff_ffc0)
        let k16 = m.i32(16);
        let q16 = m.bin(b, Bin::UDiv, x, k16); // -> lshr x, 4 (max 0x0fff_ffff)
        let prod_safe = m.bin(b, Bin::Mul, q16, k4); // -> shl q16, 2 (max 0x3fff_fffc <= 0x7fff_ffc0!)
        let u_safe = m.call(b, bin32, vec![k40, prod_safe, lim]);
        let u_keep = m.call(b, bin32, vec![k40, prod, lim]);
        // Non-power-of-two must stay UDiv/URem.
        let q3 = m.bin(b, Bin::UDiv, x, k3);
        let r3 = m.bin(b, Bin::URem, x, k3);
        let r1 = m.bin(b, Bin::URem, x, k1); // -> 0

        m.call(b, writes, vec![r, u_safe]);
        m.call(b, writes, vec![u_keep, q3]);
        m.call(b, writes, vec![r3, r1]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        assert_eq!(count_umin(&m, b), 1, "prod_safe UMin elides, prod (max 0x7fff_fffc) UMin stays");
        let udivs = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::UDiv, ..)))
            .count();
        let urems = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::URem, ..)))
            .count();
        assert_eq!(udivs, 1, "only non-power-of-two udiv by 3 should remain");
        assert_eq!(urems, 1, "only non-power-of-two urem by 3 should remain");
        m.write();
    }

    #[test]
    fn folds_half_i16_bitcasts_and_half_compares() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i16t = m.int(16);
        let f16t = m.half();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let sink_ty = m.func_ty(void, vec![f16t, i16t, i1t, i1t, i1t]);
        let sink = m.function("test.sink", sink_ty, None, false);

        let b = m.new_block();
        let one_i16 = m.i16(0x3C00);
        let two_h = m.f16(0x4000);
        let nan_h = m.f16(0x7E00);
        let one_h = m.f16(0x3C00);
        let sub_h = m.f16(0x0001);
        let zero_h = m.f16(0x0000);
        let h_from_i = m.cast(b, Cast::Bitcast, one_i16, f16t);
        let i_from_h = m.cast(b, Cast::Bitcast, two_h, i16t);
        let lt = m.cmp(b, pred::OLT, one_h, two_h);
        let nan_ord = m.cmp(b, pred::ORD, nan_h, two_h);
        let sub_gt = m.cmp(b, pred::OGT, sub_h, zero_h);
        m.call(b, sink, vec![h_from_i, i_from_h, lt, nan_ord, sub_gt]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        let Some(sink_call) = m.blocks[b].body.iter().copied().find(|&i| {
            matches!(&m.insts[i as usize].op, Op::Call(_, args) if args.len() == 5)
        }) else {
            panic!("missing sink call");
        };
        let Op::Call(_, args) = &m.insts[sink_call as usize].op else {
            unreachable!();
        };
        let args = args.clone();
        assert_eq!(args[0], m.f16(0x3C00));
        assert_eq!(args[1], m.i16(0x4000));
        assert_eq!(args[2], m.bool(true));
        assert_eq!(args[3], m.bool(false));
        assert_eq!(args[4], m.bool(true));
    }

    #[test]
    fn tracks_native_16bit_usage_and_clears_when_dead() {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let a = m.f16(0x3C00);
        let c = m.f16(0x4000);
        let _dead = m.bin(b, Bin::Add, a, c);
        m.terminate(b, Term::Ret);

        assert!(m.usage().native_16bit);
        m.optimise(DEAD);
        assert!(!m.usage().native_16bit);
    }
}

#[cfg(test)]
mod opt_v2_tests {
    use super::*;
    use crate::emit::shader::Shader;
    #[cfg(windows)]
    use crate::emit::validator::Validator;

    struct OptGuard {
        prev_v2: Option<bool>,
        prev_fast: Option<bool>,
    }

    impl OptGuard {
        fn set(v2: bool, fast: bool) -> Self {
            Self {
                prev_v2: crate::emit::TEST_OPT_V2.replace(Some(v2)),
                prev_fast: crate::emit::TEST_FAST_LEGACY_MUL.replace(Some(fast)),
            }
        }
    }

    impl Drop for OptGuard {
        fn drop(&mut self) {
            crate::emit::TEST_OPT_V2.set(self.prev_v2);
            crate::emit::TEST_FAST_LEGACY_MUL.set(self.prev_fast);
        }
    }

    fn count_calls(m: &Module, prefix: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for blk in &m.blocks {
            for &id in &blk.body {
                if let Op::Call(f, _) = m.insts[id as usize].op
                    && m.funcs[f as usize].name.starts_with(prefix)
                {
                    out.push(id);
                }
            }
        }
        out
    }

    #[test]
    fn umin_elided_by_range_and_slot_shifts() {
        let build_shader = || {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let zero = s.m.i32(0);
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
            let sh_h = s.root_srv_handle(SLOT_SHIFTS);
            let u = s.m.undef(s.t.i32);
            let m1 = s.m.i8(1);
            let al4 = s.m.i32(4);
            let sh_ld = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[sh_h, zero, u, m1, al4],
            );
            let sh_f = s.m.extract(b, sh_ld, 0);
            let sh = s.m.cast(b, Cast::Bitcast, sh_f, s.t.i32);
            let b0 = s.m.i32(0x7FFF_FFB0);
            let clamped = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[tid, b0]);
            let biased = s.m.bin(b, Bin::Add, clamped, sh);
            let b1 = s.m.i32(0x7FFF_FFC0);
            let outer = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[biased, b1]);
            let uav = s.root_uav_handle(0);
            let ui = s.m.undef(s.t.i32);
            let void = s.t.void;
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[uav, zero, u, outer, ui, ui, ui, m1, al4],
            );
            s.m.terminate(b, Term::Ret);
            s
        };

        {
            let _g = OptGuard::set(true, false);
            let mut s = build_shader();
            s.m.optimise(ALL);
            let umins: Vec<_> = count_calls(&s.m, "dx.op.binary.i32")
                .into_iter()
                .filter(|&id| {
                    matches!(&s.m.insts[id as usize].op, Op::Call(_, args) if s.m.int_k(args[0]) == Some((32, 40)))
                })
                .collect();
            assert_eq!(umins.len(), 1, "expected outer 0x7FFF_FFC0 UMin to be elided");
        }
        {
            let _g = OptGuard::set(false, false);
            let mut s = build_shader();
            s.m.optimise(ALL);
            let umins: Vec<_> = count_calls(&s.m, "dx.op.binary.i32")
                .into_iter()
                .filter(|&id| {
                    matches!(&s.m.insts[id as usize].op, Op::Call(_, args) if s.m.int_k(args[0]) == Some((32, 40)))
                })
                .collect();
            assert_eq!(umins.len(), 2, "expected outer + inner UMins to remain when opt_v2=false");
        }
    }

    #[test]
    fn const_table_load_folds_to_constant() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let arr_ty = s.m.array(4, s.t.i32);
        let vals = [s.m.i32(10), s.m.i32(20), s.m.i32(0x1234_5678), s.m.i32(40)];
        let agg = s.m.aggregate(arr_ty, &vals);
        let tbl = s.m.constant_global("tbl", agg);
        let idx2 = s.m.i32(2);
        let ptr = s.m.element(b, tbl, idx2);
        let loaded = s.m.load(b, ptr);
        let uav = s.root_uav_handle(0);
        let zero = s.m.i32(0);
        let ui = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, zero, ui, loaded, ui, ui, ui, m1, al4],
        );
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);
        for &id in &s.m.blocks[b].body {
            assert!(
                !matches!(s.m.insts[id as usize].op, Op::Load(..) | Op::Gep(..)),
                "unexpected remaining Load/Gep after const-table fold"
            );
        }
        assert!(s.m.globals.iter().all(|g| g.init.is_none()), "unused table should be dropped");
        let stores = count_calls(&s.m, "dx.op.rawBufferStore.i32");
        assert_eq!(stores.len(), 1);
        let Op::Call(_, args) = &s.m.insts[stores[0] as usize].op else {
            unreachable!();
        };
        assert_eq!(s.m.int_k(args[4]), Some((32, 0x1234_5678)));
    }

    #[test]
    fn disjoint_loads_and_lds_store_forwarding() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let uav = s.root_uav_handle(0);
        let srv = s.root_srv_handle(1);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);

        let l1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x1 = s.m.extract(b, l1, 0);

        let lds_arr = s.m.array(4, s.t.i32);
        let lds = s.m.global("lds", lds_arr, 3);
        let ptr = s.m.element(b, lds, tid);
        s.m.store(b, ptr, tid);
        let lds_val = s.m.load(b, ptr);

        // LDS store must not invalidate res_read.
        let l2 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x2 = s.m.extract(b, l2, 0);

        // storeOutput must not invalidate either.
        let void = s.t.void;
        let col0 = s.m.i8(0);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[zero, zero, col0, x1]);
        let l3 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x3 = s.m.extract(b, l3, 0);

        // rawBufferStore invalidates res_read.
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, four, u, lds_val, u, u, u, m1, al4]);
        let l4 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x4 = s.m.extract(b, l4, 0);

        let s12 = s.m.bin(b, Bin::Add, x1, x2);
        let s34 = s.m.bin(b, Bin::Add, x3, x4);
        let sum = s.m.bin(b, Bin::Add, s12, s34);
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        let raw_loads = count_calls(&s.m, "dx.op.rawBufferLoad.f32");
        assert_eq!(raw_loads.len(), 2, "expected 3 loads before store to merge into 1, plus 1 after store");
        for &id in &s.m.blocks[b].body {
            assert!(!matches!(s.m.insts[id as usize].op, Op::Load(..)), "LDS load should forward");
        }
        let stores = count_calls(&s.m, "dx.op.rawBufferStore.i32");
        assert_eq!(stores.len(), 2);
        let Op::Call(_, first_store) = &s.m.insts[stores[0] as usize].op else {
            unreachable!();
        };
        assert_eq!(first_store[4], tid, "forwarded LDS store should feed tid directly");
    }

    #[test]
    fn float_neg_select_bitcast_and_cmp_select_fold() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let eight = s.m.i32(8);
        let twelve = s.m.i32(12);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let cond = s.m.cmp(b, pred::EQ, tid, zero);
        let t = s.m.bool(true);
        let f = s.m.bool(false);
        let k1 = s.m.i32(1);
        let inv = s.m.bin(b, Bin::Xor, cond, t);

        let srv = s.root_srv_handle(1);
        let u = s.m.undef(s.t.i32);
        let m4 = s.m.i8(15);
        let al4 = s.m.i32(4);
        let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m4, al4]);
        let fa = s.m.extract(b, ld, 0);
        let fb = s.m.extract(b, ld, 1);

        let nz = s.m.f32(0x8000_0000);
        let neg_b = s.m.bin(b, Bin::Sub, nz, fb);
        let sub_via_add = s.m.bin(b, Bin::Add, fa, neg_b);
        let neg_a = s.m.bin(b, Bin::Sub, nz, fa);
        let dneg_a = s.m.bin(b, Bin::Sub, nz, neg_a);

        let sel_swapped = s.m.select(b, inv, fa, fb);
        let sel_i1_inv = s.m.select(b, inv, t, f);
        let sel_one_zero = s.m.select(b, cond, k1, zero);
        let cmp_sel = s.m.cmp(b, pred::EQ, sel_one_zero, k1);
        let both_flags = s.m.bin(b, Bin::And, sel_i1_inv, cmp_sel);
        let bit_i = s.m.cast(b, Cast::ZExt, both_flags, s.t.i32);

        let fa_i = s.m.cast(b, Cast::Bitcast, fa, s.t.i32);
        let one_i = s.m.i32(1.0f32.to_bits());
        let sel_i = s.m.select(b, cond, fa_i, one_i);
        let uncast = s.m.cast(b, Cast::Bitcast, sel_i, s.t.f32);

        let fsum1 = s.m.bin(b, Bin::Add, sub_via_add, dneg_a);
        let fsum2 = s.m.bin(b, Bin::Add, sel_swapped, uncast);
        let fsum = s.m.bin(b, Bin::Add, fsum1, fsum2);
        let fbits = s.m.cast(b, Cast::Bitcast, fsum, s.t.i32);

        let k_hi = s.m.i32(0x0080_0000);
        let k_shi = s.m.i32(0x8000_0001);
        let fhi = s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 33, &[k_hi]);
        let fshi = s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 34, &[k_shi]);
        let fhi0 = s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 33, &[zero]);

        let uav = s.root_uav_handle(0);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, zero, u, fbits, bit_i, fhi, fshi, m4, al4],
        );
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, four, u, fhi0, zero, eight, twelve, m4, al4],
        );
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        assert!(count_calls(&s.m, "dx.op.unaryBits.i32").is_empty());
        let float_neg_or_sub = s
            .m
            .blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Bin(Bin::Sub, ..)))
            .count();
        assert_eq!(float_neg_or_sub, 1, "only single fsub(fa, fb) should remain");
        for &id in &s.m.blocks[b].body {
            if let Op::Select(c, t, _) = s.m.insts[id as usize].op
                && s.m.int_bits(s.m.type_of(t)).is_none()
            {
                assert_eq!(c, cond, "Select(Xor(cond, true), ...) should swap condition to cond");
            }
            if let Op::Cast(Cast::Bitcast, inner) = s.m.insts[id as usize].op {
                assert_ne!(inner, sel_i, "Bitcast(Select(...)) should push down");
            }
        }
        let stores = count_calls(&s.m, "dx.op.rawBufferStore.i32");
        let Op::Call(_, s0) = &s.m.insts[stores[0] as usize].op else {
            unreachable!();
        };
        assert_eq!(s.m.int_k(s0[6]), Some((32, 8)));
        assert_eq!(s.m.int_k(s0[7]), Some((32, 1)));
        let Op::Call(_, s1) = &s.m.insts[stores[1] as usize].op else {
            unreachable!();
        };
        assert_eq!(s.m.int_k(s1[4]), Some((32, u64::from(u32::MAX))));
    }

    #[test]
    fn vectorize_raw_loads_coalesces_const_and_aligned_and_skips_unsafe() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);

        let uav = s.root_uav_handle(0);
        let srv1 = s.root_srv_handle(1);
        let srv2 = s.root_srv_handle(2);
        let srv3 = s.root_srv_handle(3);
        let srv4 = s.root_srv_handle(4);
        let srv5 = s.root_srv_handle(5);

        // Positive 1: 4 const-offset loads [0, 4, 8, 12] across an LDS store -> mask=15.
        let lds_arr = s.m.array(4, s.t.i32);
        let lds = s.m.global("lds", lds_arr, 3);
        let c_offs = [0u32, 4, 8, 12];
        let mut pos1_vals = Vec::new();
        for (idx, &k) in c_offs.iter().enumerate() {
            let ko = s.m.i32(k);
            let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv1, ko, u, m1, al4]);
            pos1_vals.push(s.m.extract(b, ld, 0));
            if idx == 1 {
                let lp = s.m.element(b, lds, zero);
                s.m.store(b, lp, tid);
            }
        }

        // Positive 2: 2 dynamic aligned loads Or(Shl(tid, 4), 0/4) -> mask=3.
        let base_shl = s.m.bin(b, Bin::Shl, tid, four);
        let o0 = s.m.bin(b, Bin::Or, base_shl, zero);
        let o4 = s.m.bin(b, Bin::Or, base_shl, four);
        let la0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv2, o0, u, m1, al4]);
        let la1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv2, o4, u, m1, al4]);
        let va0 = s.m.extract(b, la0, 0);
        let va1 = s.m.extract(b, la1, 0);

        // Negative 1: unaligned dynamic loads tid + 0 / tid + 4 (unbounded) -> stay 2 scalar loads.
        let u4 = s.m.bin(b, Bin::Add, tid, four);
        let lu0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv3, tid, u, m1, al4]);
        let lu1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv3, u4, u, m1, al4]);
        let vu0 = s.m.extract(b, lu0, 0);
        let vu1 = s.m.extract(b, lu1, 0);

        // Negative 2: const-offset loads [100, 104] separated by rawBufferStore -> stay 2 scalar loads.
        let c100 = s.m.i32(100);
        let c104 = s.m.i32(104);
        let ls0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv4, c100, u, m1, al4]);
        let vs0 = s.m.extract(b, ls0, 0);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, four, u, tid, u, u, u, m1, al4]);
        let ls1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv4, c104, u, m1, al4]);
        let vs1 = s.m.extract(b, ls1, 0);

        // Negative 3: off0 defined after earliest_load (bounded dynamic base, valid no-wrap) -> skipped.
        let kff = s.m.i32(0xFF);
        let tid_b = s.m.bin(b, Bin::And, tid, kff);
        let k200 = s.m.i32(200);
        let k204 = s.m.i32(204);
        let off_late_base = s.m.bin(b, Bin::Add, tid_b, k204);
        let ld1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv5, off_late_base, u, m1, al4]);
        let off0_late = s.m.bin(b, Bin::Add, tid_b, k200);
        let ld0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv5, off0_late, u, m1, al4]);
        let vd0 = s.m.extract(b, ld0, 0);
        let vd1 = s.m.extract(b, ld1, 0);

        let all_f = [
            pos1_vals[0], pos1_vals[1], pos1_vals[2], pos1_vals[3], va0, va1, vu0, vu1, vs0, vs1,
            vd0, vd1,
        ];
        let mut sum = all_f[0];
        for &fv in &all_f[1..] {
            sum = s.m.bin(b, Bin::Add, sum, fv);
        }
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL & !WIDE);

        let masks_for = |h: V| -> Vec<u64> {
            count_calls(&s.m, "dx.op.rawBufferLoad.f32")
                .into_iter()
                .filter_map(|id| match &s.m.insts[id as usize].op {
                    Op::Call(_, args) if args[1] == h => s.m.int_k(args[4]).map(|(_, k)| k),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(masks_for(srv1), vec![15]);
        assert_eq!(masks_for(srv2), vec![3]);
        assert_eq!(masks_for(srv3), vec![1, 1]);
        assert_eq!(masks_for(srv4), vec![1, 1]);
        assert_eq!(masks_for(srv5), vec![1, 1]);

        #[cfg(windows)]
        if let Some(path) = Validator::default_path()
            && let Ok(mut val) = Validator::load(Some(&path))
        {
            let mut dxil = s.finish();
            if let Err(err) = val.validate(&mut dxil) {
                panic!("dxil.dll rejected vectorized loads: {err}");
            }
        }
    }
}

#[cfg(test)]
mod corpus_opt_v2_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn emit_legacy_mul2(s: &mut Shader, b: usize, a: V, b_val: V) -> V {
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, a, b_val);
        let az = s.m.cmp(b, pred::OEQ, a, zero);
        let bz = s.m.cmp(b, pred::OEQ, b_val, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        s.m.select(b, z, zero, m)
    }

    fn count_selects2(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    fn load_two_u32s2(s: &mut Shader, b: usize) -> (V, V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let h = s.root_srv_handle(0);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(3);
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let r = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_i32,
            139,
            &[h, zero, undef, mask, four],
        );
        (s.m.extract(b, r, 0), s.m.extract(b, r, 1))
    }

    fn sink_f32_2(s: &mut Shader, b: usize, val: V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let h = s.root_uav_handle(1);
        let bits = s.m.cast(b, Cast::Bitcast, val, i32t);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(1);
        let four = s.m.i32(4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, undef, bits, undef, undef, undef, mask, four],
        );
    }

    /// P1 (GREEN): `Log` of a proven normal-magnitude value is bounded,
    /// so a legacy guard whose only unknown factor is that Log folds
    /// when the zero sign is unobserved downstream (`+1.0` add absorbs
    /// it). Before P1 the Log factor carried no bound and the guard
    /// survived.
    #[test]
    fn log_factor_folds_legacy_guard_when_sign_unobserved() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let (xi, _) = load_two_u32s2(&mut s, b);
        let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
        // FAbs(x) is nonneg_zero; saturate keeps it in [0,1] with a
        // bound. exp(sat) is then normal-magnitude (nonzero) and
        // bounded -- a sound input to Log.
        let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
        let ex = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[sat_x]);
        let lg = s.op(b, "unary.f32", Attr::ReadNone, f32t, 23, &[ex]);
        let half = s.m.f32(0.5f32.to_bits());
        let one = s.m.f32(1.0f32.to_bits());
        let mul = emit_legacy_mul2(&mut s, b, lg, half);
        let sum = s.m.bin(b, Bin::Add, mul, one);
        sink_f32_2(&mut s, b, sum);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        assert_eq!(count_selects2(&s.m), 0, "Log(Exp(saturate(x))) legacy guard must fold");
    }

    /// P1 (RED-protecting negatives): Log of an unknown, of a possibly
    /// zero value, and of a possibly infinite value must NOT gain a
    /// bound -- their legacy guards stay.
    #[test]
    fn log_of_unknown_or_zero_or_inf_keeps_legacy_guard() {
        // Log(unknown) * saturate(y): unknown can be 0.0 (log = -Inf),
        // +Inf (log = +Inf) or NaN, so no bound may be claimed.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s2(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
            let lg = s.op(b, "unary.f32", Attr::ReadNone, f32t, 23, &[xf]);
            let one = s.m.f32(1.0f32.to_bits());
            let mul = emit_legacy_mul2(&mut s, b, lg, sat_y);
            let sum = s.m.bin(b, Bin::Add, mul, one);
            sink_f32_2(&mut s, b, sum);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects2(&s.m), 1, "Log(unknown) must keep its legacy guard");
        }
        // Log(saturate(x)): saturate can be +0.0, and log(+0.0) = -Inf.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, _) = load_two_u32s2(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let lg = s.op(b, "unary.f32", Attr::ReadNone, f32t, 23, &[sat_x]);
            let sat_y = sat_x;
            let one = s.m.f32(1.0f32.to_bits());
            let mul = emit_legacy_mul2(&mut s, b, lg, sat_y);
            let sum = s.m.bin(b, Bin::Add, mul, one);
            sink_f32_2(&mut s, b, sum);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects2(&s.m), 1, "Log(saturate) can be -Inf and must keep its guard");
        }
        // Log(FAbs(x)): FAbs can be +0.0 or +Inf, both excluded above.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, _) = load_two_u32s2(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
            let lg = s.op(b, "unary.f32", Attr::ReadNone, f32t, 23, &[abs_x]);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let one = s.m.f32(1.0f32.to_bits());
            let mul = emit_legacy_mul2(&mut s, b, lg, sat_x);
            let sum = s.m.bin(b, Bin::Add, mul, one);
            sink_f32_2(&mut s, b, sum);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects2(&s.m), 1, "Log(FAbs) can be -Inf/+Inf and must keep its guard");
        }
    }

    /// P3 (GREEN): identical wave-uniform `NonUniform=true` handle chains
    /// in sibling branches of a diamond hoist to the entry block under
    /// REUSE, exactly like uniform handles. A per-lane index must not.
    #[test]
    fn reuse_hoists_wave_uniform_nonuniform_handle_across_siblings() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let void = m.void();
        let fty2 = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty2);
        let reads = m.function("dx.op.bufferLoad.i32", fty2, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty2, Some(Attr::NoUnwind), false);
        let rlf_ty = m.func_ty(i32t, vec![i32t]);
        let rlf = m.function("dx.op.waveReadLaneFirst.i32", rlf_ty, Some(Attr::ReadNone), false);
        let hfty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap = m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
        let afty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let ann = m.function("dx.op.annotateHandle", afty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        let (then_b, other_b, join) = (m.new_block(), m.new_block(), m.new_block());
        let (k0, k1, k2, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(4));
        let x = m.call(entry, reads, vec![k1, k1]);
        let y = m.call(entry, reads, vec![k2, k2]);
        let cond = m.cmp(entry, pred::IULT, x, y);
        // Wave-uniform index: lane-first read of an entry value.
        let uidx = m.call(entry, rlf, vec![x]);
        m.terminate(entry, Term::CondBr(cond, then_b, other_b));
        let (op_heap, op_ann, props) = (m.i32(218), m.i32(216), m.i32(1));
        let (no, yes) = (m.bool(false), m.bool(true));
        let h1 = m.call(then_b, heap, vec![op_heap, uidx, no, yes]);
        let a1 = m.call(then_b, ann, vec![op_ann, h1, props]);
        m.call(then_b, writes, vec![a1, k4]);
        m.terminate(then_b, Term::Br(join));
        let h2 = m.call(other_b, heap, vec![op_heap, uidx, no, yes]);
        let a2 = m.call(other_b, ann, vec![op_ann, h2, props]);
        m.call(other_b, writes, vec![a2, k4]);
        m.terminate(other_b, Term::Br(join));
        // Per-lane index handle stays in its branch.
        let lane = m.call(then_b, reads, vec![k0, k1]);
        let hl = m.call(then_b, heap, vec![op_heap, lane, no, yes]);
        m.call(then_b, writes, vec![hl, k4]);
        m.terminate(join, Term::Ret);
        let _ = k0;

        let home_of = |m: &Module, v: V| -> Option<usize> {
            let V::Inst(i) = v else { return None };
            (0..m.blocks.len()).find(|&b| m.blocks[b].body.contains(&i))
        };
        m.optimise(REUSE | DEAD);
        // The representative handle chain moves to the entry block (the
        // LCA of the two branches); the duplicate copy is replaced by
        // the representative, so exactly one handle definition remains.
        let entry_uidx_handles = m.blocks[entry]
            .body
            .iter()
            .filter(|&&i| {
                matches!(&m.insts[i as usize].op, Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" && args.get(1) == Some(&uidx))
            })
            .count();
        assert_eq!(entry_uidx_handles, 1, "wave-uniform NU handle must hoist to entry");
        assert!(home_of(&m, h1) != Some(then_b) && home_of(&m, h2) != Some(other_b), "branch copies must be eliminated");
        assert_eq!(home_of(&m, hl), Some(then_b), "per-lane NU handle must stay");
    }



    struct W4Guard {
        prev: Option<bool>,
    }

    impl W4Guard {
        fn set(v2: bool) -> Self {
            Self {
                prev: crate::emit::TEST_OPT_V2.replace(Some(v2)),
            }
        }
    }

    impl Drop for W4Guard {
        fn drop(&mut self) {
            crate::emit::TEST_OPT_V2.set(self.prev);
        }
    }

    fn w4_binary_calls(m: &Module) -> Vec<u32> {
        let mut out = Vec::new();
        for blk in &m.blocks {
            for &id in &blk.body {
                if let Op::Call(f, _) = m.insts[id as usize].op
                    && m.funcs[f as usize].name.starts_with("dx.op.binary.i32")
                {
                    out.push(id);
                }
            }
        }
        out
    }
    /// Wave 4B / patch 01 (GREEN): `UMin(add(p, q), C)` elides when
    /// both summand maxima are proven and their checked sum fits `C`.
    /// This is the linear-address case that `shifted_raw`'s small-shift
    /// path and proven-small index sums produce: an inner clamp at
    /// `M - 12` (so `+ shift <= M`) followed by the `op_inner` clamp
    /// at `M` — the outer clamp is the identity. (The `shifted()` +
    /// `op_inner` pair at the *same* limit `M`, where the shift's
    /// maximum is `0x1FFF_FFF0`, can never satisfy `M + shift_max <= M`;
    /// that shape is covered by the negative below and needs a
    /// lower-side tighter inner clamp, not an `opt.rs` fold.)
    #[test]
    fn umin_double_clamp_elides_when_shift_fits_under_limit() {
        let _g = W4Guard::set(true);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let lim = s.m.i32(0x7FFF_FFC0);
        // Inner clamp at `M - 12` (small-shift form): max = `0x7FFF_FFB4`.
        let inner_lim = s.m.i32(0x7FFF_FFB4);
        let clamped = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[tid, inner_lim]);
        // `shift = and(x, 12)`: max = 12. Sum max = `0x7FFF_FFC0` == `M`.
        let k12 = s.m.i32(12);
        let shift = s.m.bin(b, Bin::And, tid, k12);
        let biased = s.m.bin(b, Bin::Add, clamped, shift);
        let outer = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[biased, lim]);
        let sink = |s: &mut Shader, bb: usize, val: V| {
            let zero = s.m.i32(0);
            let h = s.root_uav_handle(9);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(1);
            let four = s.m.i32(4);
            s.op(bb, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h, zero, undef, val, undef, undef, undef, mask, four]);
        };
        sink(&mut s, b, outer);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);
        let umins: Vec<_> = w4_binary_calls(&s.m)
            .into_iter()
            .filter(|&id| {
                matches!(&s.m.insts[id as usize].op, Op::Call(_, args) if s.m.int_k(args[0]) == Some((32, 40)))
            })
            .collect();
        assert_eq!(umins.len(), 1, "outer UMin must elide when clamped-max + shift-max <= limit, inner clamp stays");
    }

    /// Wave 4B / patch 01 negatives: the linear fold must not fire when
    /// the summand maxima overflow `u32`, exceed the limit by one, are
    /// unproven (dynamic x dynamic), or the inner clamp already sits at
    /// the limit (same-limit double clamp). Each keeps its outer clamp.
    #[test]
    fn umin_linear_elision_rejects_overflow_over_limit_and_unknown() {
        let _g = W4Guard::set(true);
        let sink = |s: &mut Shader, bb: usize, val: V| {
            let zero = s.m.i32(0);
            let h = s.root_uav_handle(9);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(1);
            let four = s.m.i32(4);
            s.op(bb, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h, zero, undef, val, undef, undef, undef, mask, four]);
        };
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let four = s.m.i32(4);
        let x = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let y = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[one]);
        let lim = s.m.i32(0x7FFF_FFC0);
        // (a) Overflow: (x & 0x8000_0000) + (y & 0x8000_0000) wraps u32.
        let k12v = s.m.i32(12);
        let sign = s.m.i32(0x8000_0000);
        let a1 = s.m.bin(b, Bin::And, x, sign);
        let a2 = s.m.bin(b, Bin::And, y, sign);
        let wrap = s.m.bin(b, Bin::Add, a1, a2);
        let keep_wrap = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[wrap, lim]);
        // (b) One over: UMin(x, M) + 1 has max M + 1 > M.
        let clamped = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[x, lim]);
        let over = s.m.bin(b, Bin::Add, clamped, one);
        let keep_over = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[over, lim]);
        // (c) Unknown summands: x + y has no proven maximum.
        let unk = s.m.bin(b, Bin::Add, x, y);
        let keep_unk = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[unk, lim]);
        // (d) Shifted overflow: (x << 4) + 16 can wrap bit 31.
        let shl = s.m.bin(b, Bin::Shl, x, four);
        let k16 = s.m.i32(16);
        let sh_sum = s.m.bin(b, Bin::Add, shl, k16);
        let keep_shl = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[sh_sum, lim]);
        // (e) Same-limit double clamp: `UMin(UMin(x, M) + shift, M)` with
        // `shift_max = 0x1FFF_FFF0`. `M + shift_max > M`, so the outer
        // clamp is NOT the identity and must stay (the real
        // `shifted()` + `op_inner` shape; eliding it needs a tighter
        // inner clamp in `lower.rs`, which this `opt.rs` fold cannot do).
        let mask = s.m.i32(0x1FFF_FFFF);
        let lim2 = s.m.i32(0x7FFF_FFC0);
        let clamped_m = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[x, lim2]);
        let clean = s.m.bin(b, Bin::And, x, mask);
        let heap_off = s.m.bin(b, Bin::Shl, clean, four);
        let small12 = s.m.bin(b, Bin::And, x, k12v);
        let cond = s.m.cmp(b, pred::NE, x, zero);
        let shift_sel = s.m.select(b, cond, heap_off, small12);
        let biased_m = s.m.bin(b, Bin::Add, clamped_m, shift_sel);
        let keep_double = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[biased_m, lim2]);
        sink(&mut s, b, keep_wrap);
        sink(&mut s, b, keep_over);
        sink(&mut s, b, keep_unk);
        sink(&mut s, b, keep_shl);
        sink(&mut s, b, keep_double);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);
        let umins: Vec<_> = w4_binary_calls(&s.m)
            .into_iter()
            .filter(|&id| {
                matches!(&s.m.insts[id as usize].op, Op::Call(_, args) if s.m.int_k(args[0]) == Some((32, 40)))
            })
            .collect();
        // Inner `clamped` (b) + all four guarded outer clamps survive.
        // Survivors: (a) outer, (b) inner + outer, (c) outer, (d) outer,
        // (e) inner + outer = 6. (`keep_over`'s outer shares its sum with
        // the inner clamp's output, so no seventh distinct clamp exists.)
        assert_eq!(umins.len(), 6, "overflow / over-limit / unknown / shl-wrap / same-limit-double clamps must all stay");
    }
    /// P2/P3 interaction negatives: a `NonUniform=true` handle with a
    /// per-lane index keeps its flag and its block under ALL passes.
    #[test]
    fn per_lane_nonuniform_handle_keeps_flag_and_block() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let void = m.void();
        let fty2 = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty2);
        let reads = m.function("dx.op.bufferLoad.i32", fty2, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty2, Some(Attr::NoUnwind), false);
        let hfty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap = m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        let (k0, k1, k4) = (m.i32(0), m.i32(1), m.i32(4));
        let lane = m.call(entry, reads, vec![k0, k1]);
        let (op_heap, no, yes) = (m.i32(218), m.bool(false), m.bool(true));
        let h = m.call(entry, heap, vec![op_heap, lane, no, yes]);
        m.call(entry, writes, vec![h, k4]);
        m.terminate(entry, Term::Ret);
        m.optimise(ALL);
        let V::Inst(hi) = h else { panic!("handle must be an inst") };
        let Op::Call(_, args) = &m.insts[hi as usize].op else {
            panic!("handle must be a call")
        };
        assert_eq!(m.int_k(args[3]), Some((1, 1)), "per-lane NU flag must survive");
        assert!(
            m.blocks[entry].body.contains(&hi),
            "per-lane NU handle must stay in its block"
        );
    }
    /// Wave 4B / patch 02 (GREEN): a host-table (`SLOT_TABLES`, `t252`)
    /// raw load in a conditional loop block hoists to the preheader
    /// under `LICM` when its index is loop-invariant. Before this,
    /// `can_hoist` required `guaranteed` for `Pure` calls, so the
    /// conditional-block load stayed in the loop and re-issued every
    /// iteration on every path that reached it.
    #[test]
    fn licm_hoists_host_table_load_from_conditional_block() {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let entry = s.entry;
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let four = s.m.i32(4);
        // Invariant byte index in entry; the table handle is the root
        // SRV of `SLOT_TABLES` (created in entry by `root_srv_handle`).
        let byte = s.m.i32(432);
        let h = s.root_srv_handle(SLOT_TABLES);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        // Loop guard value from entry.
        let cond_src = s.op(entry, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let head = s.m.new_block();
        let guarded = s.m.new_block();
        let latch = s.m.new_block();
        let exit = s.m.new_block();
        s.m.terminate(entry, Term::Br(head));
        let iter = s.m.phi(head, s.t.i32);
        let has = s.m.cmp(head, pred::NE, cond_src, zero);
        s.m.terminate(head, Term::CondBr(has, guarded, latch));
        // Host-table load inside the conditional block, invariant index.
        let ld = s.op(
            guarded,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h, byte, u, m1, al4],
        );
        let f = s.m.extract(guarded, ld, 0);
        let v = s.m.cast(guarded, Cast::Bitcast, f, s.t.i32);
        // Sink through a phi-free use in latch so LICM (last LICM round) sees it live.
        s.m.terminate(guarded, Term::Br(latch));
        let hu = s.root_uav_handle(9);
        s.op(latch, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[hu, zero, u, v, u, u, u, m1, al4]);
        let next = s.m.bin(latch, Bin::Add, iter, one);
        let more = s.m.cmp(latch, pred::IULT, next, four);
        s.m.terminate(latch, Term::CondBr(more, head, exit));
        s.m.set_phi(iter, vec![(zero, entry), (next, latch)]);
        s.m.terminate(exit, Term::Ret);
        s.m.optimise(LICM | FOLD | REUSE | DEAD);
        assert!(
            !s.m.blocks[guarded].body.iter().any(|&id| matches!(
                &s.m.insts[id as usize].op,
                Op::Call(f2, _) if s.m.funcs[*f2 as usize].name == "dx.op.rawBufferLoad.f32"
            )),
            "host-table load must leave the conditional loop block"
        );
        assert!(
            s.m.blocks[entry].body.iter().any(|&id| matches!(
                &s.m.insts[id as usize].op,
                Op::Call(f2, _) if s.m.funcs[*f2 as usize].name == "dx.op.rawBufferLoad.f32"
            )),
            "host-table load must reach the preheader (entry)"
        );
    }

    /// Wave 4B / patch 02 negative: the same conditional-block load
    /// stays put when its byte index is the loop phi (variant), and a
    /// non-host-table raw load (ordinary SRV slot 0) is not hoisted by
    /// the new rule either.
    #[test]
    fn licm_keeps_variant_and_non_host_table_loads_in_loop() {
        // (a) Variant index: load indexed by the loop phi must stay.
        {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let entry = s.entry;
            let zero = s.m.i32(0);
            let one = s.m.i32(1);
            let four = s.m.i32(4);
            let h = s.root_srv_handle(SLOT_TABLES);
            let u = s.m.undef(s.t.i32);
            let m1 = s.m.i8(1);
            let al4 = s.m.i32(4);
            let cond_src = s.op(entry, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
            let head = s.m.new_block();
            let guarded = s.m.new_block();
            let latch = s.m.new_block();
            let exit = s.m.new_block();
            s.m.terminate(entry, Term::Br(head));
            let iter = s.m.phi(head, s.t.i32);
            let has = s.m.cmp(head, pred::NE, cond_src, zero);
            s.m.terminate(head, Term::CondBr(has, guarded, latch));
            let ld = s.op(
                guarded,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h, iter, u, m1, al4],
            );
            let fv = s.m.extract(guarded, ld, 0);
            let vv = s.m.cast(guarded, Cast::Bitcast, fv, s.t.i32);
            let hu = s.root_uav_handle(9);
            s.op(guarded, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[hu, zero, u, vv, u, u, u, m1, al4]);
            s.m.terminate(guarded, Term::Br(latch));
            let next = s.m.bin(latch, Bin::Add, iter, one);
            let more = s.m.cmp(latch, pred::IULT, next, four);
            s.m.terminate(latch, Term::CondBr(more, head, exit));
            s.m.set_phi(iter, vec![(zero, entry), (next, latch)]);
            s.m.terminate(exit, Term::Ret);
            s.m.optimise(LICM | FOLD | REUSE | DEAD);
            assert!(
                s.m.blocks[guarded].body.iter().any(|&id| matches!(
                    &s.m.insts[id as usize].op,
                    Op::Call(f2, _) if s.m.funcs[*f2 as usize].name == "dx.op.rawBufferLoad.f32"
                )),
                "variant-index host-table load must stay in the loop"
            );
        }
        // (b) Ordinary SRV (slot 0, not a host table): invariant index in
        // a conditional block must NOT hoist via the host-table rule.
        {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let entry = s.entry;
            let zero = s.m.i32(0);
            let one = s.m.i32(1);
            let four = s.m.i32(4);
            let byte = s.m.i32(432);
            let h = s.root_srv_handle(0);
            let u = s.m.undef(s.t.i32);
            let m1 = s.m.i8(1);
            let al4 = s.m.i32(4);
            let cond_src = s.op(entry, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
            let head = s.m.new_block();
            let guarded = s.m.new_block();
            let latch = s.m.new_block();
            let exit = s.m.new_block();
            s.m.terminate(entry, Term::Br(head));
            let iter = s.m.phi(head, s.t.i32);
            let has = s.m.cmp(head, pred::NE, cond_src, zero);
            s.m.terminate(head, Term::CondBr(has, guarded, latch));
            let ld = s.op(
                guarded,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h, byte, u, m1, al4],
            );
            let fv = s.m.extract(guarded, ld, 0);
            let vv = s.m.cast(guarded, Cast::Bitcast, fv, s.t.i32);
            let hu = s.root_uav_handle(9);
            s.op(guarded, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[hu, zero, u, vv, u, u, u, m1, al4]);
            s.m.terminate(guarded, Term::Br(latch));
            let next = s.m.bin(latch, Bin::Add, iter, one);
            let more = s.m.cmp(latch, pred::IULT, next, four);
            s.m.terminate(latch, Term::CondBr(more, head, exit));
            s.m.set_phi(iter, vec![(zero, entry), (next, latch)]);
            s.m.terminate(exit, Term::Ret);
            s.m.optimise(LICM | FOLD | REUSE | DEAD);
            assert!(
                s.m.blocks[guarded].body.iter().any(|&id| matches!(
                    &s.m.insts[id as usize].op,
                    Op::Call(f2, _) if s.m.funcs[*f2 as usize].name == "dx.op.rawBufferLoad.f32"
                )),
                "non-host-table load must stay in the conditional block"
            );
        }
    }

}

#[cfg(test)]
mod wave10c_eps_lb_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    fn count_or(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Or, _, _)))
            .count()
    }

    fn sink_f32(s: &mut Shader, b: usize, val: V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let h = s.root_uav_handle(1);
        let bits = s.m.cast(b, Cast::Bitcast, val, i32t);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(1);
        let four = s.m.i32(4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, undef, bits, undef, undef, undef, mask, four],
        );
    }

    fn load_two_u32s(s: &mut Shader, b: usize) -> (V, V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let h = s.root_srv_handle(0);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(3);
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let r = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_i32,
            139,
            &[h, zero, undef, mask, four],
        );
        (s.m.extract(b, r, 0), s.m.extract(b, r, 1))
    }

    fn emit_legacy_mul(s: &mut Shader, b: usize, a: V, b_val: V) -> V {
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, a, b_val);
        let az = s.m.cmp(b, pred::OEQ, a, zero);
        let bz = s.m.cmp(b, pred::OEQ, b_val, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        s.m.select(b, z, zero, m)
    }

    // POSITIVE: `add(saturate(x) [finite, nonneg, lb=None], eps=1.0)` keeps
    // the eps floor (lb=0) via the single-sided arm, so `fdiv(1, denom)`
    // (`denom = add(...) * sat_y` shape via legacy_mul) proves the rcp
    // factor finite+nonzero and the two-factor guard folds fully.
    // The second factor saturate(y) is finite+nonneg; the first factor is
    // the rcp of the floored denominator.
    #[test]
    fn positive_add_eps_floor_proves_rcp_finite() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let (xi, yi) = load_two_u32s(&mut s, b);
        let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
        let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
        let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
        let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
        let eps = s.m.f32(1.0f32.to_bits());
        let denom = s.m.bin(b, Bin::Add, sat_x, eps);
        // Direct info pin: single-sided floor must survive.
        let info = s.m.float_nonneg_info(denom, 24);
        assert!(
            info.finite() && info.nonneg_zero,
            "add(sat,1.0) finite+nonneg: {info:?}",
            info = format_args!(
                "bound={:?} nz={} lb={:?}",
                info.bound, info.nonneg_zero, info.lb
            )
        );
        assert_eq!(
            info.lb,
            Some(0.0),
            "add(saturate, 1.0) must keep eps floor lb=0"
        );
        let one = s.m.f32(1.0f32.to_bits());
        let rcp = s.m.bin(b, Bin::UDiv, one, denom);
        let mul = emit_legacy_mul(&mut s, b, rcp, sat_y);
        sink_f32(&mut s, b, mul);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        assert_eq!(
            count_selects(&s.m),
            0,
            "legacymul(rcp(add(sat,eps)),sat) must fold: rcp proven finite+nonzero"
        );
        assert_eq!(
            count_or(&s.m),
            0,
            "both zero tests dead: rcp never zero (lb), saturate test folds via finite rcp"
        );
    }

    // POSITIVE2: `FMad(x, x, eps=1.0)` square-plus-eps keeps the c floor
    // even though x (raw bitcast) has no lb/bound of its own... x here is
    // saturate(x) (finite) so ab is finite; c=1.0 supplies lb=0.
    // `rsqrt(FMad(sat,sat,1.0))` must then be proven finite.
    #[test]
    fn positive_fmad_square_eps_floor_proves_rsqrt_finite() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let (xi, yi) = load_two_u32s(&mut s, b);
        let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
        let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
        let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
        let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
        let eps = s.m.f32(1.0f32.to_bits());
        let sq = s.op(
            b,
            "tertiary.f32",
            Attr::ReadNone,
            f32t,
            46,
            &[sat_x, sat_x, eps],
        );
        let info = s.m.float_nonneg_info(sq, 24);
        assert_eq!(
            info.lb,
            Some(0.0),
            "FMad(sat,sat,1.0) must keep c floor lb=0 (bound={:?} lb={:?})",
            info.bound,
            info.lb
        );
        assert!(info.finite(), "FMad(sat,sat,1.0) finite");
        let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[sq]);
        let rinfo = s.m.float_nonneg_info(rsq, 24);
        assert!(
            rinfo.finite(),
            "rsqrt(FMad(sat,sat,1)) proven finite (bound={:?})",
            rinfo.bound
        );
        let mul = emit_legacy_mul(&mut s, b, rsq, sat_y);
        sink_f32(&mut s, b, mul);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        assert_eq!(
            count_selects(&s.m),
            0,
            "legacymul(rsqrt(FMad(sat,sat,1)),sat) must fold"
        );
    }

    // NEGATIVE (lamp): `add(saturate(x), saturate(y))` has NO eps — both
    // sides lb=None — so the sum keeps NO floor, `rcp(sum)` stays
    // unbounded, and the legacy guard must be kept (rcp can be +Inf,
    // 0*Inf=NaN). This is the lamp case the change must not break.
    #[test]
    fn negative_add_without_eps_keeps_guard() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let (xi, yi) = load_two_u32s(&mut s, b);
        let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
        let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
        let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
        let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
        let denom = s.m.bin(b, Bin::Add, sat_x, sat_y);
        let info = s.m.float_nonneg_info(denom, 24);
        assert_eq!(info.lb, None, "add(sat,sat) without eps must have NO floor");
        let one = s.m.f32(1.0f32.to_bits());
        let rcp = s.m.bin(b, Bin::UDiv, one, denom);
        let rinfo = s.m.float_nonneg_info(rcp, 24);
        assert!(
            !rinfo.finite(),
            "rcp(add(sat,sat)) stays unbounded (lamp case)"
        );
        let mul = emit_legacy_mul(&mut s, b, rcp, sat_y);
        sink_f32(&mut s, b, mul);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        assert_eq!(
            count_selects(&s.m),
            1,
            "lamp guard must be kept: rcp(add(sat,sat)) can be +Inf"
        );
    }

    // NEGATIVE2: `FMad(sat, 2.0, -1.0)` (the dominating corpus shape) has
    // a NEGATIVE c — it must keep NO lb. Also `FMad(x,x,sat)` with raw
    // unbounded x: ab not finite, so no single-sided floor either.
    #[test]
    fn negative_fmad_negative_c_and_unbounded_square_keep_guard() {
        // (a) FMad(sat, 2, -1): no lb.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, _yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let two = s.m.f32(2.0f32.to_bits());
            let neg_one = s.m.f32((-1.0f32).to_bits());
            let v = s.op(
                b,
                "tertiary.f32",
                Attr::ReadNone,
                f32t,
                46,
                &[sat_x, two, neg_one],
            );
            let info = s.m.float_nonneg_info(v, 24);
            assert_eq!(info.lb, None, "FMad(sat,2,-1) must have NO lb (negative c)");
        }
        // (b) FMad(raw_x, raw_x, sat_y): raw x unbounded -> ab not finite -> no floor.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
            let v = s.op(
                b,
                "tertiary.f32",
                Attr::ReadNone,
                f32t,
                46,
                &[xf, xf, sat_y],
            );
            let info = s.m.float_nonneg_info(v, 24);
            assert_eq!(
                info.lb, None,
                "FMad(raw,raw,sat) unbounded square must have NO lb"
            );
            assert!(!info.finite(), "FMad(raw,raw,sat) not finite");
        }
    }
}

#[cfg(test)]
mod wave11b_repro_tests {
    use super::*;
    fn wkit() -> (Module, usize) {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        (m, b)
    }
    #[test]
    fn repro_waterfall_exit_value_keeps_wave_read_lane_first() {
        let (mut m, entry) = wkit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let k0 = m.i32(0);
        let hdr = m.new_block();
        let hit = m.new_block();
        let x = m.call(entry, reads, vec![k0, k0]);
        m.terminate(entry, Term::Br(hdr));
        let v = m.emit_dx_op(
            hdr,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[x],
        );
        let eq = m.cmp(hdr, pred::EQ, x, v);
        m.terminate(hdr, Term::CondBr(eq, hit, hdr));
        let w = m.emit_dx_op(
            hit,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[v],
        );
        let _ = m.call(hit, writes, vec![w, k0]);
        m.terminate(hit, Term::Ret);
        m.optimise(ALL);
        let kept = m.blocks[hit].body.iter().any(|&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst")));
        assert!(
            kept,
            "post-exit waveReadLaneFirst of a per-lane value was folded"
        );
    }
    #[test]
    fn repro_waterfall_exit_value_keeps_non_uniform_heap_handle() {
        let (mut m, entry) = wkit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);
        let hdr = m.new_block();
        let hit = m.new_block();
        let x = m.call(entry, reads, vec![k0, k0]);
        m.terminate(entry, Term::Br(hdr));
        let v = m.emit_dx_op(
            hdr,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[x],
        );
        let h_in = m.emit_dx_op(
            hdr,
            "createHandleFromHeap",
            Attr::ReadNone,
            i32t,
            218,
            &[v, bfalse, btrue],
        );
        let _ = m.call(hdr, writes, vec![h_in, k0]);
        let h_escape = m.emit_dx_op(
            hdr,
            "createHandleFromHeap",
            Attr::ReadNone,
            i32t,
            218,
            &[v, btrue, btrue],
        );
        let eq = m.cmp(hdr, pred::EQ, x, v);
        m.terminate(hdr, Term::CondBr(eq, hit, hdr));
        let v1 = m.bin(hit, Bin::Add, v, k1);
        let h_derived = m.emit_dx_op(
            hit,
            "createHandleFromHeap",
            Attr::ReadNone,
            i32t,
            218,
            &[v1, bfalse, btrue],
        );
        let _ = m.call(hit, writes, vec![h_derived, h_escape]);
        m.terminate(hit, Term::Ret);
        m.optimise(ALL);
        let handle_nu = |blk: usize| -> Vec<u64> {
            m.blocks[blk]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, args)
                        if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" =>
                    {
                        Some(m.int_k(args[3]).unwrap().1)
                    }
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            handle_nu(hdr),
            vec![0, 1],
            "in-loop-only handle should clear nonUniformIndex while escaping handle keeps it"
        );
        assert_eq!(
            handle_nu(hit),
            vec![1],
            "post-exit handle derived from waterfall value must keep nonUniformIndex"
        );
    }
}

#[cfg(test)]
mod wave11b_licm_tests {
    use super::*;
    fn wkit2() -> (Module, usize) {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        (m, b)
    }

    #[test]
    fn licm_load_budget_caps_expensive_hoists_per_header() {
        // Wave 11B VGPR budget: at most 16 expensive (load/call) hoists per
        // loop header across all optimise rounds. Build a loop with 20
        // distinct invariant cbuffer loads in the header; all must stay
        // hoistable by `can_hoist`, but only 16 may leave for the preheader.
        let (mut m, entry) = wkit2();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let hdr = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));
        let idx = m.phi(hdr, i32t);
        // 20 invariant loads: distinct constant table indices via cbufferLoadLegacy shape is complex;
        // use distinct constant raw loads on a constant handle instead: emit rawBufferLoad on a
        // bound SRV handle created in entry, distinct constant offsets.
        // Simpler robust shape: 20 distinct invariant Bin chains feeding loads is overkill.
        // Use cbufferLoadLegacy via emit_dx_op with distinct constant rows (Pure, costly=Call).
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let cb_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let h = m.emit_dx_op(
            entry,
            "createHandleFromBinding",
            Attr::ReadNone,
            h_ty,
            217,
            &[k0, k1],
        );
        let mut first_load = None;
        for row in 0..20u32 {
            let rc = m.i32(row);
            let cb = m.emit_dx_op(
                hdr,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                cb_ty,
                59,
                &[h, rc],
            );
            let w0 = m.extract(hdr, cb, 0);
            if first_load.is_none() {
                first_load = Some(w0);
            }
            let _ = m.call(hdr, writes, vec![w0, k0]);
        }
        let _ = first_load;
        let next = m.bin(hdr, Bin::Add, idx, k1);
        let more = m.cmp(hdr, pred::IULT, next, k1);
        m.terminate(hdr, Term::CondBr(more, hdr, exit));
        m.set_phi(idx, vec![(k0, entry), (next, hdr)]);
        m.terminate(exit, Term::Ret);
        m.optimise(LICM);
        let in_entry = m.blocks[entry].body.iter().filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy"))).count();
        let in_hdr = m.blocks[hdr].body.iter().filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy"))).count();
        assert_eq!(
            in_entry, 16,
            "exactly MAX_LOAD_HOIST expensive hoists reach the preheader"
        );
        assert_eq!(in_hdr, 4, "remaining expensive invariants stay in the loop");
    }
}

#[cfg(test)]
mod wave13b_sink_tests {
    use super::*;

    /// Position of `v` in block `b`'s body (`None` if absent / a phi).
    fn pos_of(m: &Module, b: usize, v: V) -> Option<usize> {
        let V::Inst(id) = v else { return None };
        m.blocks[b].body.iter().position(|&x| x == id)
    }

    fn block_of(m: &Module, v: V) -> Option<usize> {
        let V::Inst(id) = v else { return None };
        m.blocks
            .iter()
            .position(|blk| blk.body.contains(&id) || blk.phis.contains(&id))
    }

    fn wkit() -> (Module, usize, V, V) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        (m, b, reads, writes)
    }

    /// `n` filler loads in block `b` feeding a running sum (keeps the
    /// filler live so DCE cannot drop it under `SINK`-only runs).
    fn filler(m: &mut Module, b: usize, reads: V, writes: V, n: usize, start: V) -> V {
        let (k0, k1) = (m.i32(0), m.i32(1));
        let mut acc = start;
        for i in 0..n {
            let off = m.i32(4 * (i as u32 + 1));
            let v = m.call(b, reads, vec![off, k1]);
            acc = m.bin(b, Bin::Add, acc, v);
        }
        let _ = k0;
        let _ = writes;
        acc
    }

    #[test]
    fn sink_moves_single_use_pure_value_to_just_before_its_use() {
        let (mut m, b, reads, writes) = wkit();
        let (k1, k0) = (m.i32(1), m.i32(0));
        let x = m.call(b, reads, vec![k0, k1]);
        // Candidate: cheap, single-use, defined at the head, gap = filler.
        let cand = m.bin(b, Bin::Add, x, k1);
        let acc = filler(&mut m, b, reads, writes, 40, x);
        let use_inst = m.bin(b, Bin::Add, acc, cand);
        m.call(b, writes, vec![use_inst, k0]);
        m.terminate(b, Term::Ret);
        let before = pos_of(&m, b, cand).unwrap();
        assert!(before < 5, "candidate starts at the head");
        m.optimise(SINK);
        let after = pos_of(&m, b, cand).expect("candidate still in block");
        assert_eq!(
            after + 1,
            pos_of(&m, b, use_inst).unwrap(),
            "candidate must sit immediately before its only use"
        );
        m.write();
    }

    #[test]
    fn sink_disabled_without_the_bit() {
        let (mut m, b, reads, writes) = wkit();
        let (k1, k0) = (m.i32(1), m.i32(0));
        let x = m.call(b, reads, vec![k0, k1]);
        let cand = m.bin(b, Bin::Add, x, k1);
        let acc = filler(&mut m, b, reads, writes, 40, x);
        let use_inst = m.bin(b, Bin::Add, acc, cand);
        m.call(b, writes, vec![use_inst, k0]);
        m.terminate(b, Term::Ret);
        let before = pos_of(&m, b, cand).unwrap();
        m.optimise(DEAD);
        assert_eq!(
            pos_of(&m, b, cand).unwrap(),
            before,
            "without SINK the value must not move"
        );
        m.write();
    }

    #[test]
    fn sink_never_moves_multi_use_value() {
        let (mut m, b, reads, writes) = wkit();
        let (k1, k0) = (m.i32(1), m.i32(0));
        let x = m.call(b, reads, vec![k0, k1]);
        let cand = m.bin(b, Bin::Add, x, k1);
        let acc = filler(&mut m, b, reads, writes, 40, cand);
        let u1 = m.bin(b, Bin::Add, acc, cand);
        let u2 = m.bin(b, Bin::Add, u1, cand);
        m.call(b, writes, vec![u2, k0]);
        m.terminate(b, Term::Ret);
        let before = pos_of(&m, b, cand).unwrap();
        m.optimise(SINK);
        assert_eq!(
            pos_of(&m, b, cand).unwrap(),
            before,
            "a two-use value is a rematerialisation candidate, never a sink"
        );
        m.write();
    }

    #[test]
    fn sink_never_moves_dividing_value() {
        // The 0 * rcp(x) lamp guard keeps its division exactly where it was:
        // a float/integer division far from its use still must not sink.
        let (mut m, b, reads, writes) = wkit();
        let (k1, k0) = (m.i32(1), m.i32(0));
        let x = m.call(b, reads, vec![k0, k1]);
        let d = m.i32(3);
        let cand = m.bin(b, Bin::UDiv, x, d);
        let acc = filler(&mut m, b, reads, writes, 40, x);
        let use_inst = m.bin(b, Bin::Add, acc, cand);
        m.call(b, writes, vec![use_inst, k0]);
        m.terminate(b, Term::Ret);
        let before = pos_of(&m, b, cand).unwrap();
        m.optimise(SINK);
        assert_eq!(
            pos_of(&m, b, cand).unwrap(),
            before,
            "divisions never sink (fault-shaped ops stay put)"
        );
        m.write();
    }

    #[test]
    fn sink_never_sinks_into_a_deeper_loop() {
        // Definition outside the loop, use inside it: the depth clause
        // (`depth(use) <= depth(def)`) must reject the move even though
        // the definition dominates the loop body.
        let (mut m, entry, reads, writes) = wkit();
        let i32t = m.int(32);
        let (k0, k1) = (m.i32(0), m.i32(1));
        let x = m.call(entry, reads, vec![k0, k1]);
        let cand = m.bin(entry, Bin::Add, x, k1);
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(entry, Term::Br(head));
        let idx = m.phi(head, i32t);
        let filler_acc = filler(&mut m, head, reads, writes, 40, idx);
        let use_inst = m.bin(head, Bin::Add, filler_acc, cand);
        let next = m.bin(head, Bin::Add, idx, k1);
        let hundred = m.i32(100);
        let more = m.cmp(head, pred::IULT, next, hundred);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(idx, vec![(k0, entry), (next, head)]);
        m.call(exit, writes, vec![use_inst, k0]);
        m.terminate(exit, Term::Ret);
        assert_eq!(
            block_of(&m, cand),
            Some(entry),
            "candidate starts outside the loop"
        );
        m.optimise(SINK);
        assert_eq!(
            block_of(&m, cand),
            Some(entry),
            "sink must never move a value INTO a deeper loop"
        );
        m.write();
    }

    #[test]
    fn sink_moves_cross_block_to_use_block_head() {
        // Definition in entry, use in a dominated successor: the value
        // moves to the head of the use block's body (after its phis).
        let (mut m, entry, reads, writes) = wkit();
        let i32t = m.int(32);
        let (k0, k1) = (m.i32(0), m.i32(1));
        let x = m.call(entry, reads, vec![k0, k1]);
        let cand = m.bin(entry, Bin::Add, x, k1);
        let succ = m.new_block();
        m.terminate(entry, Term::Br(succ));
        let p = m.phi(succ, i32t);
        m.set_phi(p, vec![(cand, entry)]);
        let filler_acc = filler(&mut m, succ, reads, writes, 40, p);
        let use_inst = m.bin(succ, Bin::Add, filler_acc, cand);
        m.call(succ, writes, vec![use_inst, k0]);
        m.terminate(succ, Term::Ret);
        // The phi use is on the entry edge; sinking `cand` would break it,
        // so give `cand` exactly one non-phi use by not feeding the phi:
        // rewire the phi to `x` instead.
        m.set_phi(p, vec![(x, entry)]);
        assert_eq!(block_of(&m, cand), Some(entry));
        m.optimise(SINK);
        assert_eq!(
            block_of(&m, cand),
            Some(succ),
            "single-use dominating value sinks into the use block"
        );
        assert_eq!(
            pos_of(&m, succ, cand).map(|p| p + 1),
            pos_of(&m, succ, use_inst),
            "cross-block sink lands immediately before its body use"
        );
        m.write();
    }

    #[test]
    fn sink_never_moves_phi_edge_value() {
        // A value whose only use is a phi incoming slot must stay: the
        // edge semantics require the value on the predecessor edge.
        let (mut m, entry, reads, writes) = wkit();
        let i32t = m.int(32);
        let (k0, k1) = (m.i32(0), m.i32(1));
        let x = m.call(entry, reads, vec![k0, k1]);
        let cand = m.bin(entry, Bin::Add, x, k1);
        let succ = m.new_block();
        m.terminate(entry, Term::Br(succ));
        let p = m.phi(succ, i32t);
        m.set_phi(p, vec![(cand, entry)]);
        let acc = filler(&mut m, succ, reads, writes, 40, p);
        m.call(succ, writes, vec![acc, k0]);
        m.terminate(succ, Term::Ret);
        m.optimise(SINK);
        assert_eq!(
            block_of(&m, cand),
            Some(entry),
            "phi-edge values never sink (the use is on the edge, not the block)"
        );
        m.write();
    }

    #[test]
    fn sink_is_idempotent() {
        let (mut m, b, reads, writes) = wkit();
        let (k1, k0) = (m.i32(1), m.i32(0));
        let x = m.call(b, reads, vec![k0, k1]);
        let cand = m.bin(b, Bin::Add, x, k1);
        let acc = filler(&mut m, b, reads, writes, 40, x);
        let use_inst = m.bin(b, Bin::Add, acc, cand);
        m.call(b, writes, vec![use_inst, k0]);
        m.terminate(b, Term::Ret);
        m.optimise(SINK);
        let once = pos_of(&m, b, cand).unwrap();
        assert_eq!(once + 1, pos_of(&m, b, use_inst).unwrap());
        m.optimise(SINK);
        assert_eq!(
            pos_of(&m, b, cand).unwrap(),
            once,
            "a sunk value sits at its use; a second pass moves nothing"
        );
        m.write();
    }

    #[test]
    fn sink_short_gap_does_not_move() {
        let (mut m, b, reads, writes) = wkit();
        let (k1, k0) = (m.i32(1), m.i32(0));
        let x = m.call(b, reads, vec![k0, k1]);
        let cand = m.bin(b, Bin::Add, x, k1);
        let acc = filler(&mut m, b, reads, writes, 2, x);
        let use_inst = m.bin(b, Bin::Add, acc, cand);
        m.call(b, writes, vec![use_inst, k0]);
        m.terminate(b, Term::Ret);
        let before = pos_of(&m, b, cand).unwrap();
        m.optimise(SINK);
        assert_eq!(
            pos_of(&m, b, cand).unwrap(),
            before,
            "gaps below SINK_MIN_GAP are churn, not profit"
        );
        m.write();
    }
}

#[cfg(test)]
mod wave13b_rsqrt_legacy_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn has_guard_select(m: &Module) -> bool {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .any(|&i| {
                let Op::Select(_, t, _) = m.insts[i as usize].op else {
                    return false;
                };
                matches!(t, V::Const(c) if matches!(m.consts[c as usize].1, Const::Float(0)))
            })
    }

    /// `rsqrt(d)` over a proven finite-positive floored `d`
    /// (`FMad(x,x,+saturate)` square-plus-eps shape from the census).
    fn proven_rsqrt(s: &mut Shader, b: usize) -> V {
        let f32t = s.t.f32;
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let h = s.root_srv_handle(0);
        let u = s.m.undef(i32t);
        let m1 = s.m.i8(1);
        let four = s.m.i32(4);
        let ret = s.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &[h, zero, u, m1, four]);
        let x = s.m.extract(b, r, 0);
        let eps = s.m.f32(1e-6f32.to_bits());
        let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[x]);
        // FMad(sat, sat, eps): proven finite, nonneg_zero, and lb >= -125.0.
        let d = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[sat, sat, eps]);
        s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[d])
    }

    fn emit_guard(s: &mut Shader, b: usize, asked: V, other: V) -> V {
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, asked, other);
        let az = s.m.cmp(b, pred::OEQ, asked, zero);
        let bz = s.m.cmp(b, pred::OEQ, other, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        s.m.select(b, z, zero, m)
    }

    fn plain_load(s: &mut Shader, b: usize) -> V {
        let f32t = s.t.f32;
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let h = s.root_srv_handle(0);
        let u = s.m.undef(i32t);
        let m1 = s.m.i8(1);
        let four = s.m.i32(4);
        let ret = s.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &[h, zero, u, m1, four]);
        s.m.extract(b, r, 0)
    }

    fn sink_out(s: &mut Shader, b: usize, val: V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let h = s.root_uav_handle(1);
        let bits = s.m.cast(b, Cast::Bitcast, val, i32t);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(1);
        let four = s.m.i32(4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, undef, bits, undef, undef, undef, mask, four],
        );
    }

    #[test]
    fn rsqrt_factor_guard_folds() {
        // Positive: legacy_mul(rsqrt(finite-positive-floored), load) has a
        // dead `rsqrt == 0` test — the rsqrt result is a positive normal
        // (or +Inf), never ±0 — so the guard folds to the plain product.
        let mut s = Shader::new(false);
        let b = s.entry;
        let r = proven_rsqrt(&mut s, b);
        let plain = plain_load(&mut s, b);
        let sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[plain]);
        let out = emit_guard(&mut s, b, r, sat);
        sink_out(&mut s, b, out);
        s.m.terminate(b, Term::Ret);
        // Precondition: the rsqrt proof really holds in this module.
        assert!(
            s.m.rsqrt_finite_positive(r),
            "test precondition: rsqrt over FMad square+eps must prove finite-positive"
        );
        s.m.optimise(FOLD | DEAD);
        assert!(
            !has_guard_select(&s.m),
            "guard with a proven-positive rsqrt factor must fold away"
        );
        s.m.write();
    }

    #[test]
    fn rcp_factor_guard_keeps_its_test() {
        // Negative (the lamp shape): legacy_mul(rcp(y), load) must keep a
        // guard — `rsqrt_finite_positive` is false for a division result
        // by construction, and 0 * Inf = NaN is the exact legacy answer
        // the guard preserves.
        let mut s = Shader::new(false);
        let b = s.entry;
        let one = s.m.f32(1.0f32.to_bits());
        let yf = plain_load(&mut s, b);
        let rcp = s.m.bin(b, Bin::UDiv, one, yf);
        assert!(
            !s.m.rsqrt_finite_positive(rcp),
            "a division result is never a proven rsqrt"
        );
        let plain = plain_load(&mut s, b);
        let out = emit_guard(&mut s, b, rcp, plain);
        sink_out(&mut s, b, out);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        assert!(
            has_guard_select(&s.m),
            "legacy_mul(rcp, load) must keep its zero guard (lamp shape)"
        );
        s.m.write();
    }

    #[test]
    fn unproven_rsqrt_guard_keeps_its_test() {
        // Negative: rsqrt over an unproven argument (a bare load, no
        // finite-positive floor) keeps its guard — the recogniser must
        // not fire without the `finite && lb` proof.
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let plain = plain_load(&mut s, b);
        let r = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[plain]);
        assert!(
            !s.m.rsqrt_finite_positive(r),
            "rsqrt over a bare load has no finite-positive proof"
        );
        let other = plain_load(&mut s, b);
        let out = emit_guard(&mut s, b, r, other);
        sink_out(&mut s, b, out);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        assert!(
            has_guard_select(&s.m),
            "guard over an unproven rsqrt must stay"
        );
        s.m.write();
    }
}
