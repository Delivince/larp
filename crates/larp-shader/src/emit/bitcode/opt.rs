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
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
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
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT` for default
//! passes, `LARP_SHADER_OPT_LICM` for [`LICM`], [`BARRIERS`], and [`HOIST`]),
//! part of the translation and so of the shader cache's key.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

mod guarded_facts;

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{
    ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES,
};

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
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// The default passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED;
/// Every default pass.
pub const ALL: u32 = MODULE | FIRST;
/// Opt-in module passes enabled separately via `LARP_SHADER_OPT_LICM`.
pub const OPT_IN: u32 = LICM | BARRIERS | HOIST;
/// Every module pass, including opt-in passes.
pub const ALL_MODULE: u32 = MODULE | OPT_IN;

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
}

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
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

const EMPTY_SLOT: u32 = u32::MAX;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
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
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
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

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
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

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
    /// Pairs of bits of which one holds (in the order of their values).
    either: FxHashSet<(V, V)>,
    either_undo: Vec<(V, V)>,
}

/// A set hashed as [`FxHashMap`] is.
type FxHashSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<FxHasher>>;

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
            either: FxHashSet::default(),
            either_undo: Vec::new(),
        }
    }

    /// Notes that `a` or `b` holds.
    fn either(&mut self, a: V, b: V) {
        let pair = (a.min(b), a.max(b));
        if a != b && self.either.insert(pair) {
            self.either_undo.push(pair);
        }
    }

    fn one_of(&self, a: V, b: V) -> bool {
        self.either.contains(&(a.min(b), a.max(b)))
    }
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
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer, resize a resource or
        // change its lane's number.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy")
                || name.starts_with("getDimensions")
                || name == "waveGetLaneIndex" =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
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

/// Intra-block `dx.op.barrier` tracking for [`BARRIERS`].
#[derive(Default)]
struct BarrierState {
    /// Mode of the last barrier when no memory or lane op has run since it.
    adj: Option<u64>,
    rar: RarState,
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
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal(_) | PtrRoot::PrivateGlobal(_) => {}
            PtrRoot::SharedGlobal(_) => match &mut self.rar {
                RarState::AfterAnchor { saw_lds_load, .. }
                | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                RarState::TailBeforeRet { .. } | RarState::None => {}
            },
            PtrRoot::Unknown => self.rar = RarState::None,
        }
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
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
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | LICM | BARRIERS | HOIST) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), a branch
            // that goes one way leaves blocks with one way in, and LICM
            // exposes hoisted pure values to REUSE/FOLD outside the loop.
            let mut licm_cheap: HashMap<usize, usize> = HashMap::new();
            let rounds = 6;
            for _ in 0..rounds {
                let mut changed = false;
                if passes & HOIST != 0 {
                    changed |= self.hoist_handles();
                }
                if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | BARRIERS) != 0 {
                    changed |= self.merge(passes);
                }
                if passes & FOLD != 0 {
                    changed |= self.retype_float_phis();
                    changed |= self.simplify_legacy_mul();
                    changed |= self.simplify_guarded_uses();
                    changed |= self.split_i64_pair_eq();
                    changed |= self.prune();
                    changed |= self.fold_uniform_wave_reads();
                    if passes & DEAD != 0 {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg`.
                        self.drop_dead_insts();
                    }
                    changed |= self.simplify_cfg();
                }
                if passes & LICM != 0 {
                    changed |= self.licm(&mut licm_cheap);
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if passes & BARRIERS != 0 {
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
                        Op::Load(..)
                        | Op::Store(..)
                        | Op::AtomicRmw(..)
                        | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => {
                            self.funcs[*f as usize].name == "dx.op.barrier"
                                || matches!(
                                    effects[*f as usize],
                                    Effect::Reads | Effect::Lanes | Effect::Writes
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
                        });
                        let cmp_hi_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, h1, h2),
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

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, repl: &[Option<V>], v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let v = resolve(repl, v);
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, a, true, facts, depth - 1);
                self.learn(repl, b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(repl, a, false, facts, depth - 1);
                self.learn(repl, b, false, facts, depth - 1);
            }
            // One term of an `or` that holds holds (the arm above takes
            // one that does not).
            Op::Bin(Bin::Or, a, b) if holds => {
                facts.either(resolve(repl, a), resolve(repl, b));
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(repl, x, holds != (k != 0), facts, depth - 1);
            }
            // A bit chosen by a bit (as `select(c, t, false)` is `c & t`).
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                let (c, t, f) = (resolve(repl, c), resolve(repl, t), resolve(repl, f));
                let (kt, kf) = (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1));
                match (holds, kt, kf) {
                    (true, Some(0), _) => {
                        self.learn(repl, c, false, facts, depth - 1);
                        self.learn(repl, f, true, facts, depth - 1);
                    }
                    (true, _, Some(0)) => {
                        self.learn(repl, c, true, facts, depth - 1);
                        self.learn(repl, t, true, facts, depth - 1);
                    }
                    (true, Some(1), _) => facts.either(c, f),
                    (false, Some(1), _) => {
                        self.learn(repl, c, false, facts, depth - 1);
                        self.learn(repl, f, false, facts, depth - 1);
                    }
                    (false, _, Some(1)) => {
                        self.learn(repl, c, true, facts, depth - 1);
                        self.learn(repl, t, false, facts, depth - 1);
                    }
                    // !c & f does not hold: c, or not f.
                    (false, Some(0), _) => {
                        if let V::Inst(n) = f
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[n as usize].op
                        {
                            let (x, y) = (resolve(repl, x), resolve(repl, y));
                            match (self.int_k(x), self.int_k(y)) {
                                (None, Some((1, 1))) => facts.either(c, x),
                                (Some((1, 1)), None) => facts.either(c, y),
                                _ => {}
                            }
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
                        facts.compares_undo.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    /// [`FACTS`]: the value of instruction `i` where one of each pair in
    /// `facts.either` holds, if that says it.
    fn with_either(&self, facts: &Facts, i: u32, yes: V) -> Option<V> {
        match self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b) if facts.one_of(a, b) => Some(yes),
            // c ? t : t & b, c ? t : (b ? t : _), where c or b holds: t.
            Op::Select(c, t, V::Inst(f)) => match self.insts[f as usize].op {
                Op::Bin(Bin::And, x, y)
                    if (x == t && facts.one_of(c, y)) || (y == t && facts.one_of(c, x)) =>
                {
                    Some(t)
                }
                Op::Select(b, x, _) if x == t && facts.one_of(c, b) => Some(t),
                _ => None,
            },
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
            FloatNonNeg {
                bound: Some(e),
                nonneg_zero: sign0,
                unit_interval: sign0 && f <= 1.0,
                nonzero,
            }
        } else {
            FloatNonNeg {
                bound: None,
                nonneg_zero: !f.is_nan() && sign0,
                unit_interval: false,
                nonzero,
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
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Select(_, a, b) => {
                let pa = self.float_bits_info_cached(*a, depth, memo, visiting);
                let pb = self.float_bits_info_cached(*b, depth, memo, visiting);
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).map(|(ea, eb)| ea.max(eb)),
                    nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                    unit_interval: pa.unit_interval && pb.unit_interval,
                    nonzero: pa.nonzero && pb.nonzero,
                }
            }
            Op::Phi(incoming) if !incoming.is_empty() && incoming.len() <= 8 => {
                let mut acc = self.float_bits_info_cached(incoming[0].0, depth, memo, visiting);
                for &(val, _) in &incoming[1..] {
                    let p = self.float_bits_info_cached(val, depth, memo, visiting);
                    acc.bound = acc.bound.zip(p.bound).map(|(ea, eb)| ea.max(eb));
                    acc.nonneg_zero &= p.nonneg_zero;
                    acc.unit_interval &= p.unit_interval;
                    acc.nonzero &= p.nonzero;
                    if acc.bound.is_none() && !acc.nonneg_zero && !acc.nonzero {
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
                    FloatNonNeg {
                        bound: Some(bits as f32),
                        nonneg_zero: true,
                        unit_interval: bits == 1,
                        nonzero: false,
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
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                    nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                    unit_interval: false,
                    nonzero: pa.nonneg_zero && pb.nonneg_zero && (pa.nonzero || pb.nonzero),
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
                    FloatNonNeg {
                        bound: pa.bound,
                        nonneg_zero: true,
                        unit_interval: ka == 1.0,
                        nonzero: ka > 1.0 && (ka - 1.0) >= f32::MIN_POSITIVE,
                    }
                } else {
                    FloatNonNeg {
                        bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                        nonneg_zero: false,
                        unit_interval: false,
                        nonzero: false,
                    }
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                let pa = self.float_nonneg_info_cached(*a, depth, memo, visiting);
                let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                let same = a == b;
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea + eb)),
                    nonneg_zero: same || (pa.nonneg_zero && pb.nonneg_zero),
                    unit_interval: (pa.unit_interval && pb.unit_interval)
                        || (same && pa.bound.is_some_and(|e| e <= 0.0)),
                    nonzero: false,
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
                    FloatNonNeg {
                        bound: pa.bound.and_then(|ea| held(ea - ek)),
                        nonneg_zero: pa.nonneg_zero && kb > 0.0,
                        unit_interval: pa.unit_interval && kb >= 1.0,
                        nonzero: false,
                    }
                } else if self.is_nonzero_normal_f32_const(*a)
                    && let Some(ka) = self.float_k(*a)
                    && ka.abs() >= 1.0
                {
                    let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                    // For |ka| >= 1.0 and |b| <= 2^120: |ka / b| >= 2^-120 >> MIN_POSITIVE
                    // (even if b == 0 -> ±Inf, which is also nonzero).
                    FloatNonNeg {
                        bound: None,
                        nonneg_zero: ka > 0.0 && pb.nonneg_zero,
                        unit_interval: false,
                        nonzero: pb.bound.is_some_and(|eb| eb <= 120.0),
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Select(cond, a, b) => {
                if let Some(eps) = self.match_guarded_rsqrt_select(*cond, *a, *b) {
                    FloatNonNeg {
                        bound: Some((-eps.log2() * 0.5).ceil().max(0.0)),
                        nonneg_zero: true,
                        unit_interval: false,
                        nonzero: false,
                    }
                } else {
                    let pa = self.float_nonneg_info_cached(*a, depth, memo, visiting);
                    let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                    FloatNonNeg {
                        bound: pa.bound.zip(pb.bound).map(|(ea, eb)| ea.max(eb)),
                        nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                        unit_interval: pa.unit_interval && pb.unit_interval,
                        nonzero: pa.nonzero && pb.nonzero,
                    }
                }
            }
            Op::Phi(incoming) => {
                if incoming.is_empty() || incoming.len() > 8 {
                    FloatNonNeg::default()
                } else {
                    let mut acc = self.float_nonneg_info_cached(incoming[0].0, depth, memo, visiting);
                    for &(val, _) in &incoming[1..] {
                        let p = self.float_nonneg_info_cached(val, depth, memo, visiting);
                        acc.bound = acc.bound.zip(p.bound).map(|(ea, eb)| ea.max(eb));
                        acc.nonneg_zero &= p.nonneg_zero;
                        acc.unit_interval &= p.unit_interval;
                        acc.nonzero &= p.nonzero;
                        if acc.bound.is_none() && !acc.nonneg_zero && !acc.nonzero {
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
                        // Saturate: D3D12/DXIL clamps to [+0.0, 1.0], NaN -> +0.0, -0.0 -> +0.0.
                        ("dx.op.unary.f32", 7, [_]) => FloatNonNeg {
                            bound: Some(0.0),
                            nonneg_zero: true,
                            unit_interval: true,
                            nonzero: false,
                        },
                        // FAbs: clears bit 31 unconditionally.
                        ("dx.op.unary.f32", 6, [x]) => {
                            let px = self.float_nonneg_info_cached(*x, depth, memo, visiting);
                            FloatNonNeg {
                                bound: px.bound,
                                nonneg_zero: true,
                                unit_interval: px.unit_interval,
                                nonzero: px.nonzero,
                            }
                        }
                        // Exp (2^x): sign bit is always 0 for non-NaN; |x| <= 2^e <= 64 -> 2^x in [2^-64, 2^64].
                        ("dx.op.unary.f32", 21, [x]) => {
                            let px = self.float_nonneg_info_cached(*x, depth, memo, visiting);
                            let safe_e = px.bound.filter(|&e| e <= 6.0);
                            FloatNonNeg {
                                bound: safe_e.map(|e| 2f32.powf(e).ceil()),
                                nonneg_zero: true,
                                unit_interval: false,
                                nonzero: safe_e.is_some(),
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
                            if let Some((y, eps)) = fmax_eps {
                                let py = self.float_nonneg_info_cached(y, depth, memo, visiting);
                                FloatNonNeg {
                                    bound: Some((-eps.log2() * 0.5).ceil().max(0.0)),
                                    nonneg_zero: true,
                                    unit_interval: false,
                                    nonzero: py.bound.is_some(),
                                }
                            } else {
                                let px = self.float_nonneg_info_cached(*x, depth, memo, visiting);
                                FloatNonNeg {
                                    bound: None,
                                    nonneg_zero: px.nonneg_zero,
                                    unit_interval: false,
                                    nonzero: px.bound.is_some(),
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
                            }
                        }
                        // FMad(a, b, c) = a * b + c.
                        ("dx.op.tertiary.f32", 46, [a, b, c]) => {
                            let pa = self.float_nonneg_info_cached(*a, depth, memo, visiting);
                            let pb = self.float_nonneg_info_cached(*b, depth, memo, visiting);
                            let pc = self.float_nonneg_info_cached(*c, depth, memo, visiting);
                            let ab_nonneg = (a == b) || (pa.nonneg_zero && pb.nonneg_zero);
                            FloatNonNeg {
                                bound: pa
                                    .bound
                                    .zip(pb.bound)
                                    .zip(pc.bound)
                                    .and_then(|((ea, eb), ec)| held((ea + eb).max(ec) + 1.0)),
                                nonneg_zero: ab_nonneg && pc.nonneg_zero,
                                unit_interval: false,
                                nonzero: ab_nonneg && pc.nonneg_zero && pc.nonzero,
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

    /// Matches `v_mul_legacy_f32` zero-guard selects (`select(z, +0.0, fmul(a, b))`),
    /// returning `(a, b, guard_a, guard_b_opt)`:
    /// - `guard_b_opt == None`: single-factor guard `fcmp oeq a, +0.0`;
    /// - `guard_b_opt == Some(c_b)`: two-factor OR guard `c_a || c_b` where `c_a`
    ///   tests `a == +0.0` and `c_b` tests `b == +0.0`.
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
                || (pa.nonneg_zero && pb.nonneg_zero && pb.bound.is_some())
                || (self.is_int_to_fp_no_neg_zero(a) && self.is_pos_normal_f32_const(b))
        } else {
            (pa.nonzero && pb.nonzero)
                || (pa.nonneg_zero && pa.bound.is_some() && pb.nonneg_zero && pb.bound.is_some())
                || (self.is_pos_normal_f32_const(a)
                    && (pb.nonneg_zero || self.is_int_to_fp_no_neg_zero(b)))
                || (self.is_pos_normal_f32_const(b)
                    && (pa.nonneg_zero || self.is_int_to_fp_no_neg_zero(a)))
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

        for (i, a, b, ca, cb, f) in candidates {
            if a == b {
                repl[i as usize] = Some(f);
                continue;
            }
            let pa = self.float_nonneg_info_cached(a, DEPTH, &mut memo, &mut visiting);
            let pb = self.float_nonneg_info_cached(b, DEPTH, &mut memo, &mut visiting);
            match cb {
                None => {
                    // Single-factor guard `select(a == 0, +0.0, a * b)`
                    let exact = pa.nonzero
                        || (pa.nonneg_zero && pb.nonneg_zero && pb.bound.is_some())
                        || (self.is_int_to_fp_no_neg_zero(a) && self.is_pos_normal_f32_const(b));
                    if exact || (pb.bound.is_some() && self.sign_of_zero_unobserved(i, &uses)) {
                        repl[i as usize] = Some(f);
                    }
                }
                Some(c_b) => {
                    // Two-factor guard `select((a == 0) || (b == 0), +0.0, a * b)`
                    let exact = (pa.nonzero && pb.nonzero)
                        || (pa.nonneg_zero
                            && pa.bound.is_some()
                            && pb.nonneg_zero
                            && pb.bound.is_some())
                        || (self.is_pos_normal_f32_const(a)
                            && (pb.nonneg_zero || self.is_int_to_fp_no_neg_zero(b)))
                        || (self.is_pos_normal_f32_const(b)
                            && (pa.nonneg_zero || self.is_int_to_fp_no_neg_zero(a)));
                    if exact {
                        repl[i as usize] = Some(f);
                        continue;
                    }
                    let unobs =
                        (pa.bound.is_some() || pb.bound.is_some()) && self.sign_of_zero_unobserved(i, &uses);
                    if unobs && pa.bound.is_some() && pb.bound.is_some() {
                        repl[i as usize] = Some(f);
                        continue;
                    }
                    // Partial 2->1 guard reduction:
                    if pa.nonzero {
                        reduced.push((i, c_b));
                    } else if pb.nonzero {
                        reduced.push((i, ca));
                    } else if unobs && pb.bound.is_some() {
                        reduced.push((i, c_b));
                    } else if unobs && pa.bound.is_some() {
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

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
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
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
                    _ => None,
                };
                if basic.is_some() {
                    return basic;
                }
                // Bit-exact shift and bitmask identities (e.g. `(ptr | 48) >> 16 == ptr >> 16`,
                // collapsing page-table lookups for adjacent fields in the same 64 KiB page).
                match op {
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
                                // `(x << s) >> s` is bit-exact `x & (all >> s)`.
                                if let Some((_, s1)) = self.int_k(s1v)
                                    && s1 == u64::from(s)
                                {
                                    let mask = self.k(ty, bits, all >> s);
                                    self.insts[i as usize].op = Op::Bin(Bin::And, x, mask);
                                    *changed = true;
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
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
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
                let (cp, ca, cb) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((32, k))) => (p, a, k as u32),
                    (Some((32, k)), None) => {
                        let flipped = match p {
                            pred::EQ | pred::NE => p,
                            pred::IULT => pred::IUGT,
                            pred::IULE => pred::IUGE,
                            pred::IUGT => pred::IULT,
                            pred::IUGE => pred::IULE,
                            _ => return None,
                        };
                        (flipped, b, k as u32)
                    }
                    _ => return None,
                };
                if self.int_bits(self.type_of(ca)) == Some(32) {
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
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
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
                if self.int_bits(ty) == Some(1) {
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
                        (Some(1), None) => {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                            *changed = true;
                            return None;
                        }
                        (None, Some(0)) => {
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
                let keeps_half = |v| self.int_k(v).is_some_and(|(_, mask)| mask & 0xffff == 0xffff);
                let raw = if keeps_half(b) {
                    a
                } else if keeps_half(a) {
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
                                && self.max_u32(a, 8) <= y
                            {
                                return Some(a);
                            }
                            if let Some(x) = ka
                                && self.max_u32(b, 8) <= x
                            {
                                return Some(b);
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
                if name == "dx.op.binary.f32" && args.len() == 3 {
                    let (opv, a, b) = (args[0], args[1], args[2]);
                    let opcode = self.int_k(opv)?.1 as u32;
                    if matches!(opcode, 35 | 36)
                        && a == b
                        && self.float_nonneg_info(a, 8).bound.is_some()
                    {
                        return Some(a);
                    }
                    return None;
                }
                if name == "dx.op.unaryBits.i32" && args.len() == 2 && self.int_bits(ty) == Some(32)
                {
                    let (opv, a) = (args[0], args[1]);
                    let opcode = self.int_k(opv)?.1 as u32;
                    let x = self.int_k(a)?.1 as u32;
                    return match opcode {
                        31 => Some(self.i32(x.count_ones())),
                        32 => Some(self.i32(if x == 0 { u32::MAX } else { x.trailing_zeros() })),
                        _ => None,
                    };
                }
                None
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
        match self.consts.get(c as usize)?.1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = bits as u32;
                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                    return None;
                }
                Some(self.f32(b32))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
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
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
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
            Op::Call(f, _) => effects[*f as usize],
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
                    let uniform = is_false(self, args[3]);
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

    /// [`LICM`]: hoists pure, non-trapping loop-invariant instructions out of
    /// natural loops (innermost first) to their dominating preheader.
    fn licm(&mut self, licm_cheap: &mut HashMap<usize, usize>) -> bool {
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
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All)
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

            const MAX_CHEAP_HOIST: usize = 32;
            let hoisted_cheap = licm_cheap.entry(header).or_insert(0);
            loop {
                let mut round_changed = false;
                for &b in &loop_blocks {
                    let mut guaranteed = guaranteed_blocks[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if let Op::Call(f, _) = self.insts[i as usize].op
                            && effects[f as usize] == Effect::Writes
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All
                        {
                            guaranteed = false;
                        }
                        let dom_target = preheader.unwrap_or(entry_pred);
                        let is_expensive =
                            matches!(self.insts[i as usize].op, Op::Call(..) | Op::Load(..));
                        let under_budget = is_expensive || *hoisted_cheap < MAX_CHEAP_HOIST;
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
                            if !is_expensive {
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

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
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
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let fixed = (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let deep_const_loads = passes & OPT_IN != 0;
        let escaped = if passes & BARRIERS != 0 {
            self.escaped_globals(&tree.order)
        } else {
            Vec::new()
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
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
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark, either_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    for pair in facts.either_undo.drain(either_mark..) {
                        facts.either.remove(&pair);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            let either_mark = facts.either_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(&repl, c, b == t, &mut facts, 8);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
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
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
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
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if !facts.either.is_empty()
                    && let Some(v) = self.with_either(&facts, i, yes)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i, deep_const_loads);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed
                        .as_ref()
                        .is_some_and(|(every, ff)| self.fixed_read(i, *every, ff)),
                    _ => false,
                };
                if unchanging {
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first) => {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i)
                {
                    repl[i as usize] = Some(first);
                    changed = true;
                    continue;
                }
                if class == Effect::Writes {
                    read.clear();
                }
                if passes & BARRIERS != 0 {
                    match &self.insts[i as usize].op {
                        Op::Load(p) => {
                            let (root, _) = self.trace_ptr(*p, &escaped);
                            barriers.on_load(root);
                        }
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => {
                            barriers.reset();
                        }
                        Op::Call(f, args) => match class {
                            Effect::Reads | Effect::Lanes => barriers.reset(),
                            Effect::Pure => {
                                if self.funcs[*f as usize].attr != Some(Attr::ReadNone) {
                                    barriers.reset();
                                }
                            }
                            Effect::Writes => match write_kind(&self.funcs[*f as usize]) {
                                WriteKind::Barrier => {
                                    let mode = if args.len() == 2
                                        && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                    {
                                        self.int_k(args[1]).map(|(_, m)| m)
                                    } else {
                                        None
                                    };
                                    if self.is_void(self.insts[i as usize].ty) {
                                        if let (Some(prev), Some(m)) = (barriers.adj, mode)
                                            && (prev & m) == m
                                        {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(m) = mode {
                                            let next_pos = kept.len();
                                            barriers.rar = match barriers.rar {
                                                RarState::AfterAnchor {
                                                    anchor_mode,
                                                    saw_lds_load: true,
                                                } if (m & 9) != 0 && (anchor_mode & m) == m => {
                                                    RarState::AfterMid {
                                                        anchor_mode,
                                                        mid_mode: m,
                                                        mid_pos: next_pos,
                                                        saw_lds_load: false,
                                                    }
                                                }
                                                RarState::AfterMid {
                                                    anchor_mode,
                                                    mid_mode,
                                                    mid_pos,
                                                    saw_lds_load: true,
                                                } => {
                                                    if (m & 9) == 9
                                                        && (m & mid_mode) == mid_mode
                                                    {
                                                        kept[mid_pos] = u32::MAX;
                                                        dropped_kept = true;
                                                        changed = true;
                                                        if (anchor_mode & m) == m {
                                                            RarState::AfterMid {
                                                                anchor_mode,
                                                                mid_mode: m,
                                                                mid_pos: next_pos,
                                                                saw_lds_load: false,
                                                            }
                                                        } else {
                                                            RarState::AfterAnchor {
                                                                anchor_mode: m,
                                                                saw_lds_load: false,
                                                            }
                                                        }
                                                    } else if (mid_mode & 9) == 9
                                                        && (m & 9) != 0
                                                        && (mid_mode & m) == m
                                                    {
                                                        RarState::AfterMid {
                                                            anchor_mode: mid_mode,
                                                            mid_mode: m,
                                                            mid_pos: next_pos,
                                                            saw_lds_load: false,
                                                        }
                                                    } else if (m & 9) == 9 {
                                                        RarState::AfterAnchor {
                                                            anchor_mode: m,
                                                            saw_lds_load: false,
                                                        }
                                                    } else {
                                                        RarState::None
                                                    }
                                                }
                                                _ if (m & 9) == 9 => RarState::AfterAnchor {
                                                    anchor_mode: m,
                                                    saw_lds_load: false,
                                                },
                                                _ => RarState::None,
                                            };
                                            barriers.adj = Some(m);
                                        } else {
                                            barriers.reset();
                                        }
                                    } else {
                                        barriers.reset();
                                    }
                                }
                                WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                WriteKind::ResourceMemory => {
                                    let name = self.funcs[*f as usize].name.as_str();
                                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                                    if name.starts_with("atomic") {
                                        barriers.reset();
                                    } else {
                                        barriers.on_non_lds_sink_store();
                                    }
                                }
                                WriteKind::All => barriers.reset(),
                            },
                        },
                        _ => {}
                    }
                }
                kept.push(i);
            }
            if passes & BARRIERS != 0 && matches!(self.blocks[b].term, Some(Term::Ret)) {
                match barriers.rar {
                    RarState::AfterMid {
                        mid_mode,
                        mid_pos,
                        saw_lds_load: true,
                        ..
                    } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                        kept[mid_pos] = u32::MAX;
                        dropped_kept = true;
                        changed = true;
                    }
                    RarState::TailBeforeRet { mid_pos } => {
                        kept[mid_pos] = u32::MAX;
                        dropped_kept = true;
                        changed = true;
                    }
                    _ => {}
                }
            }
            if dropped_kept {
                kept.retain(|&id| id != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark, either_mark));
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

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, and coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`).
    fn simplify_cfg(&mut self) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = self.reached();
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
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
                        .map(|&(v, _)| resolve(&repl, v));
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
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first
                            && self.blocks[b].phis.contains(&id)
                        {
                            ok = false;
                            break;
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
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

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)`)
            // into phi-free targets `t` (`e != 0`, `t != e`).
            for e in 1..n {
                if !reached[e] {
                    continue;
                }
                if !self.blocks[e].phis.is_empty() || !self.blocks[e].body.is_empty() {
                    continue;
                }
                let Some(Term::Br(t)) = self.blocks[e].term else {
                    continue;
                };
                if t == e || !self.blocks[t].phis.is_empty() {
                    continue;
                }
                for p in 0..n {
                    if !reached[p] || p == e {
                        continue;
                    }
                    match self.blocks[p].term {
                        Some(Term::Br(dst)) if dst == e => {
                            self.blocks[p].term = Some(Term::Br(t));
                            pred_count[e] -= 1;
                            pred_count[t] += 1;
                        }
                        Some(Term::CondBr(c, mut a, mut b)) if a == e || b == e => {
                            if a == e {
                                a = t;
                                pred_count[e] -= 1;
                                pred_count[t] += 1;
                            }
                            if b == e {
                                b = t;
                                pred_count[e] -= 1;
                                pred_count[t] += 1;
                            }
                            self.blocks[p].term = Some(Term::CondBr(c, a, b));
                        }
                        _ => {}
                    }
                }
                debug_assert_eq!(pred_count[e], 0);
                reached[e] = false;
                self.blocks[e].term = None;
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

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

    /// Removes dead instructions and phis from reachable blocks and empties
    /// unreachable blocks (leaving function/table cleanup to [`Self::drop_dead`]).
    fn drop_dead_insts(&mut self) {
        let effects = self.effects();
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
                if self.has_effect(&effects, i) {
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
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        self.drop_dead_insts();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        let narrow = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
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
                u.native16 |= narrow(inst.ty);
                for_each_operand(&inst.op, |v| {
                    u.int64 |= wide(self.type_of(v));
                    u.native16 |= narrow(self.type_of(v));
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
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
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn half_conversion_only_needs_the_low_bits_of_its_input() {
        let mut m = Module::default();
        let word = m.int(32);
        let float = m.float();
        let signature = m.func_ty(float, vec![word, word]);
        let convert = m.function("dx.op.legacyF16ToF32", signature, Some(Attr::ReadNone), false);
        let block = m.new_block();
        let input = m.undef(word);
        let opcode = m.i32(131);
        for (bits, reversed, redundant) in [(0xffff, false, true), (0x8000ffff, true, true), (0xfffe, false, false)] {
            let mask = m.i32(bits);
            let (a, b) = if reversed { (mask, input) } else { (input, mask) };
            let masked = m.bin(block, Bin::And, a, b);
            let V::Inst(call) = m.call(block, convert, vec![opcode, masked]) else { unreachable!() };
            let mut changed = false;
            m.simplify(call, &mut changed);
            let Op::Call(_, args) = &m.insts[call as usize].op else { unreachable!() };
            assert_eq!(changed, redundant);
            assert_eq!(args[1], if redundant { input } else { masked });
            let V::Inst(i) = masked else { unreachable!() };
            assert!(matches!(m.insts[i as usize].op, Op::Bin(Bin::And, x, y) if (x, y) == (a, b)));
        }
    }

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

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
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

    fn written(m: &Module) -> usize {
        m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum()
    }

    fn home(m: &Module, v: V) -> Option<usize> {
        let V::Inst(i) = v else { return None };
        (0..m.blocks.len()).find(|&b| m.blocks[b].body.contains(&i))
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

    fn inst_id(v: V) -> u32 {
        match v {
            V::Inst(i) => i,
            _ => panic!("expected V::Inst, got {v:?}"),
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

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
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
            let (op80, m9, m1, z) = (k.m.i32(80), k.m.i32(9), k.m.i32(1), k.m.i32(0));
            k.m.call(k.b, barrier, vec![op80, m1]);
            k.m.call(k.b, barrier, vec![op80, m9]);
            k.m.call(k.b, barrier, vec![op80, m9]);
            k.m.call(k.b, k.writes, vec![z, z]);
            k.m.call(k.b, barrier, vec![op80, m9]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(BARRIERS);
            let modes: Vec<u32> = k.m.blocks[k.b]
                .body
                .iter()
                .filter_map(|&idx| k.m.barrier_mode(idx))
                .collect();
            assert_eq!(modes, vec![9, 9]);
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

            m.optimise(FOLD | REUSE | DEAD);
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
        assert_eq!(load_count, 2, "cross-block duplicate LDS load after store must reuse");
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
}
