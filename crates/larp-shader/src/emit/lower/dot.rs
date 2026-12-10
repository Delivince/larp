//! The console's integer dot products of four signed bytes,
//! `v_dot4_i32_i8` (VOP3P) and `v_dot4c_i32_i8` (VOP2), as byte extracts and
//! float multiply-adds: the host has no such instruction either.
//!
//! The four products and their sum are exact in `f32` (a byte product is at
//! most 2^14 and the sum of four at most 2^16), and the card runs the float
//! form at full rate where 32-bit integer multiplies run at a quarter (the
//! integer form took 1.7x as long in a benchmark on an RX 5600 XT, the fork
//! `rdna1`). The AMD driver's own `dot4add_i8packed` lowering is no way out:
//! it gives wrong sums for constant weights (their bytes lose the sign;
//! gfx1010).

use super::super::bitcode::{Bin, Cast, V};
use super::{Lower, Why};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg};


impl<'a> Lower<'a> {
    /// The four signed byte products of src0 and src1 added to src2 (VOP3P)
    /// or to the destination (the VOP2 `c` form), wrapping at 32 bits.
    pub(super) fn dot4_i8(&mut self, inst: &Inst) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.clamp || v.neg != 0 || v.neg_hi != 0 {
            return Err("modifiers on an integer dot product");
        }
        let c = self.cur;
        let (a, b, acc) = if inst.name() == "v_dot4_i32_i8" {
            // op_sel / op_sel_hi pick each 16-bit half of a source, as for
            // the other packed instructions.
            let mut ab = [None; 2];
            for (k, x) in ab.iter_mut().enumerate() {
                let lo = self.packed_src(inst, k, false, false)?;
                let hi = self.packed_src(inst, k, true, false)?;
                let k16 = self.s.m.i32(16);
                let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                *x = Some(self.s.m.bin(c, Bin::Or, lo, hi));
            }
            let [Some(a), Some(b)] = ab else {
                unreachable!()
            };
            (a, b, self.src(inst, 2)?)
        } else {
            let Some(Operand::Vector { reg, .. }) = v.dst else {
                return Err("an accumulator");
            };
            let acc = inst.read(Reg::V(reg)).ok_or("an accumulator")?;
            let acc = self.i32_of(acc)?;
            (self.src(inst, 0)?, self.src(inst, 1)?, acc)
        };
        // The four products and their sum in floats: a byte product is at most
        // 2^14 and the sum of four at most 2^16 (both exact in a float).
        let k24 = self.s.m.i32(24);
        let f32t = self.s.t.f32;
        let mut sum: Option<V> = None;
        for i in 0..4u32 {
            let byte = |l: &mut Self, x: V| {
                let up = l.s.m.i32(24 - 8 * i);
                let t = l.s.m.bin(c, Bin::Shl, x, up);
                let s = l.s.m.bin(c, Bin::AShr, t, k24);
                l.s.m.cast(c, Cast::SiToFp, s, f32t)
            };
            let (x, y) = (byte(self, a), byte(self, b));
            sum = Some(match sum {
                None => self.s.m.bin(c, Bin::Mul, x, y),
                Some(s) => self.fmad(x, y, s),
            });
        }
        let sum = self
            .s
            .m
            .cast(c, Cast::FpToSi, sum.expect("four products"), self.s.t.i32);
        Ok(self.s.m.bin(c, Bin::Add, acc, sum))
    }
}
