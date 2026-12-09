//! The synthetic instructions of [`super::super::sites`](crate::emit::sites) as inline DXIL ray queries
//! (`AllocateRayQuery`, `TraceRayInline`, `Proceed`, `CommittedStatus`), and the counting
//! of the sites with a candidate body (diagnostics builds).
//!
//! The query of a site without a candidate body, under the instruction's lane guard:
//!
//! ```text
//! ray valid (no NaN among t min, t max, origin, direction; t min <= t max):
//!     q = AllocateRayQuery(flags); TraceRayInline(q, structure, flags, mask, ray)
//!     while Proceed(q) {}      (triangles only, all opaque: no candidate to look at)
//!     hit = CommittedStatus(q) == triangle
//!     t = CommittedRayT(q)    (when an output gives it)
//! else: a miss
//! ```
//!
//! A site with a candidate body is a loop the program's own control flow makes
//! ([`sites`]' substitution); each synthetic instruction of it does one step, under its
//! lane guard:
//!
//! ```text
//! E (Trace):          q = AllocateRayQuery(flags); traced = guard and ray valid;
//!                     where traced: TraceRayInline(q, ...)
//! P (Proceed):        flag = traced and Proceed(q)        (in every lane)
//! P' (Candidate):     candidate registers and fields from q's candidate getters -> C
//! J (Commit):         where the decision register holds a commit value:
//!                     CommitNonOpaqueTriangleHit(q)        -> P
//! X' (Committed):     outputs and committed fields from q's committed getters, the
//!                     outputs' values at E where it missed -> X
//! ```

use super::super::sites::{self, Kind, Meaning, RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT, SITE_SAMPLES, SPARES, Synthetic, Tmin, USER_RTAS};
use super::{Attr, Bin, Cast, Inst, Lower, Reg, Shader, Term, V, Why, pred};
use crate::native::RootType;

/// Emergency TDR guard on `rayQuery_Proceed` iterations per `body: None` query.
///
/// All `body: None` sites in [`sites`] carry `FORCE_OPAQUE` and `emit_ray_query` adds
/// [`RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`], so hardware DXR traversal resolves opaque
/// triangles inside a single `rayQuery_Proceed` call (`<= 1` step on normal scenes).
/// `65_536` (16x above the original `4_096` guard) gives generous headroom past the
/// title's `0xfffe` / `65_535`-step software traversal ceiling (`sites/table.rs`
/// `LaserLightShadowRaytracing`) while breaking pathological driver/BLAS hang loops
/// before Windows TDR (`2s`). Reaching the limit emits `rayQuery_Abort` and still
/// reads `CommittedStatus` / `CommittedRayT` in `done` rather than forcing a miss:
/// under the DXIL RayQuery contract, `rayQuery_Abort` halts traversal while
/// preserving any triangle hit already committed (`COMMITTED_TRIANGLE_HIT` = `1`),
/// whereas an uncommitted query keeps `COMMITTED_NOTHING` (`0`, clean miss).
const RAY_PROCEED_LIMIT: u32 = 65_536;

/// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`): all BLASes built by
/// `larp-gpu::rt` contain triangle geometry only (no procedural AABBs), so
/// setting this static flag lets the GPU driver/RT cores take the hardware
/// triangle-only traversal fast path.
const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

/// What [`Lower::ray_query`] gives.
struct Traced {
    /// Whether it hit (false in lanes it does not run).
    hit: V,
    /// The committed t (0 where it did not hit), when the site gives it.
    t: Option<V>,
}

/// A site's structure and ray ([`Lower::site_ray`]).
struct Ray {
    handle: V,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    tmin: V,
    /// As dwords: origin, direction, t min, t max.
    ray: [V; 8],
}

/// The query of a site with a candidate body, from its trace at E to its committed hit at
/// X' ([`Kind::Trace`]).
pub(super) struct OpenQuery {
    rq: V,
    /// Whether the lane traced (in E's guard, with a valid ray).
    traced: V,
    /// The ray as traced, as dwords: origin, direction, t min, t max.
    ray: [V; 8],
}

thread_local! {
    #[cfg(test)]
    pub(in crate::emit) static SYNTHETIC_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl<'a> Lower<'a> {
    /// A synthetic instruction of [`sites`].
    pub(super) fn synthetic(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic) -> Result<(), Why> {
        #[cfg(test)]
        SYNTHETIC_HITS.set(SYNTHETIC_HITS.get() + 1);
        let site = sites::site(s.site).ok_or("a ray-query site not in the table")?;
        match s.kind {
            Kind::Init => {
                let zero = self.s.m.i32(0);
                for k in 0..SPARES {
                    self.write_placed(inst, Reg::V(s.spare + k), zero, None);
                }
                Ok(())
            }
            Kind::Query => {
                let guard = self.guard(b, i)?;
                let q = self.ray_query(inst, s, site, guard)?;
                for &(reg, meaning) in site.outputs {
                    let v = self.output(inst, reg, meaning, q.hit, q.t)?;
                    self.write_placed(inst, Reg::V(reg), v, guard);
                }
                Ok(())
            }
            Kind::Trace => self.ray_trace(inst, b, i, s, site),
            Kind::Proceed => self.ray_proceed(inst, s),
            Kind::Candidate => self.ray_candidate(inst, b, i, s, site),
            Kind::Commit => self.ray_commit(inst, b, i, s, site),
            Kind::Committed => self.ray_committed(inst, b, i, s, site),
        }
    }

    /// The value of output `reg` with this meaning after the query: `hit` and the committed
    /// t (when the site gives it), the register's value at E read from `inst`.
    fn output(&mut self, inst: &Inst, reg: u8, meaning: Meaning, hit: V, t: Option<V>) -> Result<V, Why> {
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        Ok(match meaning {
            Meaning::Hit => self.s.m.select(self.cur, hit, one, zero),
            Meaning::Zero => zero,
            Meaning::CommittedTOrEntry => {
                let entry = inst.read(Reg::V(reg)).ok_or("an unread committed-t output")?;
                let entry = self.i32_of(entry)?;
                let t = t.ok_or("a committed-t output without the query's t")?;
                let t = self.as_int(t);
                self.s.m.select(self.cur, hit, t, entry)
            }
            _ => return Err("an output a query without a candidate body cannot give"),
        })
    }

    /// The query of site `s` in the lanes `guard` lets through ([`Traced`]). Ends in a block
    /// of its own (`self.cur`).
    fn ray_query(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site, guard: Option<V>) -> Result<Traced, Why> {
        let Ray { handle, tmax, origin, direction, tmin, ray: _ } = self.site_ray(inst, s, site)?;
        let fls = self.s.m.bool(false);
        let no_t = self.s.m.f32(0);
        let gate = self.begin_guarded(guard);
        let (hit, t, join) = emit_ray_query(
            &mut self.s,
            self.cur,
            handle,
            site.flags,
            site.mask,
            tmin,
            tmax,
            origin,
            direction,
            site.needs_t(),
        );
        self.cur = join;
        let mut values = vec![(hit, fls)];
        if let Some(t) = t {
            values.push((t, no_t));
        }
        let out = self.end_guarded(gate, &values);
        Ok(Traced { hit: out[0], t: t.map(|_| out[1]) })
    }

    /// The structure site `s` traces against and its ray, as `inst` (at E) reads them.
    fn site_ray(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site) -> Result<Ray, Why> {
        let k = sites::view_slot(s.site).ok_or("a ray-query site not in the table")?;
        if k >= u32::from(RTAS_VIEWS) {
            return Err("more structure views in a program than structure slots");
        }
        // The structure the site's view names: the host's, bound at `t<SLOT_RTAS + k>`; the
        // user-data dword tells the host which view that is.
        let (slot, dword) = self.rtas_view(site.view)?;
        self.host_word(RootType::Other(USER_RTAS + k), slot, dword);
        let handle = self.s.rtas_handle(SLOT_RTAS + k as u8);
        let mut bits = Vec::with_capacity(8);
        for &r in &site.ray {
            let v = inst.read(Reg::V(r)).ok_or("an unread ray register")?;
            bits.push(self.i32_of(v)?);
        }
        let tmin_bits = match site.tmin {
            Tmin::Const(f) => self.s.m.i32(f.to_bits()),
            Tmin::Reg { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread t min register")?;
                self.i32_of(v)?
            }
        };
        bits.push(tmin_bits);
        let x: Vec<V> = bits.iter().map(|&b| self.as_float(b)).collect();
        Ok(Ray {
            handle,
            tmax: x[0],
            origin: [x[1], x[2], x[3]],
            direction: [x[4], x[5], x[6]],
            tmin: x[7],
            // (as samples keep it: origin, direction, t min, t max)
            ray: [bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7], bits[0]],
        })
    }

    /// Whether the ray is valid: `tmin`, `origin`, and `direction` are finite,
    /// `tmax` is non-NaN and not `-Inf`, and `max(tmin, 0.0) <= tmax` (allowing
    /// `TMax = +Inf` and `TMin == TMax` per DXR), returning `(valid, clamped_tmin)`.
    fn ray_valid(&mut self, tmin: V, tmax: V, origin: [V; 3], direction: [V; 3]) -> (V, V) {
        emit_ray_valid(&mut self.s, self.cur, tmin, tmax, origin, direction)
    }

    /// The root parameter slot and table dword of the structure view the scalar load at
    /// `offset` reads (as `Self::view_address` takes it).
    fn rtas_view(&mut self, offset: usize) -> Result<(u8, u32), Why> {
        let at = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| block.insts.iter().position(|i| i.machine.offset == offset).map(|i| (b, i)))
            .ok_or("a ray-query site's structure view load is gone")?;
        let a = self.scalar.get(&at).copied().ok_or("an untracked structure view load")?;
        let rp = *self.x.native.layout.get(a.param).ok_or("a structure view not in a table")?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return Err("a structure view not at a fixed place of a table");
        }
        Ok((rp.slot, a.offset / 4))
    }

    /// A site with a candidate body, at E: allocates its query and traces the ray in the
    /// lanes of the guard whose ray is valid; diagnostics builds count them.
    fn ray_trace(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray { handle, tmax, origin, direction, tmin, ray } = self.site_ray(inst, s, site)?;
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let flags = self.s.m.i32(site.flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
        let rq = self.s.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
        let (valid, tmin) = self.ray_valid(tmin, tmax, origin, direction);
        let traced = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, valid),
            None => valid,
        };
        let (trace, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, trace, join));
        let mask = self.s.m.i32(site.mask);
        let mut args = vec![rq, handle, flags, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        if sites::counted() {
            self.body_count(trace, s, 0);
        }
        self.s.m.terminate(trace, Term::Br(join));
        self.cur = join;
        self.ray_queries.insert(s.site, OpenQuery { rq, traced, ray });
        Ok(())
    }

    /// The query of a site with a candidate body (its [`Kind::Trace`] came first: E
    /// dominates the loop).
    fn open_query(&self, s: Synthetic) -> Result<(V, V, [V; 8]), Why> {
        let q = self.ray_queries.get(&s.site).ok_or("a ray query used before its trace")?;
        Ok((q.rq, q.traced, q.ray))
    }

    /// At the loop head: the proceed flag, 1 where the query has a candidate (in the lanes
    /// that traced), else 0, in every lane; diagnostics builds count the candidates.
    fn ray_proceed(&mut self, inst: &Inst, s: Synthetic) -> Result<(), Why> {
        let (rq, traced, _) = self.open_query(s)?;
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let c = self.cur;
        let (step, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, step, join));
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        let fls = self.s.m.bool(false);
        let mut into = vec![(fls, c), (more, step)];
        if sites::counted() {
            let count = self.s.m.new_block();
            self.s.m.terminate(step, Term::CondBr(more, count, join));
            self.body_count(count, s, 1);
            self.s.m.terminate(count, Term::Br(join));
            into.push((more, count));
        } else {
            self.s.m.terminate(step, Term::Br(join));
        }
        self.cur = join;
        let phi = self.s.m.phi(join, i1);
        self.s.m.set_phi(phi, into);
        let flag = self.s.m.cast(join, Cast::ZExt, phi, i32t);
        self.write_placed(inst, s.proceed(), flag, None);
        Ok(())
    }

    /// The field registers' values from the query's getters (`committed`: the committed
    /// hit's, else the candidate's), in [`sites::Field::slot`] order, in block `c`.
    fn query_fields(&mut self, c: usize, rq: V, committed: bool) -> Vec<V> {
        let i32t = self.s.t.i32;
        // (Candidate / Committed InstanceID, InstanceContributionToHitGroupIndex,
        // InstanceIndex, GeometryIndex, PrimitiveIndex)
        let ops: [(u32, u32); 5] = [(202, 208), (214, 215), (201, 207), (203, 209), (204, 210)];
        let mut out = Vec::with_capacity(ops.len());
        for (slot, &(candidate, commit)) in ops.iter().enumerate() {
            let op = if committed { commit } else { candidate };
            let mut v = self.s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, op, &[rq]);
            if slot == 3 {
                // (the geometry's word holds its index from bit 8)
                let eight = self.s.m.i32(8);
                v = self.s.m.bin(c, Bin::Shl, v, eight);
            }
            out.push(v);
        }
        out
    }

    /// The triangle's barycentrics (`committed`: the committed hit's), in block `c`.
    fn query_barycentrics(&mut self, c: usize, rq: V, committed: bool) -> [V; 2] {
        let f32t = self.s.t.f32;
        let op = if committed { 194 } else { 193 };
        let (i, j) = (self.s.m.i8(0), self.s.m.i8(1));
        let bi = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, i]);
        let bj = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, j]);
        [bi, bj]
    }

    /// The hit kind of a triangle hit: 0xFE front face, 0xFF back face.
    fn hit_kind(&mut self, c: usize, front: V) -> V {
        let (f, k) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
        self.s.m.select(c, front, f, k)
    }

    /// At P', under the guard: the candidate registers and the candidate's field registers.
    fn ray_candidate(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let (i1, f32t) = (self.s.t.i1, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let t = self.s.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]);
        let front = self.s.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[rq]);
        let bary = body
            .candidates
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
            .then(|| self.query_barycentrics(c, rq, false));
        let mut regs = Vec::new();
        let mut values = Vec::new();
        for &(reg, meaning) in body.candidates {
            let v = match meaning {
                Meaning::T => self.as_int(t),
                Meaning::HitKind => self.hit_kind(c, front),
                Meaning::Hit | Meaning::Instance => self.s.m.i32(1),
                Meaning::BaryI | Meaning::BaryJ => {
                    let [bi, bj] = bary.ok_or("barycentrics not read")?;
                    self.as_int(if meaning == Meaning::BaryI { bi } else { bj })
                }
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => return Err("a candidate register the query cannot give"),
            };
            regs.push(Reg::V(reg));
            values.push((v, zero));
        }
        for (reg, v) in s.candidate_fields().into_iter().zip(self.query_fields(c, rq, false)) {
            regs.push(reg);
            values.push((v, zero));
        }
        let out = self.end_guarded(gate, &values);
        for (reg, v) in regs.into_iter().zip(out) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
    /// value, under J's guard; diagnostics builds count the commits.
    fn ray_commit(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a commit at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let guard = self.guard(b, i)?;
        let d = inst.read(Reg::V(body.decision)).ok_or("an unread decision register")?;
        let d = self.i32_of(d)?;
        let c = self.cur;
        let (p, value) = match body.commit {
            sites::Commit::Eq(k) => (pred::EQ, k),
            sites::Commit::Ne(k) => (pred::NE, k),
        };
        let want = self.s.m.i32(value);
        let yes = self.s.m.cmp(c, p, d, want);
        let yes = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, yes),
            None => yes,
        };
        let (commit, join) = emit_ray_commit(&mut self.s, c, rq, yes, site.flags);
        if sites::counted() {
            self.body_count(commit, s, 2);
        }
        self.cur = join;
        Ok(())
    }

    /// At X', under the guard: the outputs and the committed field registers from the
    /// committed hit, in lanes that traced; a miss elsewhere. Diagnostics builds count the
    /// hits and keep samples of them.
    fn ray_committed(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let (rq, traced, ray) = self.open_query(s)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, traced),
            None => traced,
        };
        let gate = self.begin_guarded(Some(run));
        let d = self.cur;
        let status = self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(d, pred::EQ, status, one);
        let t = self.s.op(d, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
        let front = self.s.op(d, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
        let needs_bary = site.outputs.iter().any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let bary = needs_bary.then(|| self.query_barycentrics(d, rq, true));
        let fields = self.query_fields(d, rq, true);
        // (for the samples: the geometry index itself)
        let geometry = self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 209, &[rq]);
        let (fls, zero, no_t) = (self.s.m.bool(false), self.s.m.i32(0), self.s.m.f32(0));
        let mut values = vec![(hit, fls), (t, no_t), (front, fls), (geometry, zero)];
        values.extend(bary.iter().flatten().map(|&v| (v, no_t)));
        values.extend(fields.iter().map(|&v| (v, zero)));
        let out = self.end_guarded(gate, &values);
        let j = self.cur;
        let (hit, t, front, geometry) = (out[0], self.as_int(out[1]), out[2], out[3]);
        let bary: Vec<V> = out[4..4 + 2 * usize::from(needs_bary)].iter().map(|&v| self.as_int(v)).collect();
        let fields: Vec<V> = out[4 + 2 * usize::from(needs_bary)..].iter().map(|&v| self.s.m.select(j, hit, v, zero)).collect();
        let kind = self.hit_kind(j, front);
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => self.s.m.select(j, hit, one, zero),
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, t, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, kind, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T => return Err("an output the committed hit cannot give"),
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        regs.extend(s.committed_fields());
        vals.extend(fields.iter().copied());
        if sites::counted() {
            let (count, after) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(j, Term::CondBr(hit, count, after));
            self.body_count(count, s, 3);
            self.s.m.terminate(count, Term::Br(after));
            self.cur = after;
            if s.site < SAMPLE_SITES {
                let front = self.s.m.cast(after, Cast::ZExt, front, i32t);
                let [index, id, primitive] = [fields[2], fields[0], fields[4]];
                let geometry = self.s.m.select(after, hit, geometry, zero);
                let none = self.s.m.i32(0);
                let record: Vec<V> =
                    ray.iter().copied().chain([t, index, id, geometry, primitive, front, none, none]).collect();
                self.body_sample(s, hit, &record);
            }
        }
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// Adds 1 to cell `cell` of site `s`'s counts, in block `block`.
    fn body_count(&mut self, block: usize, s: Synthetic, cell: u32) {
        let i32t = self.s.t.i32;
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let byte = self.s.m.i32((s.site * 4 + cell) * 4);
        let iu = self.s.m.undef(i32t);
        self.s.op(block, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, byte, iu, iu, one]);
    }

    /// A site with a candidate body, at X': where it hit, the lane's sample ([`SAMPLES_AT`])
    /// if it is among the first: `record` (the ray, the committed hit's t, instance index,
    /// instance ID, geometry, primitive and front face, two dwords 0).
    fn body_sample(&mut self, s: Synthetic, hit: V, record: &[V]) {
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let area = SAMPLES_AT + s.site * SITE_SAMPLES;
        let (take, store, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(hit, take, join));
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (iu, zero, one, four) = (self.s.m.undef(i32t), self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(4));
        let counter = self.s.m.i32(area * 4);
        let n = self.s.op(take, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, counter, iu, iu, one]);
        let limit = self.s.m.i32(SAMPLES_KEPT);
        let room = self.s.m.cmp(take, pred::IULT, n, limit);
        self.s.m.terminate(take, Term::CondBr(room, store, join));
        let stride = self.s.m.i32(SAMPLE_DWORDS);
        let first = self.s.m.i32(area + 1);
        let at = self.s.m.bin(store, Bin::Mul, n, stride);
        let at = self.s.m.bin(store, Bin::Add, first, at);
        let at = self.s.m.bin(store, Bin::Mul, at, four);
        let (mask, align) = (self.s.m.i8(0xF), self.s.m.i32(4));
        for (q, quad) in record.chunks(4).enumerate() {
            let off = self.s.m.i32(16 * q as u32);
            let byte = self.s.m.bin(store, Bin::Add, at, off);
            let mut args = vec![h, byte, iu];
            args.extend(quad);
            args.extend([mask, align]);
            self.s.op(store, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        }
        self.s.m.terminate(store, Term::Br(join));
        self.cur = join;
    }
}

/// Emits an inline opaque-only ray query in `block`, returning `(hit, t, join)`.
#[allow(clippy::too_many_arguments)]
fn emit_ray_query(
    s: &mut Shader,
    block: usize,
    handle: V,
    flags: u32,
    mask: u32,
    tmin: V,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    needs_t: bool,
) -> (V, Option<V>, usize) {
    let (i1, i32t, f32t, void) = (s.t.i1, s.t.i32, s.t.f32, s.t.void);
    let fls = s.m.bool(false);
    let no_t = s.m.f32(0);
    let (valid, tmin) = emit_ray_valid(s, block, tmin, tmax, origin, direction);
    let (trace, walk, check, abort, done, join) = (
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
    );
    s.m.terminate(block, Term::CondBr(valid, trace, join));
    let flags = s.m.i32(flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
    let rq = s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
    let mask = s.m.i32(mask);
    let mut args = vec![rq, handle, flags, mask];
    args.extend(origin);
    args.push(tmin);
    args.extend(direction);
    args.push(tmax);
    s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
    s.m.terminate(trace, Term::Br(walk));
    // Every candidate is an opaque triangle: nothing to decide between the steps.
    let iter = s.m.phi(walk, i32t);
    let zero = s.m.i32(0);
    let one = s.m.i32(1);
    let limit = s.m.i32(RAY_PROCEED_LIMIT);
    let next = s.m.bin(walk, Bin::Add, iter, one);
    let more = s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
    s.m.terminate(walk, Term::CondBr(more, check, done));
    let below = s.m.cmp(check, pred::IULT, next, limit);
    s.m.terminate(check, Term::CondBr(below, walk, abort));
    s.op(abort, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[rq]);
    s.m.terminate(abort, Term::Br(done));
    s.m.set_phi(iter, vec![(zero, trace), (next, check)]);
    // Per the DXIL RayQuery spec contract, `rayQuery_Abort` (181) stops further traversal
    // while keeping committed hit state intact: `done` reads `CommittedStatus` (`184`,
    // `COMMITTED_TRIANGLE_HIT = 1`) and `CommittedRayT` (`200`) safely after abort so any
    // already-committed hit is preserved rather than forced into a synthetic miss.
    let status = s.op(done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
    // (COMMITTED_TRIANGLE_HIT)
    let hit = s.m.cmp(done, pred::EQ, status, one);
    // (CommittedRayT)
    let t = needs_t.then(|| s.op(done, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]));
    s.m.terminate(done, Term::Br(join));
    let phi = s.m.phi(join, i1);
    s.m.set_phi(phi, vec![(hit, done), (fls, block)]);
    let phi_t = t.map(|t| {
        let phi_t = s.m.phi(join, f32t);
        s.m.set_phi(phi_t, vec![(t, done), (no_t, block)]);
        phi_t
    });
    (phi, phi_t, join)
}

/// Emits the conditional non-opaque triangle commit in `block`, plus `rayQuery_Abort`
/// when `ACCEPT_FIRST_HIT_AND_END_SEARCH` is set in `flags`. Returns `(commit_block, join_block)`.
fn emit_ray_commit(s: &mut Shader, block: usize, rq: V, yes: V, flags: u32) -> (usize, usize) {
    let void = s.t.void;
    let (commit, join) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(block, Term::CondBr(yes, commit, join));
    s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[rq]);
    if flags & sites::ACCEPT_FIRST_HIT_AND_END_SEARCH != 0 {
        s.op(commit, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[rq]);
    }
    s.m.terminate(commit, Term::Br(join));
    (commit, join)
}

/// Whether an f32 value is finite (neither NaN nor +/-Inf), tested in integer
/// arithmetic so host drivers cannot fold it away under fast-math.
fn emit_is_finite_f32(s: &mut Shader, block: usize, f: V) -> V {
    let bits = s.m.cast(block, Cast::Bitcast, f, s.t.i32);
    let mask = s.m.i32(0x7FFF_FFFF);
    let abs = s.m.bin(block, Bin::And, bits, mask);
    let inf = s.m.i32(0x7F80_0000);
    s.m.cmp(block, pred::IULT, abs, inf)
}

/// Checks that the ray is ordered and its non-negative lower bound fits inside TMax.
/// Compares the endpoint bits so the guard agrees with the range passed to TraceRayInline
/// even when floating-point comparisons flush subnormals. Wave 11A rebase of upstream
/// #4550: the local tree has no `clamp_tmin` split (every caller clamps), and `tmin`
/// itself must stay finite, so ORD checks cover both endpoints.
fn emit_ray_valid(s: &mut Shader, block: usize, tmin: V, tmax: V, origin: [V; 3], direction: [V; 3]) -> (V, V) {
    let inf = s.m.i32(f32::INFINITY.to_bits());
    let max_bits = s.m.cast(block, Cast::Bitcast, tmax, s.t.i32);
    let neg_zero = s.m.i32((-0.0_f32).to_bits());
    let max_is_neg_zero = s.m.cmp(block, pred::EQ, max_bits, neg_zero);
    let zero = s.m.i32(0);
    let min_bits = s.m.cast(block, Cast::Bitcast, tmin, s.t.i32);
    let non_negative = s.m.cmp(block, pred::IULE, min_bits, inf);
    let bits = s.m.select(block, non_negative, min_bits, zero);
    let clamped = s.m.cast(block, Cast::Bitcast, bits, s.t.f32);
    // A signed comparison rejects negative TMax, except that -0 is the same endpoint as +0.
    let max_key = s.m.select(block, max_is_neg_zero, zero, max_bits);
    let in_order = s.m.cmp(block, pred::SLE, bits, max_key);
    let tmin_ord = s.m.cmp(block, pred::ORD, tmin, tmin);
    let tmax_ord = s.m.cmp(block, pred::ORD, tmax, tmax);
    let ordered = s.m.bin(block, Bin::And, tmin_ord, tmax_ord);
    let mut valid = s.m.bin(block, Bin::And, ordered, in_order);
    for &v in [tmin].iter().chain(&origin).chain(&direction) {
        let finite = emit_is_finite_f32(s, block, v);
        valid = s.m.bin(block, Bin::And, valid, finite);
    }
    (valid, clamped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::RayQuerySim;

    fn eval_valid(tmin: f32, tmax: f32, origin: [f32; 3], direction: [f32; 3]) -> bool {
        let mut s = Shader::new(false);
        let b = s.entry;
        let tmin = s.m.f32(tmin.to_bits());
        let tmax = s.m.f32(tmax.to_bits());
        let origin = origin.map(|x| s.m.f32(x.to_bits()));
        let direction = direction.map(|x| s.m.f32(x.to_bits()));
        let (valid, _) = emit_ray_valid(&mut s, b, tmin, tmax, origin, direction);
        s.m.eval_i1(valid)
    }

    fn build_query_shader(
        flags: u32,
        tmin: f32,
        tmax: f32,
        origin: [f32; 3],
        direction: [f32; 3],
        needs_t: bool,
    ) -> (Shader, V, Option<V>, usize) {
        let mut s = Shader::new(false);
        let b = s.entry;
        let handle = s.rtas_handle(SLOT_RTAS);
        let tmin = s.m.f32(tmin.to_bits());
        let tmax = s.m.f32(tmax.to_bits());
        let origin = origin.map(|x| s.m.f32(x.to_bits()));
        let direction = direction.map(|x| s.m.f32(x.to_bits()));
        let (hit, t, join) = emit_ray_query(
            &mut s,
            b,
            handle,
            flags,
            0xFF,
            tmin,
            tmax,
            origin,
            direction,
            needs_t,
        );
        s.m.terminate(join, Term::Ret);
        (s, hit, t, join)
    }

    fn build_commit_shader(flags: u32, commit_yes: bool) -> (Shader, usize, usize, V) {
        let mut s = Shader::new(false);
        let b = s.entry;
        let rtas = s.rtas_handle(SLOT_RTAS);
        let fval = s.m.i32(flags);
        let rq = s.op(b, "allocateRayQuery", Attr::NoUnwind, s.t.i32, 178, &[fval]);
        let zero = s.m.f32(0);
        let one = s.m.f32(1.0f32.to_bits());
        let mask = s.m.i32(0xFF);
        s.op(
            b,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            s.t.void,
            179,
            &[rq, rtas, fval, mask, zero, zero, zero, zero, zero, zero, one, one],
        );
        let yes = s.m.bool(commit_yes);
        let (commit, join) = emit_ray_commit(&mut s, b, rq, yes, flags);
        s.m.terminate(join, Term::Ret);
        (s, commit, join, rq)
    }

    fn sim(proceed_true_steps: u32, committed_status: i32, committed_t: f32) -> RayQuerySim {
        RayQuerySim {
            proceed_true_steps,
            committed_status,
            committed_t,
            proceed_calls: 0,
            abort_calls: 0,
            trace: Vec::new(),
            aborted: false,
        }
    }

    #[test]
    fn ray_valid_allows_pos_inf_tmax_and_equal_bounds_while_rejecting_non_finite_rays() {
        let o = [0.0, 1.0, 2.0];
        let d = [0.0, 0.0, 1.0];

        assert!(eval_valid(0.01, 100.0, o, d));
        assert!(eval_valid(0.01, f32::INFINITY, o, d));
        assert!(eval_valid(1.0, 1.0, o, d));
        assert!(eval_valid(0.0, 0.0, o, d));
        assert!(eval_valid(-1.0, 0.0, o, d));

        // Subnormal endpoints keep their exact bits (#4550): float comparisons flush them.
        assert!(!eval_valid(f32::from_bits(1), 0.0, o, d));
        assert!(eval_valid(f32::from_bits(1), f32::from_bits(1), o, d));
        assert!(!eval_valid(f32::from_bits(2), f32::from_bits(1), o, d));
        assert!(!eval_valid(0.0, f32::from_bits(0x8000_0001), o, d));
        assert!(eval_valid(0.0, -0.0, o, d));

        assert!(!eval_valid(0.01, f32::NEG_INFINITY, o, d));
        assert!(!eval_valid(0.01, f32::NAN, o, d));
        assert!(!eval_valid(2.0, 1.0, o, d));
        assert!(!eval_valid(-2.0, -1.0, o, d));

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!eval_valid(bad, 10.0, o, d));
            for i in 0..3 {
                let mut bo = o;
                bo[i] = bad;
                assert!(!eval_valid(0.01, 10.0, bo, d));
                let mut bd = d;
                bd[i] = bad;
                assert!(!eval_valid(0.01, 10.0, o, bd));
            }
        }
    }

    #[test]
    fn ray_query_proceed_loop_aborts_after_limit_and_reads_committed_state() {
        let (s, hit, t, join) = build_query_shader(
            0x1 | sites::ACCEPT_FIRST_HIT_AND_END_SEARCH,
            0.01,
            100.0,
            [0.0, 1.0, 2.0],
            [0.0, 0.0, 1.0],
            true,
        );

        let walk = (0..s.m.block_count())
            .find(|&b| s.m.block_calls(b).iter().any(|c| c.1 == "dx.op.rayQuery_Proceed.i1"))
            .expect("walk block");
        let walk_calls = s.m.block_calls(walk);
        assert_eq!(walk_calls.len(), 1);
        let (more, _, proceed_op, proceed_args) = walk_calls[0];
        assert_eq!(proceed_op, Some(180));
        let rq = proceed_args[1];

        let Some(Term::CondBr(walk_cond, check, done)) = s.m.term(walk) else {
            panic!("expected walk CondBr");
        };
        assert_eq!(walk_cond, more);

        let walk_phis = s.m.block_phi_incoming(walk);
        assert_eq!(walk_phis.len(), 1);
        let (iter, ref incoming) = walk_phis[0];
        let &(init_v, _trace_b) = incoming.iter().find(|&&(_, b)| b != check).expect("trace phi edge");
        let &(next_v, back_b) = incoming.iter().find(|&&(_, b)| b == check).expect("check phi edge");
        assert_eq!(s.m.int_value(init_v), Some(0));
        assert_eq!(back_b, check);
        let Some((Bin::Add, add_lhs, add_rhs)) = s.m.bin_info(next_v) else {
            panic!("expected iter + 1");
        };
        assert_eq!(add_lhs, iter);
        assert_eq!(s.m.int_value(add_rhs), Some(1));

        let Some(Term::CondBr(below, loop_target, abort)) = s.m.term(check) else {
            panic!("expected check CondBr");
        };
        assert_eq!(loop_target, walk);
        assert_ne!(abort, done);
        let Some((cmp_pred, cmp_lhs, limit_v)) = s.m.cmp_info(below) else {
            panic!("expected loop limit compare");
        };
        assert_eq!(cmp_pred, pred::IULT);
        assert_eq!(cmp_lhs, next_v);
        assert_eq!(s.m.int_value(limit_v), Some(i64::from(RAY_PROCEED_LIMIT)));

        let abort_calls = s.m.block_calls(abort);
        assert_eq!(abort_calls.len(), 1);
        assert_eq!(abort_calls[0].1, "dx.op.rayQuery_Abort");
        assert_eq!(abort_calls[0].2, Some(181));
        assert_eq!(abort_calls[0].3[1], rq);
        assert!(matches!(s.m.term(abort), Some(Term::Br(target)) if target == done));

        let done_calls = s.m.block_calls(done);
        assert_eq!(done_calls.len(), 2);
        assert_eq!(done_calls[0].1, "dx.op.rayQuery_StateScalar.i32");
        assert_eq!(done_calls[0].2, Some(184));
        assert_eq!(done_calls[0].3[1], rq);
        assert_eq!(done_calls[1].1, "dx.op.rayQuery_StateScalar.f32");
        assert_eq!(done_calls[1].2, Some(200));
        assert_eq!(done_calls[1].3[1], rq);
        assert!(matches!(s.m.term(done), Some(Term::Br(target)) if target == join));

        let join_phis = s.m.block_phi_incoming(join);
        let (_, hit_inc) = join_phis.iter().find(|p| p.0 == hit).expect("hit phi in join");
        let &(hit_from_done, _) = hit_inc.iter().find(|&&(_, b)| b == done).expect("done hit edge");
        let Some((hit_pred, hit_lhs, hit_rhs)) = s.m.cmp_info(hit_from_done) else {
            panic!("expected status == 1 compare in done");
        };
        assert_eq!(hit_pred, pred::EQ);
        assert_eq!(hit_lhs, done_calls[0].0);
        assert_eq!(s.m.int_value(hit_rhs), Some(1));

        // Normal exit right at RAY_PROCEED_LIMIT calls (Proceed returns false on the limit-th call).
        let mut at_limit = sim(RAY_PROCEED_LIMIT - 1, 1, 17.25);
        let env = s.m.exec_ray_query_cfg(s.entry, Some(join), &mut at_limit);
        assert_eq!(at_limit.proceed_calls, RAY_PROCEED_LIMIT);
        assert_eq!(at_limit.abort_calls, 0);
        assert!(!at_limit.aborted);
        assert_eq!(env.get(&hit).copied(), Some(1));
        assert_eq!(env.get(&t.expect("t output")).copied().map(f32::from_bits), Some(17.25));
        assert_eq!(
            &at_limit.trace[at_limit.trace.len() - 3..],
            &[
                "rayQuery_Proceed.i1",
                "rayQuery_StateScalar.i32(184)",
                "rayQuery_StateScalar.f32(200)",
            ]
        );

        // Reaching limit+1 emits rayQuery_Abort and still reads CommittedStatus/CommittedRayT in done.
        let mut over_limit_hit = sim(RAY_PROCEED_LIMIT, 1, 17.25);
        let env = s.m.exec_ray_query_cfg(s.entry, Some(join), &mut over_limit_hit);
        assert_eq!(over_limit_hit.proceed_calls, RAY_PROCEED_LIMIT);
        assert_eq!(over_limit_hit.abort_calls, 1);
        assert!(over_limit_hit.aborted);
        assert_eq!(env.get(&hit).copied(), Some(1));
        assert_eq!(env.get(&t.expect("t output")).copied().map(f32::from_bits), Some(17.25));
        assert_eq!(
            &over_limit_hit.trace[over_limit_hit.trace.len() - 4..],
            &[
                "rayQuery_Proceed.i1",
                "rayQuery_Abort",
                "rayQuery_StateScalar.i32(184)",
                "rayQuery_StateScalar.f32(200)",
            ]
        );

        // Uncommitted query aborted at limit+1 evaluates to a clean miss in done.
        let mut over_limit_miss = sim(RAY_PROCEED_LIMIT, 0, 0.0);
        let env = s.m.exec_ray_query_cfg(s.entry, Some(join), &mut over_limit_miss);
        assert_eq!(over_limit_miss.proceed_calls, RAY_PROCEED_LIMIT);
        assert_eq!(over_limit_miss.abort_calls, 1);
        assert_eq!(env.get(&hit).copied(), Some(0));

        // Non-finite ray skips TraceRayInline, Proceed, and Abort altogether.
        let (bad_s, bad_hit, bad_t, bad_join) = build_query_shader(
            0x1,
            0.01,
            f32::NAN,
            [0.0, 1.0, 2.0],
            [0.0, 0.0, 1.0],
            true,
        );
        let mut bad_sim = sim(0, 1, 17.25);
        let env = bad_s.m.exec_ray_query_cfg(bad_s.entry, Some(bad_join), &mut bad_sim);
        assert_eq!(bad_sim.proceed_calls, 0);
        assert_eq!(bad_sim.abort_calls, 0);
        assert!(bad_sim.trace.is_empty());
        assert_eq!(env.get(&bad_hit).copied(), Some(0));
        assert_eq!(env.get(&bad_t.expect("t output")).copied(), Some(0));

        // When `needs_t` is false, `done` emits only CommittedStatus (184) and skips CommittedRayT (200).
        let (no_t_s, no_t_hit, no_t_val, no_t_join) = build_query_shader(
            0x1,
            0.01,
            100.0,
            [0.0, 1.0, 2.0],
            [0.0, 0.0, 1.0],
            false,
        );
        assert!(no_t_val.is_none());
        let mut no_t_sim = sim(RAY_PROCEED_LIMIT, 1, 0.0);
        let env = no_t_s.m.exec_ray_query_cfg(no_t_s.entry, Some(no_t_join), &mut no_t_sim);
        assert_eq!(env.get(&no_t_hit).copied(), Some(1));
        assert!(!no_t_sim.trace.iter().any(|call| call == "rayQuery_StateScalar.f32(200)"));
    }

    #[test]
    fn ray_commit_abort_follows_accept_first_hit_flag() {
        let (with_flag, commit_yes_blk, join_yes, rq_yes) =
            build_commit_shader(sites::ACCEPT_FIRST_HIT_AND_END_SEARCH, true);
        let calls_with_flag = with_flag.m.block_calls(commit_yes_blk);
        assert_eq!(calls_with_flag.len(), 2);
        assert_eq!(calls_with_flag[0].1, "dx.op.rayQuery_CommitNonOpaqueTriangleHit");
        assert_eq!(calls_with_flag[0].2, Some(182));
        assert_eq!(calls_with_flag[0].3[1], rq_yes);
        assert_eq!(calls_with_flag[1].1, "dx.op.rayQuery_Abort");
        assert_eq!(calls_with_flag[1].2, Some(181));
        assert_eq!(calls_with_flag[1].3[1], rq_yes);
        assert!(matches!(with_flag.m.term(commit_yes_blk), Some(Term::Br(t)) if t == join_yes));

        let mut run_yes = sim(0, 0, 0.0);
        with_flag.m.exec_ray_query_cfg(with_flag.entry, Some(join_yes), &mut run_yes);
        assert_eq!(run_yes.abort_calls, 1);
        assert!(run_yes.aborted);
        assert_eq!(run_yes.committed_status, 1);
        assert_eq!(
            &run_yes.trace[..],
            &[
                "allocateRayQuery",
                "rayQuery_TraceRayInline",
                "rayQuery_CommitNonOpaqueTriangleHit",
                "rayQuery_Abort",
            ]
        );

        let (with_flag_skip, _, join_skip, _) =
            build_commit_shader(sites::ACCEPT_FIRST_HIT_AND_END_SEARCH, false);
        let mut run_skip = sim(0, 0, 0.0);
        with_flag_skip.m.exec_ray_query_cfg(with_flag_skip.entry, Some(join_skip), &mut run_skip);
        assert_eq!(run_skip.abort_calls, 0);
        assert!(!run_skip.aborted);
        assert_eq!(run_skip.committed_status, 0);

        for other_flags in [0u32, 0x10] {
            let (without_flag, commit_blk, join_no, rq_no) = build_commit_shader(other_flags, true);
            let calls_without_flag = without_flag.m.block_calls(commit_blk);
            assert_eq!(calls_without_flag.len(), 1);
            assert_eq!(calls_without_flag[0].1, "dx.op.rayQuery_CommitNonOpaqueTriangleHit");
            assert_eq!(calls_without_flag[0].2, Some(182));
            assert_eq!(calls_without_flag[0].3[1], rq_no);
            assert!(matches!(without_flag.m.term(commit_blk), Some(Term::Br(t)) if t == join_no));
            for b in 0..without_flag.m.block_count() {
                assert!(
                    without_flag.m.block_calls(b).iter().all(|c| c.1 != "dx.op.rayQuery_Abort"),
                    "unexpected rayQuery_Abort for flags {other_flags:#x}"
                );
            }

            let mut run_no = sim(0, 0, 0.0);
            without_flag.m.exec_ray_query_cfg(without_flag.entry, Some(join_no), &mut run_no);
            assert_eq!(run_no.abort_calls, 0);
            assert!(!run_no.aborted);
            assert_eq!(run_no.committed_status, 1);
            assert_eq!(
                &run_no.trace[..],
                &[
                    "allocateRayQuery",
                    "rayQuery_TraceRayInline",
                    "rayQuery_CommitNonOpaqueTriangleHit",
                ]
            );
        }
    }

    #[test]
    fn ray_query_emits_valid_dxil_container() {
        let mut s = Shader::new(false);
        s.threads = Some([1, 1, 1]);
        let b = s.entry;
        let rtas = s.rtas_handle(SLOT_RTAS);
        let srv = s.root_srv_handle(0);
        let uav = s.root_uav_handle(0);
        let zero = s.m.i32(0);
        let sixteen = s.m.i32(16);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(0xF);
        let align = s.m.i32(4);
        let l0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, undef, mask, align]);
        let l1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, sixteen, undef, mask, align]);
        let tmin = s.m.extract(b, l0, 0);
        let tmax = s.m.extract(b, l0, 1);
        let origin = [s.m.extract(b, l0, 2), s.m.extract(b, l0, 3), s.m.extract(b, l1, 0)];
        let direction = [s.m.extract(b, l1, 1), s.m.extract(b, l1, 2), s.m.extract(b, l1, 3)];
        let (hit, t, join) = emit_ray_query(
            &mut s,
            b,
            rtas,
            0x1 | sites::ACCEPT_FIRST_HIT_AND_END_SEARCH,
            0xFF,
            tmin,
            tmax,
            origin,
            direction,
            true,
        );
        let hit_i32 = s.m.cast(join, Cast::ZExt, hit, s.t.i32);
        let t_i32 = s.m.cast(join, Cast::Bitcast, t.expect("needs_t"), s.t.i32);
        s.op(
            join,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, zero, undef, hit_i32, t_i32, zero, zero, mask, align],
        );
        s.m.terminate(join, Term::Ret);
        let dxil = s.finish();
        assert!(dxil.starts_with(b"DXBC"));
        #[cfg(windows)]
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            let mut copy = dxil;
            v.validate(&mut copy).expect("ray_query DXIL validation failed");
        }
    }
}
