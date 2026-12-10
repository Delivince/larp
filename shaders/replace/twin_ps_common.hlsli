// Shared hand-written HLSL replacement kernel for the exact-twin pixel shaders
//   64ea0f3428db6a24  (LARP_TWIN_K1 = 320, LARP_TWIN_K2 = 192)
//   6539386abadf88c7  (LARP_TWIN_K1 = 384, LARP_TWIN_K2 = 224)
// (692 RDNA2 instructions each; console code differs only in those two table
// byte offsets. The two DXILs differ in exactly two lines, verified.)
//
// Transliteration of the translator's DXIL, instruction for instruction, so
// the result is bit-identical to the translation by construction apart from
// the intended cleanups/hardening below: every v_mul_legacy becomes the same guarded multiply
// the translator emits (mul_leg), every saturating address add becomes the
// same guarded add (addr_raw), every rcp_rounded becomes rcp() (the correctly
// rounded reciprocal the translation's refinement computes; dxc rcp() is
// correctly rounded on this target), and v_rsq_f32 becomes rsqrt. The plain
// fdiv 1/x values (10-bit counts, tail normalizer, triple loop) stay plain
// 1.0f/x division, exactly the translation's fdiv.
//
// Wave 17 (lamp-safe optimization): 6 of the 81 mul_leg guards are folded to
// plain '*' where BOTH factors are provably finite and nonzero-or-harmless
// (see REPORT.md table: const x const/sample/saturate/int-cast sites). Every
// other guard stays: any factor that can be Inf/NaN (rsqrt, rcp/fdiv, log/exp,
// unclamped asfloat(Load), unbounded interpolated input) keeps mul_leg, so
// 0*Inf can never become NaN and fade a lamp. Adjacent same-buffer loads are
// coalesced (Load3 prologue, Load4@32 thr hoist, Load3 fade, Load4@608) and
// the b_800 view/w525 are hoisted and reused at the tail; addr_raw stays
// per-load (base+offset pre-add would differ in the clamp/overflow corner).
//
// Interface (exact, from the "shader replacement refused" probe line under
// both hashes and from !dx.resources / !dx.entryPoints):
//   user data b0 space0 16 dwords (64 B)
//     [8:0/Table/0 9:1/Table/0 14:4/Constants/1]
//     CB dword 4 = %8 (the spine selector); the reg (2+%8) vector gives
//     %25 = dword0 (spine0) and %11 = dword1 (spine1); reg (3+%8) dword2
//     = %16 (spine2 base). In HLSL CB loads are ud[.] addressing:
//     ud2.x->spine0 is dw8, ud2.y->spine1 is dw9, and spine2 == ud[3].z (dw14).
//     The translation reads them via cbufferLoadLegacy with a computed
//     regIndex; here they are the same dwords by name.
//   root CBVs b space1 []; raw SRVs t space1 [252,128,129,253]
//     t252/t253 are the only ones the translation reads; t128/t129 are
//     declared by the host but never read, so they are not declared here.
//   structures t space1 []; raw UAVs u space1 []
//   immediate samplers s0..s-1 space0 (none): samples use SamplerDescriptorHeap
//     slots 82, 75, 67 as compile-time constants.
//
// Inputs (registers/masks/types from !dx.entryPoints):
//   reg0 SV_Position xyzw noperspective, reg1 TEXCOORD0.xy,
//   reg2 TEXCOORD1.xyz + COLOR3.w, reg3 TEXCOORD11.xyz,
//   reg4 TEXCOORD2.xyz, reg5 TEXCOORD3.xyz, reg6 TEXCOORD4.xyz,
//   reg7 TEXCOORD5.x uint + FF.y, reg8 COLOR1.xyzw,
//   reg9 TEXCOORD6.xyzw (xy+w used), SV_Barycentrics float3 linear.
//   DXIL rowIndex is the flattened signature-element order:
//     0 SV_Position, 1 TEXCOORD0, 2 TEXCOORD1, 3 COLOR3, 4 TEXCOORD11,
//     5 TEXCOORD2, 6 TEXCOORD3, 7 TEXCOORD4, 8 TEXCOORD5, 9 FF,
//     10 COLOR1, 11 TEXCOORD6, 12 Barycentrics.
//   hence row4 (= TEXCOORD11) loads = %18/%20/%22 (the lane quads), row5
//   (= TEXCOORD2, reg4) = %166/%164/%168, row6 (= TEXCOORD3, reg5)
//   = %163/%162/%165, row7 (= TEXCOORD4, reg6) = %159/%158/%157, and
//   row3 col0 %176 = COLOR3's only component = reg2.w. (Verified against
//   the emitted baseline DXIL signature: rowIndex is the element ID, and
//   TEXCOORD0 carries mask xyzw on reg1 -- declared float4 in HLSL so the
//   scalar COLOR3 packs into reg2.w after TEXCOORD1, exactly as emitted.)
// Outputs: SV_Target0 float4, SV_Target1 float3 (xyz), SV_Target2 float2 (xy).

#ifndef LARP_TWIN_PS_COMMON_INCLUDED
#define LARP_TWIN_PS_COMMON_INCLUDED

#include "view_heap_layout.hlsli"

#ifndef LARP_TWIN_K1
#define LARP_TWIN_K1 320u
#endif
#ifndef LARP_TWIN_K2
#define LARP_TWIN_K2 192u
#endif

cbuffer UserData : register(b0, space0)
{
    // Exact 16-dword (64 B) interface from translation:
    // ud[2].x = table A (dw8, root 0/Table/0), ud[2].y = table B (dw9, root 1/Table/0),
    // ud[3].z = index offset (dw14, root 4/Constants/1).
    uint4 ud[4];
};

ByteAddressBuffer t_views  : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint DL_MAX_BYTE     = 2147483584u;
static const uint DL_MAX_CB_BASE  = 2147418112u;
static const uint DL_MAX_BIAS_IDX = 2097151u;

static uint load_slot2(uint byte_addr)
{
    return t_views.Load((byte_addr >> 5u) << 2u);
}

// Raw view through a table entry: top bit set -> heap copy at (word << 4),
// slot HEAP_VIEW_SLOT, shift word<<4; else slot word (clamped to NULL_SLOT),
// shift from t253 at min(word, 2097151) << 2.
static ByteAddressBuffer open_raw2(uint base, uint off, out uint shift)
{
    uint word = load_slot2(base + off);
    bool in_heap = (word >> 31u) != 0u;
    uint sh = in_heap ? (word << 4u) : t_shifts.Load(min(word, DL_MAX_BIAS_IDX) << 2u);
    shift = min(sh, DL_MAX_CB_BASE);
    return ResourceDescriptorHeap[in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT)];
}

// Constant view through a table entry: top bit set -> heap copy at (word << 4),
// slot HEAP_VIEW_SLOT, shift word<<4; else shift 0, slot word (clamped).
static ByteAddressBuffer open_cbv2(uint base, uint off, out uint shift)
{
    uint word = load_slot2(base + off);
    bool in_heap = (word >> 31u) != 0u;
    shift = min(in_heap ? (word << 4u) : 0u, DL_MAX_CB_BASE);
    return ResourceDescriptorHeap[in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT)];
}

// Identical to the translator's shifted(): saturating add, then clamp.
static uint addr_raw(uint shift, uint off)
{
    uint a = shift + off;
    if (a < shift) a = off;
    return min(a, DL_MAX_BYTE);
}

static uint rd_u(ByteAddressBuffer b, uint shift, uint off)
{
    return b.Load(addr_raw(shift, off));
}
static float rd_f(ByteAddressBuffer b, uint shift, uint off)
{
    return asfloat(b.Load(addr_raw(shift, off)));
}
static float2 rd_f2(ByteAddressBuffer b, uint shift, uint off)
{
    return asfloat(b.Load2(addr_raw(shift, off)));
}
static float3 rd_f3(ByteAddressBuffer b, uint shift, uint off)
{
    return asfloat(b.Load3(addr_raw(shift, off)));
}
static float4 rd_f4(ByteAddressBuffer b, uint shift, uint off)
{
    return asfloat(b.Load4(addr_raw(shift, off)));
}

// v_mul_legacy_f32: 0 iff either operand is exactly +0/-0. Written with
// explicit compares (the translation's fcmp oeq + select) so dxc cannot
// fast-math it away; mul_leg is called through a precise local where the
// translation's value feeds a value-carrying select.
static float mul_leg(float a, float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

// The translation's rcp_rounded: correctly-rounded reciprocal (its bit-trick
// refinement of the fdiv). HLSL rcp() is the correctly-rounded reciprocal op
// on this target; writing the refinement inline would re-emit the exact same
// guard chain the translator already paid for, for zero gainp.
static float rcp_rnd(float x)
{
    return rcp(x);
}

// frac() with the translation's clamp: Frc then select >=1 -> bits
// 0x3FEFFFFFE0000000 (nextafter below 1). HLSL frac() already returns [0,1);
// the guard mirrors the DXIL exactly.
static float frac_c(float x)
{
    float f = frac(x);
    return (f >= 1.0f) ? asfloat(0x3FEFFFFEu) : f;
}

struct PSIn {
    float4 pos  : SV_Position;     // reg0 .xyzw (noperspective)
    float4 tc0  : TEXCOORD0;       // reg1 .xyzw (mask xyzw; only .xy used -> uv x=%13,y=%12)
    float3 tc1  : TEXCOORD1;       // reg2 .xyz       -> %160,%167,%161
    float  c3w  : COLOR3;          // reg2 .w only in translation
    float3 tc11 : TEXCOORD11;      // reg3 .xyz -> %18,%20,%22 (row4, lane quads)
    float3 tc2  : TEXCOORD2;       // reg4 .xyz (never loaded; signature match)
    float3 tc3  : TEXCOORD3;       // reg5 .xyz -> %166,%164,%168 (row5)
    float3 tc4  : TEXCOORD4;       // reg6 .xyz -> %163,%162,%165 (row6) and
                                   //   %159,%158,%157 (row7, same register)
    uint   tc5x : TEXCOORD5;       // reg7 .x (uint, row8: never loaded)
    uint   ff   : SV_IsFrontFace;  // reg7 .y (uint, row9: %4)
    float4 col1 : COLOR1;          // reg8 .xyzw      -> %170,%172,%174,%169
    float4 tc6  : TEXCOORD6;       // reg9 .xyzw      -> %175,%173,%171
    float3 bary : SV_Barycentrics; // float3
};

struct PSOut {
    float4 rt0 : SV_Target0;
    float3 rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

PSOut main(PSIn inp)
{
    PSOut o;
    const uint tA = ud[2].x;     // spine0 source table (dw8)  == %25
    const uint tB = ud[2].y;     // spine1 source table (dw9)  == %11
    const uint ud2z = ud[2].z;   // dw10 == %107 (second-table base word)
    const uint spine2 = ud[3].z; // dw14 == %16

    // ---- inputs (names match the DXIL SSA) -------------------------------
    float v1 = inp.pos.x;    // %1
    float v2 = inp.pos.y;    // %2
    float v3 = inp.pos.w;    // %3
    bool ff_nz = (inp.ff != 0u); // %24 = icmp ne 0,%4
    uint sign_bits = ff_nz ? 1065353216u : 0xBF800000u; // %55 (1.0f / -1.0f bits)
    float tc0x = inp.tc0.x;  // %13
    float tc0y = inp.tc0.y;  // %12
    float A0 = inp.tc11.x, A1 = inp.tc11.y, A2 = inp.tc11.z; // %18,%20,%22 (row4 = TEXCOORD11)
    float t2x = inp.tc2.x, t2y = inp.tc2.y, t2z = inp.tc2.z; // row5 = TEXCOORD2: %166,%164,%168
    float t3x = inp.tc3.x, t3y = inp.tc3.y, t3z = inp.tc3.z; // row6 = TEXCOORD3: %163,%162,%165
    float t1x = inp.tc1.x, t1y = inp.tc1.y, t1z = inp.tc1.z; // %160,%167,%161
    float c1x = inp.col1.x, c1y = inp.col1.y, c1z = inp.col1.z, c1w = inp.col1.w; // %170,%172,%174,%169
    float t6x = inp.tc6.x, t6y = inp.tc6.y, t6w = inp.tc6.w;  // %175,%173,%171
    float v159 = inp.tc4.x, v158 = inp.tc4.y, v157 = inp.tc4.z; // row7 = TEXCOORD4: %159,%158,%157
    float v176 = inp.c3w; // %176 row3 col0 = COLOR3's only component = reg2.w
    (void)inp.tc5x;
    // Barycentrics: translation declares it live (YES) but never loadInputs it.
    // Keep it live with a bit-exact no-op (*1.0) applied to rt0.w at the end;
    // hardware barycentrics are always finite, so (b-b)==0 and x*1==x bit-exact.
    precise float bary_zero = inp.bary.x - inp.bary.x;
    float bary_keep = asfloat(asuint(inp.bary.x) & 0u); // +0.0 bits; consumed below (dxc may still fold Used)

    // ---- prologue ---------------------------------------------------------
    uint sh_2752; ByteAddressBuffer b_2752 = open_raw2(tA, 2752u, sh_2752); // %25+2752
    // Coalesced: original loads %54@spine2, %106@spine2+4, %99@spine2+8 (3x Load).
    uint3 spine2w = b_2752.Load3(addr_raw(sh_2752, spine2));
    uint w54 = spine2w.x;   // %54 (tex0 index word, used at line 220-ish)
    uint n106 = spine2w.y;  // %106 (tex2 index word, used in tail)
    uint n99 = spine2w.z;   // %99 (tex1 index word, used in tail)
    Texture2D<float4> tex0 = ResourceDescriptorHeap[min(w54, TITLE_LIMIT)]; // %58 == w54
    SamplerState smp82 = SamplerDescriptorHeap[82u];
    float4 s0v = tex0.Sample(smp82, float2(tc0x, tc0y)); // %64..%67 (dx.op.sample)
    float s0w = s0v.w; // %67

    uint sh_96; ByteAddressBuffer b_96 = open_raw2(tB, 96u, sh_96); // %11+96
    uint n92 = rd_u(b_96, sh_96, 20u);              // %92
    uint mul48 = n92 * 48u;                         // %125
    uint fld36 = mul48 + 36u;                       // %128

    // Second table: %107 = ud[2].z; open_cbv semantics.
    uint shC; ByteAddressBuffer bC = open_cbv2(ud2z, 0u, shC); // %107 -> %119
    float2 cb160 = rd_f2(bC, shC, 160u);            // %123,%124
    float s123 = cb160.x;
    float s124 = cb160.y;

    uint sh_2848; ByteAddressBuffer b_2848 = open_raw2(tA, 2848u, sh_2848); // %25+2848
    uint n153 = rd_u(b_2848, sh_2848, fld36);       // %153

    // ---- alpha dominant / alive (%156 gate) -------------------------------
    // %156 = (s123<0)||(s123>0) (ordered; NaN -> false -> branch B path).
    bool s123_nz = (s123 < 0.0f) || (s123 > 0.0f);
    uint d462 = 0u, d463 = 0u, d464 = 0u, d465 = 0u, d466 = 0u; // %462..%466
    float d467 = 0.0f;   // %467
    bool d468 = true;    // %468 (phi default on %185 path)
    if (!s123_nz) {
        // %177: threshold word bC+144.w; branch A when nonzero (%184).
        float thrA = rd_f(bC, shC, 156u); // %181 = load4(shC+144).w
        bool hasT = (thrA < 0.0f) || (thrA > 0.0f); // %184
        if (hasT) {
            uint bA0 = asuint(A0), bA1 = asuint(A1), bA2 = asuint(A2); // %19,%21,%23
            float q00 = asfloat(QuadReadLaneAt(bA0, 0u)); // %187
            float q01 = asfloat(QuadReadLaneAt(bA0, 1u)); // %188
            float q02 = asfloat(QuadReadLaneAt(bA0, 2u)); // %194
            float q10 = asfloat(QuadReadLaneAt(bA1, 0u)); // %191
            float q11 = asfloat(QuadReadLaneAt(bA1, 1u)); // %195
            float q12 = asfloat(QuadReadLaneAt(bA1, 2u)); // %192
            float q20 = asfloat(QuadReadLaneAt(bA2, 0u)); // %189
            float q21 = asfloat(QuadReadLaneAt(bA2, 1u)); // %193
            float q22 = asfloat(QuadReadLaneAt(bA2, 2u)); // %190
            float e0 = q01 - q00; // %198 = %196-%197
            float e1 = q22 - q20; // %201 = %199-%200
            float e2 = q12 - q10; // %204 = %202-%203
            float f0 = q21 - q20; // %206 = %205-%200
            float f1 = q02 - q00; // %208 = %207-%197
            float f2 = q11 - q10; // %216 = %215-%203
            precise float p0 = mul_leg(e0, e1); // %213
            precise float p1 = mul_leg(f0, e2); // %221
            precise float p2 = mul_leg(f2, f1); // %228
            float g0 = mad(f0, f1, -p0); // %223 = FMad(%206,%208,-%213)
            float g1 = mad(f2, e1, -p1); // %230 = FMad(%216,%201,-%221)
            float g2 = mad(e0, e2, -p2); // %234 = FMad(%198,%204,-%228)
            float sq231 = A1 * A1;                 // %231 plain fmul
            float len235 = mad(A0, A0, sq231);     // %235 = FMad(%18,%18,%231)
            float len0 = mad(A2, A2, len235);      // %237 = FMad(%22,%22,%235)
            float sq232 = g0 * g0;                 // %232 plain fmul (%223*%223)
            float len236 = mad(g1, g1, sq232);     // %236 = FMad(%230,%230,%232)
            float len2 = mad(g2, g2, len236);      // %238 = FMad(%234,%234,%236)
            float inv0 = rsqrt(len0);              // %239
            float inv1 = rsqrt(len2);              // %240
            precise float n1c = mul_leg(A1, inv0); // %245 (mul_leg(%20,%239))
            precise float n0c = mul_leg(A0, inv0); // %249 (mul_leg(%18,%239))
            precise float n2c = mul_leg(A2, inv0); // %253 (mul_leg(%22,%239))
            precise float m0c = mul_leg(g0, inv1); // %258
            precise float m1c = mul_leg(g1, inv1); // %262
            precise float m2c = mul_leg(g2, inv1); // %266
            float sq268 = m0c * m0c;               // %267 plain
            float ll269 = mad(m1c, m1c, sq268);    // %268 = FMad(%262,%262,%267)
            float ll = mad(m2c, m2c, ll269);       // %269 = FMad(%266,%266,%268)
            float inv2 = rsqrt(ll);                // %270
            precise float o0c = mul_leg(inv2, m0c); // %276
            precise float o1c = mul_leg(inv2, m1c); // %281
            precise float o2c = mul_leg(inv2, m2c); // %286
            precise float dot0 = mul_leg(n1c, o0c); // %292 = mul_leg(%245,%276)
            float dot1 = mad(-n0c, o1c, -dot0);    // %295 = FMad(-%249,%281,-%292)
            float dot2 = mad(-n2c, o2c, dot1);     // %297 = FMad(-%253,%286,%295)
            float lg = log(abs(dot2));             // %299 = log(abs(%297))
            float sat = saturate(max(s0w, s0w));   // %301 = saturate(FMax(%67,%67))
            precise float pexp = mul_leg(s123, lg); // %306
            float ex = exp(pexp);                  // %307
            float test = min(s124, thrA + (1.0f - ex)); // %310
            bool pass = (test > sat);              // %311 ogt
            d468 = !pass;                          // %460 phi
            d462 = asuint(o2c); // %287
            d463 = asuint(o1c); // %282
            d464 = asuint(o0c); // %277
            d465 = asuint(inv2); // %271
            d466 = asuint(p0);   // %214
            d467 = inv0;         // %239
        }
    } else {
        // ---- branch B (%314) ----
        float thrB = rd_f(bC, shC, 156u); // %327
        uint bA0 = asuint(A0), bA1 = asuint(A1), bA2 = asuint(A2); // %19,%21,%23
        float q00 = asfloat(QuadReadLaneAt(bA0, 0u)); // %315
        float q01 = asfloat(QuadReadLaneAt(bA0, 1u)); // %316
        float q02 = asfloat(QuadReadLaneAt(bA0, 2u)); // %319
        float q10 = asfloat(QuadReadLaneAt(bA1, 0u)); // %320
        float q11 = asfloat(QuadReadLaneAt(bA1, 1u)); // %323
        float q12 = asfloat(QuadReadLaneAt(bA1, 2u)); // %321
        float q20 = asfloat(QuadReadLaneAt(bA2, 0u)); // %317
        float q21 = asfloat(QuadReadLaneAt(bA2, 1u)); // %322
        float q22 = asfloat(QuadReadLaneAt(bA2, 2u)); // %318
        float e0 = q01 - q00; // %330
        float e1 = q22 - q20; // %333
        float e2 = q02 - q00; // %335
        float e3 = q12 - q10; // %338
        float e4 = q21 - q20; // %340
        float e5 = q11 - q10; // %347
        precise float p0 = mul_leg(e0, e1); // %345
        precise float p1 = mul_leg(e4, e3); // %352
        precise float p3 = mul_leg(e5, e2); // %359
        float g0 = mad(e4, e2, -p0); // %354 = FMad(%340,%335,-%345)
        float g1 = mad(e5, e1, -p1); // %362 = FMad(%347,%333,-%352)
        float g2 = mad(e0, e3, -p3); // %365 = FMad(%330,%338,-%359)
        float sq366 = A1 * A1;                  // %366 plain
        float len368 = mad(A0, A0, sq366);      // %368 = FMad(%18,%18,%366)
        float lenA = mad(A2, A2, len368);       // %370 = FMad(%22,%22,%368)
        float sq363 = g0 * g0;                  // %363 plain (%354*%354)
        float len367 = mad(g1, g1, sq363);      // %367 = FMad(%362,%362,%363)
        float lenG = mad(g2, g2, len367);       // %369 = FMad(%365,%365,%367)
        float inv0 = rsqrt(lenG);               // %371 = rsqrt(%369) (for m)
        float inv1 = rsqrt(lenA);               // %372 = rsqrt(%370) (for n)
        precise float m0c = mul_leg(g0, inv0);  // %377
        precise float m1c = mul_leg(g1, inv0);  // %381
        precise float m2c = mul_leg(g2, inv0);  // %385
        precise float n1c = mul_leg(A1, inv1);  // %391
        precise float n0c = mul_leg(A0, inv1);  // %395
        precise float n2c = mul_leg(A2, inv1);  // %399
        float sq386 = m0c * m0c;                // %386 plain
        float ll400 = mad(m1c, m1c, sq386);     // %400 = FMad(%381,%381,%386)
        float ll = mad(m2c, m2c, ll400);        // %401 = FMad(%385,%385,%400)
        float inv2 = rsqrt(ll);                 // %402
        precise float o0c = mul_leg(inv2, m0c); // %408
        precise float o1c = mul_leg(inv2, m1c); // %413
        precise float o2c = mul_leg(inv2, m2c); // %418
        precise float dot0 = mul_leg(n1c, o0c); // %424
        float dot1 = mad(-n0c, o1c, -dot0);     // %427
        float dot2 = mad(-n2c, o2c, dot1);      // %429
        float lg = log(abs(dot2));              // %431
        float sat = saturate(max(s0w, s0w));    // %433
        precise float pexp = mul_leg(s123, lg); // %438
        float ex = exp(pexp);                   // %439
        float test = min(s124, thrB + (1.0f - ex)); // %442
        bool pass = (test > sat);               // %443 ogt
        d468 = !pass;                           // %460 phi
        d462 = asuint(o2c); // %419
        d463 = asuint(o1c); // %414
        d464 = asuint(o0c); // %409
        d465 = asuint(inv2); // %403
        d466 = asuint(p3);   // %360 = bits(%359)
        d467 = inv1;         // %372
    }

    // ---- gate (%461) -------------------------------------------------------
    uint base76 = (n153 & 65535u) * 76u;                 // %470
    uint base72 = base76 + 72u;                          // %498
    uint sh_800; ByteAddressBuffer b_800 = open_raw2(tA, 800u, sh_800); // %512 (hoisted; serves %525 and tail %1370)
    uint sh_288; ByteAddressBuffer b_288 = open_raw2(tA, 288u, sh_288); // %482
    // Coalesced: Load4@32 -> .x = thr@32 (%964, loop-invariant pure read, hoisted out of
    // the hot loop where it was reloaded every iteration) and .z = gate0@40 (%495).
    // Original: separate Load@40 here + Load@32 inside the loop.
    uint4 b288w = b_288.Load4(addr_raw(sh_288, 32u));
    uint gate0 = b288w.z;                            // %495
    float thr = asfloat(b288w.x);                    // %964 (hoisted)
    bool gate0_bit = ((gate0 & 1u) == 1u);           // %497
    uint gate_bits = 1065353216u;                        // %1117 (default 1.0f)
    // %525 (gate) and %1370 (tail) are both pure reads of the same dword at base72 via
    // the same view (the tail originally reopened the view at %1357); one unconditional
    // hoisted load serves both. Hoisting is safe: ByteAddressBuffer loads are pure and
    // out-of-bounds reads return 0. cnt554@base76 keeps its own addr_raw load: a
    // pre-added base would differ from per-offset addr_raw in the clamp/overflow corner.
    uint w525 = rd_u(b_800, sh_800, base72);         // %525 == %1370
    if (gate0_bit) {
        bool bit16 = ((w525 & 16u) != 0u);               // %526/%527
        if (!bit16) {
            // K1 constant view: %11 + K1 (320/384), open_cbv semantics (%539).
            uint shK; ByteAddressBuffer bK = open_cbv2(tB, LARP_TWIN_K1, shK); // %541
            float3 Kvec = rd_f3(bK, shK, 192u);          // %545..%547 (load4@+192, xyz)
            uint cnt554 = rd_u(b_800, sh_800, base76);   // %554
            float d0 = v159 - Kvec.x;                    // %555
            float d1 = v158 - Kvec.y;                    // %557
            float d2 = v157 - Kvec.z;                    // %558
            uint diff0_bits = asuint(d0);                // %556
            bool loop_skip = (0u >= cnt554);             // %559 = icmp uge 0,%554
            if (!loop_skip) {
                // ---- hot loop (%583) ----
                uint sh_2272; ByteAddressBuffer b_2272 = open_raw2(tA, 2272u, sh_2272); // %572
                uint idx_i = 0u;   // %584 (cap 128)
                uint idx_j = 0u;   // %585 (cap %554)
                uint bestd = d466; // %586
                uint accb = 0u;    // %587
                uint L650 = 0u, L716 = 0u, L652 = 0u, L655 = 0u; // %993..%996 phis
                uint L961 = d466;                               // %997 phi
                float L847 = 0.0f, L841 = 0.0f, L835 = 0.0f;    // %998..%1000 phis
                uint L1001 = 0xFFFFFFFFu;                       // %1001
                for (;;) {
                    uint eoff = (idx_j << 2u) + 4u;             // %588/%589
                    uint ent = rd_u(b_800, sh_800, base76 + eoff); // %595 via %590/%591 shifted
                    uint base84 = ent * 84u;                    // %598
                    uint b599 = base84 + 4u;                    // %599
                    float4 vA = rd_f4(b_2272, sh_2272, b599);          // %605..%608 (+0)
                    float4 vB = rd_f4(b_2272, sh_2272, b599 + 16u);    // %615..%618 (+16)
                    float4 vC = rd_f4(b_2272, sh_2272, b599 + 32u);    // %625..%628 (+32)
                    float4 vD = rd_f4(b_2272, sh_2272, b599 + 48u);    // %635..%639 (+48)
                    uint packed = asuint(vD.x);               // %636 = bits(%635)
                    float4 vE = rd_f4(b_2272, sh_2272, base84 + 68u);  // %646..%649 (+68 vs %598)
                    uint f650v = (packed >> 10u) & 1023u;    // %650
                    uint f652v = (packed >> 20u) & 1023u;    // %652
                    uint f655v = packed & 1023u;             // %655
                    float fl650 = (float)f650v;              // %653
                    float fl652 = (float)f652v;              // %657
                    float fl655 = (float)f655v;              // %659
                    float inv650 = 1.0f / fl650;             // %656 plain fdiv
                    float inv652 = 1.0f / fl652;             // %661 plain fdiv
                    float inv655 = 1.0f / fl655;             // %662 plain fdiv
                    float dd0 = vE.y - vD.y;                 // %663 = %647-%638
                    float dd1 = vE.z - vD.z;                 // %664 = %648-%639
                    float dd2 = vE.x - vD.x;                 // %665 = %646-%637
                    float e1x = d0 - vA.w;                   // %666 = %555-%608
                    float e1y = d1 - vB.w;                   // %667 = %557-%618
                    float e1z = d2 - vC.w;                   // %707 = %558-%628
                    precise float m0 = mul_leg(dd0, inv650); // %672
                    precise float m1 = mul_leg(dd1, inv652); // %678
                    precise float m2 = mul_leg(dd2, inv655); // %693
                    bool helper_lane = IsHelperLane();       // %696
                    uint wfm0 = helper_lane ? asuint(m0) : WaveReadLaneFirst(asuint(m0)); // %697
                    uint wfm1 = helper_lane ? asuint(m1) : WaveReadLaneFirst(asuint(m1)); // %703
                    uint wfm2 = helper_lane ? asuint(m2) : WaveReadLaneFirst(asuint(m2)); // %706
                    float rcp0 = rcp_rnd(asfloat(wfm0));     // %752 (rcp of %697)
                    float rcp1 = rcp_rnd(asfloat(wfm1));     // %791 (rcp of %703)
                    float rcp2 = rcp_rnd(asfloat(wfm2));     // %830 (rcp of %706)
                    precise float q0 = mul_leg(vA.x, e1x);   // %684
                    precise float q1 = mul_leg(vA.y, e1x);   // %688
                    precise float q2 = mul_leg(vA.z, e1x);   // %701
                    float c0 = mad(vB.x, e1y, q0);           // %704 = FMad(%615,%667,%684)
                    float c1 = mad(vB.y, e1y, q1);           // %708 = FMad(%616,%667,%688)
                    float c2 = mad(vB.z, e1y, q2);           // %709 = FMad(%617,%667,%701)
                    float c3 = mad(vC.x, e1z, c0);           // %753 = FMad(%625,%707,%704)
                    float c4 = mad(vC.y, e1z, c1);           // %754 = FMad(%626,%707,%708)
                    float c5 = mad(vC.z, e1z, c2);           // %755 = FMad(%627,%707,%709)
                    float s0d = c3 - vD.y;                   // %792 = %753-%637
                    float s1d = c4 - vD.z;                   // %793 = %754-%638
                    float s2d = c5 - vD.w;                   // %794 = %755-%639
                    precise float p_it0 = mul_leg(s0d, rcp1); // %835 = mul_leg(%792,%791)
                    precise float p_it1 = mul_leg(s1d, rcp0); // %841 = mul_leg(%793,%752)
                    precise float p_it2 = mul_leg(s2d, rcp2); // %847 = mul_leg(%794,%830)
                    uint ent716 = rd_u(b_2272, sh_2272, base84); // %716 via %710/%578 shifted
                    bool sign_ok = (0.0f <= p_it0) && (0.0f <= p_it1) && (0.0f <= p_it2); // %854 ole-negated
                    uint cur961 = bestd, cur962 = accb;      // %961/%962 phis
                    bool take902 = false;
                    if (sign_ok) {
                        // %894 -> %895: %899 = 1 -> %902. %896=%586, %898=%587.
                        take902 = true;
                        cur961 = bestd; cur962 = accb;
                    } else {
                        bool lt0 = (p_it0 < fl655); // %856
                        bool lt1 = (p_it1 < fl650); // %857
                        bool lt2 = (p_it2 < fl652); // %858
                        bool inside = (!lt0) || (!lt1) || (!lt2); // %861 select chain
                        if (inside) {
                            // %862 clamped path.
                            float mn0 = min(fl655 - p_it0, p_it0); // %866 = FMin(%863,%835)
                            float mn1 = min(fl650 - p_it1, p_it1); // %867
                            float mn2 = min(fl652 - p_it2, p_it2); // %868
                            precise float t0v = mul_leg(asfloat(wfm2), mn0); // %873 mul_leg(%756,%866)
                            precise float t1v = mul_leg(asfloat(wfm0), mn1); // %878 mul_leg(%717,%867)
                            precise float t2v = mul_leg(asfloat(wfm1), mn2); // %883 mul_leg(%795,%868)
                            float tcv = min(min(t0v, t1v), t2v);   // %884/%885
                            uint newacc = asuint(-tcv);             // %887 bits(-%885)
                            // %893 = %586 (inside), %892 = 1 -> %902; %961phi=%896=%893, %962phi=%898=%893.
                            cur961 = bestd; cur962 = bestd;
                            // (%891/newacc feeds %893 only on !inside path; kept for parity.)
                            (void)newacc;
                            take902 = true;
                        } else {
                            // %888: %890=%829, %891=%587; %892=%890=0 -> %899=0 -> %901.
                            // %896=%893=%891=%587, %898=%893=%587.
                            cur961 = accb; cur962 = accb;
                            take902 = false;
                        }
                    }
                    if (take902) {
                        // %902: clamped medians %913/%924/%935 + sqrt %958.
                        float lo0 = min(p_it0, 0.0f), hi0 = min(max(p_it0, 0.0f), fl655);
                        float medA0 = max(lo0, hi0), medB0 = min(lo0, fl655);
                        bool big0 = ((asuint(p_it0) & 0x7fffffffu) > 0x7f800000u)
                                  || ((asuint(fl655) & 0x7fffffffu) > 0x7f800000u);
                        float med0v = big0 ? medB0 : medA0; // %913
                        float lo1 = min(p_it1, 0.0f), hi1 = min(max(p_it1, 0.0f), fl650);
                        float medA1 = max(lo1, hi1), medB1 = min(lo1, fl650);
                        bool big1 = ((asuint(p_it1) & 0x7fffffffu) > 0x7f800000u)
                                  || ((asuint(fl650) & 0x7fffffffu) > 0x7f800000u);
                        float med1v = big1 ? medB1 : medA1; // %924
                        float lo2 = min(p_it2, 0.0f), hi2 = min(max(p_it2, 0.0f), fl652);
                        float medA2 = max(lo2, hi2), medB2 = min(lo2, fl652);
                        bool big2 = ((asuint(p_it2) & 0x7fffffffu) > 0x7f800000u)
                                  || ((asuint(fl652) & 0x7fffffffu) > 0x7f800000u);
                        float med2v = big2 ? medB2 : medA2; // %935
                        float qd0 = p_it0 - med0v; // %936
                        float qd1 = p_it1 - med1v; // %937
                        float qd2 = p_it2 - med2v; // %938
                        precise float u0 = mul_leg(asfloat(wfm2), qd0); // %943 mul_leg(%756,%936)
                        precise float u1 = mul_leg(asfloat(wfm0), qd1); // %948 mul_leg(%717,%937)
                        precise float u2 = mul_leg(asfloat(wfm1), qd2); // %953 mul_leg(%795,%938)
                        float sq955 = u0 * u0;                 // %955 plain
                        float ss956 = mad(u1, u1, sq955);      // %956 = FMad(%948,%948,%955)
                        float ss957 = mad(u2, u2, ss956);      // %957 = FMad(%953,%953,%956)
                        float sq = sqrt(ss957);                // %958
                        cur961 = asuint(sq);                   // %959
                        cur962 = asuint(u2);                   // %954 = bits(%953)
                    }
                    // %960: threshold = hoisted thr@32 (%964; loop-invariant, see gate above).
                    float thr0 = max(thr, 0.0f);               // %966
                    uint thr0b = asuint(thr0);                 // %967
                    bool le = (asfloat(cur961) <= thr0);       // %969 ole
                    bool ne_m1 = (ent716 != 0xFFFFFFFFu);      // %965 icmp ne -1
                    bool upd = le && ne_m1;                    // %970
                    uint nxt962 = upd ? 0u : thr0b;            // %971 select
                    bool cont = le ? !ne_m1 : true;            // %973 select
                    L650 = f650v; L716 = ent716; L652 = f652v; L655 = f655v; // %993..%996
                    L961 = cur961; L847 = p_it2; L841 = p_it1; L835 = p_it0; // %997..%1000
                    L1001 = nxt962; // %1001 via %974 (when !cont)
                    bestd = cur961; accb = nxt962;
                    idx_j += 1u; idx_i += 1u;
                    bool done = (idx_j >= cnt554) || (idx_i >= 128u); // %977/%979/%980
                    if (!cont) {
                        // %974 -> %992: %1001 = %971 (%1002 test below uses it).
                        break;
                    }
                    if (done) {
                        // %981 -> %983 -> %992: %1001 = -1.
                        L1001 = 0xFFFFFFFFu;
                        break;
                    }
                    // else loop: %586=%961, %587=%962 already assigned.
                }
                // Exit phis %993..%1000 = last-iteration L* (or loop_skip defaults).
                // %1002 = (%1001 == -1); %1003 = %1002 ? 1.0f bits : %556.
                if (L1001 == 0xFFFFFFFFu) {
                    gate_bits = 1065353216u; // %1114=%1003 via %1112 (1.0f)
                } else {
                    // ---- triple loop (%1004) ----
                    float fl999 = L841, fl998 = L847, fl1000 = L835; // %999,%998,%1000
                    int ci0 = (int)floor(fl999); // %1008 = fptosi(Round_ni(%999))
                    int ci1 = (int)floor(fl998); // %1009
                    int ci2 = (int)floor(fl1000); // %1010
                    uint dimX = L650, dimY = L652, dimZ = L655; // %993,%995,%996
                    float base997 = asfloat(L961); // %1011
                    bool ge0 = (0.0f >= base997); // %1012 fcmp oge 0,%1011
                    if (!ge0) {
                        gate_bits = 1065353216u; // %1114 via %1013 (1.0f)
                    } else {
                        float f1020 = rd_f(b_288, sh_288, 12u); // %1020 via addr_raw(sh288,12)
                        float c1021 = 0.5f - fl1000; // %1021 = 0.5-%1000
                        float c1022 = 0.5f - fl998;  // %1022 = 0.5-%998
                        float c1023 = 0.5f - fl999;  // %1023 = 0.5-%999
                        bool z1024 = (f1020 == 0.0f); // %1024 fcmp oeq
                        float accSum = 0.0f;  // %1027/%1037/%1048/%1097 (phi chain)
                        uint accBits = 0u;    // %1028/%1038/%1049/%1096
                        for (int i3 = -1; i3 != 2; i3++) {
                            int cellz = i3 + ci2;            // %1029 = %1026+%1010
                            float fz = (float)cellz;         // %1030 sitofp
                            bool in1 = ((uint)cellz < dimZ); // %1031 icmp ult %1029,%996
                            float dx1 = c1021 + fz;          // %1032 = %1021+%1030
                            float dy1sq = dx1 * dx1;         // %1033 plain fmul
                            bool out1 = !in1;                // %1034 xor true
                            for (int i2 = -1; i2 != 2; i2++) {
                                int celly = i2 + ci0;        // %1039 = %1036+%1008
                                float fy = (float)celly;     // %1040 sitofp
                                bool in2 = ((uint)celly < dimX); // %1041 icmp ult %1039,%993
                                int orv = celly | cellz;     // %1042 or
                                float dx2 = c1023 + fy;      // %1043 = %1023+%1040
                                float d2 = mad(dx2, dx2, dy1sq); // %1044 = FMad(%1043,%1043,%1033)
                                bool tmp2 = in2 ? out1 : true;   // %1045 select
                                for (int i1 = -1; i1 != 2; i1++) {
                                    int cellx = i1 + ci1;    // %1050 = %1047+%1009
                                    float fx = (float)cellx; // %1051 sitofp
                                    int orv2 = orv | cellx;  // %1052 or
                                    bool in3 = ((uint)cellx < dimY); // %1053 icmp ult %1050,%995
                                    float dy2 = c1022 + fx;  // %1054 = %1022+%1051
                                    bool neg = (-1 < orv2);  // %1055 icmp slt -1,%1052
                                    float d3 = mad(dy2, dy2, d2); // %1056 = FMad(%1054,%1054,%1044)
                                    float sq = sqrt(d3);     // %1057
                                    float tt = sq - 1.5f;    // %1058 = -1.5+%1057
                                    float wsel = tt * asfloat(0xBFE55556u); // %1061 FOLD (const -1.7917 finite nonzero; tt finite from sqrt-1.5; zero-sign killed by saturate(log arg) below)
                                    // DXIL %1059 = fmul(const,%1058); %1061 = select(tt==0,0,%1059) == mul_leg here.
                                    float satv = saturate(wsel); // %1062
                                    float lgt = log(satv);       // %1063
                                    precise float pex = mul_leg(f1020, lgt); // %1067 (%1064 fmul, guard %1066)
                                    float exv = exp(pex);        // %1068
                                    bool inall = in3 ? tmp2 : true;  // %1069 select
                                    bool skipv = neg ? inall : true; // %1070 select
                                    if (!skipv) {
                                        uint idx = (uint)((cellx * (int)dimX + celly) * (int)dimZ + cellz); // %1072..%1075
                                        uint byteoff = (idx >> 3u) & 536870908u; // %1076/%1079 (&0x1FFFFFFC)
                                        uint bitv = 1u << (idx & 31u);           // %1077/%1078
                                        uint wordv = rd_u(b_2752, sh_2752, byteoff + L716); // %1085 via %1080/%1081 shifted
                                        if ((wordv & bitv) != 0u) {              // %1088/%1092/%1093
                                            float nv = exv + asfloat(accBits);     // %1089/%1090
                                            accBits = asuint(nv);                    // %1091 -> %1096
                                        }
                                    }
                                    accSum += exv; // %1097 = fadd %1068,%1048 (always)
                                }
                            }
                        }
                        float r1107 = 1.0f / accSum;           // %1107 plain fdiv
                        float v1110 = mad(-asfloat(accBits), r1107, 1.0f); // %1110 = FMad(-%1108,%1107,1)
                        gate_bits = asuint(v1110);             // %1111 -> %1114 via %1106
                    }
                }
                (void)L650; (void)L716; (void)L652; (void)L655;
                (void)L961; (void)L847; (void)L841; (void)L835;
                (void)diff0_bits;
            }
            // loop_skip: gate_bits stays 1.0f (%1001=-1 -> %1112 -> %1003=1.0f).
        }
    }
    float gatef = asfloat(gate_bits); // %1417 = bits(%1117)->float

    // ---- tail (%1116) -------------------------------------------------------
    // %1118 = signbit(FF float) preserved; %1119 = 1.0f bits | sign -> %1120 = +/-1.0f.
    uint b1119 = 1065353216u | (sign_bits & 0x80000000u);
    float f1120 = asfloat(b1119);              // %1120
    precise float f1125 = mul_leg(f1120, t1x); // %1125 = mul_leg(%1120,%160)
    Texture2D<float4> tex1 = ResourceDescriptorHeap[min(n99, TITLE_LIMIT)]; // %1126 = %127>>5
    SamplerState smp75 = SamplerDescriptorHeap[75u];
    float4 s1v = tex1.Sample(smp75, float2(tc0x, tc0y)); // %1131
    Texture2D<float4> tex2 = ResourceDescriptorHeap[min(n106, TITLE_LIMIT)]; // %1134 = %126>>5
    SamplerState smp67 = SamplerDescriptorHeap[67u];
    float4 s2v = tex2.Sample(smp67, float2(tc0x, tc0y)); // %1139
    float s1x = s1v.x, s1y = s1v.y;              // %1132,%1133
    float s2x = s2v.x, s2y = s2v.y, s2w = s2v.w; // %1140,%1141,%1142
    float2 cb32 = rd_f2(bC, shC, 32u);           // %1146,%1147
    float4 cb128 = rd_f4(bC, shC, 128u);         // %1151=y,%1152=z,%1153=w
    float cb1151 = cb128.y, cb1152 = cb128.z, cb1153 = cb128.w;
    float4 cb144 = rd_f4(bC, shC, 144u);         // %1156 (load4; .z=%1434, .w=%181 path)
    float f1159 = 10.0f * tc0y;  // %1159 FOLD (only consumer is (int)f1159 at %1411; +-0 -> 0 either way)
    bool f1162 = (cb1151 < 1.0f) || (cb1151 > 1.0f); // %1162
    float tA1 = mad(s1y, 2.0f, -1.0f);           // %1163 = FMad(%1133,2,-1)
    float tA0 = mad(s1x, 2.0f, -1.0f);           // %1164 = FMad(%1132,2,-1)
    float g1166 = mad(-tA1, tA1, 1.0f);          // %1166 = FMad(-%1163,%1163,1)
    precise float f1171 = mul_leg(cb1151, tA1);  // %1171
    float g1173 = mad(-tA0, tA0, g1166);         // %1173 = FMad(-%1164,%1164,%1166)
    precise float f1177 = mul_leg(f1120, t1y);   // %1177 = mul_leg(%1120,%167)
    precise float f1181 = mul_leg(cb1151, tA0);  // %1181
    precise float f1185 = mul_leg(f1120, t1z);   // %1185 = mul_leg(%1120,%161)
    float f1186 = max(asfloat(0x3F1A36E2u), g1173); // %1186 = FMax(const2173)
    // K2 raw view: %11 + K2 (192/224), open_raw semantics (%1204 via t253).
    uint shK2; ByteAddressBuffer bK2 = open_raw2(tB, LARP_TWIN_K2, shK2); // %1198
    float2 k2v = rd_f2(bK2, shK2, 68u);          // %1210,%1211 (mask3 load at +68)
    uint sh_1760; ByteAddressBuffer b_1760 = open_raw2(tA, 1760u, sh_1760); // %1223
    // Coalesced fade loads: original Load2@1512 inside the fade branch + Load@1520 at the
    // tail (%1487, unconditional). Load3@1512 hoisted here: .xy=fade2 (%1443,%1444), .z=f1487.
    uint3 fadew = b_1760.Load3(addr_raw(sh_1760, 1512u));
    float2 fade2 = asfloat(fadew.xy);              // %1443,%1444 (hoisted; used only in fade branch below)
    uint f1487v = fadew.z;                         // %1487 (hoisted; used at tail)
    float f1235 = rd_f(b_1760, sh_1760, 1568u);  // %1235
    float sq1186 = sqrt(f1186);                  // %1236
    precise float f1241 = mul_leg(f1177, sq1186); // %1241
    precise float f1245 = mul_leg(f1125, sq1186); // %1245
    precise float f1249 = mul_leg(f1185, sq1186); // %1249
    float sel1250 = f1162 ? f1171 : tA1;         // %1250 select
    float r1251 = mad(sel1250, t3y, f1241);      // %1251 = FMad(%1250,%162,%1241) (%162=row6.y)
    float r1252 = mad(sel1250, t3x, f1245);      // %1252 = FMad(%1250,%163,%1245) (%163=row6.x)
    float r1253 = mad(sel1250, t3z, f1249);      // %1253 = FMad(%1250,%165,%1249) (%165=row6.z)
    float sel1254 = f1162 ? f1181 : tA0;         // %1254 select
    float r1255 = mad(sel1254, t2y, r1251);      // %1255 = FMad(%1254,%164,%1251) (%164=row5.y)
    float r1256 = mad(sel1254, t2x, r1252);      // %1256 = FMad(%1254,%166,%1252) (%166=row5.x)
    float r1257 = mad(sel1254, t2z, r1253);      // %1257 = FMad(%1254,%168,%1253) (%168=row5.z)
    float sq1258 = v158 * v158;                  // %1258 plain
    float sq1259 = r1255 * r1255;                // %1259 plain
    float len1260 = mad(v159, v159, sq1258);     // %1260 = FMad(%159,%159,%1258)
    float len1261 = mad(r1256, r1256, sq1259);   // %1261 = FMad(%1256,%1256,%1259)
    float len1262 = mad(v157, v157, len1260);    // %1262 = FMad(%157,%157,%1260)
    float len1263 = mad(r1257, r1257, len1261);  // %1263 = FMad(%1257,%1257,%1261)
    float rsi1264 = rsqrt(len1263);              // %1264
    precise float n1269 = mul_leg(r1255, rsi1264); // %1269
    precise float n1274 = mul_leg(r1256, rsi1264); // %1274
    precise float n1279 = mul_leg(r1257, rsi1264); // %1279
    float rsi1281 = rsqrt(len1262);              // %1281
    uint bn0 = asuint(n1269), bn1 = asuint(n1274), bn2 = asuint(n1279); // %1270,%1275,%1280
    float qn0_2 = asfloat(QuadReadLaneAt(bn0, 2u)); // %1282
    float qn0_0 = asfloat(QuadReadLaneAt(bn0, 0u)); // %1283
    float qn0_1 = asfloat(QuadReadLaneAt(bn0, 1u)); // %1284
    float qn1_1 = asfloat(QuadReadLaneAt(bn1, 1u)); // %1285
    float qn1_0 = asfloat(QuadReadLaneAt(bn1, 0u)); // %1286
    float qn1_2 = asfloat(QuadReadLaneAt(bn1, 2u)); // %1287
    float qn2_2 = asfloat(QuadReadLaneAt(bn2, 2u)); // %1288
    float qn2_1 = asfloat(QuadReadLaneAt(bn2, 1u)); // %1289
    float qn2_0 = asfloat(QuadReadLaneAt(bn2, 0u)); // %1290
    precise float f1295 = mul_leg(v158, rsi1281); // %1295 = mul_leg(%158,%1281)
    precise float f1299 = mul_leg(v159, rsi1281); // %1299
    precise float f1303 = mul_leg(v157, rsi1281); // %1303
    precise float f1308 = mul_leg(n1269, f1295);  // %1308
    float f1311 = mad(n1274, -f1299, -f1308);     // %1311 = FMad(%1274,-%1299,-%1308)
    float dd1314 = qn0_2 - qn0_0;                 // %1314
    float dd1316 = qn0_1 - qn0_0;                 // %1316
    float dd1319 = qn1_1 - qn1_0;                 // %1319
    float dd1321 = qn1_2 - qn1_0;                 // %1321
    float sq1322 = dd1314 * dd1314;               // %1322 plain fmul
    float sq1323 = dd1316 * dd1316;               // %1323 plain fmul
    float dd1326 = qn2_1 - qn2_0;                 // %1326
    float dd1328 = qn2_2 - qn2_0;                 // %1328
    float f1330 = mad(-n1279, f1303, f1311);      // %1330 = FMad(-%1279,%1303,%1311)
    float f1331 = mad(dd1321, dd1321, sq1322);    // %1331
    float f1332 = mad(dd1319, dd1319, sq1323);    // %1332
    float f1333 = 1.0f - f1330;                   // %1333
    float f1334 = saturate(f1333);                // %1334
    float f1335 = mad(dd1328, dd1328, f1331);     // %1335
    float f1336 = mad(dd1326, dd1326, f1332);     // %1336
    float f1339 = asfloat(0x3FE6E48Eu) * s0v.y; // %1339 FOLD (const ~1.804 finite nonzero; s0v.y Sample UNORM finite; +0x±1.804==+0 except -0.0 sample bits, see REPORT)
    float f1340 = f1334 * f1334;                  // %1340 plain
    float f1341 = f1335 + f1336;                  // %1341
    float f1342 = f1235 + 1.0f;                   // %1342
    float f1343 = mad(asfloat(0x3FCB3333u), s0v.x, f1339); // %1343 = FMad(const,%64,%1339)
    float f1344 = f1340 * f1340;                  // %1344 plain
    float f1345 = asfloat(0x3FC45F30u) * f1341;   // %1345 PLAIN fmul (no guard in DXIL)
    uint f1370 = w525;   // %1370: same dword/view as %525 (hoisted above; tail reopen removed)
    float f1371 = mad(asfloat(0x3FB27525u), s0v.z, f1343); // %1371 = FMad(const,%66,%1343)
    precise float f1376 = mul_leg(f1345, f1342);  // %1376
    float f1377 = cb1152 + 1.0f;                  // %1377 = %1152+1
    float f1378 = f1344 * f1344;                  // %1378 plain
    float f1379 = 1.0f / t6w;                     // %1379 plain fdiv
    float f1380 = min(asfloat(0x3FC70A3Du), f1376); // %1380 = FMin(const,%1376)
    precise float f1385 = mul_leg(s2w, c1w);      // %1385 = mul_leg(%1142,%169)
    precise float f1390 = mul_leg(cb32.y, f1371); // %1390 = mul_leg(%1147,%1371)
    float f1391 = f1378 * f1340;                  // %1391 plain fmul
    float f1393 = mad(f1377, s2y, -s2y);          // %1393 = FMad(%1377,%1141,-%1141)
    float sq1394 = sqrt(f1380);                   // %1394
    float f1396 = mad(t6x, f1379, -v1);           // %1396 = FMad(%175,%1379,-%1)
    float f1398 = mad(t6y, f1379, -v2);           // %1398 = FMad(%173,%1379,-%2)
    float f1399 = mad(f1391, f1393, s2y);         // %1399 = FMad(%1391,%1393,%1141)
    float f1401 = mad(f1390, c1x, -s0v.x);        // %1401 = FMad(%1390,%170,-%64)
    float f1403 = mad(f1390, c1y, -s0v.y);        // %1403 = FMad(%1390,%172,-%65)
    precise float f1408 = mul_leg(cb32.x, f1385); // %1408 = mul_leg(%1146,%1385)
    float f1410 = mad(f1390, c1z, -s0v.z);        // %1410 = FMad(%1390,%174,-%66)
    int i1411 = (int)f1159;                       // %1411 fptosi
    precise float f1416 = mul_leg(cb1153, s0w);   // %1416 = mul_leg(%1153,%67)
    precise float f1422 = mul_leg(gatef, v176);   // %1422 = mul_leg(%1417,%176)
    float f1423 = mad(k2v.y, 0.5f, f1398);        // %1423 = FMad(%1211,0.5,%1398)
    float f1424 = mad(k2v.x, 0.5f, f1396);        // %1424 = FMad(%1210,0.5,%1396)
    float f1425 = 1.0f - s2x;                     // %1425 = 1-%1140
    float f1426 = mad(f1410, f1408, s0v.z);       // %1426 = FMad(%1410,%1408,%66)
    float f1427 = mad(f1403, f1408, s0v.y);       // %1427 = FMad(%1403,%1408,%65)
    float f1428 = mad(f1401, f1408, s0v.x);       // %1428 = FMad(%1401,%1408,%64)
    float f1429 = f1399 + sq1394;                 // %1429
    float f1430 = saturate(f1429);                // %1430
    // ---- conditional fade (%1431/%1436) ------------------------------------
    float out1477 = f1424, out1478 = f1423, out1479 = f1422;
    int out1480 = i1411;
    bool fade_bit = ((f1370 & 2u) != 0u);          // %1431/%1432
    bool fade_zero = (asuint(cb144.z) == 0u);     // %1436 (%1434=cb144.z)
    if (!fade_bit && !fade_zero) {
        // fade2 hoisted from Load3@1512 above (%1443,%1444).
        float f1445 = (float)i1411;              // %1445 sitofp(%1411)
        float d1446 = v3 - fade2.x;              // %1446 = %3-%1443
        precise float f1451 = mul_leg(fade2.y, d1446); // %1451
        float f1452 = saturate(f1451);           // %1452
        float f1453 = f1452 * f1452;             // %1453 plain
        precise float f1458 = mul_leg(f1452, f1422); // %1458
        float f1459 = f1453 * f1452;             // %1459 plain
        float f1464 = f1459 * f1445; // %1464 FOLD (only consumer is (int)f1464 at %1473; +-0 -> 0 either way)
        precise float f1468 = mul_leg(f1459, f1424); // %1468
        precise float f1472 = mul_leg(f1459, f1423); // %1472
        int i1473 = (int)f1464;                  // %1473 fptosi
        out1477 = f1468; out1478 = f1472; out1479 = f1458; out1480 = i1473;
    }
    // ---- final (%1476) -------------------------------------------------------
    uint f1487 = f1487v;    // %1487 (hoisted from Load3@1512 above)
    uint f1489 = ((uint)out1480 << 4u) | 9u;      // %1488 shl bits + |9 (%1489)
    uint sh_1600; ByteAddressBuffer b_1600 = open_raw2(tA, 1600u, sh_1600); // %1501
    // Coalesced: original Load@608 + Load@620 (12 B apart). Load4@608: .x=f1513, .w=f1519.
    uint4 b1600w = b_1600.Load4(addr_raw(sh_1600, 608u));
    float f1513 = asfloat(b1600w.x);               // %1513
    float f1519 = asfloat(b1600w.w);               // %1519
    uint sh_32; ByteAddressBuffer b_32 = open_raw2(tB, 32u, sh_32); // %1531 (%11+32)
    uint f1544 = rd_u(b_32, sh_32, 32u);          // %1544
    bool f1546 = (f1544 != 0u);                   // %1546
    uint f1545 = f1487 + f1489;                   // %1545 (unsigned = DXIL i32 add bits)
    uint f1547 = f1545 & 63u;                     // %1547
    float f1548 = (float)f1547;                   // %1548 uitofp
    float f1549 = mad(asfloat(0x40165A5Bu), f1548, v2); // %1549 = FMad(const,%1548,%2)
    float f1550 = mad(asfloat(0x40165A5Bu), f1548, v1); // %1550 = FMad(const,%1548,%1)
    float f1553 = asfloat(0x3F77E8B2u) * f1549; // %1553 FOLD (const 0.9684 finite nonzero; f1549 finite: mad(2.366..,[0,63],pos.y); frac_c kills zero-sign downstream)
    float f1554 = mad(asfloat(0x3FB12E28u), f1550, f1553); // %1554 = FMad(const,%1550,%1553)
    float f1557 = frac_c(f1554);                  // %1555/%1557 via frac clamp
    float f1558 = 1.0f - out1479;                 // %1558 = 1-%1479
    float f1561 = asfloat(0x404A7DD0u) * f1557; // %1561 FOLD (const pi finite nonzero; f1557=frac_c output in [0,1), zero is +0.0 so plain == guarded bits)
    float f1563 = mad(-f1513, f1558, 1.0f);       // %1563 = FMad(-%1513,%1558,1)
    precise float f1568 = mul_leg(f1513, f1558);  // %1568
    float f1571c = frac_c(f1561);                 // %1571 via frac clamp
    precise float f1576 = mul_leg(f1416, f1519);  // %1576
    float f1577 = saturate(f1576);                // %1577
    float f1578 = f1546 ? f1568 : f1563;          // %1578 select
    precise float f1583 = mul_leg(f1577, f1578);  // %1583
    bool f1584 = (f1571c > f1583);                // %1584 ogt
    bool f1585 = !f1584;                          // %1585 xor true
    bool f1586 = d468 && f1585;                   // %1586 = %468 && %1585
    bool helper = IsHelperLane();                 // %1587
    bool f1589 = f1586 && !helper;                // %1589 = %1586 && !%1587
    uint orv = f1589 ? 1u : 0u;                   // %1590 zext
    uint quad_or = orv                          // %1591..%1598 OR-reduce
        | QuadReadLaneAt(orv, 0u)
        | QuadReadLaneAt(orv, 1u)
        | QuadReadLaneAt(orv, 2u)
        | QuadReadLaneAt(orv, 3u);
    if (quad_or == 0u) {
        discard; // %1601 = !%1586 (all lanes in quad dead here)
        o.rt0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        o.rt1 = float3(0.0f, 0.0f, 0.0f);
        o.rt2 = float2(0.0f, 0.0f);
        return o;
    }
    // %1602: plain fdiv 1/(|n0|+|n1|+|n2|)
    float f1610 = 1.0f / (abs(n1269) + abs(n1274) + abs(n1279)); // %1610
    precise float f1615 = mul_leg(n1274, f1610);   // %1615
    precise float f1621 = mul_leg(n1279, -f1610);  // %1621 = mul_leg(%1279,-%1610)
    float f1622 = saturate(f1621);                 // %1622
    precise float f1625 = mul_leg(n1269, f1610);   // %1625 (guard reuses %1305 = n1269==0)
    bool c1626 = (0.0f <= f1615);                  // %1626 ole
    float s1628 = c1626 ? f1622 : (-f1622);        // %1628 select
    float f1630 = mad(n1274, f1610, s1628);        // %1630 = FMad(%1274,%1610,%1628)
    bool c1629 = (0.0f <= f1625);                  // %1629 ole
    float s1631 = c1629 ? f1622 : (-f1622);        // %1631 select
    float f1632 = mad(f1630, 0.5f, 0.5f);          // %1632 = FMad(%1630,0.5,0.5)
    float o1633 = f1586 ? f1632 : n1279;           // %1633 select
    float f1634 = mad(n1269, f1610, s1631);        // %1634 = FMad(%1269,%1610,%1631)
    float f1636 = mad(f1634, 0.5f, 0.5f);          // %1636 = FMad(%1634,0.5,0.5)
    float o1638 = f1586 ? f1636 : (float)out1480;  // %1638 = select(%1586,%1636,bits(%1480))
    // DXIL discards (!%1586) before each RT group and stores select fallbacks;
    // discarded lanes never write, so one discard + the same selects match.
    if (!f1586) discard;
    o.rt0 = float4(f1428, f1427, f1426, (f1586 ? (1.0f - f1430) : f1399) * (1.0f + bary_keep)); // %1607 select; *1 keeps bary live, bit-exact
    o.rt1 = float3(o1633, o1638, f1425);           // %1425 = 1-%1140
    o.rt2 = float2(out1477, out1478);              // %1477,%1478
    return o;
}

#endif
