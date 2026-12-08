// 0184869d6e47e5fa, compute: volumetric atmosphere / fog / cloud-shadow raymarcher and froxel integrator.
// NumThreads=(8, 4, 1) (32-thread group; wave-size agnostic: 0 wave ops, 0 barriers, 0 groupshared, 0 atomics).
//
// Register-pressure-aware architecture (wave32 and wave64 neutral):
//   1. Keeps only compact buffer handles/bases and live accumulators across loop phases; reads
//      single-use constant-buffer structs on demand from already-open CB views (constant-cache
//      broadcast, minimizing cross-phase register pressure and scratch spill).
//   2. Eliminates 100% of 64-bit integer ops (x/3 magic multiplies -> u/3u; 7x 64-bit shift-trunc
//      inline constant-table lookups -> exact 32-bit equivalents) and drops Int64 & Wave requirement bits.
//   3. Collapses 4x duplicated 16-branch CSM cascade selectors into a sequential helper
//      `select_csm_cascade()` and replaces the 28-instruction IEEE classifier (mask=516) with an
//      exact `-inf -> +inf` flip.
//   4. Preserves view_heap_layout.hlsli dual-heap bounds (1M + 2M), the exact 70-dword inline
//      program constant table, and all mul_legacy NaN guards on unguarded reciprocals, HDR
//      radiance/scatter products, and log2(0) boundaries.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };   // ud[1].x = table A, .y = table B, .w = tile base

ByteAddressBuffer g_tables : register(t252, space1);
ByteAddressBuffer g_shifts : register(t253, space1);

SamplerState           g_s0 : register(s0, space0);
SamplerState           g_s1 : register(s1, space0);
SamplerState           g_s2 : register(s2, space0);
SamplerState           g_s3 : register(s3, space0);
SamplerState           g_s4 : register(s4, space0);
SamplerState           g_s5 : register(s5, space0);
SamplerComparisonState g_s6 : register(s6, space0);

ByteAddressBuffer       heap_bab(uint i)     { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Buffer<float4>          heap_buf(uint i)     { Buffer<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture1D<float4>       heap_tex1d(uint i)   { Texture1D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4>       heap_tex2d(uint i)   { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2D<uint4>        heap_tex2du(uint i)  { Texture2D<uint4> r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4>  heap_tex2da(uint i)  { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture3D<float4>       heap_tex3d(uint i)   { Texture3D<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float4>     heap_rw2d(uint i)    { RWTexture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture3D<float4>     heap_rw3d(uint i)    { RWTexture3D<float4> r = ResourceDescriptorHeap[i]; return r; }

uint table_word(uint base, uint off) { return g_tables.Load(((base + off) >> 5u) << 2u); }
uint table_slot(uint base, uint off) { return min(table_word(base, off), NULL_SLOT); }

ByteAddressBuffer open_cb(uint table_base, uint table_off, out uint byte_base)
{
    uint w = table_word(table_base, table_off);
    bool hi = (w >> 31u) != 0u;
    byte_base = min(hi ? (w << 4u) : 0u, 2147418112u);
    return heap_bab(min(hi ? HEAP_VIEW_SLOT : w, NULL_SLOT));
}

ByteAddressBuffer open_raw(uint table_base, uint table_off, out uint byte_base)
{
    uint w = table_word(table_base, table_off);
    bool hi = (w >> 31u) != 0u;
    uint shift = hi ? (w << 4u) : g_shifts.Load(min(w, 2097151u) << 2u);
    byte_base = min(shift, 2147418112u);
    return heap_bab(min(hi ? HEAP_VIEW_SLOT : w, NULL_SLOT));
}

float  ld1(ByteAddressBuffer b, uint base, uint off)  { return asfloat(b.Load(base + off)); }
uint   ld1u(ByteAddressBuffer b, uint base, uint off) { return b.Load(base + off); }
float2 ld2(ByteAddressBuffer b, uint base, uint off)  { return asfloat(b.Load2(base + off)); }
uint2  ld2u(ByteAddressBuffer b, uint base, uint off) { return b.Load2(base + off); }
float3 ld3(ByteAddressBuffer b, uint base, uint off)  { return asfloat(b.Load3(base + off)); }
uint3  ld3u(ByteAddressBuffer b, uint base, uint off) { return b.Load3(base + off); }
float4 ld4(ByteAddressBuffer b, uint base, uint off)  { return asfloat(b.Load4(base + off)); }

float mul_legacy(float a, float b)
{
    return (min(abs(a), abs(b)) == 0.0f) ? 0.0f : (a * b);
}

float3 mul_legacy_s3(float s, float3 v)
{
    float as = abs(s);
    return float3(
        (min(as, abs(v.x)) == 0.0f) ? 0.0f : (s * v.x),
        (min(as, abs(v.y)) == 0.0f) ? 0.0f : (s * v.y),
        (min(as, abs(v.z)) == 0.0f) ? 0.0f : (s * v.z));
}

float3 mul_legacy_v3(float3 a, float3 b)
{
    return float3(mul_legacy(a.x, b.x), mul_legacy(a.y, b.y), mul_legacy(a.z, b.z));
}

float med3_f32(float x, float a, float b)
{
    return max(min(x, a), min(max(x, a), b));
}

// Exact 70-dword (280-byte) PC-relative constant table from the original shader binary.
// Words [0..3]: 4-frame blue-noise temporal phase sequence (0, 2, 1, 3).
// Words [4..27]: 8x float3 octant offsets (0.0 / 0.5) for 3D detail-noise erosion.
// Words [28..69]: trailing alignment and program-end words preserved verbatim for exact clamping.
static const uint k_code_table[70] = {
    0x00000000u, 0x00000002u, 0x00000001u, 0x00000003u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x3f000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x3f000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x3f000000u, 0x3f000000u, 0x3f000000u, 0x00000000u, 0x3f000000u, 0x00000000u,
    0x3f000000u, 0x00000000u, 0x3f000000u, 0x3f000000u, 0x3f000000u, 0x3f000000u, 0x3f000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0xbf810000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u,
    0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u,
    0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u,
    0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u,
    0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u,
    0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u
};

// Exact 32-bit match for the translated `(zext(i) << 2) + bias` dword load clamped to [0, 69].
uint code_table_load_u32(int idx, uint byte_bias)
{
    uint elem = (((uint(idx) << 2u) + byte_bias) >> 2u);
    return k_code_table[min(elem, 69u)];
}

float code_table_load_f32(int idx, uint byte_bias)
{
    return asfloat(code_table_load_u32(idx, byte_bias));
}

void ray_sphere_intersect(float3 o, float3 d, float r, float dd, float inv_2dd, bool dd_nonzero,
                          out float t_lo, out float t_hi, out bool hit)
{
    float b = 2.0f * dot(o, d);
    float c = dot(o, o) - (r * r);
    float disc = mad(b, b, -(c * (4.0f * dd)));
    hit = dd_nonzero && !(disc < 0.0f);
    float s = sqrt(disc);
    t_lo = mul_legacy(-b - s, inv_2dd);
    t_hi = mul_legacy(s - b, inv_2dd);
}

struct CsmSelect
{
    uint   cascade;
    float3 uvz;
    float  metric;
};

float csm_cascade_metric(float3 p, bool z_clamp)
{
    float m = max(abs(p.x), abs(p.y));
    float mz = max(0.0f, abs(p.z - 0.5f) - 0.400000006f) * 5.00000048f;
    return z_clamp ? max(mz, m) : m;
}

CsmSelect select_csm_cascade(
    float3 ls, ByteAddressBuffer cb_csm, uint csm_b,
    float thresh, bool z_clamp, bool csm0_en, bool need_c3_metric)
{
    uint   ci;
    float3 p_sel;
    float  m_sel;

    // Sequential cascade evaluation keeps only 1 float3 live (3 registers instead of 12)
    // and skips higher-cascade CB loads on early hits.
    float3 p = mad(ld3(cb_csm, csm_b, 144u), ls, ld3(cb_csm, csm_b, 208u));
    float  m = csm_cascade_metric(p, z_clamp);
    if ((thresh > m) && csm0_en)
    {
        ci = 0u; p_sel = p; m_sel = m;
    }
    else
    {
        p = mad(ld3(cb_csm, csm_b, 160u), ls, ld3(cb_csm, csm_b, 224u));
        m = csm_cascade_metric(p, z_clamp);
        if (thresh > m)
        {
            ci = 1u; p_sel = p; m_sel = m;
        }
        else
        {
            p = mad(ld3(cb_csm, csm_b, 176u), ls, ld3(cb_csm, csm_b, 240u));
            m = csm_cascade_metric(p, z_clamp);
            if (thresh > m)
            {
                ci = 2u; p_sel = p; m_sel = m;
            }
            else
            {
                p = mad(ld3(cb_csm, csm_b, 192u), ls, ld3(cb_csm, csm_b, 256u));
                ci = 3u; p_sel = p; m_sel = need_c3_metric ? csm_cascade_metric(p, z_clamp) : 0.0f;
            }
        }
    }

    CsmSelect r;
    r.cascade = ci;
    r.uvz = float3(0.5f + p_sel.x, 0.25f * ((float(ci) + 0.5f) + p_sel.y), p_sel.z);
    r.metric = m_sel;
    return r;
}

[numthreads(8, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint table_a = ud[1].x;
    const uint table_b = ud[1].y;
    const uint tile_id = gid.x + ud[1].w;

    // Core CB views (kept compact; cb_proj/cb_cam/cb_atm/cb_sun/cb_env stay outside loop live-range).
    uint vol_b, cam_b, glo_b, proj_b, frox_b, atm_b;
    ByteAddressBuffer cb_vol  = open_cb(table_a, 3232u, vol_b);
    ByteAddressBuffer cb_cam  = open_raw(table_b, 64u, cam_b);
    ByteAddressBuffer cb_glo  = open_raw(table_a, 288u, glo_b);
    ByteAddressBuffer cb_proj = open_cb(table_b, 640u, proj_b);
    ByteAddressBuffer cb_frox = open_raw(table_a, 256u, frox_b);
    ByteAddressBuffer cb_atm  = open_cb(table_a, 3168u, atm_b);

    uint3 vol_hdr = ld3u(cb_vol, vol_b, 2412u);

    // Decode work tile -> 2D half-res pixel coordinate (px, py).
    uint tile_idx = min(((vol_hdr.y * vol_hdr.z) << 3u) + tile_id, 134217727u);
    uint packed_xy = asuint(heap_buf(table_slot(table_b, 32u)).Load(tile_idx).x);
    uint px = ((packed_xy << 3u) & 2040u) + gtid.x;
    uint py = (((packed_xy >> 8u) & 255u) << 2u) + gtid.y;

    // Load half-res depth/subpixel-id and 3x3 neighborhood max depth for froxel cell ownership.
    Texture2D<float4> tex_depth_sub = heap_tex2d(table_slot(table_b, 160u));
    float2 center_ds = tex_depth_sub.Load(int3(px, py, 0)).xy;
    float center_depth = center_ds.y;

    bool is_froxel_owner;
    {
        uint bx = (px / 3u) * 3u;
        uint by = (py / 3u) * 3u;
        float max_d = 0.0f;
        max_d = max(max_d, tex_depth_sub.Load(int3(bx + 0u, by + 0u, 0)).y);
        max_d = max(max_d, tex_depth_sub.Load(int3(bx + 1u, by + 0u, 0)).y);
        max_d = max(max_d, tex_depth_sub.Load(int3(bx + 2u, by + 0u, 0)).y);
        max_d = max(max_d, tex_depth_sub.Load(int3(bx + 0u, by + 1u, 0)).y);
        max_d = max(max_d, tex_depth_sub.Load(int3(bx + 1u, by + 1u, 0)).y);
        max_d = max(max_d, tex_depth_sub.Load(int3(bx + 2u, by + 1u, 0)).y);
        max_d = max(max_d, tex_depth_sub.Load(int3(bx + 0u, by + 2u, 0)).y);
        max_d = max(max_d, tex_depth_sub.Load(int3(bx + 1u, by + 2u, 0)).y);
        max_d = max(max_d, tex_depth_sub.Load(int3(bx + 2u, by + 2u, 0)).y);
        is_froxel_owner = (center_depth == max_d);
    }

    // Pack px(12b) | py(12b) | is_froxel_owner(b24) | split_valid(b25) | hit_split(b26) | stop_flag(b27)
    // into a single cross-loop register (px <= 2047, py <= 1023).
    uint state_bits = (px & 4095u) | ((py & 4095u) << 12u) | (is_froxel_owner ? (1u << 24u) : 0u);

    uint sub_id = uint(center_ds.x);
    uint fx = (px << 1u) | ((sub_id == 1u || sub_id == 2u) ? 1u : 0u);
    uint fy = (py << 1u) | ((sub_id == 2u || sub_id == 3u) ? 1u : 0u);

    float2 inv_full_res = ld2(cb_vol, vol_b, 432u);
    float2 uv = float2((float(fx) + 0.5f) * inv_full_res.x, (float(fy) + 0.5f) * inv_full_res.y);

    float2 ndc = float2(mad(uv.x, 2.0f, -1.0f), mad(uv.y, -2.0f, 1.0f));
    float3 cam_col0 = ld3(cb_cam, cam_b, 16u);
    float3 cam_col1 = ld3(cb_cam, cam_b, 28u);
    float3 cam_col2 = ld3(cb_cam, cam_b, 40u);
    float3 rd = float3(
        mad(cam_col0.x, ndc.x, mad(ndc.y, cam_col0.y, cam_col0.z)),
        mad(cam_col1.x, ndc.x, mad(ndc.y, cam_col1.y, cam_col1.z)),
        mad(cam_col2.x, ndc.x, mad(ndc.y, cam_col2.y, cam_col2.z)));

    // Optional near-plane start distance via tile bitmask at table A +2272.
    float2 cam_tile_scl = ld2(cb_cam, cam_b, 68u);
    uint2  mask_dim     = ld2u(cb_glo, glo_b, 900u);
    uint mx = min(mask_dim.x - 1u, uint(uv.x * cam_tile_scl.x));
    uint my_raw = uint(uv.y * cam_tile_scl.y);
    uint my = min(mask_dim.y - 1u, my_raw >> 4u);
    uint tile_mask = heap_tex2du(table_slot(table_a, 2272u)).Load(int3(mx, my, 0)).x;

    float ray_start = 0.0f;
    if ((tile_mask & (1u << (my_raw & 15u))) != 0u)
    {
        float4 g = heap_tex2d(table_slot(table_b, 128u)).GatherRed(g_s0, uv);
        float gmin = min(min(g.x, g.y), min(g.z, g.w));
        if (gmin > 0.0f)
        {
            float2 cam_d = ld2(cb_cam, cam_b, 8u);
            ray_start = max(0.0f, mul_legacy(cam_d.x, 1.0f / ((cam_d.y + 1.0f) - gmin)));
        }
    }

    // Ray-sphere intersections against outer cloud shell and planet surface.
    float3 cam_origin = ld3(cb_proj, proj_b, 192u);
    float  cam_far_56 = ld1(cb_cam, cam_b, 56u);
    float  rd_len2 = dot(rd, rd);
    float  ray_far;
    {
        float3 cam_neg  = -cam_origin;
        float4 frox_592 = ld4(cb_frox, frox_b, 592u);
        float3 vol_992  = ld3(cb_vol, vol_b, 992u);
        float3 vol_2324 = ld3(cb_vol, vol_b, 2324u);
        float4 atm_32   = ld4(cb_atm, atm_b, 32u);
        bool   rd_nz    = (rd_len2 != 0.0f);
        float  inv_2dd  = 1.0f / (rd_len2 + rd_len2);

        float t1_lo, t1_hi; bool hit1;
        ray_sphere_intersect(
            float3(cam_neg.x - frox_592.z, cam_neg.y - frox_592.w, cam_neg.z + vol_2324.y),
            rd, vol_992.y + vol_2324.y, rd_len2, inv_2dd, rd_nz, t1_lo, t1_hi, hit1);
        if (!hit1) { t1_lo = -1.0f; t1_hi = -1.0f; }

        float t2_lo_km, t2_hi_km; bool hit2;
        ray_sphere_intersect(
            float3(0.00100000005f * cam_neg.x - atm_32.y,
                   0.00100000005f * cam_neg.y - atm_32.z,
                   atm_32.x + (0.00100000005f * cam_neg.z - atm_32.w)),
            rd, atm_32.x, rd_len2, inv_2dd, rd_nz, t2_lo_km, t2_hi_km, hit2);
        float t2_hi = hit2 ? (1000.0f * t2_hi_km) : -1000.0f;
        float t2_lo = hit2 ? (1000.0f * t2_lo_km) : -1000.0f;

        if ((t2_lo > 0.0f) && (t2_hi > 0.0f) && (center_depth > cam_far_56))
            ray_far = min(center_depth, min(t2_lo, t2_hi));
        else
            ray_far = ((t1_lo > 0.0f) || (t1_hi > 0.0f)) ? min(center_depth, max(t1_lo, t1_hi)) : 0.0f;
    }

    // Blue-noise temporal jitter and occlusion-depth cap.
    uint dith_b;
    ByteAddressBuffer cb_dith = open_cb(table_a, 3200u, dith_b);
    float2 dith_res = ld2(cb_dith, dith_b, 8u);
    float  ray_end = min(ld1(cb_vol, vol_b, 2056u), ray_far);

    float bn_raw = heap_tex2da(table_slot(table_a, 2400u)).Load(int4(fx & 63u, fy & 63u, 0, 0)).x;
    int frame_phase = int(code_table_load_u32(int(ld1(cb_vol, vol_b, 1200u)), 0u));
    float jitter = frac(bn_raw + ((float(frame_phase) == 0.0f) ? 0.0f : (0.25f * float(frame_phase))));
    jitter = (jitter >= 1.0f) ? 0.99999994f : jitter;

    uint occ_x = uint(mul_legacy(dith_res.x, uv.x));
    uint occ_y = uint(mul_legacy(dith_res.y, uv.y));
    float max_density_dist = heap_tex2d(table_slot(table_b, 192u)).Load(int3(occ_x, occ_y, 0)).x;

    // Optional foreground/transparent split depth (flag bit 9 in vol_hdr.x).
    float split_depth = asfloat(0x7fc00000u);
    if ((vol_hdr.x & 512u) != 0u)
    {
        split_depth = heap_tex2d(table_slot(table_b, 256u)).Load(int3(px, py, 0)).x;
        if (asuint(split_depth) != 0xffffffffu)
            state_bits |= (1u << 25u);
    }

    float min_trans_cut = ld1(cb_vol, vol_b, 1048u);

    // Compact raymarch accumulators (single ray_t & step_i replace ray_t/prev_t/final_t/frox_end_t/guard/iter/step_count).
    float3 acc_scatter = 0.0f;
    float3 acc_trans   = 1.0f;
    float3 spl_scatter = 0.0f;
    float3 spl_trans   = 1.0f;
    float  max_dens    = 0.0f;
    float  w_sum       = 0.0f;
    float  wt_sum      = 0.0f;
    float  eff_depth   = ray_start;
    float  ray_t       = ray_start;
    uint   step_i      = 0u;

    if ((min_trans_cut < 1.0f) && (ray_start <= ray_end))
    {
        float3 rd_dir = mul_legacy_s3(rsqrt(rd_len2), rd);
        float3 sun_dir = ld3(cb_vol, vol_b, 1168u);

        // Precompute view-dependent phase scalars once outside the raymarch loop.
        float cos_th = clamp(dot(sun_dir, rd_dir), -1.0f, 1.0f);
        float abs_c = abs(cos_th);
        float ac_poly = mad(abs_c, mad(abs_c, mad(abs_c, -0.0187292993f, 0.0742610022f), -0.212114394f), 1.57072878f);
        float ac_sr = sqrt(1.0f - abs_c);
        float ac_pos = ac_sr * ac_poly;
        float ac_neg = mad(-ac_sr, ac_poly, 3.14159274f);
        float ang_fwd = !(abs_c >= 0.0f) ? ac_neg : ac_pos;
        float ang_full = !((-0.0f) >= cos_th) ? ac_neg : ac_pos;

        uint phase_slot = table_slot(table_a, 1088u);
        float2 vol_1136 = ld2(cb_vol, vol_b, 1136u);
        float3 phase_tex = heap_tex2d(phase_slot).SampleLevel(g_s0, float2((cos_th > 0.0f) ? 0.4375f : 0.5625f, saturate(2.86478901f * ang_fwd)), 0.0f).xyz;
        float3 glory_rgb = mul_legacy_s3((cos_th > 0.0f) ? vol_1136.x : vol_1136.y, phase_tex);
        float phase_v = saturate(1.9098593f * (ang_full - 0.52359879f));

        float c2_p1 = mad(cos_th, cos_th, 1.0f);
        float neg_2c = -(cos_th + cos_th);
        float2 vol_2560_xy = ld2(cb_vol, vol_b, 2560u);
        float atm_g = ld1(cb_atm, atm_b, 108u);
        float gc2 = vol_2560_xy.x * vol_2560_xy.x;
        float ga2 = atm_g * atm_g;
        float phase_ray = 0.0596831031f * c2_p1;
        float phase_mie = mul_legacy(
            mul_legacy(mul_legacy(0.119366206f * (1.0f - ga2), 1.0f / (2.0f + ga2)), c2_p1),
            1.0f / exp2(1.5f * log2(mad(neg_2c, atm_g, 1.0f + ga2))));
        float phase_cld = mul_legacy(vol_2560_xy.y,
            0.0795774683f * mul_legacy(1.0f - gc2, 1.0f / exp2(1.5f * log2(mad(vol_2560_xy.x, neg_2c, 1.0f + gc2)))));

        // Open only cb_csm outside loop (cb_env & cb_sun are opened on demand in Phase 3 to reduce register pressure).
        uint csm_b;
        ByteAddressBuffer cb_csm = open_cb(table_b, 608u, csm_b);

        bool csm_enabled = (ld1u(cb_csm, csm_b, 60u) != 0u);
        float csm_ang_base = 1.0f, csm_ang_scale = 0.0f;
        if (csm_enabled)
        {
            uint view_b;
            ByteAddressBuffer cb_view = open_raw(table_b, 0u, view_b);
            float3 view_fwd = ld3(cb_view, view_b, 272u);
            float v_dot = dot(rd_dir, -view_fwd);
            float ang_t = saturate(1.0f + (-0.318309873f) * mad(mad(v_dot * v_dot, -0.698131025f, -0.872663975f), v_dot, 1.57079637f));
            float max_s_m2 = ld1(cb_vol, vol_b, 2852u) - 2.0f;
            csm_ang_base = mad(ang_t, max_s_m2, 2.0f);
            csm_ang_scale = mad(-ang_t, max_s_m2, -1.0f);
        }

        // Compact uint descriptor slots for the 5 tightly clustered 3D volume fetches.
        // Phase 3 single-use slots (sky_hi/sky_lo/alt1d/gnd2d) are loaded on demand from t252
        // to keep live-range register pressure low across loop phases.
        uint sl_ray3d  = table_slot(table_a, 2784u);
        uint sl_mie3d  = table_slot(table_a, 1280u);
        uint sl_scat3d = table_slot(table_a, 2560u);
        uint sl_ext3d  = table_slot(table_a, 2944u);
        uint sl_amb3d  = table_slot(table_a, 2656u);

        float step_bias = ld1(cb_vol, vol_b, 2324u);
        float step_dt = 0.100000001f;

        for (; step_i < 10000u; )
        {
            float dt = min(step_dt, max(0.00999999978f, ray_end - ray_t));
            float sample_t = min(mad(dt, jitter, ray_t), ray_end);
            float3 rel_p = mad(sample_t, rd, -cam_origin);

            // Phase 1: Cascaded Shadow Map sampling FIRST so its temporary registers are
            // disjoint from fog_rad/fog_s/tot_scat/tot_ext/comb_glory in Phase 2.
            // Pack csm_hit in state_bits bit 29 and above_gnd_vis in bit 28.
            float3 csm_val = 0.0f;
            state_bits = (state_bits & ~(3u << 28u)) | (1u << 28u);
            if (csm_enabled && (sample_t < ld1(cb_vol, vol_b, 2568u)))
            {
                float3 csm_m0 = ld3(cb_csm, csm_b, 0u);
                float3 csm_m1 = ld3(cb_csm, csm_b, 16u);
                float3 csm_m2 = ld3(cb_csm, csm_b, 32u);
                float  border = ld1(cb_csm, csm_b, 376u);
                float  csm_thresh = 0.5f - (border + border);
                bool   csm_zclamp = (ld1u(cb_csm, csm_b, 452u) != 0u);
                bool   csm0_en = (ld1u(cb_glo, glo_b, 1324u) == 0x3f800000u);

                float dist_blend = saturate(0.0714285746f * (ray_t - 16.0f));
                float csm_n = max(1.0f, round(mad(csm_ang_scale, dist_blend, csm_ang_base)));

                if (csm_n > 1.0f)
                {
                    float inv_n = 1.0f / csm_n;
                    float3 p0_w = mad(ray_t, rd, -cam_origin) + cam_origin;
                    float3 d_w  = dt * rd;
                    float3 ls0  = mad(csm_m2, p0_w.z, mad(csm_m1, p0_w.y, csm_m0 * p0_w.x));
                    float3 ls_d = mad(csm_m2, d_w.z,  mad(csm_m1, d_w.y,  csm_m0 * d_w.x));

                    float3 ls_first = mad(jitter * inv_n, ls_d, ls0);
                    CsmSelect s_first = select_csm_cascade(ls_first, cb_csm, csm_b, csm_thresh, csm_zclamp, csm0_en, true);

                    if (!(s_first.uvz.z < 0.0f) && !(s_first.uvz.z > 1.0f) && (abs(s_first.metric) <= 0.5f))
                    {
                        float3 tint = 1.0f;
                        {
                            float3 wp_mid = rel_p + cam_origin;
                            float3 ls_mid = mad(csm_m2, wp_mid.z, mad(csm_m1, wp_mid.y, csm_m0 * wp_mid.x));
                            CsmSelect mid_sel = select_csm_cascade(ls_mid, cb_csm, csm_b, csm_thresh, csm_zclamp, csm0_en, false);
                            if (heap_tex2d(table_slot(table_a, 1600u)).SampleLevel(g_s5, mid_sel.uvz.xy, 0.0f).x < mid_sel.uvz.z)
                                tint = heap_tex2d(table_slot(table_a, 1344u)).SampleLevel(g_s0, mid_sel.uvz.xy, 0.0f).xyz;
                        }

                        float3 ls_last = mad(((csm_n - 1.0f) + jitter) * inv_n, ls_d, ls0);
                        CsmSelect s_last = select_csm_cascade(ls_last, cb_csm, csm_b, csm_thresh, csm_zclamp, csm0_en, false);

                        Texture2D<float4> tex_sh_cmp = heap_tex2d(table_slot(table_a, 640u));
                        float sh_sum = tex_sh_cmp.SampleCmpLevelZero(g_s6, s_first.uvz.xy, s_first.uvz.z);
                        float n_mid = csm_n - 1.0f;
                        if (n_mid > 1.0f)
                        {
                            float inv_mid = 1.0f / n_mid;
                            // Bound inner shadow loops to 4096 iterations (matching translator
                            // LOOP_LIMIT) so malformed runtime constants (e.g. n_mid > 2^24 where
                            // float k += 1.0f would stall) cannot hang.
                            if (s_first.cascade == s_last.cascade)
                            {
                                float3 d_uvz = s_last.uvz - s_first.uvz;
                                for (uint ki = 1u; (ki <= 4096u) && (float(ki) < n_mid); ++ki)
                                {
                                    float3 u = mad(float(ki) * inv_mid, d_uvz, s_first.uvz);
                                    sh_sum += tex_sh_cmp.SampleCmpLevelZero(g_s6, u.xy, u.z);
                                }
                            }
                            else
                            {
                                float3 ls_span = (n_mid * inv_n) * ls_d;
                                for (uint ki = 1u; (ki <= 4096u) && (float(ki) < n_mid); ++ki)
                                {
                                    float3 ls_k = mad(float(ki) * inv_mid, ls_span, ls_first);
                                    CsmSelect sk = select_csm_cascade(ls_k, cb_csm, csm_b, csm_thresh, csm_zclamp, csm0_en, false);
                                    sh_sum += tex_sh_cmp.SampleCmpLevelZero(g_s6, sk.uvz.xy, sk.uvz.z);
                                }
                            }
                        }
                        sh_sum += tex_sh_cmp.SampleCmpLevelZero(g_s6, s_last.uvz.xy, s_last.uvz.z);
                        csm_val = (sh_sum * inv_n) * tint;
                        state_bits |= (1u << 29u);
                    }
                }
                else
                {
                    float3 wp_mid = rel_p + cam_origin;
                    float3 ls_mid = mad(csm_m2, wp_mid.z, mad(csm_m1, wp_mid.y, csm_m0 * wp_mid.x));
                    CsmSelect mid_sel = select_csm_cascade(ls_mid, cb_csm, csm_b, csm_thresh, csm_zclamp, csm0_en, true);
                    if (!(mid_sel.uvz.z < 0.0f) && !(mid_sel.uvz.z > 1.0f) && (abs(mid_sel.metric) <= 0.5f))
                    {
                        state_bits |= (1u << 29u);
                        float2 sh_rng = heap_tex2d(table_slot(table_a, 2144u)).SampleLevel(g_s5, mid_sel.uvz.xy, 0.0f).xy;
                        if (mid_sel.uvz.z > sh_rng.y)
                        {
                            csm_val = 0.0f;
                        }
                        else
                        {
                            float3 tint = 1.0f;
                            if (heap_tex2d(table_slot(table_a, 1600u)).SampleLevel(g_s5, mid_sel.uvz.xy, 0.0f).x < mid_sel.uvz.z)
                                tint = heap_tex2d(table_slot(table_a, 1344u)).SampleLevel(g_s0, mid_sel.uvz.xy, 0.0f).xyz;
                            if (mid_sel.uvz.z < sh_rng.x)
                                csm_val = tint;
                            else
                                csm_val = heap_tex2d(table_slot(table_a, 640u)).SampleCmpLevelZero(g_s6, mid_sel.uvz.xy, mid_sel.uvz.z) * tint;
                        }
                    }
                }
            }

            // Phase 2: Atmosphere / volume / ground-fog / haze density and extinction.
            float3 vol_992 = ld3(cb_vol, vol_b, 992u);
            float  planet_r_m = ld1(cb_vol, vol_b, 2328u);
            float2 frox_xy = ld2(cb_frox, frox_b, 600u);
            float  r_m = length(float3(rel_p.x - frox_xy.x, rel_p.y - frox_xy.y, rel_p.z + planet_r_m));
            float  alt_m = r_m - planet_r_m;
            float  cloud_h = saturate((alt_m - vol_992.x) * vol_992.z);

            float horizon_vis, vol_scale;
            {
                uint atm_b_loc;
                ByteAddressBuffer cb_atm_loc = open_cb(table_a, 3168u, atm_b_loc);
                float atm_r_km = ld1(cb_atm_loc, atm_b_loc, 32u);
                float3 p_km = float3(0.00100000005f * rel_p.x, 0.00100000005f * rel_p.y, mad(0.00100000005f, rel_p.z, atm_r_km));
                float r_km = length(p_km);
                if ((atm_r_km + 0.0500000007f) >= r_km)
                {
                    float clamped_alt = med3_f32(r_km - atm_r_km, 0.0500000007f, ld1(cb_atm_loc, atm_b_loc, 80u) - atm_r_km);
                    p_km = mul_legacy_s3(atm_r_km + clamped_alt, mul_legacy_s3(1.0f / r_km, p_km));
                }
                float sun_proj = dot(sun_dir, p_km);
                float3 perp = mad(-sun_proj, sun_dir, p_km);
                horizon_vis = max((sun_proj > 0.0f) ? 1.0f : 0.0f, saturate(length(perp) + (1.0f - atm_r_km)));

                float3 atm_180 = ld3(cb_atm_loc, atm_b_loc, 180u);
                float2 atm_192 = ld2(cb_atm_loc, atm_b_loc, 192u);
                float3 atm_224 = ld3(cb_atm_loc, atm_b_loc, 224u);
                float dist_u = saturate(atm_224.x * sample_t);
                float gain_num = atm_180.z * (atm_180.y - dist_u);
                float gain_curve;
                if (atm_180.y > dist_u)
                    gain_curve = mul_legacy(atm_180.y * dist_u, 1.0f / (gain_num + dist_u));
                else
                    gain_curve = mad((1.0f - atm_180.y) * (dist_u - 1.0f), 1.0f / ((1.00000095f - dist_u) - gain_num), 1.0f);
                vol_scale = (9.99999975e-05f * mad(atm_180.x - 1.0f, saturate(gain_curve), 1.0f))
                          * mad(atm_192.y - atm_192.x, saturate(mad(r_m, atm_224.y, atm_224.z)), atm_192.x);
            }

            // Staged 3D volume fetches: retire v_ray/v_mie/v_amb into fog_rad before fetching v_scat/v_ext.
            float3 uvw3d = float3(uv, sqrt(mul_legacy(ld1(cb_vol, vol_b, 2060u), sample_t)));
            float3 fog_rad;
            {
                float3 fog_in = mul_legacy_s3(phase_ray, heap_tex3d(sl_ray3d).SampleLevel(g_s1, uvw3d, 0.0f).xyz);
                fog_in += mul_legacy_s3(phase_mie, heap_tex3d(sl_mie3d).SampleLevel(g_s1, uvw3d, 0.0f).xyz);
                fog_in = mad(fog_in, horizon_vis, heap_tex3d(sl_amb3d).SampleLevel(g_s1, uvw3d, 0.0f).xyz);
                fog_rad = mul_legacy_s3(vol_scale, mul_legacy_v3(ld3(cb_vol, vol_b, 2592u), fog_in));
            }
            float3 fog_s  = mul_legacy_s3(vol_scale, heap_tex3d(sl_scat3d).SampleLevel(g_s1, uvw3d, 0.0f).xyz);
            float3 fog_e  = mul_legacy_s3(vol_scale, heap_tex3d(sl_ext3d).SampleLevel(g_s1, uvw3d, 0.0f).xyz);
            float  fog_max_s = max(fog_s.x, max(fog_s.y, fog_s.z));

            // Ground / low-altitude fog layer.
            float3 layer_ext  = fog_e;
            float3 layer_scat = 0.0f;
            float3 layer_glory = 0.0f;
            float2 layer_det  = 0.0f;
            float  layer_max_s = 0.0f;

            if (rel_p.z < ld1(cb_glo, glo_b, 1756u))
            {
                float2 warp_p = ld2(cb_vol, vol_b, 2624u);
                float warp_amp = ld1(cb_vol, vol_b, 1980u) * saturate(mad(sample_t, warp_p.x, warp_p.y));
                float2 warp_xy = 0.0f;
                if (warp_amp > 0.0f)
                {
                    float3 w_off = ld3(cb_vol, vol_b, 2032u);
                    float  w_scl = ld1(cb_vol, vol_b, 2648u);
                    warp_xy = warp_amp * (heap_tex3d(table_slot(table_a, 768u)).SampleLevel(g_s2, mad(w_scl, rel_p, w_off), 0.0f).xy - 0.5f);
                }
                float3 wp = float3(rel_p.x + warp_xy.x, rel_p.y + warp_xy.y, rel_p.z + warp_xy.x);
                float2 hm_scl = ld2(cb_vol, vol_b, 528u);
                float2 hm_off = ld2(cb_vol, vol_b, 544u);
                float3 hm = heap_tex2d(table_slot(table_a, 800u)).SampleLevel(
                    g_s3, float2(mad(hm_scl.x, wp.x, hm_off.x), mad(-hm_scl.y, wp.y, 1.0f - hm_off.y)), 0.0f).xyz;

                if (ray_t > cam_far_56)
                {
                    if ((hm.y > 0.0f) && (wp.z < hm.y))
                        state_bits |= (1u << 27u);
                    else
                        state_bits &= ~(1u << 27u);
                }
                if (rel_p.z < (hm.y - ld1(cb_vol, vol_b, 2864u)))
                    state_bits &= ~(1u << 28u);

                float gnd_dens = saturate((hm.x - wp.z) / (ld1(cb_vol, vol_b, 2684u) + 1.00000001e-07f)) * hm.z;
                if (gnd_dens > 0.0f)
                {
                    layer_scat = gnd_dens * ld3(cb_vol, vol_b, 816u);
                    layer_ext  = mad(ld3(cb_vol, vol_b, 912u), gnd_dens, layer_ext);
                    layer_max_s = max(layer_scat.x, max(layer_scat.y, layer_scat.z));
                    layer_glory = layer_max_s * ld3(cb_vol, vol_b, 624u);
                    layer_det   = layer_max_s * ld2(cb_vol, vol_b, 720u);
                }
            }

            // Height-dependent atmospheric haze layer.
            float3 vol_1056 = ld3(cb_vol, vol_b, 1056u);
            float3 vol_1072 = ld3(cb_vol, vol_b, 1072u);
            float h_t0 = saturate(1.0f - (alt_m - vol_1056.x) * vol_1056.y);
            float h_t1 = saturate(1.0f - (alt_m - vol_1072.x) * vol_1072.y);
            float haze_d = mad(vol_1072.z, h_t1 * h_t1 * h_t1, vol_1056.z * (h_t0 * h_t0 * h_t0));

            float3 vol_800 = ld3(cb_vol, vol_b, 800u);
            float3 haze_s = haze_d * vol_800;
            float  haze_max_s = max(haze_s.x, max(haze_s.y, haze_s.z));
            float3 tot_ext  = mad(ld3(cb_vol, vol_b, 896u), haze_d, layer_ext);
            float3 tot_scat = mad(vol_800, haze_d, layer_scat);
            float  comb_max_s = haze_max_s + layer_max_s;
            float2 comb_det   = mad(ld2(cb_vol, vol_b, 704u), haze_max_s, layer_det);
            float3 comb_glory = mad(ld3(cb_vol, vol_b, 608u), haze_max_s, layer_glory);

            float2 vol_1152 = ld2(cb_vol, vol_b, 1152u);
            float4 vol_496  = ld4(cb_vol, vol_b, 496u);
            float4 vol_512  = ld4(cb_vol, vol_b, 512u);
            float total_d = comb_max_s + fog_max_s;
            float g_acc   = mad(vol_1152.y, comb_max_s, vol_1152.x * fog_max_s);
            float det_w   = vol_512.w * comb_max_s;
            float base_occ = 1.0f;
            if (total_d > 0.0f)
            {
                float inv_td = 1.0f / total_d;
                g_acc      = mul_legacy(inv_td, g_acc);
                base_occ   = mul_legacy(inv_td, total_d);
                det_w      = mul_legacy(inv_td, det_w);
                comb_det   = float2(mul_legacy(inv_td, comb_det.x), mul_legacy(inv_td, comb_det.y));
                comb_glory = mul_legacy_s3(inv_td, comb_glory);
            }

            // Optional 3D animated detail-noise erosion.
            float det_fade = saturate(mad(vol_496.x, ray_t, vol_496.y));
            if ((det_fade < 1.0f) && (comb_det.x != 0.0f) && (comb_det.y != 0.0f))
            {
                float2 det_scl = ld2(cb_vol, vol_b, 488u);
                float3 wp_s = float3(det_scl.x * rel_p.x, det_scl.x * rel_p.y, det_scl.y * rel_p.z);
                float3 drift = det_w * vol_512.xyz;
                int det_base = asint(vol_496.z) * 3;
                float3 det_off0 = float3(code_table_load_f32(det_base + 0, 16u), code_table_load_f32(det_base + 1, 16u), code_table_load_f32(det_base + 2, 16u));
                float3 det_off1 = float3(code_table_load_f32(det_base + 3, 16u), code_table_load_f32(det_base + 4, 16u), code_table_load_f32(det_base + 5, 16u));

                Texture3D<float4> tex_det3d = heap_tex3d(table_slot(table_a, 1376u));
                float n0 = tex_det3d.SampleLevel(g_s4, mad(det_off0, det_w, mad(wp_s, 4.0f, -(vol_496.w * drift))), 0.0f).x;
                float n1 = tex_det3d.SampleLevel(g_s4, mad(det_off1, det_w, mad(wp_s, 4.0f, -((vol_496.w - 1.0f) * drift))), 0.0f).x;
                float ns = saturate((mad(vol_496.w, n1 - n0, n0 - comb_det.x)) / comb_det.y);
                float ss = ns * ns * mad(-2.0f, ns, 3.0f);
                float erode = mad(mad(-(ns * ns), mad(-2.0f, ns, 3.0f), 1.0f), det_fade, ss);

                tot_scat *= erode;
                tot_ext  *= erode;
            }

            // Finalize sun_vis immediately (retiring csm_val & bit29) and evaluate cloud shadow.
            float2 vol_2968 = ld2(cb_vol, vol_b, 2968u);
            float  csm_fade = saturate(mad(ray_t, vol_2968.x, vol_2968.y)) * base_occ;
            float3 shadow_rgb = csm_enabled ? (((state_bits & (1u << 29u)) != 0u) ? csm_val : float3(base_occ, base_occ, base_occ))
                                            : float3(csm_fade, csm_fade, csm_fade);
            float3 sun_vis = mad(ld1(cb_vol, vol_b, 2572u), shadow_rgb - csm_fade, csm_fade);

            float cld_shadow;
            {
                float3 world_p = rel_p + cam_origin;
                float4 r0 = ld4(cb_csm, csm_b, 528u);
                float4 r1 = ld4(cb_csm, csm_b, 544u);
                float4 r2 = ld4(cb_csm, csm_b, 560u);
                float3 csh_uvz = float3(dot(r0.xyz, world_p) + r0.w, dot(r1.xyz, world_p) + r1.w, dot(r2.xyz, world_p) + r2.w);
                float2 csh_ndc = mad(csh_uvz.xy, 2.0f, -1.0f);
                float csh_edge = 1.0f;
                float3 csh_smp = 0.0f;
                if ((abs(csh_ndc.x) <= 1.0f) && (abs(csh_ndc.y) <= 1.0f))
                {
                    csh_smp = heap_tex2d(table_slot(table_a, 2048u)).SampleLevel(g_s0, csh_uvz.xy, 1.0f).xyz;
                    csh_edge = saturate(10.0f * (max(abs(csh_ndc.x), abs(csh_ndc.y)) - 0.899999976f));
                }
                float2 vol_1092 = ld2(cb_vol, vol_b, 1092u);
                float cld_trans = saturate(exp2(-1.44269502f * min(csh_smp.z, max(0.0f, mad(csh_smp.y, csh_uvz.z, -csh_smp.x)))) + vol_1092.x);
                cld_shadow = mad(vol_1092.y - cld_trans, csh_edge, cld_trans);
            }

            // Retire fog_rad immediately into fog_sun.
            float glo_clamp = ld1(cb_glo, glo_b, 1224u);
            float3 fog_sun = saturate(1.33333337f * (cld_shadow - 0.25f)) * mul_legacy_v3(fog_rad, sun_vis);
            fog_sun = float3(
                med3_f32(fog_sun.x, 0.0f, glo_clamp),
                med3_f32(fog_sun.y, 0.0f, glo_clamp),
                med3_f32(fog_sun.z, 0.0f, glo_clamp));

            // Phase 3: Sky / ambient irradiance + 3D GI probe blend, staged to minimize peak registers.
            float  above_gnd_vis = ((state_bits & (1u << 28u)) != 0u) ? 1.0f : 0.0f;
            float3 amb_base, amb_fog;
            float  amb_len;
            {
                uint env_b;
                ByteAddressBuffer cb_env = open_raw(table_a, 192u, env_b);
                float3 frox_1996 = ld3(cb_frox, frox_b, 1996u);
                float2 sky_uv = mad(frox_1996.z, (rel_p.xy + cam_origin.xy), frox_1996.xy);
                float3 sky_hi = heap_tex2da(table_slot(table_a, 992u)).SampleLevel(g_s0, float3(sky_uv, 0.0f), 0.0f).xyz;
                float3 sky_lo = heap_tex2da(table_slot(table_a, 1152u)).SampleLevel(g_s0, float3(sky_uv, 0.0f), 0.0f).xyz;

                float env_8 = ld1(cb_env, env_b, 8u);
                float h_blend = saturate(ld1(cb_vol, vol_b, 2156u) * rel_p.z);
                float3 sky_b = mul_legacy_s3(env_8, 0.886227548f * sky_lo);
                float3 sky_d = mul_legacy_s3(env_8, 0.886227548f * (sky_hi - sky_lo));
                float3 sky_col = mad(sky_d, h_blend, sky_b);
                float3 amb_irrad = base_occ * sky_col;
                amb_len = length(amb_irrad);

                float2 frox_1024 = ld2(cb_frox, frox_b, 1024u);
                float gi_z = frox_1024.x * log2(mad(frox_1024.y, sample_t, 1.0f));
                if (gi_z < 1.0f)
                {
                    float inv_gi_n = 1.0f / float(ld1u(cb_frox, frox_b, 1012u));
                    float env_0 = ld1(cb_env, env_b, 0u);
                    float gi_w = saturate(19.9999962f * (gi_z - 0.949999988f));
                    float3 gi_s = max(0.0f, 0.886227548f * heap_tex3d(table_slot(table_a, 2528u)).SampleLevel(g_s0, float3(uv, max(0.0f, gi_z - inv_gi_n)), 0.0f).xyz);
                    amb_irrad = base_occ * mad(mad(-env_0, gi_s, sky_col), gi_w, mul_legacy_s3(env_0, gi_s));
                }

                amb_base = (ld1(cb_vol, vol_b, 2584u) * above_gnd_vis) * amb_irrad;
                amb_fog  = ld1(cb_vol, vol_b, 2604u) * amb_base;
            }

            // Ground bounce texture first so gnd_lit retires into fog_sc_part & gnd_csm before sun/phase/glory.
            float  csm_occ = csm_enabled ? 1.0f : base_occ;
            float3 fog_sc_part, gnd_csm;
            {
                float4 vol_2224 = ld4(cb_vol, vol_b, 2224u);
                float3 vol_2196 = ld3(cb_vol, vol_b, 2196u);
                float4 vol_2240 = ld4(cb_vol, vol_b, 2240u);
                float gnd_lod = max(0.0f, ld1(cb_vol, vol_b, 2380u) + 1.0f + log2(mul_legacy(rel_p.z, 1.0f / ld1(cb_vol, vol_b, 2216u))));
                float3 gnd_tex = heap_tex2d(table_slot(table_a, 2112u)).SampleLevel(g_s3, mad(vol_2224.zw, rel_p.xy, vol_2224.xy), gnd_lod).xyz;
                float gnd_alt_att = exp2(mul_legacy(vol_2196.z, log2(saturate(1.0f - mad(vol_2196.y, rel_p.z, vol_2196.x)))));
                float gnd_dist_w = mad(vol_2240.w - vol_2240.z, saturate(mad(length(rel_p + cam_origin), vol_2240.x, vol_2240.y)), vol_2240.z);
                float3 gnd_lit = (gnd_dist_w * gnd_alt_att) * mad(ld3(cb_vol, vol_b, 2176u), gnd_tex, ld3(cb_vol, vol_b, 2884u));

                float4 vol_2256 = ld4(cb_vol, vol_b, 2256u);
                if (vol_2256.z != -1.0f)
                {
                    float u = saturate(mad(vol_2256.z, length(rel_p.xy - vol_2256.xy), -vol_2256.w) / (1.0f - vol_2256.w));
                    gnd_lit *= mad(u * u, mad(-2.0f, u, 3.0f), 9.99999975e-05f);
                }

                float3 src_fog = mad(above_gnd_vis * gnd_lit, csm_occ, amb_fog);
                fog_sc_part = src_fog * fog_s;
                gnd_csm     = csm_occ * gnd_lit;
            }

            // Anisotropic phase + dual-lobe glory + direct/multi sun scatter (alt_tint fetched right where consumed).
            float3 src_haz;
            {
                float tot_max_s = max(tot_scat.x, max(tot_scat.y, tot_scat.z));
                float g_eff = saturate(-2.0f * mad(ld1(cb_vol, vol_b, 2376u), tot_max_s, -1.0f)) * g_acc;
                float hg_phase = 0.0795774683f * mul_legacy(mad(-g_eff, g_eff, 1.0f),
                    1.0f / exp2(1.5f * log2(mad(neg_2c, g_eff, mad(g_eff, g_eff, 1.0f)))));

                float3 glory_add = 0.0f;
                if (comb_glory.x > 0.0f)
                    glory_add = comb_glory.x * heap_tex2d(phase_slot).SampleLevel(g_s0, float2(0.3125f * comb_glory.y, phase_v), 0.0f).xyz;
                if (comb_glory.z > 0.0f)
                    glory_add = mad(comb_glory.z * glory_rgb, saturate(1.25f * cloud_h), glory_add);

                uint sun_b;
                ByteAddressBuffer cb_sun = open_raw(table_a, 352u, sun_b);
                float3 alt_tint = heap_tex1d(table_slot(table_a, 2848u)).SampleLevel(g_s0, exp2(0.25f * log2(0.000125000006f * rel_p.z)), 0.0f).xyz;
                float3 sun_dir_c = (ld1(cb_sun, sun_b, 240u) * cld_shadow) * (ld3(cb_vol, vol_b, 1104u) * alt_tint);
                float3 dir_phase = mad(saturate(2.0f * (cld_shadow - 0.5f)), glory_add, hg_phase);
                float3 sun_direct = sun_dir_c * dir_phase;
                float3 sun_multi  = (mad(0.5f, 1.0f - cld_shadow, cld_shadow) * phase_cld * amb_len) * ld3(cb_sun, sun_b, 144u);
                src_haz = mad(mad(sun_direct + sun_multi, sun_vis, gnd_csm), above_gnd_vis, amb_base);
            }

            float3 step_S  = mad(above_gnd_vis * csm_occ, fog_sun, mad(src_haz, tot_scat, fog_sc_part));

            float3 comb_s_rgb = tot_scat + fog_s;
            float  step_max_s = max(comb_s_rgb.x, max(comb_s_rgb.y, comb_s_rgb.z));
            float3 safe_ext = max(9.99999997e-07f, tot_ext);
            float  next_t = ray_t + dt;

            // Foreground/transparent split plane integration.
            if ((ray_t < split_depth) && (split_depth < next_t))
            {
                float dt_sp = split_depth - ray_t;
                float3 sp_tr = exp2((-1.44269502f * dt_sp) * tot_ext);
                float3 sp_int = mul_legacy_v3(1.0f - sp_tr, step_S) / safe_ext;
                spl_scatter = mad(sp_int, acc_trans, acc_scatter);
                spl_trans   = sp_tr * acc_trans;
                state_bits |= (1u << 26u);
            }

            // Analytical Beer-Lambert step integration.
            float3 st_tr = exp2((-1.44269502f * dt) * tot_ext);
            float3 st_int = mul_legacy_v3(1.0f - st_tr, step_S) / safe_ext;
            acc_scatter = mad(st_int, acc_trans, acc_scatter);
            acc_trans   = st_tr * acc_trans;

            float w_step = max(9.99999996e-13f, max(st_int.x, max(st_int.y, st_int.z)));
            wt_sum += w_step * ray_t;
            w_sum  += w_step;
            float t_r2 = acc_trans.x * acc_trans.x;
            eff_depth = mad(t_r2 * t_r2, ray_t - eff_depth, eff_depth);

            // Adaptive step size from 3D density/step accelerator volumes.
            float next_dt = dt;
            float step_norm = saturate(next_t / ld1(cb_vol, vol_b, 1052u));
            if (step_norm < 1.0f)
            {
                float3 vol_2448 = ld3(cb_vol, vol_b, 2448u);
                float4 v2464    = ld4(cb_vol, vol_b, 2464u);
                uint3  v2480_u  = ld3u(cb_vol, vol_b, 2480u);
                float  v2480_w  = ld1(cb_vol, vol_b, 2492u);
                float3 v2504    = ld3(cb_vol, vol_b, 2504u);

                float3 dim_f = float3(v2480_u);
                float z_log = v2464.w * log2(mad(v2464.z, next_t, 1.0f));
                float s_a = heap_tex3d(table_slot(table_a, 1120u)).SampleLevel(g_s0, float3(uv, z_log), 0.0f).x;

                int ix = int(min(dim_f.x - 1.0f, floor(dim_f.x * uv.x)));
                int iy = int(min(dim_f.y - 1.0f, floor(dim_f.y * uv.y)));
                int iz = int(min(dim_f.z - 1.0f, floor(dim_f.z * z_log)));
                float s_b = heap_tex3d(table_slot(table_a, 1696u)).Load(int4(ix, iy, iz, 0)).x;

                float base_s = mad(saturate(v2464.y * (exp2(v2464.x * next_t) - 1.0f)),
                                   mad(mad(step_norm, vol_2448.y - 1.0f, 1.0f), vol_2448.x, -0.100000001f),
                                   0.100000001f);
                float bias_s = saturate(mad(-saturate(1.0f - step_bias), step_norm, s_a));
                step_bias = max(0.0f, step_bias - bias_s);

                float dt_a = mad(vol_2448.z - 1.0f, bias_s, 1.0f) * base_s;
                float z_cell = max(0.0f, mad(-v2504.z, exp2((v2480_w * v2504.x) * float(iz)) - 1.0f, next_t));
                float max_tr = max(acc_trans.x, max(acc_trans.y, acc_trans.z));
                float dt_b = mad(0.100000001f, 1.0f - max_tr, 1.0f) * (s_b - z_cell);
                next_dt = min(dt_a, dt_b);
            }
            step_dt = max(0.100000001f, next_dt);

            // Write froxel slices for the owning pixel of each 3x3 cell.
            if ((state_bits & (1u << 24u)) != 0u)
            {
                float prev_t_cur = (step_i == 0u) ? 0.0f : ray_t;
                float2 frox_ab = ld2(cb_frox, frox_b, 592u);
                float inv_fz = 1.0f / ld1(cb_frox, frox_b, 576u);
                float f_log_s = 68.0f * frox_ab.x;
                int z0 = int(f_log_s * log2(mad(saturate(prev_t_cur * inv_fz), frox_ab.y, 1.0f)));
                int z1 = int(f_log_s * log2(mad(saturate(next_t * inv_fz), frox_ab.y, 1.0f)));
                if (z0 < z1)
                {
                    uint cx = (state_bits & 4095u) / 3u;
                    uint cy = ((state_bits >> 12u) & 4095u) / 3u;
                    RWTexture3D<float4> rw_sc = heap_rw3d(table_slot(table_b, 384u));
                    RWTexture3D<float4> rw_tr = heap_rw3d(table_slot(table_b, 352u));
                    int z = z0;
                    for (uint fi = 0u; (fi < 4096u) && (z < z1); ++fi, ++z)
                    {
                        rw_sc[uint3(cx, cy, uint(z))] = float4(acc_scatter, 0.0f);
                        rw_tr[uint3(cx, cy, uint(z))] = float4(acc_trans, 1.0f);
                    }
                }
            }

            if (next_t <= max_density_dist)
                max_dens = max(max_dens, step_max_s);

            ++step_i;
            ray_t = next_t;

            bool opaque = (acc_trans.x <= min_trans_cut) && (acc_trans.y <= min_trans_cut) && (acc_trans.z <= min_trans_cut);
            if (opaque || (next_t > ray_end) || ((state_bits & (1u << 27u)) != 0u))
                break;
        }
    }

    uint out_px = state_bits & 4095u;
    uint out_py = (state_bits >> 12u) & 4095u;
    float final_t    = ray_t;
    float frox_end_t = (step_i != 0u) ? ray_t : 0.0f;
    float step_count = float(step_i);

    // Fill remaining froxel slices up to slice 68.
    if ((state_bits & (1u << 24u)) != 0u)
    {
        float2 frox_ab = ld2(cb_frox, frox_b, 592u);
        float inv_fz = 1.0f / ld1(cb_frox, frox_b, 576u);
        float f_log_s = 68.0f * frox_ab.x;
        int z_start = int(f_log_s * log2(mad(saturate(frox_end_t * inv_fz), frox_ab.y, 1.0f)));
        if (z_start < 68)
        {
            uint cx = out_px / 3u;
            uint cy = out_py / 3u;
            int z_cap = int(f_log_s * log2(mad(saturate(ray_end * inv_fz), frox_ab.y, 1.0f)));
            RWTexture3D<float4> rw_sc = heap_rw3d(table_slot(table_b, 384u));
            RWTexture3D<float4> rw_tr = heap_rw3d(table_slot(table_b, 352u));
            int z = z_start;
            for (uint fi = 0u; (fi < 4096u) && (z < 68); ++fi, ++z)
            {
                rw_sc[uint3(cx, cy, uint(z))] = float4(acc_scatter, 0.0f);
                rw_tr[uint3(cx, cy, uint(z))] = float4(acc_trans, (z > z_cap) ? 0.0f : 1.0f);
            }
        }
    }

    // Remap transmittance above cutoff floor [min_trans_cut, 1] -> [0, 1] (preserving exact -inf -> +inf flip).
    float raw_rcp = 1.0f / (1.0f - min_trans_cut);
    float inv_tr_rng = (raw_rcp == asfloat(0xff800000u)) ? asfloat(0x7f800000u) : raw_rcp;
    float3 tot_tr = saturate((acc_trans - min_trans_cut) * inv_tr_rng);
    float3 sp_tr  = saturate((spl_trans - min_trans_cut) * inv_tr_rng);

    // Optional terrain-hit compositing.
    uint env_b_end;
    ByteAddressBuffer cb_env_end = open_raw(table_a, 192u, env_b_end);
    float2 vol_2576 = ld2(cb_vol, vol_b, 2576u);

    if (((state_bits & (1u << 27u)) != 0u) && (final_t > cam_far_56))
    {
        float2 p_hit = mad(final_t, rd.xy, -cam_origin.xy);
        float2 g_scl = ld2(cb_glo, glo_b, 1760u);
        float2 g_off = ld2(cb_glo, glo_b, 1772u);
        float3 g_col = heap_tex2d(table_slot(table_a, 608u)).SampleLevel(g_s0, mad(g_scl, p_hit, g_off), 0.0f).xyz;
        float3 g_rad = mul_legacy_s3(ld1(cb_env_end, env_b_end, 8u), g_col);
        float  g_fade = max(0.0500000007f, saturate(mad(final_t, vol_2576.x, vol_2576.y)));
        acc_scatter = mad(mul_legacy_v3(g_rad, tot_tr), g_fade, acc_scatter);
        float g_max = max(g_rad.x, max(g_rad.y, g_rad.z));
        wt_sum += g_max * final_t;
        w_sum  += g_max;
        tot_tr  = 0.0f;
        eff_depth = final_t;
    }

    bool use_split_out = ((state_bits & (1u << 25u)) == 0u) || ((state_bits & (1u << 26u)) != 0u);
    float3 fg_tr = use_split_out ? sp_tr : tot_tr;
    float3 fg_sc = use_split_out ? spl_scatter : acc_scatter;
    float  fallback_d = (eff_depth > ray_start) ? min(eff_depth, center_depth) : center_depth;

    float far_half = ld1(cb_vol, vol_b, 2332u);
    if (center_depth < (far_half + far_half))
    {
        float near_fade = max(0.0500000007f, saturate(mad(center_depth, vol_2576.x, vol_2576.y)));
        tot_tr *= near_fade;
    }

    // Reproject effective scatter depth for temporal motion vector output.
    float mean_d = (w_sum > 0.0f) ? mul_legacy(wt_sum, 1.0f / w_sum) : wt_sum;
    float reproj_d = (w_sum != 0.0f) ? mean_d : fallback_d;
    float3 reproj_w = mad(reproj_d, rd, -cam_origin) + cam_origin;

    uint proj_b_end;
    ByteAddressBuffer cb_proj_end = open_cb(table_b, 640u, proj_b_end);
    float4 prj0 = ld4(cb_proj_end, proj_b_end, 416u);
    float4 prj1 = ld4(cb_proj_end, proj_b_end, 432u);
    float4 prj2 = ld4(cb_proj_end, proj_b_end, 448u);
    float4 prj3 = ld4(cb_proj_end, proj_b_end, 464u);
    float clip_x = mad(prj2.x, reproj_w.z, mad(prj1.x, reproj_w.y, mul_legacy(prj0.x, reproj_w.x))) + prj3.x;
    float clip_y = mad(prj2.y, reproj_w.z, mad(prj1.y, reproj_w.y, mul_legacy(prj0.y, reproj_w.x))) + prj3.y;
    float clip_w = mad(prj2.w, reproj_w.z, mad(prj1.w, reproj_w.y, mul_legacy(prj0.w, reproj_w.x))) + prj3.w;
    float inv_cw = 1.0f / clip_w;
    float2 motion = float2(
        mad(0.5f, mul_legacy(clip_x, inv_cw), 0.5f - uv.x),
        mad(-0.5f, mul_legacy(clip_y, inv_cw), 0.5f - uv.y));

    float env_4 = ld1(cb_env_end, env_b_end, 4u);
    float3 out_tot_sc = mul_legacy_s3(env_4, acc_scatter);
    float3 out_fg_sc  = mul_legacy_s3(env_4, fg_sc);
    float  fg_fade    = max(0.0500000007f, saturate(mad(split_depth, vol_2576.x, vol_2576.y)));
    float3 out_fg_tr  = fg_fade * fg_tr;
    float  mean_w     = mul_legacy(w_sum, 1.0f / max(1.0f, step_count));

    // Write all 8 RWTexture2D outputs at half-res (out_px, out_py).
    uint2 out_xy = uint2(out_px, out_py);
    heap_rw2d(table_slot(table_b, 512u))[out_xy] = float4(out_tot_sc, 0.0f);
    heap_rw2d(table_slot(table_b, 448u))[out_xy] = float4(out_fg_sc, 0.0f);
    heap_rw2d(table_slot(table_b, 320u))[out_xy] = float4(tot_tr, 0.0f);
    heap_rw2d(table_slot(table_b, 288u))[out_xy] = float4(out_fg_tr, 0.0f);
    heap_rw2d(table_slot(table_b, 480u))[out_xy] = float4(motion.x, motion.y, mean_d, mean_w);

    RWTexture2D<float4> rw_576 = heap_rw2d(table_slot(table_b, 576u));
    float4 prev_576 = rw_576[out_xy];
    rw_576[out_xy] = float4(max(9.99999997e-07f, max_dens), prev_576.yzw);

    float tot_luma = mad(0.0720999986f, out_tot_sc.z,
                     mad(0.212500006f, out_tot_sc.x,
                         (out_tot_sc.y == 0.0f) ? 0.0f : (0.715399981f * out_tot_sc.y)));
    RWTexture2D<float4> rw_416 = heap_rw2d(table_slot(table_b, 416u));
    float4 prev_416 = rw_416[out_xy];
    rw_416[out_xy] = float4(mad(prev_416.x, max(tot_tr.x, max(tot_tr.y, tot_tr.z)), tot_luma), prev_416.yzw);

    heap_rw2d(table_slot(table_b, 544u))[out_xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
}
