// Shared alpha-test depth-only cutout pixel shader (49 RDNA2 instructions, 0 loops).
// Instantiated by byte-identical twin shaders:
//   - 3084ebdc38f9b9ec
//   - 41a3abc010f0e04d
//
// Interface (matches the translation's exact binding interface for both hashes):
//   - user data b0 space0: 16 dwords (64 B, `uint4 ud[4]`, `HostShader::user_data_dwords() == 16`)
//       [dword:root_param/type/dword  8:0/Table/0  9:1/Table/0  14:4/Constants/1]
//     Note: there is NO sampler-table user-data dword in the interface; the console program
//     indexes sampler heap slot 67 directly as a compile-time constant (matching the
//     translation's `UMin(67, 2047)` -> `createHandleFromHeap(index, samplerHeap=true)`).
//   - root CBVs b space1 []; raw SRVs t space1 [252, 253] (SLOT_TABLES, SLOT_SHIFTS);
//     structures t space1 []; raw UAVs u space1 []; immediate samplers: none.
//   - input signature: SV_Position (reg 0, xyzw, noperspective), TEXCOORD0 (reg 1, xy, linear),
//     COLOR0 (reg 2, xyzw, linear; .w used); output signature: empty (depth-only cutout).
//
// Sampling / LOD path:
//   The translation lowers the console image sample directly to `dx.op.sample.f32` (op 60,
//   implicit 2x2 quad derivatives, offset (0, 0), no explicit LOD bias/clamp, reading `.w`).
//   All descriptor-load branches reconverge before the single implicit-derivative
//   `dx.op.sample.f32`, with no `discard` prior to sampling (`discard` executes only at the
//   end), so quad liveness, filtering, and mip selection match the translation.
//
// Improvements over the translated DXIL:
//   1. Eliminates dead WQM liveness scaffolding (`IsHelperLane` + 4x `QuadReadLaneAt` + branch
//      to duplicated discard blocks) in favor of a single clean `if (threshold > alpha) discard;`.
//   2. Preserves exact `TITLE_LIMIT` / `HEAP_VIEW_SLOT` / `NULL_SLOT` bounds via
//      `view_heap_layout.hlsli` (1M and 2M compatible), `MAX_SAMPLER_SLOT` (2047) clamp,
//      `MAX_BYTE` raw-load clamps, and `precise` non-`fast` prefix `mul_legacy` / `x2`
//      multiplies (final multiply with `tex_a` and compare keep default HLSL `fast` semantics).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    // Exact 16-dword (64 B) interface from translation:
    // ud[2].x = table A (dw8, root 0/Table/0), ud[2].y = table B (dw9, root 1/Table/0),
    // ud[3].z = index offset (dw14, root 4/Constants/1).
    uint4 ud[4];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint MAX_BYTE         = 2147483584u;
static const uint MAX_BIAS_IDX     = 2097151u;
static const uint MAX_SAMPLER_SLOT = 2047u;

uint load_raw_dword(uint table_base, uint table_byte_off, uint elem_byte_off)
{
    uint word = t_tables.Load(min(((table_base + table_byte_off) >> 5u) << 2u, MAX_BYTE));
    bool in_heap = (word >> 31u) != 0u;
    uint slot = in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT);
    uint shift = in_heap ? (word << 4u) : t_shifts.Load(min(word, MAX_BIAS_IDX) << 2u);
    uint addr = elem_byte_off + shift;
    if (addr < shift) addr = elem_byte_off;
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf.Load(min(addr, MAX_BYTE));
}

float mul_legacy(float a, float b)
{
    return (min(abs(a), abs(b)) == 0.0f) ? 0.0f : (a * b);
}

struct PSInput
{
    float4 pos   : SV_Position; // reg 0 .xyzw
    float2 uv    : TEXCOORD0;   // reg 1 .xy
    float4 color : COLOR0;      // reg 2 .xyzw (.w = vertex alpha)
};

void main(PSInput input)
{
    uint tableA  = ud[2].x;
    uint tableB  = ud[2].y;
    uint raw_idx = ud[3].z;

    // A +0x740 (1856 B): bindless texture slot at byte offset raw_idx
    uint tex_word = load_raw_dword(tableA, 1856u, raw_idx);
    uint tex_slot = min(tex_word & 0x07ffffffu, TITLE_LIMIT);

    // B +0x20 (32 B): alpha scale at byte 0; A +0x400 (1024 B): alpha threshold at byte 16
    float alpha_scale = asfloat(load_raw_dword(tableB, 32u, 0u));
    float threshold   = asfloat(load_raw_dword(tableA, 1024u, 16u));

    Texture2D<float4> tex = ResourceDescriptorHeap[tex_slot];
    // Constant sampler-heap slot 67 (no sampler-table user-data dword in interface);
    // clamped to the 2048-entry D3D12 sampler heap limit to mirror `UMin(67, 2047)`.
    SamplerState smp = SamplerDescriptorHeap[min(67u, MAX_SAMPLER_SLOT)];
    float tex_a = tex.Sample(smp, input.uv).w;

    precise float prod   = mul_legacy(input.color.w, alpha_scale);
    precise float scaled = prod * 2.0f;
    float alpha          = mul_legacy(scaled, tex_a);
    if (threshold > alpha)
        discard;
}
