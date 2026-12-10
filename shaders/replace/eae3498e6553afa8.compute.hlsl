// eae3498e6553afa8, compute: the count pass of CS_WriteRasterClassificationResults (the sibling of
// b8f3f7979d6bbc50, which writes the lists). For each group of 1024 tiles, how many fall in each of the 25
// classes: 25 dwords at element s6 (stride 100) of table 1 +0x40. A later pass turns them into the list
// offsets b8f3 writes at and the indirect group counts of the CS_ShadowRenderTiled* programs.
//
// The console counts per wave of 64 and sums over the 16 waves in group-shared memory. Only the totals leave
// the program, so here each thread adds its own tile to a group-shared counter: no wave operation, no
// numbering of threads, any host wave size.
//
// Why replaced: on an NVIDIA 32-lane host under vkd3d-proton the translation's counts came out far too low
// (120 tiles in the 18 shadow lists where 1386 had their bit set), so the writer's ranges overlapped and the
// sun showed in a few 16 x 16 tiles only. Why the translation miscounts there is not established.
//
// Tile and liveness as in b8f3; the classes are b8f3's block, kept identical (tests/shadow_tile_count.rs):
// the writer fills exactly the room counted here. As on the console, a group whose thread 0 is not live
// writes nothing.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };   // ud[1].x table 0, .y table 1, .z Other(260)

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

groupshared uint counts[25];

uint list_word(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }
uint view_shift(uint e) { return view_shifts.Load(min(e, 2097151u) << 2u); }

[numthreads(1024, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint t : SV_GroupIndex)
{
    uint4 u = ud[1u];
    uint table0 = u.x;
    uint table1 = u.y;
    uint group = group_id.x + u.z;

    if (t < 25u)
        counts[t] = 0u;
    GroupMemoryBarrierWithGroupSync();

    // Table 1 +0x60, constants: .x flags, .y the tile count, .z tiles in a row.
    uint ce = list_word(table1, 96u);
    bool ce_heap = (ce >> 31u) != 0u;
    ByteAddressBuffer cv = ResourceDescriptorHeap[min(ce_heap ? HEAP_VIEW_SLOT : ce, NULL_SLOT)];
    uint4 k = cv.Load4(min(ce_heap ? (ce << 4u) : 0u, MAX_BYTE));
    uint count = k.y;
    uint width = max(k.z, 1u);
    RWBuffer<float4> words = ResourceDescriptorHeap[min(list_word(table0, 1920u), NULL_SLOT)];

    // Table 1 +0x0: the floats at bytes 68 and 72, the picture's size.
    uint se = list_word(table1, 0u);
    uint ss = view_shift(se);
    ByteAddressBuffer sv = ResourceDescriptorHeap[min(se, NULL_SLOT)];
    float edge_x = asfloat(sv.Load(68u + ss));
    float edge_y = asfloat(sv.Load(72u + ss));

    uint gid = (group << 10u) + t;
    bool live = edge_x > float((gid % width) << 4u) && edge_y > float((gid / width) << 4u) && gid < count;

    uint word = live ? asuint(words[min((count << 1u) + gid, MAX_ELEMENT)].x) : 0u;

    // 0x138-0x280: its classes, at most two, as a mask.
    uint mask = 0u;
    if (live && (word & 1u) != 0u)
    {
        bool b10 = ((word >> 10u) & 1u) != 0u;
        bool b11 = ((word >> 11u) & 1u) != 0u;
        bool b13 = ((word >> 13u) & 1u) != 0u;
        bool a = (word & 0x200u) == 0u && ((word & 16u) | ((k.x >> 8u) & 1u)) != 0u;   // 0x154, 0x168, 0x1c4
        uint c0;
        if ((word & 2u) == 0u)                  // 0x1cc
        {
            if (b11) c0 = b10 ? 15u : (a ? 12u : 10u);                                    // 0x1d8, 0x1e0
            else c0 = b10 ? 6u : (a ? 3u : 1u);                                           // 0x1ec, 0x1f4
        }
        else
        {
            if (b11) c0 = a ? (b10 ? 14u : 11u) : (b10 ? 13u : 9u);                       // 0x208-0x21c
            else c0 = a ? (b10 ? 5u : 2u) : (b10 ? 4u : 0u);                              // 0x228, 0x230
        }
        mask = 1u << c0;                        // 0x25c, 0x270
        if ((word & 0x2004u) != 0u)             // 0x190, 0x1b0, 0x240
        {
            uint c1 = (((word >> 6u) & 1u) | 18u) + (b13 ? 2u : 0u);                      // 0x244-0x254
            mask |= 1u << c1;                   // 0x278, 0x280
        }
    }
    [unroll]
    for (uint c = 0u; c < 25u; c += 1u)
    {
        if ((mask & (1u << c)) != 0u)
            InterlockedAdd(counts[c], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    uint gid0 = group << 10u;
    bool live0 = edge_x > float((gid0 % width) << 4u) && edge_y > float((gid0 / width) << 4u) && gid0 < count;
    if (live0 && t < 25u)
    {
        uint be = list_word(table1, 64u);
        uint bs = view_shift(be);
        RWByteAddressBuffer bv = ResourceDescriptorHeap[min(be, NULL_SLOT)];
        uint off = group * 100u + (t << 2u);
        uint off_s = off + bs;
        bv.Store(min(off_s < bs ? off : off_s, MAX_BYTE), counts[t]);
    }
}
