// Hand-written HLSL replacement for 64ea0f3428db6a24 (pixel; exact twin of
// 6539386abadf88c7, differing only in table offsets 320/192 vs 384/224).
#include "view_heap_layout.hlsli"
#define LARP_TWIN_K1 320u
#define LARP_TWIN_K2 192u
#include "twin_ps_common.hlsli"
