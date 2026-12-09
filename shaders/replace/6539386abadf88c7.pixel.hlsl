// Hand-written HLSL replacement for 6539386abadf88c7 (pixel; exact twin of
// 64ea0f3428db6a24, differing only in table offsets 384/224 vs 320/192).
#include "view_heap_layout.hlsli"
#define LARP_TWIN_K1 384u
#define LARP_TWIN_K2 224u
#include "twin_ps_common.hlsli"
