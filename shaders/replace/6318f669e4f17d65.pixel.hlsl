// Hand-written HLSL replacement for pixel shader 6318f669e4f17d65 (wave18 18B hand optimization).
// Built block-for-block from the translator DXIL; mul_leg kept everywhere a factor can be
// Inf/NaN. Folded to plain * only where both factors are provably finite (4 sites, OPT_TABLE.md).
// Dead post-mul_leg bool parts removed, mul_leg aliases inlined, duplicate pure Load4s CSE-hoisted within dominator blocks (read-only buffers).
// Interface (exact, from !dx.entryPoints / !dx.resources):
//   user data b0 space0 48 B (12 dwords); spine selector dw8 selects
//   table B (dword1 of reg 2+sel) and table A (dword0).
//   root SRV BABs t128/t252/t130/t129 space1; immediate samplers s0/s1/s2 space0.
//   heap textures: ResourceDescriptorHeap[slot & 0x1FFFFFF] (DXIL masks only, no NULL clamp).
//   heap-view BABs: DXIL literal slot 1 when top bit set -> HEAP_VIEW_SLOT
//   (same physical heap-copy slot as the twin/deferred replacements; see REPORT.md).
//   heap-view shift: DXIL packs it as (word>>27)&12 (non-heap) or word<<4 (heap);
//   the clamped loads use min(off, 2147483584-shift)+shift, first site unclamped.
#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3]; // 48 B
};

ByteAddressBuffer t128   : register(t128, space1);
ByteAddressBuffer t252tab : register(t252, space1);
ByteAddressBuffer t130   : register(t130, space1);
ByteAddressBuffer t129   : register(t129, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);
SamplerState s2 : register(s2, space0);

static const uint DL_MAX_BYTE = 2147483584u;

// v_mul_legacy_f32: 0 iff either operand is exactly +0/-0 (lamp-safe guard).
static float mul_leg(float a, float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

// Heap texture slot: DXIL literal (masked, unclamped).
static uint heap_slot(uint word)
{
    return word & 536870911u;
}

// Heap-view BAB: top bit set -> heap copy slot + (word<<4) shift; else
// slot (masked) + packed shift ((word>>27)&12). Mirrors the DXIL exactly,
// except the heap slot is HEAP_VIEW_SLOT rather than DXIL literal 1.
static ByteAddressBuffer open_heap_view(uint word, out uint shift)
{
    bool in_heap = ((word >> 31u) & 1u) != 0u;
    shift = in_heap ? (word << 4u) : ((word >> 27u) & 12u);
    return ResourceDescriptorHeap[in_heap ? HEAP_VIEW_SLOT : (word & 536870911u)];
}

// Clamped heap-view load address: min(off, DL_MAX_BYTE-shift)+shift (DXIL UMin form).
static uint hv_addr(uint shift, uint off)
{
    return min(off, DL_MAX_BYTE - shift) + shift;
}

struct PSIn {
    noperspective float4 pos : SV_Position; // reg0 .xy used
    float4 tc0 : TEXCOORD0;                 // reg1 .xyz used; float4 so TEXCOORD1 packs into reg2.x
    float tc1x : TEXCOORD1;                // reg2 .x
};

float4 main(PSIn inp) : SV_Target0
{
    // phi variables (assigned at predecessor ends; structured control flow).
    uint v40 = 0u; // phi %40
    float v442 = 0.0f; // phi %442
    float v466 = 0.0f; // phi %466
    float v467 = 0.0f; // phi %467
    float v468 = 0.0f; // phi %468
    float v517 = 0.0f; // phi %517
    float v534 = 0.0f; // phi %534
    uint v619 = 0u; // phi %619
    float v686 = 0.0f; // phi %686
    uint v692 = 0u; // phi %692
    float v824 = 0.0f; // phi %824
    uint v829 = 0u; // phi %829
    float v873 = 0.0f; // phi %873
    float v959 = 0.0f; // phi %959
    float v960 = 0.0f; // phi %960
    float v961 = 0.0f; // phi %961
    float v1101 = 0.0f; // phi %1101
    float v1270 = 0.0f; // phi %1270
    float v1271 = 0.0f; // phi %1271
    uint v1272 = 0u; // phi %1272
    float v1297 = 0.0f; // phi %1297
    float v1304 = 0.0f; // phi %1304
    float v1307 = 0.0f; // phi %1307
    float v1308 = 0.0f; // phi %1308
    float v1323 = 0.0f; // phi %1323
    float v1337 = 0.0f; // phi %1337
    float v1344 = 0.0f; // phi %1344
    float v1347 = 0.0f; // phi %1347
    float v1362 = 0.0f; // phi %1362
    uint v1378 = 0u; // phi %1378
    uint v1387 = 0u; // phi %1387
    uint v1388 = 0u; // phi %1388
    uint v1391 = 0u; // phi %1391
    uint v1392 = 0u; // phi %1392
    uint v1409 = 0u; // phi %1409
    float v1411 = 0.0f; // phi %1411
    float v1412 = 0.0f; // phi %1412
    uint v1413 = 0u; // phi %1413
    float v1577 = 0.0f; // phi %1577
    float v1578 = 0.0f; // phi %1578
    float v1579 = 0.0f; // phi %1579
    uint v1624 = 0u; // phi %1624
    uint v1625 = 0u; // phi %1625
    uint v1626 = 0u; // phi %1626
    uint v1727 = 0u; // phi %1727
    uint v1728 = 0u; // phi %1728
    uint v1729 = 0u; // phi %1729
    uint v1795 = 0u; // phi %1795
    uint v1796 = 0u; // phi %1796
    uint v1797 = 0u; // phi %1797
    uint v1858 = 0u; // phi %1858
    uint v1859 = 0u; // phi %1859
    uint v1860 = 0u; // phi %1860
    float v1962 = 0.0f; // phi %1962
    float v1963 = 0.0f; // phi %1963
    float v1964 = 0.0f; // phi %1964
    float v2031 = 0.0f; // phi %2031
    float v2046 = 0.0f; // phi %2046
    float v2047 = 0.0f; // phi %2047
    float v2048 = 0.0f; // phi %2048
    float v2049 = 0.0f; // phi %2049
    float4 o = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float v1 = inp.pos.x; // %1
    float v2 = inp.pos.y; // %2
    uint4 v5 = ud[2]; // %5
    uint v6 = v5.z; // %6
    uint v7 = 2u + v6; // %7
    uint4 v8 = ud[v7]; // %8 (reg 2+sel)
    uint v9 = v8.y; // %9
    float v10 = inp.tc0.x; // %10
    float v11 = inp.tc0.y; // %11
    float v12 = inp.tc0.z; // %12
    float4 v15 = asfloat(t128.Load4(1296u)); // rawload %15 @1296u
    float v16 = v15.y; // %16
    uint v17 = asuint(v16); // %17
    bool v18 = v17 != 0u; // %18
    bool v19 = v17 == 0u; // %19
    uint v20 = v9 >> 5u; // %20
    uint v21 = v20 << 2u; // %21
    uint v24 = v8.x; // %24
    uint v25 = v24 >> 5u; // %25
    uint v26 = v25 << 2u; // %26
    float4 v33 = asfloat(t128.Load4(1280u)); // rawload %33 @1280u
    float v27 = inp.tc1x; // %27
    if (v19) { // br %0 -> %38/%32, join %39
    v40 = 0u; // phi from %38
    } else {
    float v34 = v33.x; // %34
    uint v35 = asuint(v34); // %35
    bool v36 = v35 != 0u; // %36
    uint v37 = v36 ? 0xFFFFFFFFu : 0u; // %37
    v40 = v37; // phi from %32
    }
    float4 v41 = asfloat(t128.Load4(784u)); // rawload %41 @784u
    float v42 = v41.x; // %42
    float v43 = v41.y; // %43
    float v44 = v41.z; // %44
    float v45 = v41.w; // %45
    uint v46 = v21 + 128u; // %46
    float4 v47 = asfloat(t252tab.Load4(v46)); // rawload %47 @v46
    float v48 = v47.x; // %48
    uint v49 = asuint(v48); // %49
    uint v50 = v49 & 536870911u; // %50
    Texture2D<float4> h52 = ResourceDescriptorHeap[heap_slot(v50)]; // %52 heap Texture2D<float4>
    float4 v55 = h52.SampleLevel(s0, float2(v10, v11), 0.000000e+00); // %55
    float v56 = v55.x; // %56
    float4 v57 = asfloat(t128.Load4(0u)); // rawload %57 @0u
    float v58 = v57.z; // %58
    float v59 = v57.w; // %59
    float4 v60 = asfloat(t128.Load4(1040u)); // rawload %60 @1040u
    float v61 = v60.x; // %61
    uint v62 = asuint(v61); // %62
    float v63 = v59 + 1.000000e+00f; // %63
    bool v64 = v62 != 0u; // %64
    float v65 = v63 - v56; // %65
    float v66 = 1.000000e+00f / v65; // %66 plain fdiv (arcp)
    precise float v67 = mul_leg(v58, v66); // %67 GUARDED (both)
    uint v72 = v21 + 152u; // %72
    float4 v73 = asfloat(t252tab.Load4(v72)); // rawload %73 @v72
    float v74 = v73.x; // %74
    uint v75 = asuint(v74); // %75
    uint v76 = v75 & 536870911u; // %76
    Texture2D<float4> h78 = ResourceDescriptorHeap[heap_slot(v76)]; // %78 heap Texture2D<float4>
    float4 v81 = h78.Sample(s1, float2(v10, v11)); // %81
    float v82 = v81.x; // %82
    float v83 = v81.y; // %83
    float v84 = v81.z; // %84
    float4 v85 = asfloat(t128.Load4(656u)); // rawload %85 @656u
    float v86 = v85.x; // %86
    float v87 = v85.y; // %87
    float v88 = v85.z; // %88
    float v89 = v85.w; // %89
    float4 v90 = asfloat(t128.Load4(672u)); // rawload %90 @672u
    float v91 = v90.x; // %91
    float v92 = v90.y; // %92
    float v93 = v90.z; // %93
    float v94 = v90.w; // %94
    float4 v95 = asfloat(t128.Load4(688u)); // rawload %95 @688u
    float v96 = v95.x; // %96
    float v97 = v95.y; // %97
    float v98 = v95.z; // %98
    float v99 = v95.w; // %99
    float4 v100 = asfloat(t128.Load4(704u)); // rawload %100 @704u
    float v101 = v100.x; // %101
    float v102 = v100.y; // %102
    float v103 = v100.z; // %103
    float v104 = v100.w; // %104
    uint v105 = v21 + 40u; // %105
    float4 v106 = asfloat(t252tab.Load4(v105)); // rawload %106 @v105
    float v107 = v106.x; // %107
    uint v108 = asuint(v107); // %108
    uint v109 = v108 & 536870911u; // %109
    Texture2D<float4> h111 = ResourceDescriptorHeap[heap_slot(v109)]; // %111 heap Texture2D<float4>
    float4 v114 = h111.SampleLevel(s2, float2(v10, v11), 0.000000e+00); // %114
    float v115 = v114.x; // %115
    float v116 = v114.y; // %116
    float v117 = v114.z; // %117
    float v118 = v114.w; // %118
    float4 v119 = asfloat(t128.Load4(800u)); // rawload %119 @800u
    float v120 = v119.x; // %120
    float v121 = 1.000000e+00f - v118; // %121
    float v122 = mad(v121, v82, v115); // %122
    float v123 = mad(v121, v83, v116); // %123
    float v124 = mad(v121, v84, v117); // %124
    float v125 = v11 - v94; // %125
    float v126 = saturate(v125); // %126
    uint v127 = v21 + 16u; // %127
    float4 v128 = asfloat(t252tab.Load4(v127)); // rawload %128 @v127
    float v129 = v128.x; // %129
    uint v130 = asuint(v129); // %130
    uint v131 = v130 & 536870911u; // %131
    Texture2D<float4> h133 = ResourceDescriptorHeap[heap_slot(v131)]; // %133 heap Texture2D<float4>
    float4 v134 = h133.Load(int3((int)(2u), (int)(0u), 0)); // %134 texload 2D
    float v135 = v134.x; // %135
    float v136 = v134.y; // %136
    float v137 = v134.z; // %137
    precise float v138 = mul_leg(v102, v11); // %138 GUARDED (both)
    float v143 = saturate(v138); // %143
    precise float v144 = mul_leg(v101, v126); // %144 GUARDED (both)
    float v149 = saturate(v144); // %149
    float v150 = v89 + v143; // %150
    float v151 = saturate(v150); // %151
    float v152 = v149 - v99; // %152
    float v153 = saturate(v152); // %153
    float v154 = mad(v103, v135, v86); // %154
    float v155 = mad(v103, v135, v87); // %155
    float v156 = mad(v103, v135, v88); // %156
    float v157 = mad(v104, v136, v92); // %157
    float v158 = max(v120, v154); // %158
    float v159 = max(v120, v155); // %159
    float v160 = max(v120, v156); // %160
    float v161 = mad(v104, v136, v91); // %161
    float v162 = mad(v104, v136, v93); // %162
    float4 v163 = asfloat(t128.Load4(720u)); // rawload %163 @720u
    float v164 = v163.x; // %164
    float v165 = v163.y; // %165
    float v166 = v163.z; // %166
    float v167 = v163.w; // %167
    float4 v168 = asfloat(t128.Load4(736u)); // rawload %168 @736u
    float v169 = v168.x; // %169
    float v170 = v168.y; // %170
    float v171 = v168.z; // %171
    float v172 = v168.w; // %172
    float4 v173 = asfloat(t128.Load4(752u)); // rawload %173 @752u
    float v174 = v173.x; // %174
    float v175 = v173.y; // %175
    float v176 = v173.z; // %176
    float v177 = v173.w; // %177
    float4 v178 = asfloat(t128.Load4(768u)); // rawload %178 @768u
    float v179 = v178.x; // %179
    float v180 = v178.y; // %180
    float v181 = v178.z; // %181
    float v182 = v178.w; // %182
    float v183 = max(v120, v157); // %183
    float v184 = max(v120, v161); // %184
    float v185 = max(v120, v162); // %185
    float v186 = mad(v164, v137, v96); // %186
    float v187 = mad(v164, v137, v97); // %187
    float v188 = mad(v164, v137, v98); // %188
    float v189 = max(v120, v186); // %189
    float v190 = max(v120, v187); // %190
    float v191 = max(v120, v188); // %191
    float v192 = v189 + v158; // %192
    float v193 = v190 + v159; // %193
    float v194 = v191 + v160; // %194
    float v195 = -v184; // %195
    float v196 = mad(v192, 5.000000e-01f, v195); // %196
    float v197 = -v183; // %197
    float v198 = mad(v193, 5.000000e-01f, v197); // %198
    float v199 = -v185; // %199
    float v200 = mad(v194, 5.000000e-01f, v199); // %200
    float v201 = mad(v44, v196, v184); // %201
    float v202 = mad(v44, v198, v183); // %202
    float v203 = mad(v44, v200, v185); // %203
    float v204 = v201 - v158; // %204
    float v205 = v202 - v159; // %205
    float v206 = v203 - v160; // %206
    float v207 = mad(v204, v151, v158); // %207
    float v208 = mad(v205, v151, v159); // %208
    float v209 = mad(v206, v151, v160); // %209
    float v210 = v189 - v201; // %210
    float v211 = v190 - v202; // %211
    float v212 = v191 - v203; // %212
    float v213 = mad(v210, v153, v201); // %213
    float v214 = mad(v211, v153, v202); // %214
    float v215 = mad(v212, v153, v203); // %215
    float v216 = v10 - v174; // %216
    float v217 = saturate(v216); // %217
    float v218 = v213 - v207; // %218
    float v219 = v214 - v208; // %219
    float v220 = v215 - v209; // %220
    precise float v221 = mul_leg(v180, v217); // %221 GUARDED (both)
    float v226 = saturate(v221); // %226
    float v227 = mad(v218, v11, v207); // %227
    float v228 = mad(v220, v11, v209); // %228
    float v229 = mad(v219, v11, v208); // %229
    float v230 = v226 - v179; // %230
    float v231 = saturate(v230); // %231
    float4 v232 = h133.Load(int3((int)(3u), (int)(0u), 0)); // %232 texload 2D
    float v233 = v232.x; // %233
    float v234 = v232.y; // %234
    float v235 = v232.z; // %235
    precise float v236 = mul_leg(v181, v10); // %236 GUARDED (both)
    float v241 = saturate(v236); // %241
    float v242 = v169 + v241; // %242
    float v243 = saturate(v242); // %243
    float v244 = mad(v43, v235, v175); // %244
    float v245 = mad(v182, v233, v165); // %245
    float v246 = mad(v43, v235, v176); // %246
    float v247 = mad(v43, v235, v177); // %247
    float v248 = mad(v182, v233, v166); // %248
    float v249 = max(v120, v244); // %249
    uint v250 = asuint(v249); // %250
    float v251 = max(v120, v245); // %251
    float v252 = mad(v182, v233, v167); // %252
    float v253 = max(v120, v247); // %253
    uint v254 = asuint(v253); // %254
    float v255 = max(v120, v248); // %255
    uint v256 = WaveReadLaneFirst(v250); // %256
    bool v257 = IsHelperLane(); // %257
    uint v258 = v257 ? v250 : v256; // %258
    float v259 = max(v120, v246); // %259
    uint v260 = asuint(v259); // %260
    float v261 = mad(v42, v234, v170); // %261
    uint v262 = WaveReadLaneFirst(v254); // %262
    uint v263 = v257 ? v254 : v262; // %263
    float v264 = mad(v42, v234, v171); // %264
    float v265 = asfloat(v258); // %265
    float v266 = v265 + v251; // %266
    uint v267 = asuint(v266); // %267
    uint v268 = WaveReadLaneFirst(v260); // %268
    uint v269 = v257 ? v260 : v268; // %269
    float v270 = mad(v42, v234, v172); // %270
    float v271 = max(v120, v252); // %271
    float v272 = max(v120, v261); // %272
    uint v273 = WaveReadLaneFirst(v267); // %273
    uint v274 = v257 ? v267 : v273; // %274
    float v275 = asfloat(v269); // %275
    float v276 = v275 + v255; // %276
    uint v277 = asuint(v276); // %277
    float v278 = max(v120, v264); // %278
    float v279 = max(v120, v270); // %279
    float4 v280 = asfloat(t128.Load4(80u)); // rawload %280 @80u
    float v281 = v280.x; // %281
    uint v282 = asuint(v281); // %282
    float v283 = v280.y; // %283
    uint v284 = WaveReadLaneFirst(v277); // %284
    uint v285 = v257 ? v277 : v284; // %285
    float v286 = asfloat(v263); // %286
    float v287 = v286 + v271; // %287
    uint v288 = asuint(v287); // %288
    uint v289 = WaveReadLaneFirst(v288); // %289
    uint v290 = v257 ? v288 : v289; // %290
    float v291 = asfloat(v274); // %291
    float v292 = -v272; // %292
    float v293 = mad(v291, 5.000000e-01f, v292); // %293
    uint v294 = asuint(v293); // %294
    uint v295 = WaveReadLaneFirst(v294); // %295
    uint v296 = v257 ? v294 : v295; // %296
    float v297 = asfloat(v285); // %297
    float v298 = -v278; // %298
    float v299 = mad(v297, 5.000000e-01f, v298); // %299
    uint v300 = asuint(v299); // %300
    float v301 = asfloat(v296); // %301
    float v302 = mad(v301, v45, v272); // %302
    uint v303 = WaveReadLaneFirst(v300); // %303
    uint v304 = v257 ? v300 : v303; // %304
    float v305 = asfloat(v290); // %305
    float v306 = -v279; // %306
    float v307 = mad(v305, 5.000000e-01f, v306); // %307
    float v308 = mad(v45, v307, v279); // %308
    float v309 = v302 - v251; // %309
    uint v310 = asuint(v309); // %310
    float v311 = asfloat(v304); // %311
    float v312 = mad(v311, v45, v278); // %312
    bool v313 = v282 == 0u; // %313
    float v314 = v286 - v308; // %314
    uint v315 = WaveReadLaneFirst(v310); // %315
    uint v316 = v257 ? v310 : v315; // %316
    float v317 = v312 - v255; // %317
    uint v318 = asuint(v317); // %318
    float v319 = asfloat(v316); // %319
    float v320 = mad(v319, v243, v251); // %320
    uint v321 = WaveReadLaneFirst(v318); // %321
    uint v322 = v257 ? v318 : v321; // %322
    float v323 = v308 - v271; // %323
    float v324 = mad(v323, v243, v271); // %324
    float v325 = v275 - v312; // %325
    float v326 = asfloat(v322); // %326
    float v327 = mad(v326, v243, v255); // %327
    float v328 = v265 - v302; // %328
    float v329 = mad(v314, v231, v308); // %329
    float v330 = mad(v325, v231, v312); // %330
    precise float v331 = mul_leg(v228, v124); // %331 GUARDED (both)
    float v336 = mad(v328, v231, v302); // %336
    float v337 = v329 - v324; // %337
    float v338 = v330 - v327; // %338
    float v339 = v336 - v320; // %339
    float v340 = mad(v337, v10, v324); // %340
    precise float v341 = mul_leg(v229, v123); // %341 GUARDED (both)
    float v346 = mad(v338, v10, v327); // %346
    float4 v369 = asfloat(t128.Load4(608u)); // rawload %369 @608u
    float4 v374 = asfloat(t128.Load4(592u)); // rawload %374 @592u
    float4 v379 = asfloat(t128.Load4(624u)); // rawload %379 @624u
    float4 v384 = asfloat(t128.Load4(640u)); // rawload %384 @640u
    float v347 = mad(v339, v10, v320); // %347
    precise float v348 = mul_leg(v227, v122); // %348 GUARDED (both)
    precise float v353 = mul_leg(v331, v340); // %353 GUARDED (both)
    precise float v358 = mul_leg(v341, v346); // %358 GUARDED (both)
    precise float v363 = mul_leg(v348, v347); // %363 GUARDED (both)
    if (v313) { // br %39 -> %464/%368, join %465
    v466 = v363; // phi from %464
    v467 = v353; // phi from %464
    v468 = v358; // phi from %464
    } else {
    float v370 = v369.w; // %370
    uint v371 = asuint(v370); // %371
    bool v372 = v371 == 0u; // %372
    if (v372) { // br %368 -> %440/%373, join %441
    v442 = 0.000000e+00f; // phi from %440
    } else {
    float v375 = v374.x; // %375
    float v376 = v374.y; // %376
    float v377 = v374.z; // %377
    float v378 = v374.w; // %378
    float v380 = v379.x; // %380
    float v381 = v379.y; // %381
    float v382 = v379.z; // %382
    float v383 = v379.w; // %383
    float v385 = v384.x; // %385
    float v386 = v384.w; // %386
    float v387 = v10 - v375; // %387
    float v388 = v11 - v376; // %388
    precise float v389 = mul_leg(v382, v387); // %389 GUARDED (both)
    precise float v394 = mul_leg(v380, v387); // %394 GUARDED (both)
    float v398 = mad(v383, v388, v389); // %398
    float v399 = mad(v381, v388, v394); // %399
    precise float v400 = mul_leg(v378, v398); // %400 GUARDED (both)
    precise float v405 = mul_leg(v377, v399); // %405 GUARDED (both)
    float v410 = -v385; // %410
    float v411 = mad(v400, v400, v410); // %411
    float v412 = mad(v405, v405, v411); // %412
    precise float v413 = mul_leg(v386, v412); // %413 GUARDED (both)
    float v418 = max(0.000000e+00f, v413); // %418
    bool v419 = 1.000000e+00f > v418; // %419
    float v420 = mad(-1.000000e+01f, v418, 0.000000e+00f); // %420
    float v421 = exp(v420); // %421
    float v422 = 1.000000e+00f - v421; // %422
    float v423 = -2.000000e+00f + v418; // %423
    float v424 = -1.000000e+00f + v418; // %424
    uint v425 = asuint(v422); // %425
    float v426 = mad(1.000000e+01f, v423, 0.000000e+00f); // %426
    bool v427 = 0.000000e+00f < v424; // %427
    float v428 = exp(v426); // %428
    uint v429 = asuint(v428); // %429
    uint v430 = v427 ? v429 : 0u; // %430
    uint v431 = v419 ? v425 : v430; // %431
    float v432 = asfloat(v431); // %432
    float v433 = 0.9980499744415283f + v432; // %433
    float v434 = v419 ? v432 : v433; // %434
    precise float v435 = mul_leg(v370, v434); // %435 GUARDED (both)
    v442 = v435; // phi from %373
    }
    float v444 = saturate(v442); // %444
    float v445 = mad(v444, v283, v281); // %445
    float v446 = saturate(v445); // %446
    uint v447 = v21 + 144u; // %447
    float4 v448 = asfloat(t252tab.Load4(v447)); // rawload %448 @v447
    float v449 = v448.x; // %449
    uint v450 = asuint(v449); // %450
    uint v451 = v450 & 536870911u; // %451
    Texture2D<float4> h453 = ResourceDescriptorHeap[heap_slot(v451)]; // %453 heap Texture2D<float4>
    float4 v454 = h453.Sample(s1, float2(v10, v11)); // %454
    float v455 = v454.x; // %455
    float v456 = v454.y; // %456
    float v457 = v454.z; // %457
    float v458 = v455 - v363; // %458
    float v459 = v456 - v358; // %459
    float v460 = v457 - v353; // %460
    float v461 = mad(v458, v446, v363); // %461
    float v462 = mad(v459, v446, v358); // %462
    float v463 = mad(v460, v446, v353); // %463
    v466 = v461; // phi from %441
    v467 = v463; // phi from %441
    v468 = v462; // phi from %441
    }
    uint v469 = v26 + 16u; // %469
    float4 v470 = asfloat(t252tab.Load4(v469)); // rawload %470 @v469
    float v471 = v470.x; // %471
    uint v472 = asuint(v471); // %472
    uint v473 = v472 >> 31u; // %473
    bool v474 = v473 != 0u; // %474
    uint v477 = v472 << 4u; // %477
    uint sh479; ByteAddressBuffer h479 = open_heap_view(v472, sh479); // %479 heap-view BAB (word %472)
    uint v480 = v472 >> 27u; // %480
    uint v481 = v480 & 12u; // %481
    uint v482 = v474 ? v477 : v481; // %482
    float4 v483 = asfloat(h479.Load4(v482)); // rawload %483 via heap view
    float v484 = v483.x; // %484
    precise float v485 = mul_leg(v484, v468); // %485 GUARDED (both)
    precise float v490 = mul_leg(v484, v466); // %490 GUARDED (both)
    precise float v494 = mul_leg(v484, v467); // %494 GUARDED (both)
    float v498 = mad(0.715399980545044f, v485, 0.000000e+00f); // %498
    float v499 = mad(0.21250000596046448f, v490, v498); // %499
    float v500 = mad(0.07209999859333038f, v494, v499); // %500
    float v501 = 0.03999999910593033f + v500; // %501
    float v502 = 1.000000e+00f / v501; // %502 plain fdiv (arcp)
    float4 v508 = asfloat(t252tab.Load4(v21)); // rawload %508 @v21
    float4 v505 = asfloat(t128.Load4(992u)); // rawload %505 @992u
    float v503 = mad(0.03999999910593033f, v502, 0.000000e+00f); // %503
    if (v64) { // br %465 -> %507/%504, join %516
    float v509 = v508.x; // %509
    uint v510 = asuint(v509); // %510
    uint v511 = v510 & 536870911u; // %511
    Buffer<float4> h513 = ResourceDescriptorHeap[heap_slot(v511)]; // %513 heap Buffer<float4>
    float4 v514 = h513[0u]; // %514 typed buffer load
    float v515 = v514.x; // %515
    v517 = v515; // phi from %507
    } else {
    float v506 = v505.z; // %506
    v517 = v506; // phi from %504
    }
    float v519 = saturate(v517); // %519
    uint v520 = asuint(v519); // %520
    if (v64) { // br %516 -> %524/%521, join %533
    float v526 = v508.x; // %526
    uint v527 = asuint(v526); // %527
    uint v528 = v527 & 536870911u; // %528
    Buffer<float4> h530 = ResourceDescriptorHeap[heap_slot(v528)]; // %530 heap Buffer<float4>
    float4 v531 = h530[0u]; // %531 typed buffer load
    float v532 = v531.y; // %532
    v534 = v532; // phi from %524
    } else {
    float v523 = v505.w; // %523
    v534 = v523; // phi from %521
    }
    float v536 = saturate(v534); // %536
    uint v537 = asuint(v536); // %537
    uint v538 = WaveReadLaneFirst(v520); // %538
    bool v539 = IsHelperLane(); // %539
    uint v540 = v539 ? v520 : v538; // %540
    uint v541 = WaveReadLaneFirst(v537); // %541
    uint v542 = v539 ? v537 : v541; // %542
    uint v543 = v542 | v540; // %543
    bool v544 = v543 == 0u; // %544
    if (v544) { // br %533 -> %871/%545, join %872
    v873 = v12; // phi from %871
    } else {
    uint v546 = v21 + 32u; // %546
    float4 v547 = asfloat(t252tab.Load4(v546)); // rawload %547 @v546
    float v548 = v547.x; // %548
    uint v549 = asuint(v548); // %549
    uint v550 = v549 & 536870911u; // %550
    Texture2D<float4> h552 = ResourceDescriptorHeap[heap_slot(v550)]; // %552 heap Texture2D<float4>
    float4 v553 = h552.Sample(s1, float2(v10, v11)); // %553
    float v554 = v553.x; // %554
    float v555 = v553.y; // %555
    float v556 = v553.z; // %556
    float4 v557 = asfloat(t128.Load4(1072u)); // rawload %557 @1072u
    float v558 = v557.y; // %558
    uint v559 = asuint(v558); // %559
    float v560 = v557.z; // %560
    uint v561 = asuint(v560); // %561
    precise float v562 = mul_leg(v484, v555); // %562 GUARDED (both)
    precise float v566 = mul_leg(v484, v554); // %566 GUARDED (both)
    precise float v570 = mul_leg(v484, v556); // %570 GUARDED (both)
    float v574 = mad(0.715399980545044f, v562, 0.000000e+00f); // %574
    float v575 = mad(0.21250000596046448f, v566, v574); // %575
    float v576 = mad(0.07209999859333038f, v570, v575); // %576
    uint v577 = asuint(v576); // %577
    float v578 = min(v576, v558); // %578
    float v579 = max(v576, v558); // %579
    float v580 = min(v579, v560); // %580
    float v581 = max(v578, v580); // %581
    float v582 = min(v578, v560); // %582
    uint v583 = v577 & 2147483647u; // %583
    bool v584 = v583 > 2139095040u; // %584
    uint v585 = v559 & 2147483647u; // %585
    bool v586 = v585 > 2139095040u; // %586
    uint v587 = v561 & 2147483647u; // %587
    bool v588 = v587 > 2139095040u; // %588
    bool v589 = v584 || v586; // %589
    bool v590 = v589 || v588; // %590
    float4 v607 = asfloat(t128.Load4(1024u)); // rawload %607 @1024u
    float4 v593 = asfloat(t128.Load4(896u)); // rawload %593 @896u
    float4 v597 = asfloat(t128.Load4(912u)); // rawload %597 @912u
    float v591 = v590 ? v582 : v581; // %591
    if (v64) { // br %545 -> %606/%592, join %618
    float v608 = v607.x; // %608
    float v609 = max(9.999999974752427e-07f, v591); // %609
    float v610 = 1.000000e+00f / v609; // %610 plain fdiv (arcp)
    precise float v611 = mul_leg(v608, v610); // %611 GUARDED (both)
    float v616 = log(v611); // %616
    uint v617 = asuint(v616); // %617
    v619 = v617; // phi from %606
    } else {
    float v594 = v593.y; // %594
    float v595 = v593.z; // %595
    float v596 = v593.w; // %596
    float v598 = v597.x; // %598
    float v599 = v596 + v591; // %599
    float v600 = mad(v598, v591, -1.000000e+01f); // %600
    float v601 = log(v599); // %601
    float v602 = v595 + v600; // %602
    float v603 = mad(0.6931471824645996f, v601, 0.000000e+00f); // %603
    float v604 = mad(v594, v603, v602); // %604
    uint v605 = asuint(v604); // %605
    v619 = v605; // phi from %592
    }
    float4 v620 = asfloat(t128.Load4(1008u)); // rawload %620 @1008u
    float v621 = v620.x; // %621
    uint v622 = asuint(v621); // %622
    float v623 = v620.y; // %623
    uint v624 = asuint(v623); // %624
    float v625 = v620.z; // %625
    uint v626 = asuint(v625); // %626
    float v627 = v620.w; // %627
    uint v628 = asuint(v627); // %628
    if (v64) { // br %618 -> %630/%629, join %691
    float v632 = v607.w; // %632
    uint v633 = asuint(v632); // %633
    bool v634 = v633 == 0u; // %634
    if (v634) { // br %630 -> %637/%635, join %685
    float v638 = v623 - v621; // %638
    float v639 = asfloat(v619); // %639
    float v640 = min(v639, v621); // %640
    float v641 = max(v639, v621); // %641
    float v642 = min(v641, v623); // %642
    float v643 = max(v640, v642); // %643
    float v644 = min(v640, v623); // %644
    uint v645 = v619 & 2147483647u; // %645
    bool v646 = v645 > 2139095040u; // %646
    uint v647 = v622 & 2147483647u; // %647
    bool v648 = v647 > 2139095040u; // %648
    uint v649 = v624 & 2147483647u; // %649
    bool v650 = v649 > 2139095040u; // %650
    bool v651 = v646 || v648; // %651
    bool v652 = v651 || v650; // %652
    float v653 = v652 ? v644 : v643; // %653
    float v654 = 1.000000e+00f / v638; // %654 plain fdiv (arcp)
    float v655 = v653 - v621; // %655
    precise float v656 = mul_leg(v655, v654); // %656 GUARDED (both)
    uint v661 = v21 + 56u; // %661
    float4 v662 = asfloat(t252tab.Load4(v661)); // rawload %662 @v661
    float v663 = v662.x; // %663
    uint v664 = asuint(v663); // %664
    uint v665 = v664 & 536870911u; // %665
    Texture1D<float4> h667 = ResourceDescriptorHeap[heap_slot(v665)]; // %667 heap Texture1D<float4>
    float4 v668 = h667.SampleLevel(s1, v656, 0.000000e+00); // %668
    float v669 = v668.x; // %669
    uint v670 = asuint(v669); // %670
    float v671 = min(v669, v625); // %671
    float v672 = max(v669, v625); // %672
    float v673 = min(v672, v627); // %673
    float v674 = max(v671, v673); // %674
    float v675 = min(v671, v627); // %675
    uint v676 = v670 & 2147483647u; // %676
    bool v677 = v676 > 2139095040u; // %677
    uint v678 = v626 & 2147483647u; // %678
    bool v679 = v678 > 2139095040u; // %679
    uint v680 = v628 & 2147483647u; // %680
    bool v681 = v680 > 2139095040u; // %681
    bool v682 = v677 || v679; // %682
    bool v683 = v682 || v681; // %683
    float v684 = v683 ? v675 : v674; // %684
    v686 = v684; // phi from %637
    } else {
    float v636 = v607.z; // %636
    v686 = v636; // phi from %635
    }
    float v687 = v607.y; // %687
    float v688 = asfloat(v619); // %688
    float v689 = mad(v687, v686, v688); // %689
    uint v690 = asuint(v689); // %690
    v692 = v690; // phi from %685
    } else {
    v692 = v619; // phi from %629
    }
    float4 v693 = asfloat(t128.Load4(1056u)); // rawload %693 @1056u
    float v694 = v693.x; // %694
    uint v695 = asuint(v694); // %695
    float v696 = v693.y; // %696
    uint v697 = asuint(v696); // %697
    float v698 = v693.z; // %698
    float v699 = v693.w; // %699
    float v701 = asfloat(v692); // %701
    float v702 = min(v701, v694); // %702
    float v703 = max(v701, v694); // %703
    float v704 = min(v703, v696); // %704
    float v705 = max(v702, v704); // %705
    float v706 = min(v702, v696); // %706
    uint v707 = v692 & 2147483647u; // %707
    bool v708 = v707 > 2139095040u; // %708
    uint v709 = v695 & 2147483647u; // %709
    bool v710 = v709 > 2139095040u; // %710
    uint v711 = v697 & 2147483647u; // %711
    bool v712 = v711 > 2139095040u; // %712
    bool v713 = v708 || v710; // %713
    bool v714 = v713 || v712; // %714
    float v715 = v714 ? v706 : v705; // %715
    uint v716 = asuint(v715); // %716
    uint v717 = 0x80000000u & v716; // %717
    uint v718 = 1065353216u | v717; // %718
    bool v719 = 0.000000e+00f < v715; // %719
    bool v720 = 0.000000e+00f > v715; // %720
    bool v721 = v719 || v720; // %721
    float v722 = abs(v715); // %722
    precise float v723 = mul_leg(v699, v722); // %723 GUARDED (both)
    uint v728 = v721 ? v718 : 0u; // %728
    float v729 = asfloat(v728); // %729
    float v730 = mad(v723, v729, v715); // %730
    float v731 = v698 + v730; // %731
    uint v732 = asuint(v731); // %732
    float v733 = min(v731, v694); // %733
    float v734 = max(v731, v694); // %734
    float v735 = min(v734, v696); // %735
    float v736 = max(v733, v735); // %736
    float v737 = min(v733, v696); // %737
    uint v738 = v732 & 2147483647u; // %738
    bool v739 = v738 > 2139095040u; // %739
    bool v740 = v739 || v710; // %740
    bool v741 = v740 || v712; // %741
    float v742 = v741 ? v737 : v736; // %742
    float v743 = v742 - v27; // %743
    float v744 = mad(v519, v743, v27); // %744
    if (v64) { // br %691 -> %759/%745, join %828
    float v761 = v607.x; // %761
    float v762 = max(9.999999974752427e-07f, v500); // %762
    float v763 = 1.000000e+00f / v762; // %763 plain fdiv (arcp)
    precise float v764 = mul_leg(v761, v763); // %764 GUARDED (both)
    float v769 = log(v764); // %769
    uint v770 = asuint(v769); // %770
    float v771 = v607.w; // %771
    uint v772 = asuint(v771); // %772
    bool v773 = v772 == 0u; // %773
    if (v773) { // br %759 -> %776/%774, join %823
    float v777 = v623 - v621; // %777
    float v778 = min(v769, v621); // %778
    float v779 = max(v769, v621); // %779
    float v780 = min(v779, v623); // %780
    float v781 = max(v778, v780); // %781
    float v782 = min(v778, v623); // %782
    uint v783 = v770 & 2147483647u; // %783
    bool v784 = v783 > 2139095040u; // %784
    uint v785 = v622 & 2147483647u; // %785
    bool v786 = v785 > 2139095040u; // %786
    uint v787 = v624 & 2147483647u; // %787
    bool v788 = v787 > 2139095040u; // %788
    bool v789 = v784 || v786; // %789
    bool v790 = v789 || v788; // %790
    float v791 = v790 ? v782 : v781; // %791
    float v792 = 1.000000e+00f / v777; // %792 plain fdiv (arcp)
    float v793 = v791 - v621; // %793
    precise float v794 = mul_leg(v793, v792); // %794 GUARDED (both)
    uint v799 = v21 + 56u; // %799
    float4 v800 = asfloat(t252tab.Load4(v799)); // rawload %800 @v799
    float v801 = v800.x; // %801
    uint v802 = asuint(v801); // %802
    uint v803 = v802 & 536870911u; // %803
    Texture1D<float4> h805 = ResourceDescriptorHeap[heap_slot(v803)]; // %805 heap Texture1D<float4>
    float4 v806 = h805.SampleLevel(s1, v794, 0.000000e+00); // %806
    float v807 = v806.x; // %807
    uint v808 = asuint(v807); // %808
    float v809 = min(v807, v625); // %809
    float v810 = max(v807, v625); // %810
    float v811 = min(v810, v627); // %811
    float v812 = max(v809, v811); // %812
    float v813 = min(v809, v627); // %813
    uint v814 = v808 & 2147483647u; // %814
    bool v815 = v814 > 2139095040u; // %815
    uint v816 = v626 & 2147483647u; // %816
    bool v817 = v816 > 2139095040u; // %817
    uint v818 = v628 & 2147483647u; // %818
    bool v819 = v818 > 2139095040u; // %819
    bool v820 = v815 || v817; // %820
    bool v821 = v820 || v819; // %821
    float v822 = v821 ? v813 : v812; // %822
    v824 = v822; // phi from %776
    } else {
    float v775 = v607.z; // %775
    v824 = v775; // phi from %774
    }
    float v825 = v607.y; // %825
    float v826 = mad(v825, v824, v769); // %826
    uint v827 = asuint(v826); // %827
    v829 = v827; // phi from %823
    } else {
    float v747 = v593.y; // %747
    float v748 = v593.z; // %748
    float v749 = v593.w; // %749
    float v751 = v597.x; // %751
    float v752 = v749 + v500; // %752
    float v753 = log(v752); // %753
    float v754 = mad(0.6931471824645996f, v753, 0.000000e+00f); // %754
    float v755 = mad(v751, v500, -1.000000e+01f); // %755
    float v756 = v748 + v755; // %756
    float v757 = mad(v747, v754, v756); // %757
    uint v758 = asuint(v757); // %758
    v829 = v758; // phi from %745
    }
    float v830 = asfloat(v829); // %830
    float v831 = min(v830, v694); // %831
    float v832 = max(v830, v694); // %832
    float v833 = min(v832, v696); // %833
    float v834 = max(v831, v833); // %834
    float v835 = min(v831, v696); // %835
    uint v836 = v829 & 2147483647u; // %836
    bool v837 = v836 > 2139095040u; // %837
    bool v838 = v837 || v710; // %838
    bool v839 = v838 || v712; // %839
    float v840 = v839 ? v835 : v834; // %840
    uint v841 = asuint(v840); // %841
    uint v843 = 0x80000000u & v841; // %843
    uint v844 = 1065353216u | v843; // %844
    bool v845 = 0.000000e+00f < v840; // %845
    bool v846 = 0.000000e+00f > v840; // %846
    bool v847 = v845 || v846; // %847
    float v848 = abs(v840); // %848
    precise float v849 = mul_leg(v699, v848); // %849 GUARDED (both)
    uint v853 = v847 ? v844 : 0u; // %853
    float v854 = asfloat(v853); // %854
    float v855 = mad(v849, v854, v840); // %855
    float v856 = v698 + v855; // %856
    uint v857 = asuint(v856); // %857
    float v858 = min(v856, v694); // %858
    float v859 = max(v856, v694); // %859
    float v860 = min(v859, v696); // %860
    float v861 = max(v858, v860); // %861
    float v862 = min(v858, v696); // %862
    uint v863 = v857 & 2147483647u; // %863
    bool v864 = v863 > 2139095040u; // %864
    bool v865 = v864 || v710; // %865
    bool v866 = v865 || v712; // %866
    float v867 = v866 ? v862 : v861; // %867
    float v868 = v867 - v744; // %868
    float v869 = mad(v536, v868, v744); // %869
    float v870 = exp(v869); // %870
    v873 = v870; // phi from %828
    }
    float v875 = v369.x; // %875
    float v876 = v369.y; // %876
    float v877 = v369.z; // %877
    float v878 = v369.w; // %878
    uint v879 = asuint(v878); // %879
    bool v880 = v879 == 0u; // %880
    if (v880) { // br %872 -> %957/%881, join %958
    v959 = v485; // phi from %957
    v960 = v490; // phi from %957
    v961 = v494; // phi from %957
    } else {
    float v883 = v374.x; // %883
    float v884 = v374.y; // %884
    float v885 = v374.z; // %885
    float v886 = v374.w; // %886
    float v888 = v379.x; // %888
    float v889 = v379.y; // %889
    float v890 = v379.z; // %890
    float v891 = v379.w; // %891
    float v893 = v384.x; // %893
    float v894 = v384.w; // %894
    float v895 = v10 - v883; // %895
    float v896 = v11 - v884; // %896
    precise float v897 = mul_leg(v890, v895); // %897 GUARDED (both)
    precise float v902 = mul_leg(v888, v895); // %902 GUARDED (both)
    float v906 = mad(v891, v896, v897); // %906
    float v907 = mad(v889, v896, v902); // %907
    precise float v908 = mul_leg(v886, v906); // %908 GUARDED (both)
    precise float v913 = mul_leg(v885, v907); // %913 GUARDED (both)
    float v918 = -v893; // %918
    float v919 = mad(v908, v908, v918); // %919
    float v920 = mad(v913, v913, v919); // %920
    precise float v921 = mul_leg(v894, v920); // %921 GUARDED (both)
    float v926 = max(0.000000e+00f, v921); // %926
    bool v927 = 1.000000e+00f > v926; // %927
    float v928 = mad(-1.000000e+01f, v926, 0.000000e+00f); // %928
    float v929 = exp(v928); // %929
    float v930 = 1.000000e+00f - v929; // %930
    float v931 = -2.000000e+00f + v926; // %931
    float v932 = -1.000000e+00f + v926; // %932
    uint v933 = asuint(v930); // %933
    float v934 = mad(1.000000e+01f, v931, 0.000000e+00f); // %934
    bool v935 = 0.000000e+00f < v932; // %935
    float v936 = exp(v934); // %936
    uint v937 = asuint(v936); // %937
    uint v938 = v935 ? v937 : 0u; // %938
    uint v939 = v927 ? v933 : v938; // %939
    float v940 = asfloat(v939); // %940
    float v941 = 0.9980499744415283f + v940; // %941
    float v942 = v927 ? v940 : v941; // %942
    precise float v943 = mul_leg(v878, v942); // %943 GUARDED (both)
    float v948 = -v490; // %948
    float v949 = mad(v875, v490, v948); // %949
    float v950 = -v494; // %950
    float v951 = mad(v877, v494, v950); // %951
    float v952 = -v485; // %952
    float v953 = mad(v876, v485, v952); // %953
    float v954 = mad(v949, v943, v490); // %954
    float v955 = mad(v951, v943, v494); // %955
    float v956 = mad(v953, v943, v485); // %956
    v959 = v956; // phi from %881
    v960 = v954; // phi from %881
    v961 = v955; // phi from %881
    }
    if (v18) { // br %958 -> %1033/%962, join %1623
    float4 v1034 = asfloat(t128.Load4(960u)); // rawload %1034 @960u
    float v1035 = v1034.x; // %1035
    uint v1036 = asuint(v1035); // %1036
    bool v1037 = v1036 == 0u; // %1037
    if (v1037) { // br %1033 -> %1099/%1038, join %1100
    v1101 = 1.000000e+00f; // phi from %1099
    } else {
    float4 v1039 = h133.Load(int3((int)(4u), (int)(0u), 0)); // %1039 texload 2D
    float v1040 = v1039.y; // %1040
    float v1041 = v1039.z; // %1041
    float v1042 = v1034.y; // %1042
    float v1043 = v1034.z; // %1043
    float v1044 = v1034.w; // %1044
    float4 v1045 = asfloat(t128.Load4(976u)); // rawload %1045 @976u
    float v1046 = v1045.x; // %1046
    float v1047 = log(v12); // %1047
    float v1048 = 9.99999993922529e-09f + v500; // %1048
    float v1049 = log(v1048); // %1049
    float v1050 = 9.99999993922529e-09f + v1040; // %1050
    float v1051 = 9.99999993922529e-09f + v1041; // %1051
    float v1052 = log(v1050); // %1052
    float v1053 = log(v1051); // %1053
    float v1054 = v1053 - v1052; // %1054
    float v1055 = v1049 - v1052; // %1055
    float v1056 = v1047 + v1049; // %1056
    float v1057 = max(9.99999993922529e-09f, v1054); // %1057
    float v1058 = mad(9.687500e-01f, v1055, 0.000000e+00f); // %1058
    float v1059 = 1.000000e+00f / v1057; // %1059 plain fdiv (arcp)
    float v1060 = mad(v1058, v1059, 1.562500e-02f); // %1060
    uint v1061 = v21 + 148u; // %1061
    float4 v1062 = asfloat(t252tab.Load4(v1061)); // rawload %1062 @v1061
    float v1063 = v1062.x; // %1063
    uint v1064 = asuint(v1063); // %1064
    uint v1065 = v1064 & 536870911u; // %1065
    Texture3D<float4> h1067 = ResourceDescriptorHeap[heap_slot(v1065)]; // %1067 heap Texture3D<float4>
    float4 v1068 = h1067.Sample(s1, float3(v10, v11, v1060)); // %1068
    float v1069 = v1068.x; // %1069
    float v1070 = v1068.y; // %1070
    uint v1071 = v21 + 116u; // %1071
    float4 v1072 = asfloat(t252tab.Load4(v1071)); // rawload %1072 @v1071
    float v1073 = v1072.x; // %1073
    uint v1074 = asuint(v1073); // %1074
    uint v1075 = v1074 & 536870911u; // %1075
    Texture2D<float4> h1077 = ResourceDescriptorHeap[heap_slot(v1075)]; // %1077 heap Texture2D<float4>
    float4 v1078 = h1077.Sample(s1, float2(v10, v11)); // %1078
    float v1079 = v1078.x; // %1079
    float v1080 = 1.000000e+00f / v1070; // %1080 plain fdiv (arcp)
    bool v1081 = 0.0010000000474974513f > v1070; // %1081
    precise float v1082 = mul_leg(v1069, v1080); // %1082 GUARDED (both)
    float v1087 = v1081 ? v1079 : v1082; // %1087
    float v1088 = v1079 - v1087; // %1088
    float v1089 = v1087 + v1047; // %1089
    float v1090 = -2.473931074142456f - v1056; // %1090
    float v1091 = mad(v1046, v1088, v1089); // %1091
    float v1092 = 2.473931074142456f + v1091; // %1092
    float v1093 = v1056 - v1091; // %1093
    bool v1094 = 0.000000e+00f < v1092; // %1094
    float v1095 = mad(v1044, v1093, v1090); // %1095
    float v1096 = v1094 ? v1043 : v1042; // %1096
    float v1097 = mad(v1096, v1092, v1095); // %1097
    float v1098 = exp(v1097); // %1098
    v1101 = v1098; // phi from %1038
    }
    uint v1102 = v26 + 24u; // %1102
    float4 v1103 = asfloat(t252tab.Load4(v1102)); // rawload %1103 @v1102
    float v1104 = v1103.x; // %1104
    uint v1105 = asuint(v1104); // %1105
    uint v1106 = v1105 >> 31u; // %1106
    bool v1107 = v1106 != 0u; // %1107
    uint v1110 = v1105 << 4u; // %1110
    uint sh1112; ByteAddressBuffer h1112 = open_heap_view(v1105, sh1112); // %1112 heap-view BAB (word %1105)
    uint v1113 = v1105 >> 27u; // %1113
    uint v1114 = v1113 & 12u; // %1114
    uint v1115 = v1107 ? v1110 : v1114; // %1115
    uint v1116 = 2147483584u - v1115; // %1116
    uint v1117 = min(1520u, v1116); // %1117 UMin
    uint v1118 = v1117 + v1115; // %1118
    float4 v1119 = asfloat(h1112.Load4(v1118)); // rawload %1119 via heap view
    float v1120 = v1119.x; // %1120
    uint v1121 = asuint(v1120); // %1121
    int v1122 = (int)v1; // %1122 fptosi
    int v1123 = (int)v2; // %1123 fptosi
    float4 v1124 = asfloat(t128.Load4(64u)); // rawload %1124 @64u
    float v1125 = v1124.x; // %1125
    float v1126 = v1124.y; // %1126
    float4 v1127 = asfloat(t128.Load4(1312u)); // rawload %1127 @1312u
    float v1128 = v1127.y; // %1128
    uint v1129 = asuint(v1128); // %1129
    float v1130 = v1127.z; // %1130
    uint v1131 = 63u & v1122; // %1131
    uint v1132 = 63u & v1123; // %1132
    precise float v1133 = mul_leg(v1101, v960); // %1133 GUARDED (both)
    precise float v1138 = mul_leg(v1101, v961); // %1138 GUARDED (both)
    float4 v1142 = asfloat(t130.Load4(64u)); // rawload %1142 @64u
    float v1143 = v1142.x; // %1143
    float v1144 = v1142.y; // %1144
    uint v1145 = v1121 & 31u; // %1145
    bool v1146 = v1129 == 0u; // %1146
    uint v1147 = v26 + 84u; // %1147
    float4 v1148 = asfloat(t252tab.Load4(v1147)); // rawload %1148 @v1147
    float v1149 = v1148.x; // %1149
    uint v1150 = asuint(v1149); // %1150
    uint v1151 = v1150 & 536870911u; // %1151
    Texture2DArray<float4> h1153 = ResourceDescriptorHeap[heap_slot(v1151)]; // %1153 heap Texture2DArray<float4>
    float4 v1154 = h1153.Load(int4((int)(v1131), (int)(v1132), (int)(v1145), 0)); // %1154 texload 2DArray (x,y,slice)
    float v1155 = v1154.x; // %1155
    float4 v1156 = h1153.Load(int4((int)(v1132), (int)(v1131), (int)(v1145), 0)); // %1156 texload 2DArray (x,y,slice)
    float v1157 = v1156.x; // %1157
    precise float v1158 = mul_leg(v1143, v1126); // %1158 GUARDED (both)
    precise float v1163 = mul_leg(v1144, v1126); // %1163 GUARDED (both)
    float v1167 = mad(v1155, 2.000000e+00f, -1.000000e+00f); // %1167
    float v1168 = mad(v1157, 2.000000e+00f, -1.000000e+00f); // %1168
    float v1169 = mad(v1158, v1167, v10); // %1169
    float v1170 = mad(v1163, v1168, v11); // %1170
    precise float v1171 = mul_leg(v1101, v959); // %1171 GUARDED (both)
    uint v1175 = v21 + 156u; // %1175
    float4 v1176 = asfloat(t252tab.Load4(v1175)); // rawload %1176 @v1175
    float v1177 = v1176.x; // %1177
    uint v1178 = asuint(v1177); // %1178
    uint v1179 = v1178 & 536870911u; // %1179
    Texture2D<float4> h1181 = ResourceDescriptorHeap[heap_slot(v1179)]; // %1181 heap Texture2D<float4>
    float4 v1182 = h1181.Sample(s2, float2(v1169, v1170)); // %1182
    float v1183 = v1182.x; // %1183
    float v1184 = v1182.y; // %1184
    float v1185 = v1182.z; // %1185
    precise float v1186 = mul_leg(v484, v1183); // %1186 GUARDED (both)
    precise float v1190 = mul_leg(v484, v1184); // %1190 GUARDED (both)
    precise float v1194 = mul_leg(v484, v1185); // %1194 GUARDED (both)
    float v1198 = mad(v1125, v1186, v1133); // %1198
    float v1199 = mad(v1125, v1190, v1171); // %1199
    float v1200 = mad(v1125, v1194, v1138); // %1200
    precise float v1201 = mul_leg(v1198, v12); // %1201 GUARDED (both)
    precise float v1206 = mul_leg(v1199, v12); // %1206 GUARDED (both)
    precise float v1210 = mul_leg(v1200, v12); // %1210 GUARDED (both)
    float v1214 = max(0.000000e+00f, v1201); // %1214
    float v1215 = max(0.000000e+00f, v1206); // %1215
    float v1216 = max(0.000000e+00f, v1210); // %1216
    uint v1217 = asuint(v1216); // %1217
    if (v1146) { // br %1100 -> %1268/%1218, join %1269
    v1270 = v1215; // phi from %1268
    v1271 = v1214; // phi from %1268
    v1272 = v1217; // phi from %1268
    } else {
    float v1219 = v15.w; // %1219
    float v1220 = v1127.x; // %1220
    float v1221 = 1.000000e+00f / v1220; // %1221 plain fdiv (arcp)
    precise float v1222 = mul_leg(v1214, v1221); // %1222 GUARDED (both)
    precise float v1227 = mul_leg(v1215, v1221); // %1227 GUARDED (both)
    precise float v1231 = mul_leg(v1216, v1221); // %1231 GUARDED (both)
    float v1235 = log(v1222); // %1235
    float v1236 = log(v1227); // %1236
    float v1237 = log(v1231); // %1237
    precise float v1238 = mul_leg(v1219, v1235); // %1238 GUARDED (both)
    precise float v1243 = mul_leg(v1219, v1236); // %1243 GUARDED (both)
    float v1247 = exp(v1238); // %1247
    precise float v1248 = mul_leg(v1219, v1237); // %1248 GUARDED (both)
    float v1252 = exp(v1243); // %1252
    float v1253 = exp(v1248); // %1253
    precise float v1254 = mul_leg(v1220, v1247); // %1254 GUARDED (both)
    precise float v1259 = mul_leg(v1220, v1252); // %1259 GUARDED (both)
    precise float v1263 = mul_leg(v1220, v1253); // %1263 GUARDED (both)
    uint v1267 = asuint(v1263); // %1267
    v1270 = v1259; // phi from %1218
    v1271 = v1254; // phi from %1218
    v1272 = v1267; // phi from %1218
    }
    bool v1273 = 0xFFFFFFFFu == v40; // %1273
    if (v1273) { // br %1269 -> %1275/%1274, join %1410
    float4 v1276 = asfloat(t128.Load4(1328u)); // rawload %1276 @1328u
    float v1277 = v1276.x; // %1277
    float v1278 = v1276.y; // %1278
    float v1279 = v1276.z; // %1279
    float v1280 = v1276.w; // %1280
    float v1282 = v33.y; // %1282
    float v1283 = v33.z; // %1283
    bool v1284 = v1277 > v1271; // %1284
    float4 v1289 = asfloat(t128.Load4(1344u)); // rawload %1289 @1344u
    bool v1285 = v1278 < v1271; // %1285
    bool v1287 = !(v1285 || v1284); // %1287
    if (v1287) { // br %1275 -> %1305/%1288, join %1306
    v1307 = v1271; // phi from %1305
    v1308 = v1206; // phi from %1305
    } else {
    float v1290 = v1289.x; // %1290
    float v1291 = v1289.y; // %1291
    if (v1284) { // br %1288 -> %1293/%1292, join %1296
    float v1294 = v1271 - v1277; // %1294
    float v1295 = mad(v1290, v1294, v1279); // %1295
    v1297 = v1295; // phi from %1293
    } else {
    v1297 = v1206; // phi from %1292
    }
    bool v1298 = v1285 ? v1284 : true; // %1298
    if (v1298) { // br %1296 -> %1302/%1299, join %1303
    v1304 = v1297; // phi from %1302
    } else {
    float v1300 = v1271 - v1278; // %1300
    float v1301 = mad(v1291, v1300, v1280); // %1301
    v1304 = v1301; // phi from %1299
    }
    v1307 = v1304; // phi from %1303
    v1308 = v1304; // phi from %1303
    }
    uint v1312 = v21 + 88u; // %1312
    float4 v1313 = asfloat(t252tab.Load4(v1312)); // rawload %1313 @v1312
    bool v1309 = v1285 || v1284; // %1309
    if (v1309) { // br %1306 -> %1321/%1310, join %1322
    v1323 = v1307; // phi from %1321
    } else {
    float v1311 = mad(v1282, v1307, v1283); // %1311
    float v1314 = v1313.x; // %1314
    uint v1315 = asuint(v1314); // %1315
    uint v1316 = v1315 & 536870911u; // %1316
    Texture1D<float4> h1318 = ResourceDescriptorHeap[heap_slot(v1316)]; // %1318 heap Texture1D<float4>
    float4 v1319 = h1318.SampleLevel(s1, v1311, 0.000000e+00); // %1319
    float v1320 = v1319.x; // %1320
    v1323 = v1320; // phi from %1310
    }
    bool v1324 = v1277 > v1270; // %1324
    bool v1325 = v1278 < v1270; // %1325
    bool v1327 = !(v1325 || v1324); // %1327
    if (v1327) { // br %1322 -> %1345/%1328, join %1346
    v1347 = v1270; // phi from %1345
    } else {
    float v1330 = v1289.x; // %1330
    float v1331 = v1289.y; // %1331
    if (v1324) { // br %1328 -> %1333/%1332, join %1336
    float v1334 = v1270 - v1277; // %1334
    float v1335 = mad(v1330, v1334, v1279); // %1335
    v1337 = v1335; // phi from %1333
    } else {
    v1337 = v1308; // phi from %1332
    }
    bool v1338 = v1325 ? v1324 : true; // %1338
    if (v1338) { // br %1336 -> %1342/%1339, join %1343
    v1344 = v1337; // phi from %1342
    } else {
    float v1340 = v1270 - v1278; // %1340
    float v1341 = mad(v1331, v1340, v1280); // %1341
    v1344 = v1341; // phi from %1339
    }
    v1347 = v1344; // phi from %1343
    }
    bool v1348 = v1325 || v1324; // %1348
    if (v1348) { // br %1346 -> %1360/%1349, join %1361
    v1362 = v1347; // phi from %1360
    } else {
    float v1350 = mad(v1282, v1347, v1283); // %1350
    float v1353 = v1313.x; // %1353
    uint v1354 = asuint(v1353); // %1354
    uint v1355 = v1354 & 536870911u; // %1355
    Texture1D<float4> h1357 = ResourceDescriptorHeap[heap_slot(v1355)]; // %1357 heap Texture1D<float4>
    float4 v1358 = h1357.SampleLevel(s1, v1350, 0.000000e+00); // %1358
    float v1359 = v1358.x; // %1359
    v1362 = v1359; // phi from %1349
    }
    float v1363 = asfloat(v1272); // %1363
    bool v1364 = v1277 > v1363; // %1364
    bool v1365 = v1278 < v1363; // %1365
    bool v1367 = !(v1365 || v1364); // %1367
    if (v1367) { // br %1361 -> %1389/%1368, join %1390
    v1391 = v40; // phi from %1389
    v1392 = v1272; // phi from %1389
    } else {
    float v1370 = v1289.x; // %1370
    float v1371 = v1289.y; // %1371
    if (v1364) { // br %1368 -> %1373/%1372, join %1377
    float v1374 = v1363 - v1277; // %1374
    float v1375 = mad(v1370, v1374, v1279); // %1375
    uint v1376 = asuint(v1375); // %1376
    v1378 = v1376; // phi from %1373
    } else {
    v1378 = v40; // phi from %1372
    }
    bool v1379 = v1365 ? v1364 : true; // %1379
    if (v1379) { // br %1377 -> %1385/%1380, join %1386
    v1387 = v1378; // phi from %1385
    v1388 = v1272; // phi from %1385
    } else {
    float v1381 = v1363 - v1278; // %1381
    uint v1382 = asuint(v1381); // %1382
    float v1383 = mad(v1371, v1381, v1280); // %1383
    uint v1384 = asuint(v1383); // %1384
    v1387 = v1384; // phi from %1380
    v1388 = v1382; // phi from %1380
    }
    v1391 = v1387; // phi from %1386
    v1392 = v1388; // phi from %1386
    }
    bool v1393 = v1365 || v1364; // %1393
    if (v1393) { // br %1390 -> %1407/%1394, join %1408
    v1409 = v1391; // phi from %1407
    } else {
    float v1395 = asfloat(v1392); // %1395
    float v1396 = mad(v1282, v1395, v1283); // %1396
    float v1399 = v1313.x; // %1399
    uint v1400 = asuint(v1399); // %1400
    uint v1401 = v1400 & 536870911u; // %1401
    Texture1D<float4> h1403 = ResourceDescriptorHeap[heap_slot(v1401)]; // %1403 heap Texture1D<float4>
    float4 v1404 = h1403.SampleLevel(s1, v1396, 0.000000e+00); // %1404
    float v1405 = v1404.x; // %1405
    uint v1406 = asuint(v1405); // %1406
    v1409 = v1406; // phi from %1394
    }
    v1411 = v1362; // phi from %1408
    v1412 = v1323; // phi from %1408
    v1413 = v1409; // phi from %1408
    } else {
    v1411 = v1270; // phi from %1274
    v1412 = v1271; // phi from %1274
    v1413 = v1272; // phi from %1274
    }
    float v1414 = 0.00310505204834044f + v1412; // %1414
    float v1415 = asfloat(v1413); // %1415
    float v1416 = 0.00310505204834044f + v1415; // %1416
    float v1417 = 0.00310505204834044f + v1411; // %1417
    float v1418 = log(v1414); // %1418
    float v1419 = log(v1417); // %1419
    float v1420 = log(v1416); // %1420
    float v1421 = mad(0.06926407665014267f, v1418, 0.592205286026001f); // %1421
    float v1422 = mad(0.06926407665014267f, v1419, 0.592205286026001f); // %1422
    float v1423 = mad(0.06926407665014267f, v1420, 0.592205286026001f); // %1423
    uint v1424 = v21 + 72u; // %1424
    float4 v1425 = asfloat(t252tab.Load4(v1424)); // rawload %1425 @v1424
    float v1426 = v1425.x; // %1426
    uint v1427 = asuint(v1426); // %1427
    uint v1428 = v1427 & 536870911u; // %1428
    Texture3D<float4> h1430 = ResourceDescriptorHeap[heap_slot(v1428)]; // %1430 heap Texture3D<float4>
    float4 v1431 = h1430.SampleLevel(s1, float3(v1421, v1422, v1423), 0.000000e+00); // %1431
    float v1432 = v1431.x; // %1432
    float v1433 = v1431.y; // %1433
    float v1434 = v1431.z; // %1434
    uint v1435 = v21 + 12u; // %1435
    float4 v1436 = asfloat(t252tab.Load4(v1435)); // rawload %1436 @v1435
    float v1437 = v1436.x; // %1437
    uint v1438 = asuint(v1437); // %1438
    uint v1439 = v1438 >> 31u; // %1439
    bool v1440 = v1439 != 0u; // %1440
    uint v1443 = v1438 << 4u; // %1443
    uint sh1445; ByteAddressBuffer h1445 = open_heap_view(v1438, sh1445); // %1445 heap-view BAB (word %1438)
    uint v1446 = v1438 >> 27u; // %1446
    uint v1447 = v1446 & 12u; // %1447
    uint v1448 = v1440 ? v1443 : v1447; // %1448
    uint v1449 = 2147483584u - v1448; // %1449
    float4 v1450 = asfloat(h1445.Load4(v1448)); // rawload %1450 via heap view
    float v1451 = v1450.x; // %1451
    uint v1452 = asuint(v1451); // %1452
    bool v1453 = v1452 < 1u; // %1453
    if (v1453) { // br %1410 -> %1575/%1454, join %1576
    v1577 = v1432; // phi from %1575
    v1578 = v1433; // phi from %1575
    v1579 = v1434; // phi from %1575
    } else {
    float v1455 = mad(0.9696969985961914f, v1432, 0.01515151560306549f); // %1455
    float v1456 = mad(0.9696969985961914f, v1433, 0.01515151560306549f); // %1456
    float v1457 = mad(0.9696969985961914f, v1434, 0.01515151560306549f); // %1457
    uint v1458 = v21 + 96u; // %1458
    float4 v1459 = asfloat(t252tab.Load4(v1458)); // rawload %1459 @v1458
    float v1460 = v1459.x; // %1460
    uint v1461 = asuint(v1460); // %1461
    uint v1462 = v1461 & 536870911u; // %1462
    Texture3D<float4> h1464 = ResourceDescriptorHeap[heap_slot(v1462)]; // %1464 heap Texture3D<float4>
    float4 v1465 = h1464.SampleLevel(s1, float3(v1455, v1456, v1457), 0.000000e+00); // %1465
    float v1466 = v1465.x; // %1466
    float v1467 = v1465.y; // %1467
    float v1468 = v1465.z; // %1468
    uint v1469 = min(16u, v1449); // %1469 UMin
    uint v1470 = v1469 + v1448; // %1470
    float4 v1471 = asfloat(h1445.Load4(v1470)); // rawload %1471 via heap view
    float v1472 = v1471.x; // %1472
    float v1473 = v1471.y; // %1473
    float v1474 = v1471.z; // %1474
    float v1475 = v1471.w; // %1475
    uint v1476 = min(32u, v1449); // %1476 UMin
    uint v1477 = v1476 + v1448; // %1477
    float4 v1478 = asfloat(h1445.Load4(v1477)); // rawload %1478 via heap view
    float v1479 = v1478.x; // %1479
    float v1480 = v1478.y; // %1480
    float v1481 = v1478.z; // %1481
    float v1482 = v1478.w; // %1482
    uint v1483 = v21 + 140u; // %1483
    float4 v1484 = asfloat(t252tab.Load4(v1483)); // rawload %1484 @v1483
    float v1485 = v1484.x; // %1485
    uint v1486 = asuint(v1485); // %1486
    uint v1487 = v1486 & 536870911u; // %1487
    Texture2D<float4> h1489 = ResourceDescriptorHeap[heap_slot(v1487)]; // %1489 heap Texture2D<float4>
    float4 v1490 = h1489.Sample(s1, float2(v10, v11)); // %1490
    float v1491 = v1490.x; // %1491
    float v1492 = v1490.y; // %1492
    float v1493 = v1490.z; // %1493
    float v1494 = v67 - v1472; // %1494
    float v1495 = v67 - v1474; // %1495
    bool v1496 = v1474 > v67; // %1496
    precise float v1497 = mul_leg(v1494, v1473); // %1497 GUARDED (both)
    float v1502 = saturate(v1497); // %1502
    float v1503 = -v1475; // %1503
    precise float v1504 = mul_leg(v1503, v1495); // %1504 GUARDED (both)
    float v1509 = v1504 + 1.000000e+00f; // %1509
    float v1510 = saturate(v1509); // %1510
    uint v1511 = min(48u, v1449); // %1511 UMin
    uint v1512 = v1511 + v1448; // %1512
    float4 v1513 = asfloat(h1445.Load4(v1512)); // rawload %1513 via heap view
    float v1514 = v1513.x; // %1514
    float v1515 = v1513.y; // %1515
    bool v1516 = v1482 > v67; // %1516
    float v1517 = v1496 ? v1502 : v1510; // %1517
    float v1518 = v1517 + v1479; // %1518
    float v1519 = saturate(v1518); // %1519
    float v1520 = v67 - v1480; // %1520
    precise float v1521 = mul_leg(v1520, v1481); // %1521 GUARDED (both)
    float v1526 = saturate(v1521); // %1526
    float v1527 = v1467 - v1433; // %1527
    float v1528 = v1466 - v1432; // %1528
    float v1529 = v1468 - v1434; // %1529
    float v1530 = mad(v1527, v1519, v1433); // %1530
    float v1531 = mad(v1528, v1519, v1432); // %1531
    float v1532 = mad(v1529, v1519, v1434); // %1532
    float v1533 = v67 - v1482; // %1533
    float v1534 = mad(0.9696969985961914f, v1530, 0.01515151560306549f); // %1534
    float v1535 = mad(0.9696969985961914f, v1531, 0.01515151560306549f); // %1535
    float v1536 = mad(0.9696969985961914f, v1532, 0.01515151560306549f); // %1536
    float v1537 = -v1514; // %1537
    precise float v1538 = mul_leg(v1537, v1533); // %1538 GUARDED (both)
    float v1543 = v1538 + 1.000000e+00f; // %1543
    float v1544 = saturate(v1543); // %1544
    uint v1545 = v21 + 24u; // %1545
    float4 v1546 = asfloat(t252tab.Load4(v1545)); // rawload %1546 @v1545
    float v1547 = v1546.x; // %1547
    uint v1548 = asuint(v1547); // %1548
    uint v1549 = v1548 & 536870911u; // %1549
    Texture3D<float4> h1551 = ResourceDescriptorHeap[heap_slot(v1549)]; // %1551 heap Texture3D<float4>
    float4 v1552 = h1551.SampleLevel(s1, float3(v1535, v1534, v1536), 0.000000e+00); // %1552
    float v1553 = v1552.x; // %1553
    float v1554 = v1552.y; // %1554
    float v1555 = v1552.z; // %1555
    float v1556 = mad(0.7152000069618225f, v1492, 0.000000e+00f); // %1556
    float v1557 = v1516 ? v1526 : v1544; // %1557
    float v1558 = v1557 + v1515; // %1558
    float v1559 = saturate(v1558); // %1559
    float v1560 = mad(0.2125999927520752f, v1491, v1556); // %1560
    float v1561 = mad(0.0722000002861023f, v1493, v1560); // %1561
    float v1562 = v1554 - v1530; // %1562
    float v1563 = v1553 - v1531; // %1563
    float v1564 = v1555 - v1532; // %1564
    precise float v1565 = (v1562 * v1559); // folded mul_leg->* : both finite (OPT_TABLE)
    precise float v1568 = (v1563 * v1559); // folded mul_leg->* : both finite (OPT_TABLE)
    precise float v1570 = (v1564 * v1559); // folded mul_leg->* : both finite (OPT_TABLE)
    float v1572 = mad(v1565, v1561, v1530); // %1572
    float v1573 = mad(v1568, v1561, v1531); // %1573
    float v1574 = mad(v1570, v1561, v1532); // %1574
    v1577 = v1573; // phi from %1454
    v1578 = v1572; // phi from %1454
    v1579 = v1574; // phi from %1454
    }
    float v1580 = -0.4183773100376129f + v1577; // %1580
    float v1581 = -0.4183773100376129f + v1578; // %1581
    float v1582 = -0.4183773100376129f + v1579; // %1582
    float v1583 = 1.000000e+00f / v1130; // %1583 plain fdiv (arcp)
    float v1584 = mad(1.400000e+01f, v1580, 0.000000e+00f); // %1584
    float v1585 = mad(1.400000e+01f, v1581, 0.000000e+00f); // %1585
    float v1586 = mad(1.400000e+01f, v1582, 0.000000e+00f); // %1586
    float v1587 = v1130 + -1.000000e+00f; // %1587
    float v1588 = exp(v1584); // %1588
    precise float v1589 = mul_leg(v1587, v1583); // %1589 GUARDED (both)
    float v1594 = exp(v1585); // %1594
    float v1595 = mad(5.000000e-01f, v1583, 0.000000e+00f); // %1595
    float v1596 = exp(v1586); // %1596
    float v1597 = mad(0.18000000715255737f, v1588, 1.0000000116860974e-07f); // %1597
    float v1598 = mad(0.18000000715255737f, v1594, 1.0000000116860974e-07f); // %1598
    float v1599 = log(v1597); // %1599
    float v1600 = mad(0.18000000715255737f, v1596, 1.0000000116860974e-07f); // %1600
    float v1601 = log(v1598); // %1601
    float v1602 = log(v1600); // %1602
    float v1603 = mad(0.0714285746216774f, v1599, 0.5950866937637329f); // %1603
    float v1604 = mad(0.0714285746216774f, v1601, 0.5950866937637329f); // %1604
    float v1605 = mad(v1589, v1603, v1595); // %1605
    float v1606 = mad(0.0714285746216774f, v1602, 0.5950866937637329f); // %1606
    float v1607 = mad(v1589, v1604, v1595); // %1607
    float v1608 = mad(v1589, v1606, v1595); // %1608
    uint v1609 = v21 + 124u; // %1609
    float4 v1610 = asfloat(t252tab.Load4(v1609)); // rawload %1610 @v1609
    float v1611 = v1610.x; // %1611
    uint v1612 = asuint(v1611); // %1612
    uint v1613 = v1612 & 536870911u; // %1613
    Texture3D<float4> h1615 = ResourceDescriptorHeap[heap_slot(v1613)]; // %1615 heap Texture3D<float4>
    float4 v1616 = h1615.SampleLevel(s1, float3(v1605, v1607, v1608), 0.000000e+00); // %1616
    float v1617 = v1616.x; // %1617
    uint v1618 = asuint(v1617); // %1618
    float v1619 = v1616.y; // %1619
    uint v1620 = asuint(v1619); // %1620
    float v1621 = v1616.z; // %1621
    uint v1622 = asuint(v1621); // %1622
    v1624 = v1618; // phi from %1576
    v1625 = v1620; // phi from %1576
    v1626 = v1622; // phi from %1576
    } else {
    uint v963 = v21 + 4u; // %963
    float4 v964 = asfloat(t252tab.Load4(v963)); // rawload %964 @v963
    float v965 = v964.x; // %965
    uint v966 = asuint(v965); // %966
    uint v967 = v966 & 536870911u; // %967
    Buffer<float4> h969 = ResourceDescriptorHeap[heap_slot(v967)]; // %969 heap Buffer<float4>
    float4 v970 = h969[0u]; // %970 typed buffer load
    float v971 = v970.x; // %971
    float v972 = v970.y; // %972
    float v973 = v970.z; // %973
    precise float v974 = mul_leg(v961, v873); // %974 GUARDED (both)
    precise float v979 = mul_leg(v959, v873); // %979 GUARDED (both)
    float4 v983 = h969[1u]; // %983 typed buffer load
    float v984 = v983.x; // %984
    float v985 = v983.y; // %985
    float v986 = v983.z; // %986
    float v987 = v983.w; // %987
    precise float v988 = mul_leg(v960, v873); // %988 GUARDED (both)
    float v992 = max(0.000000e+00f, v974); // %992
    float v993 = max(0.000000e+00f, v979); // %993
    float v994 = max(0.000000e+00f, v988); // %994
    float v995 = mad(v993, v971, v972); // %995
    float v996 = mad(v994, v971, v972); // %996
    float v997 = mad(v992, v971, v972); // %997
    float v998 = mad(v994, v971, v984); // %998
    float v999 = mad(v995, v993, v986); // %999
    float v1000 = mad(v996, v994, v986); // %1000
    float v1001 = mad(v997, v992, v986); // %1001
    float v1002 = mad(v992, v971, v984); // %1002
    float v1003 = mad(v993, v971, v984); // %1003
    float v1004 = 1.000000e+00f / v999; // %1004 plain fdiv (arcp)
    float v1005 = mad(v998, v994, v985); // %1005
    float v1006 = mad(v1002, v992, v985); // %1006
    float v1007 = 1.000000e+00f / v1000; // %1007 plain fdiv (arcp)
    float v1008 = mad(v1003, v993, v985); // %1008
    float v1009 = 1.000000e+00f / v1001; // %1009 plain fdiv (arcp)
    float v1010 = -v987; // %1010
    float v1011 = mad(v1008, v1004, v1010); // %1011
    float v1012 = mad(v1005, v1007, v1010); // %1012
    precise float v1013 = mul_leg(v1011, v973); // %1013 GUARDED (both)
    float v1018 = saturate(v1013); // %1018
    uint v1019 = asuint(v1018); // %1019
    float v1020 = mad(v1006, v1009, v1010); // %1020
    precise float v1021 = mul_leg(v1020, v973); // %1021 GUARDED (both)
    float v1025 = saturate(v1021); // %1025
    uint v1026 = asuint(v1025); // %1026
    precise float v1027 = mul_leg(v1012, v973); // %1027 GUARDED (both)
    float v1031 = saturate(v1027); // %1031
    uint v1032 = asuint(v1031); // %1032
    v1624 = v1032; // phi from %962
    v1625 = v1019; // phi from %962
    v1626 = v1026; // phi from %962
    }
    float4 v1627 = asfloat(t128.Load4(544u)); // rawload %1627 @544u
    float v1628 = v1627.x; // %1628
    float v1629 = v1627.y; // %1629
    float v1630 = v1627.z; // %1630
    float v1631 = v1627.w; // %1631
    uint v1632 = asuint(v1631); // %1632
    bool v1633 = v1632 == 0u; // %1633
    if (v1633) { // br %1623 -> %1793/%1634, join %1794
    v1795 = v1624; // phi from %1793
    v1796 = v1625; // phi from %1793
    v1797 = v1626; // phi from %1793
    } else {
    float4 v1635 = asfloat(t128.Load4(528u)); // rawload %1635 @528u
    float v1636 = v1635.x; // %1636
    float v1637 = v1635.y; // %1637
    float v1638 = v1635.z; // %1638
    float v1639 = v1635.w; // %1639
    float4 v1640 = asfloat(t128.Load4(560u)); // rawload %1640 @560u
    float v1641 = v1640.x; // %1641
    float v1642 = v1640.y; // %1642
    float v1643 = v1640.z; // %1643
    float v1644 = v1640.w; // %1644
    float4 v1645 = asfloat(t128.Load4(576u)); // rawload %1645 @576u
    float v1646 = v1645.x; // %1646
    float v1647 = v1645.z; // %1647
    float v1648 = v1645.w; // %1648
    float v1649 = v10 - v1636; // %1649
    float v1650 = v11 - v1637; // %1650
    precise float v1651 = mul_leg(v1643, v1649); // %1651 GUARDED (both)
    precise float v1656 = mul_leg(v1641, v1649); // %1656 GUARDED (both)
    float v1660 = mad(v1644, v1650, v1651); // %1660
    float v1661 = mad(v1642, v1650, v1656); // %1661
    precise float v1662 = mul_leg(v1639, v1660); // %1662 GUARDED (both)
    precise float v1667 = mul_leg(v1638, v1661); // %1667 GUARDED (both)
    float v1672 = -v1646; // %1672
    float v1673 = mad(v1662, v1662, v1672); // %1673
    float v1674 = mad(v1667, v1667, v1673); // %1674
    precise float v1675 = mul_leg(v1674, v1648); // %1675 GUARDED (both)
    float v1680 = saturate(v1675); // %1680
    uint v1681 = v21 + 20u; // %1681
    float4 v1682 = asfloat(t252tab.Load4(v1681)); // rawload %1682 @v1681
    float v1683 = v1682.x; // %1683
    uint v1684 = asuint(v1683); // %1684
    uint v1685 = v1684 & 536870911u; // %1685
    Texture1D<float4> h1687 = ResourceDescriptorHeap[heap_slot(v1685)]; // %1687 heap Texture1D<float4>
    float4 v1688 = h1687.Sample(s1, v1680); // %1688
    float v1689 = v1688.w; // %1689
    bool v1690 = v1647 <= 1.000000e+00f; // %1690
    bool v1691 = v1647 > 1.000000e+00f; // %1691
    precise float v1692 = mul_leg(v1631, v1689); // %1692 GUARDED (both)
    if (v1690) { // br %1634 -> %1725/%1697, join %1726
    v1727 = v1624; // phi from %1725
    v1728 = v1625; // phi from %1725
    v1729 = v1626; // phi from %1725
    } else {
    float v1698 = asfloat(v1624); // %1698
    float v1699 = v1647 + v1698; // %1699
    float v1700 = asfloat(v1625); // %1700
    float v1701 = v1647 + v1700; // %1701
    float v1702 = asfloat(v1626); // %1702
    float v1703 = v1647 + v1702; // %1703
    float v1704 = 1.000000e+00f / v1699; // %1704 plain fdiv (arcp)
    float v1705 = 1.000000e+00f / v1701; // %1705 plain fdiv (arcp)
    float v1706 = 1.000000e+00f / v1703; // %1706 plain fdiv (arcp)
    precise float v1707 = mul_leg(v1698, v1704); // %1707 GUARDED (both)
    uint v1712 = asuint(v1707); // %1712
    precise float v1713 = mul_leg(v1700, v1705); // %1713 GUARDED (both)
    uint v1718 = asuint(v1713); // %1718
    precise float v1719 = mul_leg(v1702, v1706); // %1719 GUARDED (both)
    uint v1724 = asuint(v1719); // %1724
    v1727 = v1712; // phi from %1697
    v1728 = v1718; // phi from %1697
    v1729 = v1724; // phi from %1697
    }
    float v1730 = max(v1628, 0.000000e+00f); // %1730
    float v1731 = min(v1730, 5.000000e-01f); // %1731
    float v1732 = max(v1629, 0.000000e+00f); // %1732
    float v1733 = min(v1732, 5.000000e-01f); // %1733
    float v1734 = max(v1630, 0.000000e+00f); // %1734
    float v1735 = min(v1734, 5.000000e-01f); // %1735
    float v1736 = v1691 ? v1731 : v1628; // %1736
    float v1737 = asfloat(v1727); // %1737
    float v1738 = v1736 - v1737; // %1738
    float v1739 = v1691 ? v1733 : v1629; // %1739
    float v1740 = asfloat(v1728); // %1740
    float v1741 = v1739 - v1740; // %1741
    float v1742 = v1691 ? v1735 : v1630; // %1742
    float v1743 = asfloat(v1729); // %1743
    float v1744 = v1742 - v1743; // %1744
    float v1745 = mad(v1738, v1692, v1737); // %1745
    uint v1746 = asuint(v1745); // %1746
    float v1747 = mad(v1741, v1692, v1740); // %1747
    uint v1748 = asuint(v1747); // %1748
    float v1749 = mad(v1744, v1692, v1743); // %1749
    uint v1750 = asuint(v1749); // %1750
    if (v1691) { // br %1726 -> %1752/%1751, join %1794
    float v1753 = 1.000000e+00f - v1745; // %1753
    float v1754 = 1.000000e+00f - v1747; // %1754
    float v1755 = 1.000000e+00f - v1749; // %1755
    precise float v1756 = mul_leg(v1647, v1745); // %1756 GUARDED (both)
    precise float v1761 = mul_leg(v1647, v1747); // %1761 GUARDED (both)
    float v1765 = max(9.999999974752427e-07f, v1753); // %1765
    float v1766 = max(9.999999974752427e-07f, v1754); // %1766
    float v1767 = max(9.999999974752427e-07f, v1755); // %1767
    precise float v1768 = mul_leg(v1647, v1749); // %1768 GUARDED (both)
    float v1772 = 1.000000e+00f / v1765; // %1772 plain fdiv (arcp)
    float v1773 = 1.000000e+00f / v1766; // %1773 plain fdiv (arcp)
    float v1774 = 1.000000e+00f / v1767; // %1774 plain fdiv (arcp)
    precise float v1775 = mul_leg(v1756, v1772); // %1775 GUARDED (both)
    uint v1780 = asuint(v1775); // %1780
    precise float v1781 = mul_leg(v1761, v1773); // %1781 GUARDED (both)
    uint v1786 = asuint(v1781); // %1786
    precise float v1787 = mul_leg(v1768, v1774); // %1787 GUARDED (both)
    uint v1792 = asuint(v1787); // %1792
    v1795 = v1780; // phi from %1752
    v1796 = v1786; // phi from %1752
    v1797 = v1792; // phi from %1752
    } else {
    v1795 = v1746; // phi from %1751
    v1796 = v1748; // phi from %1751
    v1797 = v1750; // phi from %1751
    }
    }
    if (v18) { // br %1794 -> %1856/%1798, join %1857
    v1858 = v1795; // phi from %1856
    v1859 = v1796; // phi from %1856
    v1860 = v1797; // phi from %1856
    } else {
    float4 v1799 = asfloat(t129.Load4(32u)); // rawload %1799 @32u
    float v1800 = v1799.w; // %1800
    float4 v1801 = asfloat(t129.Load4(48u)); // rawload %1801 @48u
    float v1802 = v1801.x; // %1802
    float v1803 = v1801.y; // %1803
    float v1804 = v1801.z; // %1804
    float v1805 = asfloat(v1795); // %1805
    float v1806 = log(v1805); // %1806
    bool v1807 = 0.0031308000907301903f > v1805; // %1807
    float v1808 = asfloat(v1796); // %1808
    float v1809 = log(v1808); // %1809
    float v1810 = asfloat(v1797); // %1810
    float v1811 = log(v1810); // %1811
    precise float v1812 = mul_leg(v1800, v1805); // %1812 GUARDED (both)
    uint v1817 = asuint(v1812); // %1817
    precise float v1818 = mul_leg(v1802, v1806); // %1818 GUARDED (both)
    precise float v1823 = mul_leg(v1802, v1809); // %1823 GUARDED (both)
    precise float v1827 = mul_leg(v1802, v1811); // %1827 GUARDED (both)
    precise float v1831 = mul_leg(v1800, v1808); // %1831 GUARDED (both)
    uint v1835 = asuint(v1831); // %1835
    precise float v1836 = mul_leg(v1800, v1810); // %1836 GUARDED (both)
    uint v1840 = asuint(v1836); // %1840
    float v1841 = exp(v1818); // %1841
    float v1842 = exp(v1823); // %1842
    float v1843 = exp(v1827); // %1843
    float v1844 = -v1804; // %1844
    float v1845 = mad(v1841, v1803, v1844); // %1845
    uint v1846 = asuint(v1845); // %1846
    float v1847 = mad(v1842, v1803, v1844); // %1847
    uint v1848 = asuint(v1847); // %1848
    uint v1849 = v1807 ? v1817 : v1846; // %1849
    bool v1850 = 0.0031308000907301903f > v1808; // %1850
    float v1851 = mad(v1843, v1803, v1844); // %1851
    uint v1852 = asuint(v1851); // %1852
    uint v1853 = v1850 ? v1835 : v1848; // %1853
    bool v1854 = 0.0031308000907301903f > v1810; // %1854
    uint v1855 = v1854 ? v1840 : v1852; // %1855
    v1858 = v1849; // phi from %1798
    v1859 = v1853; // phi from %1798
    v1860 = v1855; // phi from %1798
    }
    float v1861 = asfloat(v1858); // %1861
    float v1862 = mad(0.5149000287055969f, v1861, 0.000000e+00f); // %1862
    float v1863 = mad(0.2653999924659729f, v1861, 0.000000e+00f); // %1863
    float v1864 = mad(0.024800000712275505f, v1861, 0.000000e+00f); // %1864
    float4 v1865 = asfloat(t128.Load4(1104u)); // rawload %1865 @1104u
    float v1866 = v1865.x; // %1866
    float v1867 = v1865.y; // %1867
    float v1868 = v1865.z; // %1868
    float v1869 = v1865.w; // %1869
    float4 v1870 = asfloat(t128.Load4(1120u)); // rawload %1870 @1120u
    float v1871 = v1870.x; // %1871
    float v1872 = v1870.y; // %1872
    float v1873 = asfloat(v1859); // %1873
    float v1874 = mad(0.32440000772476196f, v1873, v1862); // %1874
    float v1875 = mad(0.6704000234603882f, v1873, v1863); // %1875
    float v1876 = mad(0.12479999661445618f, v1873, v1864); // %1876
    float4 v1877 = asfloat(t128.Load4(1152u)); // rawload %1877 @1152u
    float v1878 = v1877.x; // %1878
    float v1879 = v1877.y; // %1879
    float v1880 = v1877.z; // %1880
    float v1881 = v1877.w; // %1881
    uint v1882 = asuint(v1881); // %1882
    float v1883 = asfloat(v1860); // %1883
    float v1884 = mad(0.1606999933719635f, v1883, v1874); // %1884
    float v1885 = mad(0.06419999897480011f, v1883, v1875); // %1885
    float v1886 = mad(0.8503999710083008f, v1883, v1876); // %1886
    float v1887 = max(0.009999999776482582f, v1884); // %1887
    float v1888 = max(0.000000e+00f, v1885); // %1888
    float v1889 = max(0.000000e+00f, v1886); // %1889
    float v1890 = 1.000000e+00f / v1887; // %1890 plain fdiv (arcp)
    float v1891 = v1889 + v1888; // %1891
    bool v1892 = v1882 == 0u; // %1892
    float v1893 = mad(v1891, v1890, 1.000000e+00f); // %1893
    float v1894 = mad(v1893, 1.3300000429153442f, -1.6799999475479126f); // %1894
    precise float v1895 = mul_leg(v1894, v1888); // %1895 GUARDED (both)
    float v1900 = mad(v503, v1871, v1872); // %1900
    float v1901 = saturate(v1900); // %1901
    precise float v1902 = mul_leg(v1869, v1895); // %1902 GUARDED (both)
    float v1907 = -v1861; // %1907
    float v1908 = mad(v1902, v1866, v1907); // %1908
    float v1909 = -v1873; // %1909
    float v1910 = mad(v1902, v1867, v1909); // %1910
    float v1911 = -v1883; // %1911
    float v1912 = mad(v1902, v1868, v1911); // %1912
    float v1913 = mad(v1908, v1901, v1861); // %1913
    float v1914 = mad(v1910, v1901, v1873); // %1914
    float v1915 = mad(v1912, v1901, v1883); // %1915
    if (v1892) { // br %1857 -> %1960/%1916, join %1961
    v1962 = v1913; // phi from %1960
    v1963 = v1914; // phi from %1960
    v1964 = v1915; // phi from %1960
    } else {
    float4 v1917 = asfloat(t128.Load4(1168u)); // rawload %1917 @1168u
    float v1918 = v1917.x; // %1918
    float v1919 = v1917.y; // %1919
    float v1920 = v1917.z; // %1920
    float v1921 = v1917.w; // %1921
    float v1922 = 5.000000e-01f - v1879; // %1922
    float v1923 = 5.000000e-01f - v1878; // %1923
    float v1924 = v1919 - v1918; // %1924
    float v1925 = v1920 - v1921; // %1925
    float v1926 = mad(v1924, v10, v1918); // %1926
    float v1927 = mad(v1925, v11, v1921); // %1927
    float v1928 = -5.000000e-01f + v10; // %1928
    float v1929 = -5.000000e-01f + v11; // %1929
    float v1930 = 1.000000e+00f / v1926; // %1930 plain fdiv (arcp)
    precise float v1931 = mul_leg(v1880, v1928); // %1931 GUARDED (both)
    precise float v1936 = mul_leg(v1880, v1929); // %1936 GUARDED (both)
    float v1940 = 1.000000e+00f / v1927; // %1940 plain fdiv (arcp)
    float v1941 = mad(v1936, v1930, v1922); // %1941
    float v1942 = mad(v1931, v1940, v1923); // %1942
    uint v1943 = v21 + 132u; // %1943
    float4 v1944 = asfloat(t252tab.Load4(v1943)); // rawload %1944 @v1943
    float v1945 = v1944.x; // %1945
    uint v1946 = asuint(v1945); // %1946
    uint v1947 = v1946 & 536870911u; // %1947
    Texture2D<float4> h1949 = ResourceDescriptorHeap[heap_slot(v1947)]; // %1949 heap Texture2D<float4>
    float4 v1950 = h1949.Sample(s1, float2(v1942, v1941)); // %1950
    float v1951 = v1950.x; // %1951
    float v1952 = v1950.y; // %1952
    float v1953 = v1950.z; // %1953
    float v1954 = v1951 - v1913; // %1954
    float v1955 = v1952 - v1914; // %1955
    float v1956 = v1953 - v1915; // %1956
    float v1957 = mad(v1881, v1954, v1913); // %1957
    float v1958 = mad(v1881, v1955, v1914); // %1958
    float v1959 = mad(v1881, v1956, v1915); // %1959
    v1962 = v1957; // phi from %1916
    v1963 = v1958; // phi from %1916
    v1964 = v1959; // phi from %1916
    }
    uint v1965 = v26 + 24u; // %1965
    float4 v1966 = asfloat(t252tab.Load4(v1965)); // rawload %1966 @v1965
    float v1967 = v1966.x; // %1967
    uint v1968 = asuint(v1967); // %1968
    uint v1969 = v1968 >> 31u; // %1969
    bool v1970 = v1969 != 0u; // %1970
    uint v1973 = v1968 << 4u; // %1973
    uint sh1975; ByteAddressBuffer h1975 = open_heap_view(v1968, sh1975); // %1975 heap-view BAB (word %1968)
    uint v1976 = v1968 >> 27u; // %1976
    uint v1977 = v1976 & 12u; // %1977
    uint v1978 = v1970 ? v1973 : v1977; // %1978
    uint v1979 = 2147483584u - v1978; // %1979
    uint v1980 = min(1520u, v1979); // %1980 UMin
    uint v1981 = v1980 + v1978; // %1981
    float4 v1982 = asfloat(h1975.Load4(v1981)); // rawload %1982 via heap view
    float v1983 = v1982.x; // %1983
    uint v1984 = asuint(v1983); // %1984
    uint v1985 = (uint)v1; // %1985 fptoui
    uint v1986 = (uint)v2; // %1986 fptoui
    uint v1987 = 63u & v1985; // %1987
    uint v1988 = 63u & v1986; // %1988
    uint v1989 = v1984 & 31u; // %1989
    float4 v1990 = asfloat(t129.Load4(0u)); // rawload %1990 @0u
    float v1991 = v1990.w; // %1991
    uint v1992 = asuint(v1991); // %1992
    float4 v1993 = asfloat(t128.Load4(384u)); // rawload %1993 @384u
    float v1994 = v1993.x; // %1994
    float v1995 = v1993.y; // %1995
    float v1996 = v1993.z; // %1996
    uint v1997 = v26 + 84u; // %1997
    float4 v1998 = asfloat(t252tab.Load4(v1997)); // rawload %1998 @v1997
    float v1999 = v1998.x; // %1999
    uint v2000 = asuint(v1999); // %2000
    uint v2001 = v2000 & 536870911u; // %2001
    Texture2DArray<float4> h2003 = ResourceDescriptorHeap[heap_slot(v2001)]; // %2003 heap Texture2DArray<float4>
    float4 v2004 = h2003.Load(int4((int)(v1987), (int)(v1988), (int)(v1989), 0)); // %2004 texload 2DArray (x,y,slice)
    float v2005 = v2004.x; // %2005
    float v2006 = mad(0.715399980545044f, v1963, 0.000000e+00f); // %2006
    float v2007 = mad(0.21250000596046448f, v1962, v2006); // %2007
    float v2008 = mad(0.07209999859333038f, v1964, v2007); // %2008
    bool v2009 = v1992 == 0u; // %2009
    float v2010 = mad(v2005, 2.000000e+00f, -1.000000e+00f); // %2010
    uint v2011 = asuint(v2010); // %2011
    if (v2009) { // br %1961 -> %2029/%2012, join %2030
    v2031 = v2010; // phi from %2029
    } else {
    float v2013 = abs(v2010); // %2013
    float v2014 = 1.000000e+00f - v2013; // %2014
    uint v2015 = 0x80000000u & v2011; // %2015
    uint v2016 = 1065353216u | v2015; // %2016
    bool v2017 = 0.000000e+00f < v2010; // %2017
    bool v2018 = 0.000000e+00f > v2010; // %2018
    bool v2019 = v2017 || v2018; // %2019
    float v2020 = sqrt(v2014); // %2020
    uint v2021 = v2019 ? v2016 : 0u; // %2021
    float v2022 = 1.000000e+00f - v2020; // %2022
    float v2023 = asfloat(v2021); // %2023
    precise float v2024 = (v2022 * v2023); // folded mul_leg->* : both finite (OPT_TABLE)
    v2031 = v2024; // phi from %2012
    }
    float v2032 = mad(v1994, v2031, v1962); // %2032
    float v2033 = mad(v1995, v2031, v1963); // %2033
    float v2034 = mad(v1996, v2031, v1964); // %2034
    if (v2009) { // br %2030 -> %2036/%2035, join %2045
    float v2038 = saturate(v2032); // %2038
    float v2040 = saturate(v2033); // %2040
    float v2042 = saturate(v2034); // %2042
    float v2044 = saturate(v2008); // %2044
    v2046 = v2038; // phi from %2036
    v2047 = v2044; // phi from %2036
    v2048 = v2040; // phi from %2036
    v2049 = v2042; // phi from %2036
    } else {
    v2046 = v2032; // phi from %2035
    v2047 = v2008; // phi from %2035
    v2048 = v2033; // phi from %2035
    v2049 = v2034; // phi from %2035
    }
    o.x = v2046; // store col 0
    o.y = v2048; // store col 1
    o.z = v2049; // store col 2
    o.w = v2047; // store col 3
    return o; // ret
}

