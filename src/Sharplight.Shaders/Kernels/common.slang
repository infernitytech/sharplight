#pragma once
// Sharplight common kernel helpers.
// Conventions shared by all kernels:
//  * Parameters are passed as an entry-point `uniform` struct: all pointers first, then 32-bit
//    scalars. On Vulkan this becomes a push-constant block (pointers = buffer device addresses),
//    on CUDA plain kernel parameters. No descriptor sets.
//  * Shapes and strides are compile-time constants injected as preprocessor macros; only the
//    token count T (and runtime scalars read through `rt`) are dynamic.
//  * SG = subgroup (wave/warp) size the kernel was specialized for.

#ifndef SG
#define SG 32
#endif

// SL_UNIFORM(x): x, a value every invocation of the workgroup computes alike (row table / run table loads) that guards a return or
// bounds a loop before a barrier. The identity here; on WGSL (wgsl_ptr.slang, #2146) a round trip through workgroupUniformLoad, so
// Tint's uniformity analysis accepts the barrier. Call it in uniform control flow only.
#ifndef SL_UNIFORM
#define SL_UNIFORM(x) (x)
#endif

// SL_UNROLL_IN_LOOP: [ForceUnroll] for a constant-count loop nested in a runtime loop. On WGSL (wgsl_ptr.slang, #2147) [loop]: SwiftShader
// (Chrome's CPU WebGPU adapter) needs memory exponential in the number of conditional loads in one loop body; decode_combine's 16
// unrolled `if (active && s < ns) num += ... load4(...)` in its wide-row loop exhausted Chrome's GPU process (> 13 GB), rolled it
// compiles in 0.3 s.
#ifndef SL_UNROLL_IN_LOOP
#define SL_UNROLL_IN_LOOP [ForceUnroll]
#endif

// SL_WGSL_LONG_CHAIN(n): 1 on WGSL when an unrolled accumulation over n steps (r = max(r, a[i]), s = fma(w[i], x[i], s)) is too
// long for Tint (Chrome's WGSL compiler): Slang folds such a chain into one nested expression, and Tint's parser stops at a
// recursion depth of ~128 ("maximum parser recursive depth reached", #2166). Kernels keep such loops rolled when it is 1.
#if SL_TARGET_WGSL
#define SL_WGSL_LONG_CHAIN(n) ((n) > 32)
#else
#define SL_WGSL_LONG_CHAIN(n) 0
#endif

// SL_NAN / SL_INF: a quiet NaN and +infinity as bit patterns. Tint (Chrome, Edge) evaluates bitcast<f32>(u32(0x7FC00000)) as a constant
// expression and rejects it ("value nan cannot be represented as 'f32'", likewise inf; WGSL has no NaN constant at all), so
// wgsl_ptr.slang replaces both there (#2176). Never write asfloat(<non-finite bits>) in a kernel that can reach WGSL: use these, or
// 1.0 / 0.0 and -1.0 / 0.0 (Slang's _slang_getInfinity helper on WGSL).
#ifndef SL_NAN
#define SL_NAN asfloat(0x7FC00000u)
#define SL_INF asfloat(0x7F800000u)
#endif

// CUDA C++ (SL_TARGET_CUDA): wave operations run over the lanes active when they execute (__activemask(), the semantics of
// subgroup operations on SPIR-V and MSL). Without this Slang's CUDA backend tracks the active mask through every branch and
// loop iteration of a kernel that has a wave operation (a __ballot_sync per branch), which made the decode attention 3.5x slower
// than its SPIR-V form. The kernels call wave operations in subgroup-uniform control flow or in branches whose lanes are
// meant to participate, as they must for SPIR-V.
// HIP on CDNA with 64-lane subgroups (SG 64, #2077): every wave operation over the whole wavefront (wave64_hip.slang).
#if SL_TARGET_CUDA && SG == 64
#include "wave64_hip.slang"
#endif
#if SL_TARGET_CUDA && !SL_WAVE64
#define WaveReadLaneAt(v, l) WaveMaskReadLaneAt(WaveGetConvergedMask(), v, l)
// Sum / Max / Min: float scalars through wave_sum_f / wave_max_f / wave_min_f below (an unrolled xor butterfly with every lane active,
// Slang's path otherwise; #2441); other types (integers: Slang emits redux.sync, vectors, half) through Slang's mask operations.
#define WaveActiveSum(v) sl_active_sum(v)
#define WaveActiveMax(v) sl_active_max(v)
#define WaveActiveMin(v) sl_active_min(v)
#define WaveActiveProduct(v) WaveMaskProduct(WaveGetConvergedMask(), v)
#define WaveActiveAllTrue(c) WaveMaskAllTrue(WaveGetConvergedMask(), c)
#define WaveActiveAnyTrue(c) WaveMaskAnyTrue(WaveGetConvergedMask(), c)
#define WaveIsFirstLane() WaveMaskIsFirstLane(WaveGetConvergedMask())
#define WavePrefixSum(v) WaveMaskPrefixSum(WaveGetConvergedMask(), v)
// A warp has 32 lanes on every CUDA GPU. Slang emits warpSize, which NVVM does not fold: `256 / lanes` and `tid / lanes` of the
// workgroup reductions became integer divisions and their loops over the per-warp partials runtime-bounded ones (#1711).
#define WaveGetLaneCount() 32u
#endif

#if SL_TARGET_CUDA
// exp as the hardware approximation (__expf: ex2.approx after a scale), the precision SPIR-V's Exp has on NVIDIA's Vulkan driver
// (GLSL.std.450 allows 3 + 2|x| ULP); Slang's CUDA output otherwise calls the correctly rounded expf (the prefill attention fe:
// 5 % faster with __expf).
float cu_fast_exp(float x)
{
    __target_switch { case cuda: __intrinsic_asm "__expf($0)"; }
}
float2 cu_fast_exp(float2 x) { return float2(cu_fast_exp(x.x), cu_fast_exp(x.y)); }
float3 cu_fast_exp(float3 x) { return float3(cu_fast_exp(x.x), cu_fast_exp(x.y), cu_fast_exp(x.z)); }
float4 cu_fast_exp(float4 x) { return float4(cu_fast_exp(x.x), cu_fast_exp(x.y), cu_fast_exp(x.z), cu_fast_exp(x.w)); }
half cu_fast_exp(half x) { return half(cu_fast_exp(float(x))); }
#define exp(x) cu_fast_exp(x)
#endif

// Float sums / maxima / minima over a subgroup (#1711: the row kernels' workgroup reductions; #2441: every float WaveActiveSum / Max / Min
// on CUDA, through the macros above), and the subgroup's first lane. CUDA: Slang's _waveSum / _waveMax take the lane count of the active
// mask at run time and loop over the shuffle offsets; with every lane active the shuffles here are unrolled, in the same order (xor 16,
// 8, 4, 2, 1), so the results are bit-identical. Other masks take Slang's path. SG 64 (HIP wave64): wave64_hip.slang.
#if SL_WAVE64
#elif SL_TARGET_CUDA
#define SL_WAVE_PRELUDE R"(
#ifndef SL_WAVE_PRELUDE_H
#define SL_WAVE_PRELUDE_H
__device__ __forceinline__ float sl_wave_sum_f(float v)
{
    const unsigned m = __activemask();
    if (m != 0xffffffffu) return _waveSum(m, v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sl_wave_max_f(float v)
{
    const unsigned m = __activemask();
    if (m != 0xffffffffu) return _waveMax(m, v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float sl_wave_min_f(float v)
{
    const unsigned m = __activemask();
    if (m != 0xffffffffu) return _waveMin(m, v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ bool sl_wave_first()
{
    unsigned l;
#ifdef SL_HIP
    l = __lane_id() & 31u; // the lane of the logical 32-lane warp (two per wavefront on wave64; HIP prelude)
#else
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
#endif
    return (int)l == __ffs(__activemask()) - 1;
}
#endif
)"
float wave_sum_f(float v)
{
    __target_switch { case cuda: __requirePrelude(SL_WAVE_PRELUDE); __intrinsic_asm "sl_wave_sum_f($0)"; }
}
float wave_max_f(float v)
{
    __target_switch { case cuda: __requirePrelude(SL_WAVE_PRELUDE); __intrinsic_asm "sl_wave_max_f($0)"; }
}
float wave_min_f(float v)
{
    __target_switch { case cuda: __requirePrelude(SL_WAVE_PRELUDE); __intrinsic_asm "sl_wave_min_f($0)"; }
}
bool wave_first_lane()
{
    __target_switch { case cuda: __requirePrelude(SL_WAVE_PRELUDE); __intrinsic_asm "sl_wave_first()"; }
}
// Targets of the WaveActiveSum / Max / Min macros above (#2441). A float scalar takes the butterfly: at a full mask Slang's own path
// runs the same xor 16, 8, 4, 2, 1 shuffles with the same operand order (a + shuffled), only as a loop whose length it reads from the
// mask at run time, so sums are bit-identical; maxima / minima are the same value in any order (fmaxf / fminf instead of Slang's
// a > b ? a : b differ only on NaN operands). Everything else (an exact match of the generic overloads) keeps Slang's operation.
float sl_active_sum(float v) { return wave_sum_f(v); }
float sl_active_max(float v) { return wave_max_f(v); }
float sl_active_min(float v) { return wave_min_f(v); }
__generic<SlWT : __BuiltinArithmeticType> SlWT sl_active_sum(SlWT v) { return WaveMaskSum(WaveGetConvergedMask(), v); }
__generic<SlWT : __BuiltinArithmeticType> SlWT sl_active_max(SlWT v) { return WaveMaskMax(WaveGetConvergedMask(), v); }
__generic<SlWT : __BuiltinArithmeticType> SlWT sl_active_min(SlWT v) { return WaveMaskMin(WaveGetConvergedMask(), v); }
__generic<SlWT : __BuiltinArithmeticType, let SlWN : int> vector<SlWT, SlWN> sl_active_sum(vector<SlWT, SlWN> v) { return WaveMaskSum(WaveGetConvergedMask(), v); }
__generic<SlWT : __BuiltinArithmeticType, let SlWN : int> vector<SlWT, SlWN> sl_active_max(vector<SlWT, SlWN> v) { return WaveMaskMax(WaveGetConvergedMask(), v); }
__generic<SlWT : __BuiltinArithmeticType, let SlWN : int> vector<SlWT, SlWN> sl_active_min(vector<SlWT, SlWN> v) { return WaveMaskMin(WaveGetConvergedMask(), v); }
#else
float wave_sum_f(float v) { return WaveActiveSum(v); }
float wave_max_f(float v) { return WaveActiveMax(v); }
float wave_min_f(float v) { return WaveActiveMin(v); }
bool wave_first_lane() { return WaveIsFirstLane(); }
#endif

// Runtime scalar slot of the KV offset (n_past) in the `rt` buffer (uint array).
#ifndef RT_N_PAST
#define RT_N_PAST 0
#endif

// Multi-sequence (continuous batching) forms of the stateful kernels; SLOT_CTX = cache rows per sequence slot.
#ifndef MULTI_SEQ
#define MULTI_SEQ 0
#endif
#ifndef SLOT_CTX
#define SLOT_CTX 0
#endif

// Paged KV caches (multi-sequence): the cache is a pool of PAGE_BS-row blocks and `pages` [slots, PAGE_MB] maps block
// pos / PAGE_BS of a slot to its physical block; otherwise slot s owns rows [s * SLOT_CTX, (s + 1) * SLOT_CTX).
#ifndef PAGED
#define PAGED 0
#endif

// The block table of a parameter struct (member `pages`, present only when PAGED).
#if PAGED
#define SEQ_PAGES(p) ((p).pages)
#else
#define SEQ_PAGES(p) ((int*)0)
#endif

// Cache row of position `pos` of sequence slot `slot`.
uint64_t seq_row(int* pages, uint slot, uint pos)
{
#if PAGED
    // Clamped so that positions past a sequence's end (tile tails whose loads a select discards) still address the cache.
    int block = pages[slot * PAGE_MB + min(pos / PAGE_BS, uint(PAGE_MB - 1))];
    return uint64_t(uint(max(block, 0))) * PAGE_BS + pos % PAGE_BS;
#else
    return uint64_t(slot) * SLOT_CTX + pos;
#endif
}

// Compressed caches (KV_COMP positions per row, see StateDefinition.Compression): row of entry `e` (positions [e * KV_COMP,
// (e + 1) * KV_COMP)) of slot `slot`, with COMP_SLOT_CTX rows per slot, or through the block table with ceil(PAGE_BS / KV_COMP) rows per
// block. Position `pos` closes the window of entry (pos + 1) / KV_COMP - 1 when (pos + 1) % KV_COMP == 0.
#ifndef KV_COMP
#define KV_COMP 1
#endif
#ifndef COMP_SLOT_CTX
#define COMP_SLOT_CTX 0
#endif
uint64_t seq_row_c(int* pages, uint slot, uint e)
{
#if PAGED
    uint first = e * KV_COMP;
    int block = pages[slot * PAGE_MB + min(first / PAGE_BS, uint(PAGE_MB - 1))];
    return uint64_t(uint(max(block, 0))) * ((PAGE_BS + KV_COMP - 1) / KV_COMP) + (first % PAGE_BS) / KV_COMP;
#else
    return uint64_t(slot) * COMP_SLOT_CTX + e;
#endif
}

float gelu_tanh(float x) { return 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x))); }
float erf_approx(float x)
{
    // Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7)
    float s = sign(x); x = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * x);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
    return s * y;
}
float gelu_erf(float x) { return 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865476)); }

// An integer address held in a variable, parameter or return value (#2482): uint64_t, on WGSL wgsl_ptr.slang's SlAddr (slot and offset
// apart, so `(T*)(a + n)` keeps a constant slot; a uint64_t would hold slot << SL_WG_OFFSET_BITS | offset and lose it). Write
// `addr_t a = uint64_t(ptr) + ...` where code computes addresses on integers; numbers (strides, byte counts) stay uint64_t. Only
// `+` / `-` with an integer keep the SlAddr; masks and `%` see the one-word form (`a - (uint(a) & 3)`, not `a & ~3`).
#if SL_TARGET_WGSL
typealias addr_t = SlAddr;
#else
typealias addr_t = uint64_t;
#endif

// Address `bytes` past `base`, computed on integers: NVIDIA's driver truncates a 64-bit OpPtrAccessChain index to 32 bits, so
// element or byte offsets into a tensor of 4 GiB or more (large KV caches, embedding tables) must not go through pointer indexing.
// WGSL (#2462): pointer arithmetic. Offsets there are 32 bits anyway, and an integer address (slot << SL_WG_OFFSET_BITS | offset,
// wgsl_ptr.slang) hides the pointer's slot from the compiler: the constant slot is not folded and every load through the result
// branches over the slots (SmolLM2-135M decode: the Q8_0 matvecs' binaries 1.4x as large, 3 % of the step's GPU time).
uint8_t* byteAt(uint8_t* base, uint64_t bytes)
{
#if SL_TARGET_WGSL
    return base + bytes;
#else
    return (uint8_t*)(uint64_t(base) + bytes);
#endif
}

// ---- 16-bit float helpers ----------------------------------------------------------------
float h2f(uint16_t h) { return f16tof32(uint(h)); }
float bf2f(uint16_t b) { return asfloat(uint(b) << 16); }
uint16_t f2h(float f) { return uint16_t(f32tof16(f)); }

// ---- weight formats ------------------------------------------------------------------------
// Each format provides load8(base, row, g, out float v[8]): the 8 consecutive logical values
// [8g, 8g+8) of row `row`, where ROW_BYTES is the byte size of one row (K elements).
// Formats are selected with WFMT_* = 1 macros so different weight types specialize the same kernel.

#define FMT_F32 0
#define FMT_F16 1
#define FMT_BF16 2
#define FMT_Q8_0 8
#define FMT_Q8_0R 108
#define FMT_Q4_0 2001
#define FMT_Q4_K 12
#define FMT_Q5_K 13
#define FMT_Q6_K 14
#define FMT_Q4_1 3
#define FMT_Q5_0 6
#define FMT_Q5_1 7
#define FMT_IQ4_NL 20
#define FMT_IQ4_XS 23
#define FMT_Q1_0 41
#define FMT_Q2_0 42
#define FMT_Q2_0_G128 142
#define FMT_TERN1_G128 143
// Trellis-coded formats (TrellisBlocks.cs), decoded through the codebook grid.
#define FMT_TRELLIS_V4K8 144
#define FMT_TRELLIS_V4K6 145
#define FMT_TRELLIS_V4K7 146
#define FMT_TRELLIS_V2K5 147
#define FMT_TRELLIS_V2K6 148
#define FMT_TRELLIS_V2K7 149
// ggml type ids of the formats decoded in quant_k.slang / quant_iq.slang.
#define FMT_Q2_K 10
#define FMT_Q3_K 11
#define FMT_IQ2_XXS 16
#define FMT_IQ2_XS 17
#define FMT_IQ3_XXS 18
#define FMT_IQ1_S 19
#define FMT_IQ3_S 21
#define FMT_IQ2_S 22
#define FMT_IQ1_M 29
#define FMT_TQ1_0 34
#define FMT_TQ2_0 35
#define FMT_MXFP4 39
#define FMT_MXFP4R 139
#define FMT_NVFP4 40
// NVFP4 / NVFP4_GS rows in planar groups of 128 rows (WeightRepack.Nvfp4Planar / Nvfp4GsPlanar, nvfp4p_* below).
#define FMT_NVFP4P 140
#define FMT_NVFP4P_GS 141
// FP8 formats decoded in quant_fp8.slang.
#define FMT_F8E4M3 50
#define FMT_F8E5M2 51
#define FMT_F8E4M3_B32 52
#define FMT_F8E4M3_B128 53
// The same in the aligned split layout [K codes][K / B f32 scales] (WeightRepack.Fp8B32Split / Fp8B128Split).
#define FMT_F8E4M3_B32R 152
#define FMT_F8E4M3_B128R 153
// f8e4m3_b128r rows in groups of 128 rows: [128 rows of K codes][K / 128 blocks of 128 f32 scales] (WeightRepack.Fp8B128Grouped).
#define FMT_F8E4M3_B128G 154
// Group-scaled formats of quantized Hugging Face checkpoints, decoded in quant_group.slang.
#define FMT_NVFP4_GS 60
#define FMT_Q4Z_G32 61
// Q4Z_G32 in the compact 148-byte blocks of 8 groups (WeightRepack.Q4zG32Compact, quant_group.slang; CUDA only, #2344).
#define FMT_Q4Z_G32C 161
#define FMT_Q4Z_G128 62
#define FMT_Q8Z_G32 63
#define FMT_Q8Z_G128 64
#define FMT_NF4_B64 65
#define FMT_FP4_B64 66
#define FMT_Q8A_G32 67
#define FMT_Q2S_G128 68
// Q4_1 codes in groups of 64 (MLX affine 4-bit, group 64), decoded by load8_q4_1_g64 below.
#define FMT_Q4_1_G64 69
// 8-bit codes with an f16 scale and offset per 64 (MLX affine 8-bit / 6-bit, group 64), decoded by load8_q8_1_g64 (quant_group.slang).
#define FMT_Q8_1_G64 70
// The same block with a bf16 scale and offset.
#define FMT_Q8_1B_G64 71
// Packed 6-bit codes with an f16 scale and offset per 64 (MLX affine 6-bit, group 64; #2409), decoded by load8_q6_1_g64 (quant_group.slang).
#define FMT_Q6_1_G64 72

// IQ formats (and NF4, its 16 f32 code values) decode through a lookup grid that lives in a device buffer (GridTables.cs). The lowering prepends its address to the parameter block
// of every kernel that reads such a weight: those kernels declare `uint* grid` first under HAS_GRID and call GRID_BIND(p) at the start of each entry
// point, which stores it in g_grid for the decoders (quant_iq.slang).
#if WFMT >= FMT_TRELLIS_V4K8 && WFMT <= FMT_TRELLIS_V2K7
#define WFMT_TRELLIS 1
#else
#define WFMT_TRELLIS 0
#endif
#if WFMT == FMT_IQ2_XXS || WFMT == FMT_IQ2_XS || WFMT == FMT_IQ2_S || WFMT == FMT_IQ3_XXS || WFMT == FMT_IQ3_S || WFMT == FMT_IQ1_S || WFMT == FMT_IQ1_M || WFMT_TRELLIS || WFMT == FMT_NF4_B64 || WFMT == FMT_FP4_B64
#define HAS_GRID 1
static uint* g_grid;
#define GRID_BIND(p) g_grid = (p).grid;
#else
#define HAS_GRID 0
#define GRID_BIND(p)
#endif

void load8_f32(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    float4* p = (float4*)(base + rowBytes * row + uint64_t(g) * 32);
    float4 a = p[0], b = p[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

void load8_f16(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint4 u = *(uint4*)(base + rowBytes * row + uint64_t(g) * 16);
    v[0] = f16tof32(u.x & 0xFFFF); v[1] = f16tof32(u.x >> 16);
    v[2] = f16tof32(u.y & 0xFFFF); v[3] = f16tof32(u.y >> 16);
    v[4] = f16tof32(u.z & 0xFFFF); v[5] = f16tof32(u.z >> 16);
    v[6] = f16tof32(u.w & 0xFFFF); v[7] = f16tof32(u.w >> 16);
}

void load8_bf16(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint4 u = *(uint4*)(base + rowBytes * row + uint64_t(g) * 16);
    v[0] = asfloat(u.x << 16); v[1] = asfloat(u.x & 0xFFFF0000u);
    v[2] = asfloat(u.y << 16); v[3] = asfloat(u.y & 0xFFFF0000u);
    v[4] = asfloat(u.z << 16); v[5] = asfloat(u.z & 0xFFFF0000u);
    v[6] = asfloat(u.w << 16); v[7] = asfloat(u.w & 0xFFFF0000u);
}

// Q8_0: block of 32 = { f16 d; int8 q[32]; } (34 bytes, 2-byte aligned)
void load8_q8_0(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint16_t* blk = (uint16_t*)(base + rowBytes * row + uint64_t(g >> 2) * 34);
    float d = h2f(blk[0]);
    uint q = (g & 3) * 4 + 1; // u16 index of the first quant pair
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        uint w = uint(blk[q + i]);
        v[2 * i] = d * float(int(w << 24) >> 24);
        v[2 * i + 1] = d * float(int(w << 16) >> 24);
    }
}

// Q8_0R (repacked): row = [K/32 f16 scales][K int8 quants]; rowBytes = 17K/16, scales take rowBytes/17.
void load8_q8_0r(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint8_t* r = base + rowBytes * row;
    float d = h2f(*(uint16_t*)(r + (g >> 2) * 2));
    // K % 64 == 0 keeps the quants 4-byte aligned; 8-byte aligned only where the row bytes (17 K / 16) are a multiple of 8 (K % 128 == 0).
    uint8_t* qp = r + rowBytes / 17 + uint64_t(g) * 8;
    uint2 q = (rowBytes & 7) == 0 ? *(uint2*)qp : uint2(*(uint*)qp, *(uint*)(qp + 4));
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        v[i] = d * float(int(q.x << (24 - 8 * i)) >> 24);
        v[4 + i] = d * float(int(q.y << (24 - 8 * i)) >> 24);
    }
}

// Q4_0: block of 32 = { f16 d; uint8 qs[16]; } (18 bytes). value j<16: lo nibble of qs[j]; j>=16: hi nibble of qs[j-16]
void load8_q4_0(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 2) * 18;
    float d = h2f(*(uint16_t*)blk);
    uint sub = g & 3;               // which 8-group inside the 32 block
    uint off = (sub & 1) * 8;       // qs byte offset
    uint shift = (sub >> 1) * 4;    // lo or hi nibble
    // The 8 code bytes as four 16-bit loads (2-byte aligned in the 18-byte blocks) instead of eight byte loads.
    uint16_t* q = (uint16_t*)(blk + 2 + off);
    uint w0 = uint(q[0]) | (uint(q[1]) << 16);
    uint w1 = uint(q[2]) | (uint(q[3]) << 16);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        v[i] = d * (float((w0 >> (8 * i + shift)) & 0xF) - 8.0);
        v[4 + i] = d * (float((w1 >> (8 * i + shift)) & 0xF) - 8.0);
    }
}

// K-quant 6-bit scale/min unpacking (ggml get_scale_min_k4).
void scale_min_k4(uint8_t* q, uint j, out float sc, out float mn)
{
    if (j < 4) { sc = float(uint(q[j]) & 63); mn = float(uint(q[j + 4]) & 63); }
    else
    {
        sc = float((uint(q[j + 4]) & 0xF) | ((uint(q[j - 4]) >> 6) << 4));
        mn = float((uint(q[j + 4]) >> 4) | ((uint(q[j]) >> 6) << 4));
    }
}

// scale_min_k4 on the 12 scale bytes held in three words (byte n in bits 8 (n % 4) of word n / 4).
// Byte selects instead of an indexed array, which would live in local memory.
uint kq_byte(uint3 words, uint n)
{
    uint w = n < 4 ? words.x : n < 8 ? words.y : words.z;
    return (w >> (8 * (n & 3))) & 0xFFu;
}
void scale_min_k4_words(uint3 words, uint j, out float sc, out float mn)
{
    if (j < 4) { sc = float(kq_byte(words, j) & 63); mn = float(kq_byte(words, j + 4) & 63); }
    else
    {
        sc = float((kq_byte(words, j + 4) & 0xF) | ((kq_byte(words, j - 4) >> 6) << 4));
        mn = float((kq_byte(words, j + 4) >> 4) | ((kq_byte(words, j) >> 6) << 4));
    }
}

// Q4_K: 256 values = { f16 d; f16 dmin; u8 scales[12]; u8 qs[128]; } (144 bytes)
void load8_q4_k(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 5) * 144;
    float d = h2f(*(uint16_t*)blk);
    float dmin = h2f(*(uint16_t*)(blk + 2));
    uint idx = (g & 31) * 8;        // value index inside the 256 block
    uint j = idx >> 6;              // 64-value chunk
    uint hi = (idx >> 5) & 1;       // second 32 of the chunk uses the high nibble
    uint l0 = idx & 31;
    float sc, mn;
    scale_min_k4(blk + 4, 2 * j + hi, sc, mn);
    float a = d * sc, b = dmin * mn;
    uint8_t* qs = blk + 16 + 32 * j + l0;
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
        v[i] = a * float((uint(qs[i]) >> (4 * hi)) & 0xF) - b;
}

// Q5_K: 256 values = { f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]; } (176 bytes)
void load8_q5_k(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 5) * 176;
    float d = h2f(*(uint16_t*)blk);
    float dmin = h2f(*(uint16_t*)(blk + 2));
    uint idx = (g & 31) * 8;
    uint j = idx >> 6;
    uint hi = (idx >> 5) & 1;
    uint l0 = idx & 31;
    float sc, mn;
    scale_min_k4(blk + 4, 2 * j + hi, sc, mn);
    float a = d * sc, b = dmin * mn;
    uint8_t* qh = blk + 16;
    uint8_t* qs = blk + 48 + 32 * j + l0;
    uint hbit = 2 * j + hi;
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
    {
        uint q = ((uint(qs[i]) >> (4 * hi)) & 0xF) | (((uint(qh[l0 + i]) >> hbit) & 1) << 4);
        v[i] = a * float(q) - b;
    }
}

// Q6_K: 256 values = { u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d; } (210 bytes)
void load8_q6_k(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 5) * 210;
    float d = h2f(*(uint16_t*)(blk + 208));
    uint idx = (g & 31) * 8;
    uint n = idx >> 7;              // 128-value half
    uint r = idx & 127;
    uint qd = r >> 5;               // quarter 0..3
    uint l0 = r & 31;
    float s = d * float(int(uint(blk[192 + n * 8 + (l0 >> 4) + 2 * qd]) << 24) >> 24);
    uint8_t* ql = blk + n * 64 + (qd & 1) * 32 + l0;
    uint8_t* qh = blk + 128 + n * 32 + l0;
    uint lshift = (qd >> 1) * 4;
    uint hshift = 2 * qd;
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
    {
        int q = int(((uint(ql[i]) >> lshift) & 0xF) | (((uint(qh[i]) >> hshift) & 3) << 4)) - 32;
        v[i] = s * float(q);
    }
}

// Q4_1: block of 32 = { f16 d; f16 m; u8 qs[16] } (20 bytes): x = d * nibble + m (j<16 lo nibble of qs[j], j>=16 hi nibble of qs[j-16]).
void load8_q4_1(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 2) * 20;
    float d = h2f(*(uint16_t*)blk), m = h2f(*(uint16_t*)(blk + 2));
    uint sub = g & 3, off = (sub & 1) * 8, shift = (sub >> 1) * 4;
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
        v[i] = d * float((uint(blk[4 + off + i]) >> shift) & 0xF) + m;
}

// Q4_1_G64: block of 64 = { f16 d; f16 m; u8 qs[32] } (36 bytes): two 16-byte runs of Q4_1 codes under one scale and offset, x = d * nibble + m.
void load8_q4_1_g64(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 3) * 36;
    float d = h2f(*(uint16_t*)blk), m = h2f(*(uint16_t*)(blk + 2));
    uint sub = g & 7, off = (sub >> 2) * 16 + (sub & 1) * 8, shift = ((sub >> 1) & 1) * 4;
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
        v[i] = d * float((uint(blk[4 + off + i]) >> shift) & 0xF) + m;
}

// Q5_0: block of 32 = { f16 d; u8 qh[4]; u8 qs[16] } (22 bytes): x = d * ((nibble | bit 4 from qh) - 16); Q5_1 adds an offset m instead: { f16 d; f16 m; u8 qh[4]; u8 qs[16] } (24 bytes), x = d * q5 + m.
void load8_q5(uint8_t* base, uint64_t rowBytes, uint row, uint g, bool withMin, out float v[8])
{
    uint bytes = withMin ? 24 : 22;
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 2) * bytes;
    float d = h2f(*(uint16_t*)blk);
    float m = withMin ? h2f(*(uint16_t*)(blk + 2)) : 0.0;
    uint8_t* hp = blk + (withMin ? 4 : 2);
    uint qh = uint(hp[0]) | (uint(hp[1]) << 8) | (uint(hp[2]) << 16) | (uint(hp[3]) << 24);
    uint sub = g & 3, off = (sub & 1) * 8, shift = (sub >> 1) * 4;
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
    {
        uint j = sub * 8 + i;                       // element index inside the block
        uint q = ((uint(hp[4 + off + i]) >> shift) & 0xF) | (((qh >> j) & 1u) << 4);
        v[i] = withMin ? d * float(q) + m : d * (float(q) - 16.0);
    }
}

// IQ4_NL / IQ4_XS: the nibble indexes the fixed codebook kvalues = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113},
// here as int8 bytes packed four per word. Never index a local array or a vector by the nibble: CUDA puts such an array in local
// memory and rebuilds it per lookup, and the drivers' dynamic vector extracts were not much better (#1277: the IQ4_XS split-K matvec of
// [5120 -> 17408] took 2.6 ms on CUDA and 0.87 ms on Vulkan, the IQ4_NL int-dot matvec 295 / 174 us, against Q4_0's 19 / 35 us).
// Metal is the exception for the f32 values (iq4_values8_bytes, #1299): Apple's compiler serves the local array well.
#define IQ4_KV0 0xBFAD9881u
#define IQ4_KV1 0xF6EADDCFu
#define IQ4_KV2 0x26190D01u
#define IQ4_KV3 0x71594535u

#if SL_TARGET_CUDA
// __byte_perm (PRMT): byte n of the result is byte s<4n+2:4n> of the 8-byte value b:a.
uint sl_byte_perm(uint a, uint b, uint s)
{
    __target_switch { case cuda: __intrinsic_asm "__byte_perm($0, $1, $2)"; }
}
#endif

#if SL_TARGET_METAL
// Metal: one codebook entry from a local array, one lookup per call (#1299: Apple's compiler serves such an array well, while an
// array indexed several times in one function or the two selects below make the matvecs compute-bound).
int iq4_code(uint nib)
{
    const int kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    return kv[nib];
}
#endif

// Four nibbles (the low 4 bits of each byte of u) through the codebook, as four int8 bytes: two selects pick the entry's word, a shift
// its byte (Metal: iq4_code).
uint iq4_bytes(uint u)
{
    uint r = 0;
    [ForceUnroll]
    for (uint i = 0; i < 4; i++)
    {
        uint n = (u >> (8 * i)) & 0xF;
#if SL_TARGET_METAL
        r |= (uint(iq4_code(n)) & 0xFF) << (8 * i);
#else
        uint w = (n & 8) != 0 ? ((n & 4) != 0 ? IQ4_KV3 : IQ4_KV2) : ((n & 4) != 0 ? IQ4_KV1 : IQ4_KV0);
        r |= ((w >> (8 * (n & 3))) & 0xFF) << (8 * i);
#endif
    }
    return r;
}

// The codebook bytes of the eight nibbles of q: x those of the low nibbles of its four bytes, y those of the high nibbles. On CUDA seven
// byte permutes (llama.cpp's get_int_from_table_16): entries 0..7 and 8..15 by the nibble's low 3 bits, then the half by its bit 3.
uint2 iq4_pair(uint q)
{
#if SL_TARGET_CUDA
    uint sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint t0 = sl_byte_perm(sl_byte_perm(IQ4_KV0, IQ4_KV1, q), sl_byte_perm(IQ4_KV2, IQ4_KV3, q), sel);
    uint t1 = sl_byte_perm(sl_byte_perm(IQ4_KV0, IQ4_KV1, q >> 16), sl_byte_perm(IQ4_KV2, IQ4_KV3, q >> 16), sel >> 16);
    return uint2(sl_byte_perm(t0, t1, 0x6420u), sl_byte_perm(t0, t1, 0x7531u));
#else
    return uint2(iq4_bytes(q & 0x0F0F0F0Fu), iq4_bytes((q >> 4) & 0x0F0F0F0Fu));
#endif
}

// The 32 codes of 16 code bytes through the IQ4 codebook (common.slang): lo the low nibbles'
// (values 0..15 of an IQ4 block), hi the high ones (16..31).
void iq4_codes(uint4 qs, out uint4 lo, out uint4 hi)
{
    uint2 a = iq4_pair(qs.x);
    uint2 b = iq4_pair(qs.y);
    uint2 c = iq4_pair(qs.z);
    uint2 d = iq4_pair(qs.w);
    lo = uint4(a.x, b.x, c.x, d.x);
    hi = uint4(a.y, b.y, c.y, d.y);
}

#if SL_TARGET_METAL
// Metal: eight IQ4 values from the 8 code bytes at p, read one byte at a time, each nibble (shift 0 or 4) through iq4_value, whose
// local array is indexed once per call. Apple's compiler makes the f32 matvecs compute-bound with the packed form below (#1299,
// benchmarks section 390, M6: IQ4_XS [5120 -> 17408]x2 fused gate/up 1188 us with iq4_pair, 789 us with only the used nibbles through
// the selects, 1157-1195 us with one array indexed eight times in one function, 711 us with iq4_code after an 8-byte load; 643 us here).
float iq4_value(uint nib)
{
    const int kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    return float(kv[nib]);
}

void iq4_values8_bytes(uint8_t* p, uint shift, float d, out float v[8])
{
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
        v[i] = d * iq4_value((uint(p[i]) >> shift) & 0xF);
}
#endif

// Eight IQ4 values: the low (shift 0) or high (shift 4) nibbles of the 8 code bytes q, scaled by d. Outside CUDA only the nibbles
// used go through the codebook (half the selects of iq4_pair).
void iq4_values8(uint2 q, uint shift, float d, out float v[8])
{
#if SL_TARGET_CUDA
    uint2 a = iq4_pair(q.x);
    uint2 b = iq4_pair(q.y);
    uint lo = shift == 0 ? a.x : a.y;
    uint hi = shift == 0 ? b.x : b.y;
#else
    uint lo = iq4_bytes((q.x >> shift) & 0x0F0F0F0Fu);
    uint hi = iq4_bytes((q.y >> shift) & 0x0F0F0F0Fu);
#endif
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        v[i] = d * float(int(lo << (24 - 8 * i)) >> 24);
        v[i + 4] = d * float(int(hi << (24 - 8 * i)) >> 24);
    }
}

// IQ4_NL: block of 32 = { f16 d; u8 qs[16] } (18 bytes); value j<16: lo nibble of qs[j]; j>=16: hi nibble of qs[j-16].
void load8_iq4_nl(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 2) * 18;
    float d = h2f(*(uint16_t*)blk);
    uint sub = g & 3;
#if SL_TARGET_METAL
    iq4_values8_bytes(blk + 2 + (sub & 1) * 8, (sub >> 1) * 4, d, v);
#else
    // Blocks are 2-byte aligned.
    uint16_t* q = (uint16_t*)(blk + 2 + (sub & 1) * 8);
    iq4_values8(uint2(uint(q[0]) | (uint(q[1]) << 16), uint(q[2]) | (uint(q[3]) << 16)), (sub >> 1) * 4, d, v);
#endif
}

// IQ4_XS: 256 values = { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] } (136 bytes); eight 32-value sub-blocks like IQ4_NL with a 6-bit scale (ls - 32).
void load8_iq4_xs(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 5) * 136;
    uint head = *(uint*)blk;
    float d = f16tof32(head & 0xFFFF);
    uint sh = head >> 16;
    uint ib = (g & 31) >> 2;        // 32-value sub-block
    uint sub = g & 3;
    uint ls = ((uint(blk[4 + (ib >> 1)]) >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
    float dl = d * float(int(ls) - 32);
#if SL_TARGET_METAL
    iq4_values8_bytes(blk + (8 + 16 * ib + (sub & 1) * 8), (sub >> 1) * 4, dl, v);
#else
    // 136-byte blocks are 8-byte aligned.
    iq4_values8(*(uint2*)(blk + (8 + 16 * ib + (sub & 1) * 8)), (sub >> 1) * 4, dl, v);
#endif
}

// Q1_0: 128 values = { f16 d; u8 bits[16] } (18 bytes); bit j (LSB first) set = +d, clear = -d.
void load8_q1_0(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 4) * 18;
    float d = h2f(*(uint16_t*)blk);
    uint b = uint(blk[2 + (g & 15)]);
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
        v[i] = ((b >> i) & 1) != 0 ? d : -d;
}

// Two-bit codes (Q2_0 group 64 and Q2_0_G128): { f16 d; u8 qs[GROUP/4] }; value j = ((qs[j/4] >> 2(j%4)) & 3) - 1, times d.
void load8_q2(uint8_t* base, uint64_t rowBytes, uint row, uint blockIdx, uint sub, uint blockBytes, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(blockIdx) * blockBytes;
    float d = h2f(*(uint16_t*)blk);
    uint w = uint(blk[2 + 2 * sub]) | (uint(blk[3 + 2 * sub]) << 8);
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
        v[i] = d * float(int((w >> (2 * i)) & 3) - 1);
}

// Dense ternary, group 128: { u8 qs[24]; u8 qh[2]; f16 d } (28 bytes), see DataType.Tern1_G128.
float tern_digit(uint b, uint n)
{
    uint pw = 1;
    for (uint i = 0; i < n; i++) pw *= 3;
    return float(int((((b * pw) & 255u) * 3u) >> 8) - 1);
}

void load8_tern1(uint8_t* base, uint64_t rowBytes, uint row, uint g, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 4) * 28;
    float d = h2f(*(uint16_t*)(blk + 26));
    uint sub = g & 15;
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
    {
        uint n, bi;
        if (sub < 10) { n = sub >> 1; bi = (sub & 1) * 8 + i; }
        else if (sub < 15) { n = sub - 10; bi = 16 + i; }
        else { n = uint(i) >> 1; bi = 24 + (uint(i) & 1); }
        v[i] = d * tern_digit(uint(blk[bi]), n);
    }
}

#if WFMT_TRELLIS
// Trellis-coded group-128 blocks { f16 d; u8 qs[steps * k / 8] } (TrellisBlocks.cs): the 16-bit state of step t, from the byte path
// (k = 8: qs[t - 1] << 8 | qs[t]) or the circular bit stream (16 bits from bit (steps - 1 - t) * k, LSB first).
uint trellis_state(uint8_t* qs, uint steps, uint k, uint t)
{
    if (k == 8)
    {
        return (uint(qs[(t + steps - 1) % steps]) << 8) | uint(qs[t]);
    }
    uint nbytes = steps * k / 8;
    uint off = (steps - 1 - t) * k;
    uint i0 = off >> 3;
    uint i1 = i0 + 1 >= nbytes ? i0 + 1 - nbytes : i0 + 1;
    uint i2 = i0 + 2 >= nbytes ? i0 + 2 - nbytes : i0 + 2;
    uint w = uint(qs[i0]) | (uint(qs[i1]) << 8) | (uint(qs[i2]) << 16);
    return (w >> (off & 7)) & 0xFFFFu;
}

// The codebook grid holds point p as one word (f16 value 0 | f16 value 1 << 16).
void trellis_point(uint p, float d, out float a, out float b)
{
    uint w = g_grid[p];
    a = d * f16tof32(w & 0xFFFFu);
    b = d * f16tof32(w >> 16);
}

// Four values per step (32 steps of k bits): group g covers steps 2 (g % 16) and 2 (g % 16) + 1 of block g / 16.
void load8_trellis4(uint8_t* base, uint64_t rowBytes, uint row, uint g, uint k, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 4) * (2 + 4 * k);
    float d = h2f(*(uint16_t*)blk);
    [ForceUnroll]
    for (uint i = 0; i < 2; i++)
    {
        uint x = (trellis_state(blk + 2, 32, k, (g & 15) * 2 + i) & 0x7FFFu) * 0x9E3779B1u;
        trellis_point(x >> 21, d, v[4 * i], v[4 * i + 1]);
        trellis_point((x >> 10) & 2047u, d, v[4 * i + 2], v[4 * i + 3]);
    }
}

// Two values per step (64 steps of k bits): group g covers steps 4 (g % 16) .. + 3 of block g / 16.
void load8_trellis2(uint8_t* base, uint64_t rowBytes, uint row, uint g, uint k, out float v[8])
{
    uint8_t* blk = base + rowBytes * row + uint64_t(g >> 4) * (2 + 8 * k);
    float d = h2f(*(uint16_t*)blk);
    [ForceUnroll]
    for (uint i = 0; i < 4; i++)
    {
        uint x = (trellis_state(blk + 2, 64, k, (g & 15) * 4 + i) & 0x7FFFu) * 0x9E3779B1u;
        trellis_point(x >> 21, d, v[2 * i], v[2 * i + 1]);
    }
}
#endif

// 16 bytes at any byte address: 4 or 5 aligned words, funnel-shifted (the fifth word is read only when the address is not
// word aligned, as the bytes may end the buffer).
uint4 load16_any(addr_t at)
{
    uint lo = uint(at & 3);
    uint* wp = (uint*)(at - lo);
    uint sh = lo * 8;
    uint4 q = uint4(wp[0], wp[1], wp[2], wp[3]);
    if (sh != 0)
    {
        q = (q >> sh) | (uint4(wp[1], wp[2], wp[3], wp[4]) << (32 - sh));
    }
    return q;
}

// MXFP4R (WeightRepack.Mxfp4Split): rows in groups of 16, each group [16 rows x K/2 code bytes][K/32 blocks x 16 rows E8M0
// scales], rowBytes = 17 K / 32 as in MXFP4. Block b of row `row` has its 16 code bytes (16-byte aligned) at
// mxfp4r_codes(..) + 16 b and its scale at mxfp4r_scale(.., b): the scales of one block of a row group are 16 adjacent bytes,
// so the rows of a tile read their scales from a few sectors. `table` is the start of the matrix (a multiple of 16 rows).
addr_t mxfp4r_codes(uint8_t* table, uint64_t rowBytes, uint row)
{
    return uint64_t(table) + uint64_t(row >> 4) * 16 * rowBytes + uint64_t(row & 15) * (rowBytes / 17 * 16);
}

uint mxfp4r_scale(uint8_t* table, uint64_t rowBytes, uint row, uint block)
{
    return uint(*(uint8_t*)(uint64_t(table) + uint64_t(row >> 4) * 16 * rowBytes + 256 * (rowBytes / 17) + uint64_t(block) * 16 + (row & 15)));
}

// NVFP4P / NVFP4P_GS (WeightRepack.Nvfp4Planar / Nvfp4GsPlanar): rows in groups of 128 (rowBytes = 36 or 40 bytes per 64 values as in
// NVFP4 / NVFP4_GS, the type's row size), each group [128 rows x K/2 code bytes][K/128 blocks of 1 KB: the 128 rows' 8 UE4M3 scales]
// [NVFP4P_GS: 128 rows' f32 second-level scales], the layout of the FP4 activation rows (quantize_fp4.cu): 128 rowBytes for NVFP4P,
// 128 (K/2 + K/16 + 4) for NVFP4P_GS (not 128 rowBytes, #1269). Each 16-value sub-block's 8 code bytes hold value i in the low nibble of
// byte i and i + 8 in the high one. `table` is the start of the matrix.
#if WFMT == FMT_NVFP4P_GS
#define NVFP4P_BLOCK 40
#else
#define NVFP4P_BLOCK 36
#endif
addr_t nvfp4p_group(uint8_t* table, uint64_t rowBytes, uint row)
{
#if WFMT == FMT_NVFP4P_GS
    return uint64_t(table) + uint64_t(row >> 7) * 128 * (rowBytes / NVFP4P_BLOCK * 36 + 4);
#else
    return uint64_t(table) + uint64_t(row >> 7) * 128 * rowBytes;
#endif
}

// The row's code bytes (16-byte aligned).
addr_t nvfp4p_codes(uint8_t* table, uint64_t rowBytes, uint row)
{
    return nvfp4p_group(table, rowBytes, row) + uint64_t(row & 127) * (rowBytes / NVFP4P_BLOCK * 32);
}

// The address of the scale of 16-value sub-block j of the row.
addr_t nvfp4p_scale_at(uint8_t* table, uint64_t rowBytes, uint row, uint j)
{
    return nvfp4p_group(table, rowBytes, row) + 128 * (rowBytes / NVFP4P_BLOCK * 32) + uint64_t(j >> 3) * 1024 + (row & 127) * 8 + (j & 7);
}

// The row's second-level scale (1 for NVFP4P).
float nvfp4p_g(uint8_t* table, uint64_t rowBytes, uint row)
{
#if WFMT == FMT_NVFP4P_GS
    return asfloat(*(uint*)(nvfp4p_group(table, rowBytes, row) + 128 * (rowBytes / NVFP4P_BLOCK * 36) + (row & 127) * 4));
#else
    return 1.0;
#endif
}

// Accesses to data one workgroup of a launch writes and another one of the same launch reads (fused reductions: decode, gemm_kq, splitk).
// On SPIR-V, fences alone do not make plain accesses visible across workgroups: an SM whose L1 holds the data's cache line (a neighbour in
// the line was accessed there earlier) may read the old bytes (#433, RTX 4090). Kernels compiled with SL_VULKAN_MEMORY_MODEL
// (SlangCompiler.VulkanMemoryModelMacro) make every store available and every load visible at device scope. On CUDA the fence makes plain
// accesses visible; launches that read the data behind a barrier need neither.
#ifndef SL_VULKAN_MEMORY_MODEL
#define SL_VULKAN_MEMORY_MODEL 0
#endif
// On Metal (SL_METAL_COHERENT, #934), plain device accesses and threadgroup_barrier(mem_device) only order memory within a threadgroup:
// MSL 3.2's coherent(device) accesses and device-scope fences (atomic_thread_fence, thread_scope_device) hand data across threadgroups.
// XWG_FENCE is the device-scope fence of a hand-off (publish before counting an arrival, acquire after the last one).
// Metal has no XWG_STORE_MATRIX: the cooperative-matrix GEMMs that store partials with it (gemm_cm2, gemm_fp8) don't run there (#1232);
// the fused split-K gemm_sg stores its partials with scalar XWG_STORE (#1436).
#ifndef SL_METAL_COHERENT
#define SL_METAL_COHERENT 0
#endif
#if SL_VULKAN_MEMORY_MODEL
#define XWG_LOAD(ptr) loadCoherent<4, MemoryScope.Device>(ptr)
#define XWG_STORE(ptr, value) storeCoherent<4, MemoryScope.Device>(ptr, value)
#define XWG_STORE_MATRIX(m, ptr, stride) (m).StoreCoherent<CoopMatMatrixLayout.RowMajor>(ptr, 0u, stride, MemoryScope.Device)
#define XWG_FENCE() DeviceMemoryBarrier()
#elif SL_METAL_COHERENT
T xwg_load_metal<T>(T* ptr)
{
    __target_switch { case metal: __intrinsic_asm "(*((coherent(device) device $TR*)($0)))"; }
}
void xwg_store_metal<T>(T* ptr, T value)
{
    __target_switch { case metal: __intrinsic_asm "(*((coherent(device) device $T1*)($0)) = ($1))"; }
}
void xwg_fence_metal()
{
    __target_switch { case metal: __intrinsic_asm "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)"; }
}
#define XWG_LOAD(ptr) xwg_load_metal(ptr)
#define XWG_STORE(ptr, value) xwg_store_metal(ptr, value)
#define XWG_FENCE() xwg_fence_metal()
#else
#define XWG_LOAD(ptr) (*(ptr))
#define XWG_STORE(ptr, value) *(ptr) = (value)
#define XWG_STORE_MATRIX(m, ptr, stride) (m).Store<CoopMatMatrixLayout.RowMajor>(ptr, 0u, stride)
#define XWG_FENCE() DeviceMemoryBarrier()
#endif

// 16 bytes from an address that is a multiple of 16 (an address CUDA C++ may read as one uint4). A plain `*(uint4*)p` goes to
// SPIR-V as a load with the element alignment (`Aligned 4`), which NVIDIA's Vulkan compiler splits into four 4-byte loads: the
// Q4_K gemm_cm2 tile [4096 → 14336] at 512 rows took 337 instead of 317 µs (RTX PRO 6000, #160, benchmarks.md section 139).
// Other targets: a plain load.
#define LOAD16A(p) loadAligned<16>((uint4*)(p))
#define LOAD16AF(p) loadAligned<16>((float4*)(p))
// The store of the same kind (p a uint4*, v a uint4): without it NVIDIA's Vulkan compiler splits the store into 4-byte stores (conv_cl's
// 16-byte items: resnet50 b8 -12 % fast, -23 % reduced precision on an RTX PRO 6000, #468, benchmarks.md section 265).
#define STORE16A(p, v) storeAligned<16>(p, v)

// 16-byte-aligned loads outside the GEMM fetch paths (#189), one switch per kernel family so each can be measured on its
// own: SL_A16_MV (matmul.slang matvecs), SL_A16_KQ (gemm_kq), SL_A16_SK (matmul_skinny), SL_A16_MQ (mmvq int-dot matvecs),
// SL_A16_ATT (attention K / V loads); stores too: SL_A16_CV (activation conversions), SL_A16_CH (chunked.slang's P planes), below (#627).
// Set by the lowering (MV, MQ, CV, CH, SK for E4M3 on Blackwell; #517, #626, #627) or SHARPLIGHT_ALIGNED_LOADS=MV,KQ,...
// (SPIR-V and Metal compiles only; CUDA C++ reads `*(uint4*)p` as one 16-byte load already). Off, each such load (MV_U4, KQ_U4, ...) is the
// plain `*(T*)p` of before. A declared alignment that does not hold gives wrong results on NVIDIA's Vulkan driver. That CUDA reads the
// expression as a vector is no proof: the lowering may keep the misaligned shapes from CUDA only (LoweringOptions.AlignedVectorAccess: the
// int-dot matvecs at K % 64 != 0). What guarantees the 16 bytes (buffers and arena allocations start at multiples of 256):
//  * f32 x rows (MV, SK, quantize_q8_1): PrepareMatMulInput (base a multiple of 16 bytes, X_STRIDE of 4 values, else a dense copy; K is a multiple of 8).
//  * f16 x rows (SK): dense 2 K byte rows, K % 32 == 0.
//  * q8_1 rows (MQ): codes only where QROW = 5 K / 4 is a multiple of 16 (MQ_X4 in mmvq.slang); block scales read as vectors only by K-quants (K % 256 == 0).
//  * weights: K-quant super-blocks of 144 / 176 bytes, mxfp4r codes (rows of K / 2 bytes, K % 32 == 0), E4M3 codes without block scales (rows of K bytes,
//    K % 32 == 0) and split ones (WeightRepack only where the rows are multiples of 16 bytes). The *_U4A forms take a compile-time
//    alignment (Q8R_ALIGN) and declare 16 only where it holds (LOAD_U4_ALIGNED).
#if defined(SL_A16_MV) && SL_A16_MV
#define MV_U4(p) LOAD16A(p)
#define MV_U4A(p, align) LOAD_U4_ALIGNED(p, align)
#define MV_F4(p) LOAD16AF(p)
#else
#define MV_U4(p) (*(uint4*)(p))
#define MV_U4A(p, align) (*(uint4*)(p))
#define MV_F4(p) (*(float4*)(p))
#endif
#if defined(SL_A16_KQ) && SL_A16_KQ
#define KQ_U4(p) LOAD16A(p)
#else
#define KQ_U4(p) (*(uint4*)(p))
#endif
#if defined(SL_A16_SK) && SL_A16_SK
#define SK_U4(p) LOAD16A(p)
#define SK_F4(p) LOAD16AF(p)
#else
#define SK_U4(p) (*(uint4*)(p))
#define SK_F4(p) (*(float4*)(p))
#endif
#if defined(SL_A16_MQ) && SL_A16_MQ
#define MQ_U4(p) LOAD16A(p)
#define MQ_U4A(p, align) LOAD_U4_ALIGNED(p, align)
#define MQ_F4(p) LOAD16AF(p)
#else
#define MQ_U4(p) (*(uint4*)(p))
#define MQ_U4A(p, align) (*(uint4*)(p))
#define MQ_F4(p) (*(float4*)(p))
#endif
// SL_A16_CV (#627): the f32 -> f16 / split-f16 activation conversions (data.slang to_f16, to_f16_ranged and moe.slang's ranged
// moe_gather_x16 through f16_range_row.slang, f16_range_fixup, split_rows, split_rows_narrow, split_blocks, split_strided; the plain
// moe_gather_x16): their 16-byte stores of 8 f16 values (CV_ST16), their f32 loads of 8 values (CV_F4) and the f16 reloads (CV_U4).
// The lowering (AlignConversion) sets it only where both hold: x f32 at a byte offset % 16 == 0 with X_STRIDE % 4 == 0, the copy at
// a byte offset % 16 == 0 with K % 8 == 0 (its rows are 2 K, 4 K + 16 or 2 K + SPLIT_BLOCK_SCALE_BYTES bytes, all multiples of 16).
#if defined(SL_A16_CV) && SL_A16_CV
#define CV_ST16(p, v) STORE16A((uint4*)(p), v)
#define CV_F4(p) LOAD16AF(p)
#define CV_U4(p) LOAD16A(p)
#else
#define CV_ST16(p, v) (*(uint4*)(p) = (v))
#define CV_F4(p) (*(float4*)(p))
#define CV_U4(p) (*(uint4*)(p))
#endif
// SL_A16_CH (#627): chunked.slang's 8-byte stores of four f16 P values (delta_chunk_prep): tp_off is a multiple of 64 halves and
// the column a multiple of 4, in tp planes at a 256-byte-aligned offset of the delta-chunk scratch, so 8 bytes are certain.
#if defined(SL_A16_CH) && SL_A16_CH
#define CH_ST8(p, v) storeAligned<8>((uint2*)(p), v)
#else
#define CH_ST8(p, v) (*(uint2*)(p) = (v))
#endif
#if defined(SL_A16_ATT) && SL_A16_ATT
#define ATT_U4(p) LOAD16A(p)
#define ATT_F4(p) LOAD16AF(p)
#else
#define ATT_U4(p) (*(uint4*)(p))
#define ATT_F4(p) (*(float4*)(p))
#endif

// Start of row `row`. The address is computed on integers: NVIDIA's driver truncates a 64-bit OpPtrAccessChain index on a byte
// pointer to 32 bits, which breaks rows that start 4 GiB or more into a table.
// Alignment in bytes (1-16) that a byte offset guarantees, and vector loads at addresses of a known alignment (a compile-time
// constant). CUDA faults on a vector load whose address is not a multiple of its size, SPIR-V and MSL only assume the element
// alignment: on CUDA the loads are split into the widest aligned parts, elsewhere they are vector loads that declare the
// vector's alignment where the address has it (loadAligned, see LOAD16A).
#define ALIGN_OF(x) (((x) & 15) == 0 ? 16u : ((x) & 7) == 0 ? 8u : ((x) & 3) == 0 ? 4u : ((x) & 1) == 0 ? 2u : 1u)
#if SL_TARGET_CUDA
uint4 load_u4_aligned(uint8_t* p, uint align)
{
    if (align >= 16)
    {
        return *(uint4*)p;
    }
    if (align >= 8)
    {
        uint2 a = *(uint2*)p, b = *(uint2*)(p + 8);
        return uint4(a.x, a.y, b.x, b.y);
    }
    if (align >= 4)
    {
        return uint4(*(uint*)p, *(uint*)(p + 4), *(uint*)(p + 8), *(uint*)(p + 12));
    }
    uint w[4];
    [ForceUnroll]
    for (uint i = 0; i < 4; i++)
    {
        w[i] = uint(*(uint16_t*)(p + 4 * i)) | (uint(*(uint16_t*)(p + 4 * i + 2)) << 16);
    }
    return uint4(w[0], w[1], w[2], w[3]);
}
uint2 load_u2_aligned(uint8_t* p, uint align)
{
    if (align >= 8)
    {
        return *(uint2*)p;
    }
    if (align >= 4)
    {
        return uint2(*(uint*)p, *(uint*)(p + 4));
    }
    return uint2(uint(*(uint16_t*)p) | (uint(*(uint16_t*)(p + 2)) << 16), uint(*(uint16_t*)(p + 4)) | (uint(*(uint16_t*)(p + 6)) << 16));
}
#define LOAD_U4_ALIGNED(p, align) load_u4_aligned((uint8_t*)(p), align)
#define LOAD_U2_ALIGNED(p, align) load_u2_aligned((uint8_t*)(p), align)
#else
// The loads carry the alignment (SPIR-V `Aligned`) where it is that of the vector: with the element alignment NVIDIA's Vulkan
// compiler splits a vector load into 4-byte loads.
uint4 load_u4_aligned(uint8_t* p, uint align)
{
    if (align >= 16)
    {
        return loadAligned<16>((uint4*)p);
    }
    return *(uint4*)p;
}
uint2 load_u2_aligned(uint8_t* p, uint align)
{
    if (align >= 8)
    {
        return loadAligned<8>((uint2*)p);
    }
    return *(uint2*)p;
}
#define LOAD_U4_ALIGNED(p, align) load_u4_aligned((uint8_t*)(p), align)
#define LOAD_U2_ALIGNED(p, align) load_u2_aligned((uint8_t*)(p), align)
#endif
// Alignment of the code rows of repacked Q8_0 weights ([K / 32 f16 scales][K int8] per row).
#ifdef ROW_BYTES
#define Q8R_ALIGN min(ALIGN_OF(ROW_BYTES), ALIGN_OF((ROW_BYTES) / 17))
#endif

uint8_t* rowStart(uint8_t* base, uint64_t rowBytes, uint row)
{
#if SL_TARGET_WGSL
    // As byteAt: keeps the slot a constant on WGSL.
    return base + rowBytes * row;
#else
    return (uint8_t*)(uint64_t(base) + rowBytes * row);
#endif
}

#if defined(WFMT) && (WFMT == FMT_Q4_K || WFMT == FMT_Q5_K || WFMT == FMT_Q6_K || WFMT == FMT_Q4_0 || WFMT == FMT_Q5_0 || WFMT == FMT_Q4Z_G32 || WFMT == FMT_Q4Z_G32C \
    || WFMT == FMT_Q4Z_G128)
// Packed-half decoding of quantized codes for the tensor-core GEMMs (needs Float16).

// Bytes 0,1 (hi false) or 2,3 of u (codes 0..255) as half2 (code - offset) * scale + add.
uint codes_h2(uint u, bool hi, half offset, half2 scale, half2 add)
{
    uint v = hi ? (((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u)) : ((u & 0xFFu) | ((u << 8) & 0xFF0000u));
    return bit_cast<uint>((bit_cast<half2>(v | 0x64006400u) - half2(offset, offset)) * scale + add);
}

// 16 bytes from a 2-byte aligned address: four word loads when it is 4-byte aligned, else five word loads from the word
// boundary below it (the 2 bytes before and after the range must be readable, e.g. inside the same block) joined by
// shifts, instead of eight halfword loads. The address is computed on integers (pointer minus integer miscompiles).
uint4 load16_u16(uint8_t* p)
{
    addr_t a = uint64_t(p);
    uint* w = (uint*)(a - (uint(a) & 3));
    if ((a & 2) == 0)
    {
        return uint4(w[0], w[1], w[2], w[3]);
    }
    uint w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
    return uint4((w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16), (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16));
}
#endif

#if defined(WFMT) && (WFMT == FMT_Q4_K || WFMT == FMT_Q5_K || WFMT == FMT_Q6_K)

// 8 consecutive weights of row `row` from K offset 8g as packed halves: one 8-byte code load (Q6_K: u16 loads, its
// 210-byte blocks are only 2-byte aligned) and half2 math, as load16h in matmul.slang. Offsets are summed before
// they are added to the pointer.
uint4 load8h_kquant(uint8_t* w, uint64_t rowBytes, uint row, uint g)
{
    uint idx = (g & 31) * 8;
#if WFMT == FMT_Q6_K
    uint8_t* blk = rowStart(w, rowBytes, row) + uint64_t(g >> 5) * 210;
    uint n = idx >> 7, qd = (idx & 127) >> 5, l0 = idx & 31;
    uint16_t* pl = (uint16_t*)(blk + (n * 64 + (qd & 1) * 32 + l0));
    uint16_t* ph = (uint16_t*)(blk + (128 + n * 32 + l0));
    uint2 ql = uint2(uint(pl[0]) | (uint(pl[1]) << 16), uint(pl[2]) | (uint(pl[3]) << 16));
    uint2 qh = uint2(uint(ph[0]) | (uint(ph[1]) << 16), uint(ph[2]) | (uint(ph[3]) << 16));
    uint2 q = ((ql >> ((qd >> 1) * 4)) & 0x0F0F0F0Fu) | (((qh >> (2 * qd)) & 0x03030303u) << 4);
    float d = h2f(*(uint16_t*)(blk + 208));
    half2 a = half2(half(d * float(int(uint(blk[192 + n * 8 + (l0 >> 4) + 2 * qd]) << 24) >> 24)));
    half2 add = half2(0.0h, 0.0h);
    half offset = 1056.0h;
#else
#if WFMT == FMT_Q4_K
    uint8_t* blk = rowStart(w, rowBytes, row) + uint64_t(g >> 5) * 144;
    uint qsOffset = 16;
#else
    uint8_t* blk = rowStart(w, rowBytes, row) + uint64_t(g >> 5) * 176;
    uint qsOffset = 48;
#endif
    uint j = idx >> 6, upper = (idx >> 5) & 1, l0 = idx & 31;
    uint2 q = (*(uint2*)(blk + (qsOffset + 32 * j + l0)) >> (4 * upper)) & 0x0F0F0F0Fu;
#if WFMT == FMT_Q5_K
    q |= ((*(uint2*)(blk + (16 + l0)) >> (2 * j + upper)) & 0x01010101u) << 4;
#endif
    float sc, mn;
    scale_min_k4(blk + 4, 2 * j + upper, sc, mn);
    uint dm = *(uint*)blk;
    half2 a = half2(half(f16tof32(dm & 0xFFFF) * sc));
    half2 add = half2(half(-f16tof32(dm >> 16) * mn));
    half offset = 1024.0h;
#endif
    return uint4(codes_h2(q.x, false, offset, a, add), codes_h2(q.x, true, offset, a, add),
                 codes_h2(q.y, false, offset, a, add), codes_h2(q.y, true, offset, a, add));
}
#endif

#include "e4m3.slang"

#ifdef WFMT
#include "quant_k.slang"
#include "quant_iq.slang"
#include "quant_fp8.slang"
#include "quant_group.slang"

void load8(uint8_t* table, uint64_t rowBytes, uint tableRow, uint g, out float v[8])
{
    // Every decoder then addresses within one row only.
    uint8_t* base = rowStart(table, rowBytes, tableRow);
    const uint row = 0;
#if WFMT == FMT_F32
    load8_f32(base, rowBytes, row, g, v);
#elif WFMT == FMT_F16
    load8_f16(base, rowBytes, row, g, v);
#elif WFMT == FMT_BF16
    load8_bf16(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q8_0R
    load8_q8_0r(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q8_0
    load8_q8_0(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q4_0
    load8_q4_0(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q4_K
    load8_q4_k(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q5_K
    load8_q5_k(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q6_K
    load8_q6_k(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q4_1
    load8_q4_1(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q4_1_G64
    load8_q4_1_g64(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q5_0
    load8_q5(base, rowBytes, row, g, false, v);
#elif WFMT == FMT_Q5_1
    load8_q5(base, rowBytes, row, g, true, v);
#elif WFMT == FMT_IQ4_NL
    load8_iq4_nl(base, rowBytes, row, g, v);
#elif WFMT == FMT_IQ4_XS
    load8_iq4_xs(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q1_0
    load8_q1_0(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q2_0
    load8_q2(base, rowBytes, row, g >> 3, g & 7, 18, v);
#elif WFMT == FMT_Q2_0_G128
    load8_q2(base, rowBytes, row, g >> 4, g & 15, 34, v);
#elif WFMT == FMT_TERN1_G128
    load8_tern1(base, rowBytes, row, g, v);
#elif WFMT == FMT_TRELLIS_V4K8
    load8_trellis4(base, rowBytes, row, g, 8, v);
#elif WFMT == FMT_TRELLIS_V4K6
    load8_trellis4(base, rowBytes, row, g, 6, v);
#elif WFMT == FMT_TRELLIS_V4K7
    load8_trellis4(base, rowBytes, row, g, 7, v);
#elif WFMT == FMT_TRELLIS_V2K5
    load8_trellis2(base, rowBytes, row, g, 5, v);
#elif WFMT == FMT_TRELLIS_V2K6
    load8_trellis2(base, rowBytes, row, g, 6, v);
#elif WFMT == FMT_TRELLIS_V2K7
    load8_trellis2(base, rowBytes, row, g, 7, v);
#elif WFMT == FMT_Q2_K
    load8_q2_k(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q3_K
    load8_q3_k(base, rowBytes, row, g, v);
#elif WFMT == FMT_IQ2_XXS
    load8_iq2_xxs(base, rowBytes, row, g, v);
#elif WFMT == FMT_IQ2_XS
    load8_iq2_xs(base, rowBytes, row, g, v);
#elif WFMT == FMT_IQ2_S
    load8_iq2_s(base, rowBytes, row, g, v);
#elif WFMT == FMT_IQ3_XXS
    load8_iq3_xxs(base, rowBytes, row, g, v);
#elif WFMT == FMT_IQ3_S
    load8_iq3_s(base, rowBytes, row, g, v);
#elif WFMT == FMT_IQ1_S
    load8_iq1_s(base, rowBytes, row, g, v);
#elif WFMT == FMT_IQ1_M
    load8_iq1_m(base, rowBytes, row, g, v);
#elif WFMT == FMT_TQ1_0
    load8_tq1_0(base, rowBytes, row, g, v);
#elif WFMT == FMT_TQ2_0
    load8_tq2_0(base, rowBytes, row, g, v);
#elif WFMT == FMT_MXFP4
    load8_mxfp4(base, rowBytes, row, g, v);
#elif WFMT == FMT_MXFP4R
    // Group g: codes 8 (g & 1) .. + 8 of block g / 4, low nibbles for g & 2 == 0, else high.
    uint2 q = *(uint2*)(mxfp4r_codes(table, rowBytes, tableRow) + uint64_t(g >> 2) * 16 + (g & 1) * 8) >> ((g & 2) * 2);
    float d = e8m0_half(mxfp4r_scale(table, rowBytes, tableRow, g >> 2));
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
        v[i] = fp4_value(((i < 4 ? q.x : q.y) >> (8 * (i & 3))) & 0xF) * d;
#elif WFMT == FMT_NVFP4P || WFMT == FMT_NVFP4P_GS
    // Group g: the low (g even) or high nibbles of sub-block g / 2's 8 code bytes.
    uint2 q = *(uint2*)(nvfp4p_codes(table, rowBytes, tableRow) + uint64_t(g >> 1) * 8);
    uint shift = (g & 1) * 4;
    float d = ue4m3_half(uint(*(uint8_t*)nvfp4p_scale_at(table, rowBytes, tableRow, g >> 1))) * nvfp4p_g(table, rowBytes, tableRow);
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
        v[i] = fp4_value(((i < 4 ? q.x : q.y) >> (8 * (i & 3) + shift)) & 0xF) * d;
#elif WFMT == FMT_NVFP4
    load8_nvfp4(base, rowBytes, row, g, v);
#elif WFMT == FMT_NVFP4_GS
    load8_nvfp4_gs(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q4Z_G32
    load8_q4z(base, rowBytes, row, g, 1, v);
#elif WFMT == FMT_Q4Z_G32C
    load8_q4zc(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q4Z_G128
    load8_q4z(base, rowBytes, row, g, 4, v);
#elif WFMT == FMT_Q8Z_G32
    load8_q8z(base, rowBytes, row, g, 32, v);
#elif WFMT == FMT_Q8Z_G128
    load8_q8z(base, rowBytes, row, g, 128, v);
#elif WFMT == FMT_Q8_1_G64
    load8_q8_1_g64(base, rowBytes, row, g, false, v);
#elif WFMT == FMT_Q8_1B_G64
    load8_q8_1_g64(base, rowBytes, row, g, true, v);
#elif WFMT == FMT_Q6_1_G64
    load8_q6_1_g64(base, rowBytes, row, g, v);
#elif WFMT == FMT_NF4_B64 || WFMT == FMT_FP4_B64
    load8_nf4_b64(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q8A_G32
    load8_q8a(base, rowBytes, row, g, v);
#elif WFMT == FMT_Q2S_G128
    load8_q2s(base, rowBytes, row, g, v);
#elif WFMT == FMT_F8E4M3
    load8_fp8(base, rowBytes, row, g, 0, false, v);
#elif WFMT == FMT_F8E5M2
    load8_fp8(base, rowBytes, row, g, 0, true, v);
#elif WFMT == FMT_F8E4M3_B32 || WFMT == FMT_F8E4M3_B32R
    load8_fp8(base, rowBytes, row, g, 32, false, v);
#elif WFMT == FMT_F8E4M3_B128 || WFMT == FMT_F8E4M3_B128R
    load8_fp8(base, rowBytes, row, g, 128, false, v);
#elif WFMT == FMT_F8E4M3_B128G
    // Rows of a 128-row group share the group's scale area: addressed from the table and its row.
    load8_fp8(table, rowBytes, tableRow, g, 128, false, v);
#else
#error "unsupported WFMT"
#endif
}
#endif

// ---------------------------------------------------------------------------------------------
// Split f16 form of f32 values (the split-f16 tensor-core GEMM): a value v becomes an f16 hi part (v rounded to 11
// significant bits on the bits, which compilers cannot fold away) and an f16 lo part (the rest), so hi + lo keeps about
// 22 bits when both are normal f16 numbers. split_scale gives the power of two that brings a row whose largest magnitude
// is m into [2^14, 2^15) (both parts in f16 range for every value of the row); 1 / split_scale(m) undoes it exactly.
float split_scale(float m)
{
    int e = int((asuint(m) >> 23) & 0xFFu);
    return asfloat(uint(clamp(268 - e, 1, 253)) << 23);
}

// split_scale for the split-f16 flash attention kernels: 1 while the largest magnitude m is in [2^-6, 2^15), else split_scale(m).
// Inside, the unscaled f16 parts hold the values (at most the lo parts of the smallest ones lose bits to f16's subnormals) and the
// kernels round exactly as their outputs were validated: SD3.5 Medium's 1024 px image follows its text encoders' attention so
// closely that rescaling every in-range row moved it from 38.4 to 27 dB against diffusers (docs/benchmarks.md section 42).
// Outside, the hi parts would overflow (from 2^15) or the largest values' parts lose their low bits (below 2^-6).
float split_scale_outside(float m)
{
    return m >= 0.015625 && m < 32768.0 ? 1.0 : split_scale(m);
}

// Range guard of the f16 activation copies the tensor-core GEMMs read ("row-ranged" copies): f16 ends at 65504, while
// activations that no norm bounds (a gated FFN's product feeding the down projection, ...) can exceed it, e.g. Qwen3-TTS's code
// predictor at 1.5e5. A row whose largest magnitude m reaches 2^15 is stored multiplied by split_scale(m) (into [2^14, 2^15)),
// every other row as is (bit-identical to the plain copy). Each row has a scale word after the rows: 0 for an unscaled row,
// else the bits of 1 / split_scale(m), which the GEMMs multiply into the row's outputs (exact: a power of two).
float f16_range_scale(float m)
{
    return m < 32768.0 ? 1.0 : split_scale(m);
}

// The factor undoing a row's range scale, from its scale word.
float f16_range_inverse(uint word)
{
    return word == 0 ? 1.0 : asfloat(word);
}

// Two values as packed f16 hi parts (returned) and lo parts.
uint split_h2(float a, float b, out uint lo)
{
    float ha = asfloat((asuint(a) + 0x1000u) & 0xFFFFE000u);
    float hb = asfloat((asuint(b) + 0x1000u) & 0xFFFFE000u);
    lo = f32tof16(a - ha) | (f32tof16(b - hb) << 16);
    return f32tof16(ha) | (f32tof16(hb) << 16);
}

// 16 raw f32 values (a, b: values 0-7, c, d: values 8-15) times s as packed hi parts (h0: values 0-7, h1: 8-15) and lo parts (l0, l1),
// rounded as split_h2 and the host's SplitScaleTable.Split round (gemm_cm2's W_F32 staging, #1823).
void split16_f32(uint4 a, uint4 b, uint4 c, uint4 d, float s, out uint4 h0, out uint4 h1, out uint4 l0, out uint4 l1)
{
    h0.x = split_h2(asfloat(a.x) * s, asfloat(a.y) * s, l0.x);
    h0.y = split_h2(asfloat(a.z) * s, asfloat(a.w) * s, l0.y);
    h0.z = split_h2(asfloat(b.x) * s, asfloat(b.y) * s, l0.z);
    h0.w = split_h2(asfloat(b.z) * s, asfloat(b.w) * s, l0.w);
    h1.x = split_h2(asfloat(c.x) * s, asfloat(c.y) * s, l1.x);
    h1.y = split_h2(asfloat(c.z) * s, asfloat(c.w) * s, l1.y);
    h1.z = split_h2(asfloat(d.x) * s, asfloat(d.y) * s, l1.z);
    h1.w = split_h2(asfloat(d.z) * s, asfloat(d.w) * s, l1.w);
}

// One value as its f16 hi part (returned) and lo part, rounded as split_h2 rounds each of its two.
uint16_t split_h1(float a, out uint16_t lo)
{
    float ha = asfloat((asuint(a) + 0x1000u) & 0xFFFFE000u);
    lo = uint16_t(f32tof16(a - ha));
    return uint16_t(f32tof16(ha));
}

// Block-split rows (#429): the split-f16 form with one power-of-two scale per 32-value block of a row instead of one per row,
// written by the producing GEMM's store (gemm_cm2 / splitk_reduce with Y_SPLIT) or split_blocks and read by gemm_cm2 with
// X_BLOCKS. Per row of K values (K % 32 == 0): K hi halves, K lo halves, then K / 32 f32 inverse block scales (1 / split_scale of
// the block's largest magnitude), padded to 16 bytes.
// Block-scaled rows (#835, fast matrix precision, SPLIT_PARTS 1): the same without the lo halves (K hi halves, then the K / 32
// inverse block scales), written with Y_SPLIT_PARTS 1 / split_blocks with SPLIT_PARTS 1 and read by the single-product GEMM.
#define SPLIT_BLOCK_SCALE_BYTES(k) (((uint64_t(k) / 8 + 15) / 16) * 16)
#define SPLIT_BLOCK_ROW_BYTES(k) (4 * uint64_t(k) + SPLIT_BLOCK_SCALE_BYTES(k))
#define SCALED_BLOCK_ROW_BYTES(k) (2 * uint64_t(k) + SPLIT_BLOCK_SCALE_BYTES(k))

// 8 values times s as packed hi parts (returned) and lo parts.
uint4 split8_scaled(float v[8], float s, out uint4 lo)
{
    uint4 hi;
    hi.x = split_h2(v[0] * s, v[1] * s, lo.x);
    hi.y = split_h2(v[2] * s, v[3] * s, lo.y);
    hi.z = split_h2(v[4] * s, v[5] * s, lo.z);
    hi.w = split_h2(v[6] * s, v[7] * s, lo.w);
    return hi;
}

// Grouped tile order of a 2D GEMM grid launched as (column tiles, token tiles): workgroup (x, y) is remapped so that consecutive
// workgroups walk `group` token tiles of one column tile before moving to the next column tile. The workgroups running at once then
// share a few weight tiles (read from DRAM about once per group) and the group's activation rows (which stay in L2), instead of
// all streaming every weight tile once per token tile. Returns (column tile, token tile); group 0 keeps the launch order.
uint2 grouped_tile(uint2 gid, uint colTiles, uint tokTiles, uint group)
{
    if (group == 0)
    {
        return gid;
    }
    uint linear = gid.y * colTiles + gid.x;
    uint per = group * colTiles;
    uint g = linear / per, r = linear % per;
    uint rows = min(group, tokTiles - g * group);
    return uint2(r / rows, g * group + r % rows);
}
