// Integer-dot matrix-vector products for small row counts (decode, small batches), DeviceFeatures.IntDot.
// Activations are first quantized per 32-value block to int8 (quantize_q8_1); the weight kernel then multiplies
// packed int8 quads with dot4add_i8packed (dp4a) and applies the block scales once per block, so every weight
// block is read once for all activation rows and the activation traffic is one byte per value.
//
// Quantized activation row (QROW bytes): [K int8 q][K/32 float2 (d, d * sum(q))], x ≈ d * q per 32-value block.
// Specialization macros: WFMT (q8_0r, q4_k, q5_k, q6_k, the 32-value block formats q8_0, q4_0, q5_0, iq4_nl, iq4_xs (by sub-block), mxfp4, the group formats q4z_*, q8z_*, nvfp4, nvfp4_gs
// and the grid formats iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s), K, N,
// Y_STRIDE, ROW_BYTES, SG;
// MQ_COLS (activation rows handled per launch, >= T), MQ_ROWS (weight rows per workgroup), MQ_SG (subgroups per workgroup).
#include "common.slang"

#ifndef DUAL
#define DUAL 0
#endif
#ifndef MQ_SELECT_SCALES
#if SL_TARGET_CUDA
#define MQ_SELECT_SCALES 1
#else
#define MQ_SELECT_SCALES 0
#endif
#endif
#define QROW (K + K / 4)
// A vector of the quantized activation codes, at a multiple of 16 bytes into a row: 16-byte aligned (SL_A16_MQ) where the rows are, i.e. where
// K is a multiple of 64. The block formats (32-value chunks) run other K too, with odd rows at 8-byte aligned addresses (#517).
#if (K + K / 4) % 16 == 0
#define MQ_X4(p) MQ_U4(p)
#else
#define MQ_X4(p) (*(uint4*)(p))
#endif

// ---------------------------------------------------------------------------------------------
// Activation quantization: one thread per 4 values, 8 threads per 32-value block (X_STRIDE: f32 row stride). Q8_INTEGER: x holds
// integers in [-128, 127], stored as they are with block scale 1.
#ifdef KERNEL_QUANTIZE_Q8_1
#ifndef Q8_INTEGER
#define Q8_INTEGER 0
#endif
struct QuantParams
{
    float* x;
    uint8_t* q;
    uint T;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void quantize_q8_1(uint3 dtid : SV_DispatchThreadID, uniform QuantParams p)
{
    uint i = dtid.x;
    uint t = i / (K / 4);
    uint k4 = i % (K / 4);
    bool live = t < p.T;
    float4 v = 0;
    if (live) v = MQ_F4(p.x + uint64_t(t) * X_STRIDE + k4 * 4);
    uint lane = WaveGetLaneIndex();
#if Q8_INTEGER
    // Integers in [-128, 127] (the int8 codes of a static quantization, #1692): the codes themselves, block scale 1.
    float d = 1.0;
    int4 q = int4(v);
#else
    float amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    [ForceUnroll]
    for (uint m = 1; m < 8; m <<= 1) amax = max(amax, WaveReadLaneAt(amax, lane ^ m));
    float d = amax / 127.0;
    float id = d > 0 ? 1.0 / d : 0.0;
    int4 q = int4(round(v * id));
#endif
    int s = q.x + q.y + q.z + q.w;
    [ForceUnroll]
    for (uint m = 1; m < 8; m <<= 1) s += WaveReadLaneAt(s, lane ^ m);
    if (!live) return;
    uint8_t* row = p.q + uint64_t(t) * QROW;
    *(uint*)(row + k4 * 4) = (uint(q.x) & 0xFF) | ((uint(q.y) & 0xFF) << 8) | ((uint(q.z) & 0xFF) << 16) | (uint(q.w) << 24);
    if ((k4 & 7) == 0)
    {
        *(float2*)(row + K + (k4 / 8) * 8) = float2(d, d * float(s));
    }
}
#endif

// ---------------------------------------------------------------------------------------------
// Weight chunks: each thread handles one chunk of a weight row per iteration (CHUNK_VALUES values). Per format:
//   WChunk load_chunk(w, row, ch)            weights of chunk ch of row `row`, unpacked to int8 quads + scales
//   XChunk load_xchunk(xrow, ch)             the matching activation quads and block scales
//   float dot_chunk(WChunk, XChunk, ch)      their contribution to the row's dot product
#if defined(KERNEL_MMVQ) || defined(KERNEL_MOE_MMVQ)
#if SL_TARGET_CUDA
// CUDA C++: __dp4a itself. Slang's CUDA form of dot4add_i8packed unpacks the four bytes in C++, and NVVM turns that back into a
// dp4a only where it can bound an operand's range: the 8-row dual Q4_K kernel had 48 IDP against ~1600 IMAD and ~1000 SHF
// (#217, benchmarks section 218). The same integers either way.
int dot4(uint a, uint b, int acc)
{
    __target_switch { case cuda: __intrinsic_asm "__dp4a(int($0), int($1), $2)"; }
}
#else
int dot4(uint a, uint b, int acc) { return dot4add_i8packed(a, b, acc); }
#endif
int dot16(uint4 a, uint4 b) { return dot4(a.w, b.w, dot4(a.z, b.z, dot4(a.y, b.y, dot4(a.x, b.x, 0)))); }

// Reads of a quantized activation row x (QROW bytes) by the chunk loaders: XQ(x, o) the 16 codes at byte o (a multiple of 16),
// XD(x, b) the (d, d * sum) pair of 32-value block b, XD1 its d alone, XD4 the pairs of blocks b and b + 1. MQ_XS (#2481; the
// single-row mmvq on WGSL): the row the workgroup quantized into shared memory itself (mq_quantize_x), x is not read.
#ifndef MQ_XS
#define MQ_XS 0
#endif
#if MQ_XS
#if MQ_COLS != 1 || !defined(KERNEL_MMVQ) || defined(MQ_MULTI)
#error "mmvq: MQ_XS needs one activation row"
#endif
groupshared uint4 mqXq[K / 16];
groupshared float2 mqXd[K / 32];
#define XQ(x, o) mqXq[(o) >> 4]
#define XD(x, b) mqXd[b]
#define XD1(x, b) mqXd[b].x
#define XD4(x, b) float4(mqXd[b], mqXd[(b) + 1])
#else
#define XQ(x, o) MQ_X4((x) + (o))
#define XD(x, b) (*(float2*)((x) + K + (b) * 8))
#define XD1(x, b) (*(float*)((x) + K + (b) * 8))
#define XD4(x, b) MQ_F4((x) + K + (b) * 8)
#endif

// 16 bytes from a 2-byte aligned address.
uint4 load16_a2(uint8_t* p)
{
    uint16_t* h = (uint16_t*)p;
    return uint4(uint(h[0]) | (uint(h[1]) << 16), uint(h[2]) | (uint(h[3]) << 16), uint(h[4]) | (uint(h[5]) << 16), uint(h[6]) | (uint(h[7]) << 16));
}

#if WFMT == FMT_Q8_0R
// Repacked Q8_0 row: [K/32 f16 scales][K int8]. Chunk = 16 values (one 16-byte load, coalesced across lanes).
#define CHUNK_VALUES 16
struct WChunk { uint4 q; float d; };
struct XChunk { uint4 q; float d; };
WChunk load_chunk(uint8_t* w, uint row, uint ch)
{
    uint8_t* r = rowStart(w, ROW_BYTES, row);
    WChunk c;
    c.d = h2f(*(uint16_t*)(r + (ch >> 1) * 2));
    c.q = MQ_U4A(r + ROW_BYTES / 17 + uint64_t(ch) * 16, Q8R_ALIGN);
    return c;
}
XChunk load_xchunk(uint8_t* x, uint ch)
{
    XChunk c;
    c.q = XQ(x, ch * 16);
    c.d = XD1(x, ch >> 1);
    return c;
}
float dot_chunk(WChunk w, XChunk x, uint ch) { return w.d * x.d * float(dot16(w.q, x.q)); }
#define ADD_CHUNK_FMA
float add_chunk_fma(float acc, WChunk w, XChunk x)
{
    precise float d = w.d * x.d;
    return fma(d, float(dot16(w.q, x.q)), acc);
}

#elif WFMT == FMT_Q4_K || WFMT == FMT_Q5_K
// Q4_K / Q5_K super-block of 256 values (144 / 176 bytes, 16-byte aligned): chunk i (0..7) holds the 16 quant bytes
// at 16i of qs, i.e. 16 values of sub-block 2j (low nibbles) and 16 of sub-block 2j+1 (high nibbles), j = i / 2.
#define CHUNK_VALUES 32
#if WFMT == FMT_Q4_K
#define KQ_BYTES 144
#define KQ_QS 16
#else
#define KQ_BYTES 176
#define KQ_QS 48
#endif
struct WChunk { uint4 lo; uint4 hi; float dlo; float dhi; float mlo; float mhi; };
struct XChunk { uint4 lo; uint4 hi; float2 dlo; float2 dhi; };

uint byte_of(uint3 s, uint i)
{
    uint w = i < 4 ? s.x : i < 8 ? s.y : s.z;
    return (w >> (8 * (i & 3))) & 0xFF;
}

// ggml get_scale_min_k4 on the 12 scale bytes held in registers.
// MQ_SELECT_SCALES (CUDA C++ by default): both forms computed and selected instead of a branch on j, which differs between the
// lanes of a subgroup, so the chunk stays one basic block (Gemma's dual gate / up Q4_K 4-8 % faster on CUDA, #217). The same
// integers either way.
void scale_min_regs(uint3 s, uint j, out float sc, out float mn)
{
#if MQ_SELECT_SCALES
    uint bj = byte_of(s, j);
    uint bj4 = byte_of(s, j + 4);
    uint bjm4 = byte_of(s, (j + 4) & 7);
    bool low = j < 4;
    sc = float(low ? bj & 63 : (bj4 & 0xF) | ((bjm4 >> 6) << 4));
    mn = float(low ? bj4 & 63 : (bj4 >> 4) | ((bj >> 6) << 4));
#else
    if (j < 4)
    {
        sc = float(byte_of(s, j) & 63);
        mn = float(byte_of(s, j + 4) & 63);
    }
    else
    {
        sc = float((byte_of(s, j + 4) & 0xF) | ((byte_of(s, j - 4) >> 6) << 4));
        mn = float((byte_of(s, j + 4) >> 4) | ((byte_of(s, j) >> 6) << 4));
    }
#endif
}

WChunk load_chunk(uint8_t* w, uint row, uint ch)
{
    uint8_t* blk = rowStart(w, ROW_BYTES, row) + uint64_t(ch >> 3) * KQ_BYTES;
    uint i = ch & 7;
    uint j = i >> 1;
    uint4 head = MQ_U4(blk);
    uint4 qs = MQ_U4(blk + KQ_QS + 16 * i);
    float d = f16tof32(head.x & 0xFFFF);
    float dmin = f16tof32(head.x >> 16);
    float sc0, mn0, sc1, mn1;
    scale_min_regs(head.yzw, 2 * j, sc0, mn0);
    scale_min_regs(head.yzw, 2 * j + 1, sc1, mn1);
    WChunk c;
    c.lo = qs & 0x0F0F0F0Fu;
    c.hi = (qs >> 4) & 0x0F0F0F0Fu;
#if WFMT == FMT_Q5_K
    // Fifth bits: bit 2j (low nibbles) and 2j+1 (high nibbles) of qh[l], l = position inside the 32-value sub-block.
    uint4 qh = MQ_U4(blk + 16 + 16 * (i & 1));
    c.lo |= ((qh >> (2 * j)) & 0x01010101u) << 4;
    c.hi |= ((qh >> (2 * j + 1)) & 0x01010101u) << 4;
#endif
    c.dlo = d * sc0;
    c.dhi = d * sc1;
    // The min term covers whole 32-value sub-blocks: only the first chunk of each sub-block pair adds it.
    bool first = (i & 1) == 0;
    c.mlo = first ? dmin * mn0 : 0.0;
    c.mhi = first ? dmin * mn1 : 0.0;
    return c;
}
XChunk load_xchunk(uint8_t* x, uint ch)
{
    uint i = ch & 7;
    uint base = (ch >> 3) * 256 + (i >> 1) * 64 + (i & 1) * 16;
    uint sb = (ch >> 3) * 8 + (i >> 1) * 2;
    XChunk c;
    c.lo = XQ(x, base);
    c.hi = XQ(x, base + 32);
    float4 ds = XD4(x, sb);
    c.dlo = ds.xy;
    c.dhi = ds.zw;
    return c;
}
float dot_chunk(WChunk w, XChunk x, uint ch)
{
#ifdef MQ_FMA_CHAIN
    // SPIR-V compiles (plain and row-invariant alike, #102): the sum as explicit operations (the scaled int dots as mul + fma,
    // the two min terms joined before they are subtracted), fixed with `precise` so that kernels for more activation rows,
    // or with K split over more subgroups, cannot contract it otherwise.
    precise float m = fma(w.mhi, x.dhi.y, w.mlo * x.dlo.y);
    precise float s = fma(w.dhi * x.dhi.x, float(dot16(w.hi, x.hi)), (w.dlo * x.dlo.x) * float(dot16(w.lo, x.lo)));
    return s - m;
#else
    return w.dlo * x.dlo.x * float(dot16(w.lo, x.lo)) + w.dhi * x.dhi.x * float(dot16(w.hi, x.hi))
         - w.mlo * x.dlo.y - w.mhi * x.dhi.y;
#endif
}

#elif WFMT == FMT_Q6_K
// Q6_K super-block { ql[128]; qh[64]; int8 scales[16]; f16 d } (210 bytes, 2-byte aligned). Chunk = 64 values: half n
// (128 values) and positions l0..l0+15 of its four 32-value quarters, each quarter 16 values with one scale.
#define CHUNK_VALUES 64
struct WChunk { uint4 q0; uint4 q1; uint4 q2; uint4 q3; float4 s; };
struct XChunk { uint4 q0; uint4 q1; uint4 q2; uint4 q3; float4 d; };

// q - 32 for bytes holding 6-bit q: (q & 31) when bit 5 is set, else q | 0xE0.
uint4 minus32(uint4 q) { return (q & 0x1F1F1F1Fu) | (((~q) & 0x20202020u) * 7u); }

WChunk load_chunk(uint8_t* w, uint row, uint ch)
{
    uint8_t* blk = rowStart(w, ROW_BYTES, row) + uint64_t(ch >> 2) * 210;
    uint n = (ch >> 1) & 1;
    uint l0 = (ch & 1) * 16;
    uint4 qa = load16_a2(blk + n * 64 + l0);
    uint4 qb = load16_a2(blk + n * 64 + 32 + l0);
    uint4 qh = load16_a2(blk + 128 + n * 32 + l0);
    float d = h2f(*(uint16_t*)(blk + 208));
    WChunk c;
    c.q0 = minus32((qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
    c.q1 = minus32((qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
    c.q2 = minus32(((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
    c.q3 = minus32(((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
    // Scales of the four quarters: bytes 0, 2, 4, 6 from (l0 / 16), as sign-extended int8.
    uint8_t* sc = blk + 192 + n * 8 + (l0 >> 4);
    c.s = d * float4(float(int(uint(sc[0]) << 24) >> 24), float(int(uint(sc[2]) << 24) >> 24),
                     float(int(uint(sc[4]) << 24) >> 24), float(int(uint(sc[6]) << 24) >> 24));
    return c;
}
XChunk load_xchunk(uint8_t* x, uint ch)
{
    uint base = (ch >> 2) * 256 + ((ch >> 1) & 1) * 128;
    uint l0 = (ch & 1) * 16;
    XChunk c;
    c.q0 = XQ(x, base + l0);
    c.q1 = XQ(x, base + 32 + l0);
    c.q2 = XQ(x, base + 64 + l0);
    c.q3 = XQ(x, base + 96 + l0);
    float4 a = XD4(x, base >> 5);
    float4 b = XD4(x, (base >> 5) + 2);
    c.d = float4(a.x, a.z, b.x, b.z);
    return c;
}
float dot_chunk(WChunk w, XChunk x, uint ch)
{
    float4 i = float4(float(dot16(w.q0, x.q0)), float(dot16(w.q1, x.q1)), float(dot16(w.q2, x.q2)), float(dot16(w.q3, x.q3)));
#ifdef MQ_FMA_CHAIN
    // SPIR-V compiles: dot() as an explicit mul + fma chain, fixed with `precise` so that no variant contracts it otherwise.
    precise float4 s = w.s * x.d;
    precise float t = s.x * i.x;
    t = fma(s.y, i.y, t);
    t = fma(s.z, i.z, t);
    return fma(s.w, i.w, t);
#else
    return dot(w.s * x.d, i);
#endif
}
#elif WFMT == FMT_Q4Z_G32 || WFMT == FMT_Q4Z_G32C || WFMT == FMT_Q4Z_G128 || WFMT == FMT_Q8Z_G32 || WFMT == FMT_Q8Z_G128 || WFMT == FMT_NVFP4 \
    || WFMT == FMT_NVFP4_GS || WFMT == FMT_NVFP4P || WFMT == FMT_NVFP4P_GS
// The group-scaled formats of quantized Hugging Face checkpoints (quant_group.slang), 32 values per chunk:
//  * Q4Z { f16 d; f16 z; u8 qs[16 * runs] } and Q8Z { f16 d; f16 z; u8 q[group] }: unsigned codes (Q8Z biased by -128 into
//    int8) with the zero point applied through the activation block sum, d * (sum(q x) - z sum(x)), as Q4_0 does with its 8.
//  * NVFP4 { u8 d[4]; u8 qs[32] } and NVFP4_GS { f32 g; u8 d[4]; u8 qs[32] }: one chunk is two 16-value sub-blocks with
//    their own UE4M3 scales (times g); codes as the doubled int8 E2M1 values of MXFP4, sub-block i in lo / hi.
//  * NVFP4P / NVFP4P_GS: the same values in the planar 128-row groups (common.slang): one aligned 16-byte load of the chunk's codes.
//  * Q4Z_G32C: Q4Z_G32 in the compact 148-byte blocks of 8 groups (quant_group.slang): the same d, z and codes.
#define CHUNK_VALUES 32
#if WFMT == FMT_NVFP4 || WFMT == FMT_NVFP4_GS || WFMT == FMT_NVFP4P || WFMT == FMT_NVFP4P_GS
#define MQ_NVFP4 1
#else
#define MQ_NVFP4 0
#endif
struct WChunk { uint4 lo; uint4 hi; float d; float d2; float off; };
struct XChunk { uint4 lo; uint4 hi; float2 d; };

#if MQ_NVFP4
uint fp4_bytes(uint u)
{
    uint m = u & 0x07070707u;
    uint ge4 = (m >> 2) & 0x01010101u;
    uint ge6 = ge4 & (m >> 1);
    uint v = m + (m & 0x03030303u & (ge4 * 0xFFu)) + ((m & ge6) << 1);
    uint neg = (u >> 3) & 0x01010101u & ((v + 0x7F7F7F7Fu) >> 7);
    return (v ^ (neg * 0xFFu)) + neg;
}

// The 16 codes of one sub-block (8 bytes: value i in the low nibble of byte i, i + 8 in the high one) in value order.
uint4 fp4_sub_block(addr_t at)
{
    uint a = *(uint*)at;
    uint b = *(uint*)(at + 4);
    return uint4(fp4_bytes(a), fp4_bytes(b), fp4_bytes(a >> 4), fp4_bytes(b >> 4));
}
#endif

WChunk load_chunk(uint8_t* w, uint row, uint ch)
{
    WChunk c;
#if WFMT == FMT_NVFP4P || WFMT == FMT_NVFP4P_GS
    uint4 q = MQ_U4(nvfp4p_codes(w, ROW_BYTES, row) + uint64_t(ch) * 16);
    uint s = *(uint16_t*)nvfp4p_scale_at(w, ROW_BYTES, row, ch * 2);
    float g = nvfp4p_g(w, ROW_BYTES, row);
    c.d = ue4m3_half(s & 0xFFu) * g;
    c.d2 = ue4m3_half(s >> 8) * g;
    c.lo = uint4(fp4_bytes(q.x), fp4_bytes(q.y), fp4_bytes(q.x >> 4), fp4_bytes(q.y >> 4));
    c.hi = uint4(fp4_bytes(q.z), fp4_bytes(q.w), fp4_bytes(q.z >> 4), fp4_bytes(q.w >> 4));
    c.off = 0.0;
#else
    addr_t base = uint64_t(rowStart(w, ROW_BYTES, row));
#if WFMT == FMT_NVFP4 || WFMT == FMT_NVFP4_GS
#if WFMT == FMT_NVFP4
    addr_t at = base + uint64_t(ch >> 1) * 36;
    addr_t scales = at;
    addr_t codes = at + 4;
    float g = 1.0;
#else
    addr_t at = base + uint64_t(ch >> 1) * 40;
    addr_t scales = at + 4;
    addr_t codes = at + 8;
    float g = asfloat(*(uint*)at);
#endif
    uint s = (ch & 1) * 2;
    c.d = ue4m3_half(uint(*(uint8_t*)(scales + s))) * g;
    c.d2 = ue4m3_half(uint(*(uint8_t*)(scales + s + 1))) * g;
    c.lo = fp4_sub_block(codes + 8 * s);
    c.hi = fp4_sub_block(codes + 8 * s + 8);
    c.off = 0.0;
#else
#if WFMT == FMT_Q4Z_G32C
    addr_t at = base + uint64_t(ch >> 3) * 148;
    addr_t codes = at + q4zc_codes_offset(ch & 7);
#elif WFMT == FMT_Q4Z_G32
    addr_t at = base + uint64_t(ch) * 20;
    addr_t codes = at + 4;
#elif WFMT == FMT_Q4Z_G128
    addr_t at = base + uint64_t(ch >> 2) * 68;
    addr_t codes = at + 4 + (ch & 3) * 16;
#elif WFMT == FMT_Q8Z_G32
    addr_t at = base + uint64_t(ch) * 36;
    addr_t codes = at + 4;
#else
    addr_t at = base + uint64_t(ch >> 2) * 132;
    addr_t codes = at + 4 + (ch & 3) * 32;
#endif
#if WFMT == FMT_Q4Z_G32C
    c.d = f16tof32(uint(*(uint16_t*)(at + 64 + 2 * (ch & 7))));
    c.off = float(q4zc_zero(at, ch & 7));
#else
    uint dz = *(uint*)at;
    c.d = f16tof32(dz & 0xFFFFu);
    c.off = f16tof32(dz >> 16);
#endif
    c.d2 = c.d;
#if WFMT == FMT_Q4Z_G32 || WFMT == FMT_Q4Z_G32C || WFMT == FMT_Q4Z_G128
    uint4 qs = load16_any(codes);
    c.lo = qs & 0x0F0F0F0Fu;
    c.hi = (qs >> 4) & 0x0F0F0F0Fu;
#else
    c.lo = load16_any(codes) ^ 0x80808080u;
    c.hi = load16_any(codes + 16) ^ 0x80808080u;
    c.off -= 128.0;
#endif
#endif
#endif
    return c;
}
XChunk load_xchunk(uint8_t* x, uint ch)
{
    XChunk c;
    c.lo = XQ(x, ch * 32);
    c.hi = XQ(x, ch * 32 + 16);
    c.d = XD(x, ch);
    return c;
}
#if MQ_NVFP4
float dot_chunk(WChunk w, XChunk x, uint ch) { return x.d.x * (w.d * float(dot16(w.lo, x.lo)) + w.d2 * float(dot16(w.hi, x.hi))); }
#define ADD_CHUNK_FMA
float add_chunk_fma(float acc, WChunk w, XChunk x)
{
    precise float v = w.d * float(dot16(w.lo, x.lo));
    v = fma(w.d2, float(dot16(w.hi, x.hi)), v);
    return fma(x.d.x, v, acc);
}
#else
float dot_chunk(WChunk w, XChunk x, uint ch) { return w.d * (x.d.x * float(dot16(w.lo, x.lo) + dot16(w.hi, x.hi)) - w.off * x.d.y); }
#define ADD_CHUNK_FMA
float add_chunk_fma(float acc, WChunk w, XChunk x)
{
    precise float m = w.off * x.d.y;
    return fma(w.d, fma(x.d.x, float(dot16(w.lo, x.lo) + dot16(w.hi, x.hi)), -m), acc);
}
#endif
#elif WFMT == FMT_Q8_0 || WFMT == FMT_Q4_0 || WFMT == FMT_Q5_0 || WFMT == FMT_IQ4_NL || WFMT == FMT_IQ4_XS || WFMT == FMT_MXFP4 || WFMT == FMT_MXFP4R
// One 32-value block per chunk: Q8_0 { f16 d; i8 qs[32] } (34 bytes), Q4_0 { f16 d; u8 qs[16] } (18), Q5_0 { f16 d; u32 qh;
// u8 qs[16] } (22), IQ4_NL like Q4_0 through the codebook (common.slang), IQ4_XS's 32-value sub-blocks (#1277: super-blocks of 256 values
// { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] }, 136 bytes, codes like IQ4_NL's with the 6-bit scale ls - 32), MXFP4 { u8 e; u8 qs[16] } (17). Nibble formats hold values 0..15
// in the low nibbles and 16..31 in the high ones. Q4_0 / Q5_0 codes stay unsigned: their offset (8 / 16) is applied through
// the activation block sum, sum((q - o) x) = sum(q x) - o sum(x).
#define CHUNK_VALUES 32
struct WChunk { uint4 lo; uint4 hi; float d; float off; };
struct XChunk { uint4 lo; uint4 hi; float2 d; };

#if WFMT == FMT_MXFP4 || WFMT == FMT_MXFP4R
// Four E2M1 codes (one per byte of u, low 4 bits) as the doubled int8 values: magnitude code m (0..7) maps to
// m + max(0, m - 4) + 2 max(0, m - 6) = {0, 1, 2, 3, 4, 6, 8, 12}, computed bytewise without carries; then the sign
// (bit 3) negates as (v ^ 0xFF) + 1, skipping zero bytes so no carry crosses a byte.
uint fp4_bytes(uint u)
{
    uint m = u & 0x07070707u;
    uint ge4 = (m >> 2) & 0x01010101u;
    uint ge6 = ge4 & (m >> 1);
    uint v = m + (m & 0x03030303u & (ge4 * 0xFFu)) + ((m & ge6) << 1);
    uint neg = (u >> 3) & 0x01010101u & ((v + 0x7F7F7F7Fu) >> 7);
    return (v ^ (neg * 0xFFu)) + neg;
}
#endif

WChunk load_chunk(uint8_t* w, uint row, uint ch)
{
#if WFMT == FMT_MXFP4R
    // The aligned split layout (common.slang): one 16-byte load of the codes, the scale from the group's scale bytes.
    WChunk c;
    c.off = 0.0;
    c.d = e8m0_half(mxfp4r_scale(w, ROW_BYTES, row, ch));
    uint4 qs = MQ_U4(mxfp4r_codes(w, ROW_BYTES, row) + uint64_t(ch) * 16);
    uint4 h = qs >> 4;
    c.lo = uint4(fp4_bytes(qs.x), fp4_bytes(qs.y), fp4_bytes(qs.z), fp4_bytes(qs.w));
    c.hi = uint4(fp4_bytes(h.x), fp4_bytes(h.y), fp4_bytes(h.z), fp4_bytes(h.w));
    return c;
#elif WFMT == FMT_IQ4_XS
    uint8_t* blk = rowStart(w, ROW_BYTES, row) + uint64_t(ch >> 3) * 136;
    uint ib = ch & 7;
    uint head = *(uint*)blk;
    uint ls = ((uint(blk[4 + (ib >> 1)]) >> (4 * (ib & 1))) & 0xF) | (((head >> (16 + 2 * ib)) & 3) << 4);
    WChunk c;
    c.off = 0.0;
    c.d = f16tof32(head & 0xFFFF) * float(int(ls) - 32);
    // 136-byte super-blocks are 8-byte aligned.
    uint2* q8 = (uint2*)(blk + (8 + 16 * ib));
    iq4_codes(uint4(q8[0], q8[1]), c.lo, c.hi);
    return c;
#else
#if WFMT == FMT_Q8_0
    const uint blockBytes = 34;
#elif WFMT == FMT_Q5_0
    const uint blockBytes = 22;
#elif WFMT == FMT_MXFP4
    const uint blockBytes = 17;
#else
    const uint blockBytes = 18;
#endif
    addr_t at = uint64_t(rowStart(w, ROW_BYTES, row)) + uint64_t(ch) * blockBytes;
    WChunk c;
    c.off = 0.0;
#if WFMT == FMT_Q8_0
    c.d = h2f(*(uint16_t*)at);
    c.lo = load16_any(at + 2);
    c.hi = load16_any(at + 18);
#elif WFMT == FMT_MXFP4
    // E2M1 codes as the doubled int8 values {0, 1, 2, 3, 4, 6, 8, 12} (and negatives), with the halved E8M0 scale.
    c.d = e8m0_half(uint(*(uint8_t*)at));
    uint4 qs = load16_any(at + 1);
    uint4 h = qs >> 4;
    c.lo = uint4(fp4_bytes(qs.x), fp4_bytes(qs.y), fp4_bytes(qs.z), fp4_bytes(qs.w));
    c.hi = uint4(fp4_bytes(h.x), fp4_bytes(h.y), fp4_bytes(h.z), fp4_bytes(h.w));
#else
    c.d = h2f(*(uint16_t*)at);
    uint4 qs = load16_any(at + (WFMT == FMT_Q5_0 ? 6 : 2));
    c.lo = qs & 0x0F0F0F0Fu;
    c.hi = (qs >> 4) & 0x0F0F0F0Fu;
#if WFMT == FMT_Q5_0
    // Bit 4 of value i is bit i of qh: each nibble of qh spread to bit 4 of four bytes (shifted copies do not overlap).
    uint qh = uint(*(uint16_t*)(at + 2)) | (uint(*(uint16_t*)(at + 4)) << 16);
    c.lo |= ((uint4(qh, qh >> 4, qh >> 8, qh >> 12) & 0xFu) * 0x00204081u & 0x01010101u) << 4;
    c.hi |= ((uint4(qh >> 16, qh >> 20, qh >> 24, qh >> 28) & 0xFu) * 0x00204081u & 0x01010101u) << 4;
    c.off = 16.0;
#elif WFMT == FMT_Q4_0
    c.off = 8.0;
#else
    iq4_codes(qs, c.lo, c.hi);
#endif
#endif
    return c;
#endif
}
XChunk load_xchunk(uint8_t* x, uint ch)
{
    XChunk c;
    c.lo = XQ(x, ch * 32);
    c.hi = XQ(x, ch * 32 + 16);
    c.d = XD(x, ch);
    return c;
}
float dot_chunk(WChunk w, XChunk x, uint ch) { return w.d * (x.d.x * float(dot16(w.lo, x.lo) + dot16(w.hi, x.hi)) - w.off * x.d.y); }
#define ADD_CHUNK_FMA
float add_chunk_fma(float acc, WChunk w, XChunk x)
{
    float i = float(dot16(w.lo, x.lo) + dot16(w.hi, x.hi));
#if WFMT == FMT_Q4_0 || WFMT == FMT_Q5_0
    precise float m = w.off * x.d.y;
    precise float v = fma(x.d.x, i, -m);
#else
    precise float v = x.d.x * i;
#endif
    return fma(w.d, v, acc);
}
#elif WFMT == FMT_IQ2_XXS || WFMT == FMT_IQ2_XS || WFMT == FMT_IQ2_S || WFMT == FMT_IQ3_XXS || WFMT == FMT_IQ3_S
// ggml's grid formats (quant_iq.slang), one 32-value sub-block per chunk: the grid entries hold the magnitudes as bytes (all
// nonzero, below 64) and each value has a sign bit, so the weights unpack to signed int8 quads; the sub-block scale (IQ2_XS /
// IQ2_S: one per 16 values) applies once per chunk. Values 0..15 of the chunk are in lo, 16..31 in hi.
#define CHUNK_VALUES 32
struct WChunk { uint4 lo; uint4 hi; float dlo; float dhi; };
struct XChunk { uint4 lo; uint4 hi; float2 d; };

// Four magnitude bytes with the sign bits s (bit j negates byte j) applied: (m ^ 0xFF) + 1 per negative byte, without carries as no
// magnitude is zero.
uint signed_bytes(uint m, uint s)
{
    uint neg = ((s & 0xFu) * 0x00204081u) & 0x01010101u;
    return (m ^ (neg * 0xFFu)) + neg;
}

#if WFMT == FMT_IQ3_XXS || WFMT == FMT_IQ3_S
// The 8 values l of a sub-block: two 4-byte grid entries.
uint2 iq_values(uint i1, uint i2, uint signs) { return uint2(signed_bytes(g_grid[i1], signs), signed_bytes(g_grid[i2], signs >> 4)); }
#else
// The 8 values of one 8-byte grid entry.
uint2 iq_values(uint idx, uint signs) { return uint2(signed_bytes(g_grid[2 * idx], signs), signed_bytes(g_grid[2 * idx + 1], signs >> 4)); }
#endif

WChunk load_chunk(uint8_t* w, uint row, uint ch)
{
    uint ib = ch & 7;
    WChunk c;
    uint2 v[4];
#if WFMT == FMT_IQ2_XXS
    uint8_t* blk = rowStart(w, ROW_BYTES, row) + uint64_t(ch >> 3) * 66;
    float d = h2f(*(uint16_t*)blk);
    uint w0 = rd32(blk, 2 + 8 * ib);
    uint w1 = rd32(blk, 6 + 8 * ib);
    c.dlo = d * (0.5 + float(w1 >> 28)) * 0.25;
    c.dhi = c.dlo;
    [ForceUnroll]
    for (uint l = 0; l < 4; l++) v[l] = iq_values((w0 >> (8 * l)) & 255, iq_sign_byte((w1 >> (7 * l)) & 127));
#elif WFMT == FMT_IQ2_XS
    uint8_t* blk = rowStart(w, ROW_BYTES, row) + uint64_t(ch >> 3) * 74;
    float d = h2f(*(uint16_t*)blk);
    uint sc = uint(blk[66 + ib]);
    c.dlo = d * (0.5 + float(sc & 15)) * 0.25;
    c.dhi = d * (0.5 + float(sc >> 4)) * 0.25;
    [ForceUnroll]
    for (uint l = 0; l < 4; l++)
    {
        uint q = rd16(blk, 2 + 8 * ib + 2 * l);
        v[l] = iq_values(q & 511, iq_sign_byte(q >> 9));
    }
#elif WFMT == FMT_IQ2_S
    uint8_t* blk = rowStart(w, ROW_BYTES, row) + uint64_t(ch >> 3) * 82;
    float d = h2f(*(uint16_t*)blk);
    uint sc = uint(blk[74 + ib]);
    uint qh = uint(blk[66 + ib]);
    c.dlo = d * (0.5 + float(sc & 15)) * 0.25;
    c.dhi = d * (0.5 + float(sc >> 4)) * 0.25;
    [ForceUnroll]
    for (uint l = 0; l < 4; l++) v[l] = iq_values(uint(blk[2 + 4 * ib + l]) | ((qh << (8 - 2 * l)) & 0x300), uint(blk[34 + 4 * ib + l]));
#elif WFMT == FMT_IQ3_XXS
    uint8_t* blk = rowStart(w, ROW_BYTES, row) + uint64_t(ch >> 3) * 98;
    float d = h2f(*(uint16_t*)blk);
    uint word = rd32(blk, 66 + 4 * ib);
    c.dlo = d * (0.5 + float(word >> 28)) * 0.5;
    c.dhi = c.dlo;
    [ForceUnroll]
    for (uint l = 0; l < 4; l++) v[l] = iq_values(uint(blk[2 + 8 * ib + 2 * l]), uint(blk[3 + 8 * ib + 2 * l]), iq_sign_byte((word >> (7 * l)) & 127));
#else
    uint8_t* blk = rowStart(w, ROW_BYTES, row) + uint64_t(ch >> 3) * 110;
    float d = h2f(*(uint16_t*)blk);
    uint qh = uint(blk[66 + ib]);
    c.dlo = d * float(1 + 2 * ((uint(blk[106 + (ib >> 1)]) >> (4 * (ib & 1))) & 15));
    c.dhi = c.dlo;
    [ForceUnroll]
    for (uint l = 0; l < 4; l++)
    {
        v[l] = iq_values(uint(blk[2 + 8 * ib + 2 * l]) | ((qh << (8 - 2 * l)) & 256), uint(blk[3 + 8 * ib + 2 * l]) | ((qh << (7 - 2 * l)) & 256),
            uint(blk[74 + 4 * ib + l]));
    }
#endif
    c.lo = uint4(v[0], v[1]);
    c.hi = uint4(v[2], v[3]);
    return c;
}
XChunk load_xchunk(uint8_t* x, uint ch)
{
    XChunk c;
    c.lo = XQ(x, ch * 32);
    c.hi = XQ(x, ch * 32 + 16);
    c.d = XD(x, ch);
    return c;
}
float dot_chunk(WChunk w, XChunk x, uint ch) { return x.d.x * (w.dlo * float(dot16(w.lo, x.lo)) + w.dhi * float(dot16(w.hi, x.hi))); }
#else
#error "mmvq: unsupported WFMT"
#endif

// acc + dot_chunk. MQ_FMA_CHAIN (every SPIR-V compile of a format whose single rows take this kernel, #102 / #440): as explicit
// operations, so that no variant (more activation rows, K split over more subgroups, another driver) contracts the chunk's products
// with each other or with the running sum otherwise. The K-quants fix theirs inside dot_chunk.
float add_chunk(float acc, WChunk w, XChunk x, uint ch)
{
#if defined(MQ_FMA_CHAIN) && defined(ADD_CHUNK_FMA)
    return add_chunk_fma(acc, w, x);
#else
    return acc + dot_chunk(w, x, ch);
#endif
}

#define CHUNKS (K / CHUNK_VALUES)
#ifndef MQ_COLS
#define MQ_COLS 8
#endif
#ifndef MQ_ROWS
#define MQ_ROWS 1
#endif
#ifndef MQ_SG
#define MQ_SG 4
#endif
#ifndef MQ_UNROLL
#define MQ_UNROLL 1
#endif
// MQ_LPR (lanes per row group) < SG: every LPR lanes own MQ_ROWS rows and split K among themselves, so each subgroup
// works on SG / LPR row groups at once and their activation loads hit the same addresses (broadcast). MQ_LPR == SG:
// whole subgroups split K, and the MQ_SG subgroups of a workgroup split it further (reduced through shared memory).
#ifndef MQ_LPR
#define MQ_LPR SG
#endif
// MQ_SG_ROWS (#2538): with MQ_LPR == SG, the subgroups of a workgroup own MQ_ROWS rows each (whole subgroups split K, row groups
// of a subgroup's size) instead of splitting K further. MQ_RG: the layout of row groups (MQ_LPR lanes each own their rows).
#ifndef MQ_SG_ROWS
#define MQ_SG_ROWS 0
#endif
#if MQ_LPR < SG || MQ_SG_ROWS
#define MQ_RG 1
#else
#define MQ_RG 0
#endif
#define MQ_THREADS (SG * MQ_SG)
#define MQ_OUT (MQ_ROWS * MQ_COLS)
#if MQ_RG
#define MQ_GROUP_ROWS (MQ_THREADS / MQ_LPR * MQ_ROWS)
#else
#define MQ_GROUP_ROWS MQ_ROWS
#endif

// Chunk step of a thread in the chunk loop (chStep in mmvq), and with MQ_XS the chunks a thread loads before quantizing x: up to 4
// iterations of the loop (MQ_XS_PRE).
#if MQ_RG
#define MQ_CHSTEP MQ_LPR
#else
#define MQ_CHSTEP MQ_THREADS
#endif
#ifndef MQ_XS_PRE
#if (CHUNKS + MQ_CHSTEP - 1) / MQ_CHSTEP < 4
#define MQ_XS_PRE ((CHUNKS + MQ_CHSTEP - 1) / MQ_CHSTEP)
#else
#define MQ_XS_PRE 4
#endif
#endif

#if MQ_SG > 1 && !MQ_RG && defined(KERNEL_MMVQ)
groupshared float mqPart[MQ_SG][MQ_OUT * (1 + DUAL)];
#endif

// Sum over the MQ_LPR lanes of a row group (lane groups are aligned within the subgroup).
float row_group_sum(float v, uint lane)
{
#if MQ_LPR < SG
    [ForceUnroll] for (uint m = 1; m < MQ_LPR; m <<= 1) v += WaveReadLaneAt(v, lane ^ m);
    return v;
#else
    return WaveActiveSum(v);
#endif
}

#if defined(KERNEL_MMVQ) && !defined(MQ_MULTI)
struct Params
{
#if HAS_GRID
    uint* grid;
#endif
    uint8_t* xq;
#if MQ_XS || MQ_XS_ARG
    float* xf;        // MQ_XS: the f32 activation row, quantized by every workgroup (xq is not read)
#endif
    uint8_t* w;
#if DUAL
    uint8_t* w2;
#endif
    float* y;
#if MQ_Y8 || MQ_Y8_ARG
    uint8_t* y8;      // MQ_Y8: the q8_1 row of y ([1, N + N / 4] bytes) for the next int-dot reader
    uint* arrivals;   // MQ_Y8: [N / 32] arrivals per 32-value block, zero between launches
#elif MQ_Y8L || MQ_Y8L_ARG
    uint8_t* y8;      // MQ_Y8L: the q8_1 row of y ([1, N + N / 4] bytes) for the next int-dot reader
#endif
#if MM_EPI && MM_EPI_ARGS > 0
    float* e0;   // the store epilogue's tensors (mm_epi.slang; not with DUAL)
#endif
#if MM_EPI && MM_EPI_ARGS > 1
    float* e1;
#endif
#if MM_EPI && MM_EPI_ARGS > 2
    float* e2;
#endif
    uint T;
};

#include "mm_epi.slang"

#if MQ_XS
// MQ_XS (#2481): the workgroup quantizes the activation row into shared memory before its chunk loop, instead of reading the q8_1
// row of a quantize_q8_1 launch of its own: on WebGPU that launch is one more barrier-separated dispatch per matvec, which costs more
// than the matvec saves over the f32 one (#2462). x is K floats at one row, so each workgroup reads it once from cache. One thread per
// 16 values, two per 32-value block, with the operations of quantize_q8_1 per value (the maximum and the integer sum do not depend on
// the order): the codes and scales are those of quantize_q8_1.
void mq_quantize_x(float* x, uint tid)
{
    uint lane = WaveGetLaneIndex();
    for (uint b = 0; b < K / 16; b += MQ_THREADS)
    {
        uint i = b + tid;
        bool live = i < K / 16;
        float4 v[4];
        [ForceUnroll] for (int j = 0; j < 4; j++) v[j] = 0;
        if (live)
        {
            [ForceUnroll] for (int j = 0; j < 4; j++) v[j] = MQ_F4(x + i * 16 + j * 4);
        }
        float amax = 0;
        [ForceUnroll] for (int j = 0; j < 4; j++) amax = max(amax, max(max(abs(v[j].x), abs(v[j].y)), max(abs(v[j].z), abs(v[j].w))));
        amax = max(amax, WaveReadLaneAt(amax, lane ^ 1));
        float d = amax / 127.0;
        float id = d > 0 ? 1.0 / d : 0.0;
        uint4 packed;
        int s = 0;
        [ForceUnroll]
        for (int j = 0; j < 4; j++)
        {
            int4 q = int4(round(v[j] * id));
            s += q.x + q.y + q.z + q.w;
            packed[j] = (uint(q.x) & 0xFF) | ((uint(q.y) & 0xFF) << 8) | ((uint(q.z) & 0xFF) << 16) | (uint(q.w) << 24);
        }
        s += WaveReadLaneAt(s, lane ^ 1);
        if (live)
        {
            mqXq[i] = packed;
            if ((i & 1) == 0)
            {
                mqXd[i >> 1] = float2(d, d * float(s));
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
}
#endif

#ifndef MQ_Y8
#define MQ_Y8 0
#endif
#ifndef MQ_Y8_ARG
#define MQ_Y8_ARG 0
#endif
#if MQ_Y8 && (MQ_COLS != 1 || MQ_ROWS != 1 || MQ_LPR != SG || N % 32 != 0)
#error "mmvq: MQ_Y8 needs one activation row, one weight row per workgroup and whole 32-value blocks"
#endif

// MQ_Y8 (#1173; single rows, one output value per workgroup): the q8_1 row of y for the next int-dot matvec, instead of its own
// quantize_q8_1 launch. The thread storing y[n] stores it coherently and counts its arrival at n's 32-value block; the last
// workgroup of the block loads the 32 values and writes the block as quantize_q8_1 does (the same operations per value; the
// maximum and the integer sum do not depend on the order), so the bytes are identical. It resets the counter for the next launch.
void store_y(Params p, uint n, float s)
{
#if MQ_Y8
    XWG_STORE(p.y + n, s);
    XWG_FENCE();
    uint arrived;
    InterlockedAdd(p.arrivals[n / 32], 1u, arrived);
    if (arrived != 31) return;
    XWG_FENCE();
    uint b = n / 32;
    float v[32];
    float amax = 0;
    [ForceUnroll]
    for (int i = 0; i < 32; i++)
    {
        v[i] = XWG_LOAD(p.y + b * 32 + i);
        amax = max(amax, abs(v[i]));
    }
    float d = amax / 127.0;
    float id = d > 0 ? 1.0 / d : 0.0;
    int s8 = 0;
    [ForceUnroll]
    for (int j = 0; j < 8; j++)
    {
        int4 q = int4(round(float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]) * id));
        s8 += q.x + q.y + q.z + q.w;
        *(uint*)(p.y8 + b * 32 + j * 4) = (uint(q.x) & 0xFF) | ((uint(q.y) & 0xFF) << 8) | ((uint(q.z) & 0xFF) << 16) | (uint(q.w) << 24);
    }
    *(float2*)(p.y8 + N + b * 8) = float2(d, d * float(s8));
    p.arrivals[b] = 0;
#else
    p.y[n] = s;
#endif
}

#ifndef MQ_Y8L
#define MQ_Y8L 0
#endif
#if MQ_Y8L
#if MQ_COLS != 1 || !MQ_RG || MQ_GROUP_ROWS % 32 != 0 || N % MQ_GROUP_ROWS != 0 || MQ_Y8
#error "mmvq: MQ_Y8L needs one activation row, row groups and whole 32-value blocks per workgroup"
#endif
// MQ_Y8L (#2538; single rows, MQ_GROUP_ROWS a multiple of 32 dividing N): the q8_1 row of y for the next int-dot matvec, made in the
// workgroup without cross-workgroup fences (WGSL has none, so MQ_Y8 is off there). The workgroup owns whole 32-value blocks of y: it
// keeps its outputs in shared memory and quantizes them as quantize_q8_1 does (one thread per 4 values, 8 per block, the same
// operations per value; the maximum and the integer sum do not depend on the order), so the bytes are identical.
groupshared float mqY[MQ_GROUP_ROWS];

void mq_store_y8(Params p, uint first, uint tid)
{
    uint lane = WaveGetLaneIndex();
    for (uint b = 0; b < MQ_GROUP_ROWS / 4; b += MQ_THREADS)
    {
        uint i = b + tid;
        bool live = i < MQ_GROUP_ROWS / 4;
        float4 v = 0;
        if (live) v = float4(mqY[i * 4], mqY[i * 4 + 1], mqY[i * 4 + 2], mqY[i * 4 + 3]);
        float amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
        [ForceUnroll]
        for (uint m = 1; m < 8; m <<= 1) amax = max(amax, WaveReadLaneAt(amax, lane ^ m));
        float d = amax / 127.0;
        float id = d > 0 ? 1.0 / d : 0.0;
        int4 q = int4(round(v * id));
        int s = q.x + q.y + q.z + q.w;
        [ForceUnroll]
        for (uint m = 1; m < 8; m <<= 1) s += WaveReadLaneAt(s, lane ^ m);
        if (live)
        {
            uint n = first + i * 4;
            *(uint*)(p.y8 + n) = (uint(q.x) & 0xFF) | ((uint(q.y) & 0xFF) << 8) | ((uint(q.z) & 0xFF) << 16) | (uint(q.w) << 24);
            if ((i & 7) == 0)
            {
                *(float2*)(p.y8 + N + (n / 32) * 8) = float2(d, d * float(s));
            }
        }
    }
}
#endif

[shader("compute")]
[numthreads(MQ_THREADS, 1, 1)]
void mmvq(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint tid = ltid.x;
    uint lane = tid % SG;
#if MQ_RG
    uint row0 = gid.x * MQ_GROUP_ROWS + (tid / MQ_LPR) * MQ_ROWS;
    uint chBegin = lane % MQ_LPR;
    const uint chStep = MQ_LPR;
#else
    uint row0 = gid.x * MQ_ROWS;
    uint chBegin = tid;
    const uint chStep = MQ_THREADS;
#endif
    float acc[MQ_OUT];
    [ForceUnroll] for (int i = 0; i < MQ_OUT; i++) acc[i] = 0;
#if DUAL
    float acc2[MQ_OUT];
    [ForceUnroll] for (int i = 0; i < MQ_OUT; i++) acc2[i] = 0;
#endif

#if MQ_XS
    // The thread's first MQ_XS_PRE weight chunks are loaded before the quantization of x, so that they are in flight while the
    // workgroup quantizes and waits at its barrier (with them loaded after it, the matvec took ~2-3 us longer per launch than the f32
    // split-K matvec on WebGPU, #2481). The chunks are summed in the loop's order.
    WChunk pre[MQ_XS_PRE][MQ_ROWS];
#if DUAL
    WChunk pre2[MQ_XS_PRE][MQ_ROWS];
#endif
    [ForceUnroll]
    for (int i = 0; i < MQ_XS_PRE; i++)
    {
        [ForceUnroll]
        for (int r = 0; r < MQ_ROWS; r++)
        {
            uint row = min(row0 + r, uint(N - 1));
            pre[i][r] = load_chunk(p.w, row, min(chBegin + i * chStep, uint(CHUNKS - 1)));
#if DUAL
            pre2[i][r] = load_chunk(p.w2, row, min(chBegin + i * chStep, uint(CHUNKS - 1)));
#endif
        }
    }
    mq_quantize_x(p.xf, tid);
    [ForceUnroll]
    for (int i = 0; i < MQ_XS_PRE; i++)
    {
        uint ch = chBegin + i * chStep;
        if (ch < CHUNKS)
        {
            XChunk xc = load_xchunk(p.xq, ch);
            [ForceUnroll]
            for (int r = 0; r < MQ_ROWS; r++)
            {
                acc[r] = add_chunk(acc[r], pre[i][r], xc, ch);
#if DUAL
                acc2[r] = add_chunk(acc2[r], pre2[i][r], xc, ch);
#endif
            }
        }
    }
    chBegin += MQ_XS_PRE * chStep;
#endif

    [unroll(MQ_UNROLL)]
    for (uint ch = chBegin; ch < CHUNKS; ch += chStep)
    {
        WChunk wc[MQ_ROWS];
#if DUAL
        WChunk wc2[MQ_ROWS];
#endif
        [ForceUnroll]
        for (int r = 0; r < MQ_ROWS; r++)
        {
            uint row = min(row0 + r, uint(N - 1));
            wc[r] = load_chunk(p.w, row, ch);
#if DUAL
            wc2[r] = load_chunk(p.w2, row, ch);
#endif
        }
        // Columns past T (bucket padding) recompute the last row: unconditional loads can all be in flight at once.
        [ForceUnroll]
        for (int c = 0; c < MQ_COLS; c++)
        {
            uint col = min(uint(c), p.T - 1);
            XChunk xc = load_xchunk(p.xq + uint64_t(col) * QROW, ch);
            [ForceUnroll]
            for (int r = 0; r < MQ_ROWS; r++)
            {
                acc[r * MQ_COLS + c] = add_chunk(acc[r * MQ_COLS + c], wc[r], xc, ch);
#if DUAL
                acc2[r * MQ_COLS + c] = add_chunk(acc2[r * MQ_COLS + c], wc2[r], xc, ch);
#endif
            }
        }
    }

#if MQ_RG
    [ForceUnroll]
    for (int i = 0; i < MQ_OUT; i++)
    {
        uint r = i / MQ_COLS;
        uint c = i % MQ_COLS;
        float s = row_group_sum(acc[i], lane);
#if DUAL
        s = epi2(s, row_group_sum(acc2[i], lane));
#endif
#if MQ_Y8L
        if (lane % MQ_LPR == 0)
        {
            float v = MM_STORE(s, 0, row0 + r);
            p.y[row0 + r] = v;
            mqY[row0 + r - gid.x * MQ_GROUP_ROWS] = v;
        }
#else
        if (lane % MQ_LPR == 0 && c < p.T && row0 + r < N) p.y[uint64_t(c) * Y_STRIDE + row0 + r] = MM_STORE(s, c, row0 + r);
#endif
    }
#if MQ_Y8L
    GroupMemoryBarrierWithGroupSync();
    mq_store_y8(p, gid.x * MQ_GROUP_ROWS, tid);
#endif
#elif MQ_SG > 1
    uint sg = tid / SG;
    [ForceUnroll]
    for (int i = 0; i < MQ_OUT; i++)
    {
        float s = WaveActiveSum(acc[i]);
        if (lane == 0) mqPart[sg][i] = s;
#if DUAL
        float s2 = WaveActiveSum(acc2[i]);
        if (lane == 0) mqPart[sg][MQ_OUT + i] = s2;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = tid; i < MQ_OUT; i += MQ_THREADS)
    {
        uint r = i / MQ_COLS;
        uint c = i % MQ_COLS;
        if (c >= p.T || row0 + r >= N) continue;
        float s = 0;
        [ForceUnroll] for (int g = 0; g < MQ_SG; g++) s += mqPart[g][i];
#if DUAL
        float s2 = 0;
        [ForceUnroll] for (int g = 0; g < MQ_SG; g++) s2 += mqPart[g][MQ_OUT + i];
        s = epi2(s, s2);
#endif
#if MQ_Y8
        store_y(p, row0, MM_STORE(s, 0, row0));
#else
        p.y[uint64_t(c) * Y_STRIDE + row0 + r] = MM_STORE(s, c, row0 + r);
#endif
    }
#else
    [ForceUnroll]
    for (int i = 0; i < MQ_OUT; i++)
    {
        uint r = i / MQ_COLS;
        uint c = i % MQ_COLS;
        float s = WaveActiveSum(acc[i]);
#if DUAL
        s = epi2(s, WaveActiveSum(acc2[i]));
#endif
#if MQ_Y8
        if (lane == 0 && row0 < N) store_y(p, row0, MM_STORE(s, 0, row0));
#else
        if (lane == 0 && c < p.T && row0 + r < N) p.y[uint64_t(c) * Y_STRIDE + row0 + r] = MM_STORE(s, c, row0 + r);
#endif
    }
#endif
}
#endif

#if defined(KERNEL_MMVQ) && defined(MQ_MULTI)
// Multi-output form (MQ_MULTI 2 or 3, MQ_ROWS 1, MQ_LPR == SG; MQ_COLS 1, or 2 in the row-invariant bucket): the q / k / v projections of a
// decode step that share x, one launch instead of one per matrix (#470: k and v alone are a few hundred short workgroups each).
// Workgroups [0, MQM_WG1) compute rows of p.w into p.y, [MQM_WG1, MQM_WG2) rows of p.w1 into p.y1 and (MQ_MULTI 3) [MQM_WG2, ...)
// rows of p.w2 into p.y2. Each member keeps the K split of its own mmvq launch (MQM_SG<i> subgroups per row, MQ_SG = the most of
// them), so a workgroup runs MQ_SG / MQM_SG<i> row teams that each compute one row exactly as a workgroup of that launch does
// (mmvq_multi_member.slang). MQM_N<i>: the members' rows, MQM_YS<i>: their output row strides.
struct Params
{
#if HAS_GRID
    uint* grid;
#endif
    uint8_t* xq;
    uint8_t* w;
    uint8_t* w1;
#if MQ_MULTI > 2
    uint8_t* w2;
#endif
    float* y;
    float* y1;
#if MQ_MULTI > 2
    float* y2;
#endif
    uint T;
};

[shader("compute")]
[numthreads(MQ_THREADS, 1, 1)]
void mmvq_multi(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform Params p)
{
    GRID_BIND(p);
    uint tid = ltid.x;
    uint lane = tid % SG;
    uint sg = tid / SG;
    if (gid.x < MQM_WG1)
    {
#define MQM_SGN MQM_SG0
#define MQM_NM MQM_N0
#define MQM_YS MQM_YS0
#define MQM_W p.w
#define MQM_Y p.y
#define MQM_WGI gid.x
#include "mmvq_multi_member.slang"
    }
#if MQ_MULTI > 2
    else if (gid.x < MQM_WG2)
#else
    else
#endif
    {
#define MQM_SGN MQM_SG1
#define MQM_NM MQM_N1
#define MQM_YS MQM_YS1
#define MQM_W p.w1
#define MQM_Y p.y1
#define MQM_WGI (gid.x - MQM_WG1)
#include "mmvq_multi_member.slang"
    }
#if MQ_MULTI > 2
    else
    {
#define MQM_SGN MQM_SG2
#define MQM_NM MQM_N2
#define MQM_YS MQM_YS2
#define MQM_W p.w2
#define MQM_Y p.y2
#define MQM_WGI (gid.x - MQM_WG2)
#include "mmvq_multi_member.slang"
    }
#endif
}
#endif

#ifdef KERNEL_MOE_MMVQ
// Expert-indexed int-dot matvec (MatMulId with few rows): y[item, n] = W[ids[item], n, :] · x[row(item)], item = t * S + s,
// row(item) = PER_SLOT ? item : t. Grid: (N / MOE_GROUP_ROWS, items). Macros as above plus E, S, PER_SLOT, EXPERT_BYTES;
// MQ_LPR lanes per row group, no split across subgroups.
// Every MQ_LPR lanes own MQ_ROWS rows of one item: MQ_THREADS / MQ_LPR row groups per workgroup.
// DUAL: a second expert matrix w2 of the same shape (gate / up) is multiplied with the same x and routing, and the stored value
// is MOE_EPI(m0, m1, e, n), defined by the including generated source (the fused elementwise group; it may read per-expert
// rows of tables declared by MOE_EPI_FIELDS, e.g. the experts' biases).
// SLOT_SUM: one workgroup row per token instead of per item, and one subgroup per slot (MQ_SG == S); each slot's product
// goes through MOE_EPI1(m, e, n, t, s) (defined by the including generated source) and the workgroup stores the sum in slot
// order: y[t, n] = (((0 + v0) + v1) + ...), the order of the narrow ReduceSum. The values pass through shared memory, so
// no multiply of the group is contracted into the sum.
#ifndef SLOT_SUM
#define SLOT_SUM 0
#endif
#define MOE_GROUP_ROWS (MQ_THREADS / MQ_LPR * MQ_ROWS)
#if SLOT_SUM
// MQ_SG == S: the slot values of a workgroup's SLOT_ROWS rows, summed in slot order once all are stored.
#define SLOT_ROWS (SG / MQ_LPR * MQ_ROWS)
groupshared float slotPart[S][SLOT_ROWS];
#endif
struct MoeParams
{
#if HAS_GRID
    uint* grid;
#endif
    uint8_t* xq;
    uint8_t* w;
#if DUAL
    uint8_t* w2;
#endif
    uint* ids;
    float* y;
#ifdef MOE_EPI_FIELDS
    MOE_EPI_FIELDS
#endif
    uint T;
};

[shader("compute")]
[numthreads(MQ_THREADS, 1, 1)]
void moe_mmvq(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform MoeParams p)
{
    GRID_BIND(p);
    uint tid = ltid.x;
    uint lane = tid % SG;
#if SLOT_SUM
    {
        // Subgroup s computes slot s of the workgroup's rows; the slot values meet in shared memory.
        uint t = gid.y;
        uint s = tid / SG;
        uint rg = lane / MQ_LPR;
        uint row0 = gid.x * SLOT_ROWS + rg * MQ_ROWS;
        uint e = p.ids[t * S + s];
        float acc[MQ_ROWS];
        [ForceUnroll] for (int r = 0; r < MQ_ROWS; r++) acc[r] = 0;
        if (e < E)
        {
            uint8_t* wb = rowStart(p.w, EXPERT_BYTES, e);
            uint8_t* xr = p.xq + uint64_t(PER_SLOT ? t * S + s : t) * QROW;
            [unroll(MQ_UNROLL)]
            for (uint ch = lane % MQ_LPR; ch < CHUNKS; ch += MQ_LPR)
            {
                XChunk xc = load_xchunk(xr, ch);
                [ForceUnroll]
                for (int r = 0; r < MQ_ROWS; r++)
                {
                    acc[r] += dot_chunk(load_chunk(wb, min(row0 + r, uint(N - 1)), ch), xc, ch);
                }
            }
        }
        [ForceUnroll]
        for (int r = 0; r < MQ_ROWS; r++)
        {
            float m = row_group_sum(acc[r], lane);
            if (lane % MQ_LPR == 0)
            {
                slotPart[s][rg * MQ_ROWS + r] = MOE_EPI1(m, min(e, uint(E - 1)), min(row0 + r, uint(N - 1)), t, s);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid < SLOT_ROWS && gid.x * SLOT_ROWS + tid < N)
        {
            float total = 0;
            [ForceUnroll] for (uint i = 0; i < S; i++) total += slotPart[i][tid];
            p.y[uint64_t(t) * N + gid.x * SLOT_ROWS + tid] = total;
        }
        return;
    }
#endif
    uint item = gid.y;
    uint row0 = gid.x * MOE_GROUP_ROWS + (tid / MQ_LPR) * MQ_ROWS;
    uint e = p.ids[item];
    if (e >= E)
    {
        [ForceUnroll]
        for (int r = 0; r < MQ_ROWS; r++)
        {
            if (lane % MQ_LPR == 0 && row0 + r < N) p.y[uint64_t(item) * N + row0 + r] = 0.0;
        }
        return;
    }
    uint8_t* wb = rowStart(p.w, EXPERT_BYTES, e);
#if DUAL
    uint8_t* wb2 = rowStart(p.w2, EXPERT_BYTES, e);
#endif
    uint8_t* xr = p.xq + uint64_t(PER_SLOT ? item : item / S) * QROW;
    float acc[MQ_ROWS];
    [ForceUnroll] for (int r = 0; r < MQ_ROWS; r++) acc[r] = 0;
#if DUAL
    float acc2[MQ_ROWS];
    [ForceUnroll] for (int r = 0; r < MQ_ROWS; r++) acc2[r] = 0;
#endif
    [unroll(MQ_UNROLL)]
    for (uint ch = lane % MQ_LPR; ch < CHUNKS; ch += MQ_LPR)
    {
        XChunk xc = load_xchunk(xr, ch);
        [ForceUnroll]
        for (int r = 0; r < MQ_ROWS; r++)
        {
            acc[r] += dot_chunk(load_chunk(wb, min(row0 + r, uint(N - 1)), ch), xc, ch);
#if DUAL
            acc2[r] += dot_chunk(load_chunk(wb2, min(row0 + r, uint(N - 1)), ch), xc, ch);
#endif
        }
    }
    [ForceUnroll]
    for (int r = 0; r < MQ_ROWS; r++)
    {
        float s = row_group_sum(acc[r], lane);
#if DUAL
        float s2 = row_group_sum(acc2[r], lane);
        if (lane % MQ_LPR == 0 && row0 + r < N) s = MOE_EPI(s, s2, e, row0 + r);
#endif
        if (lane % MQ_LPR == 0 && row0 + r < N) p.y[uint64_t(item) * N + row0 + r] = s;
    }
}
#endif
#endif
