#pragma once
// Pointer emulation for WGSL (the WebGPU provider, #2093). WGSL has no pointers into storage memory, no 64-bit and no 8- / 16-bit
// integers, so WgslSourceRewriter rewrites every kernel of the library before Slang sees it:
//  * `T*` becomes `SlPtr<SlE>`: a (storage buffer slot, byte offset) pair. E is T for 32-bit scalars and vectors (float, uint, int,
//    float4, ...), a marker type for narrower ones (SlU8, SlI8, SlU16, SlI16, SlF16) whose loads return the 32-bit value type.
//  * `(T*)x` becomes `SlPtr<SlE>(x)` (a reinterpretation: same slot and offset), `*x` of a pointer becomes `x[0]`.
//  * uint64_t / int64_t values become uint / int (pointers to them: SlU64 / SlI64, 8-byte elements), uint8_t / uint16_t / int8_t / int16_t become uint / int (values are 32-bit; narrow
//    stores mask through the pointer).
//  * The entry point's `uniform Params p` becomes a read-only byte address buffer at binding 0, read once: its layout (8-byte pointers
//    first, then 4-byte scalars) is the one the Vulkan provider writes into push constants, with (slot, byte offset) in each pointer.
// Every buffer of a launch is bound at binding 1 + slot as an array of atomic words, so narrow stores can read-modify-write their
// word without racing the neighbouring lanes; plain loads and stores are relaxed atomic loads and stores.

#ifndef SL_WG_SLOTS
#define SL_WG_SLOTS 8
#endif

// Integer addresses (`uint64_t(ptr)`, byte arithmetic, `(T*)address`): the slot in the top bits, the byte offset below. A kernel
// addresses at most 2^SL_WG_OFFSET_BITS bytes from the start of each binding (the provider binds a window of the buffer per launch).
#if SL_WG_SLOTS > 8
#define SL_WG_OFFSET_BITS 28
#else
#define SL_WG_OFFSET_BITS 29
#endif
#define SL_WG_OFFSET_MASK ((1u << SL_WG_OFFSET_BITS) - 1u)

[[vk::binding(1, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg0;
#if SL_WG_SLOTS > 1
[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg1;
#endif
#if SL_WG_SLOTS > 2
[[vk::binding(3, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg2;
#endif
#if SL_WG_SLOTS > 3
[[vk::binding(4, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg3;
#endif
#if SL_WG_SLOTS > 4
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg4;
#endif
#if SL_WG_SLOTS > 5
[[vk::binding(6, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg5;
#endif
#if SL_WG_SLOTS > 6
[[vk::binding(7, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg6;
#endif
#if SL_WG_SLOTS > 7
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg7;
#endif
#if SL_WG_SLOTS > 8
[[vk::binding(9, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg8;
#endif
#if SL_WG_SLOTS > 9
[[vk::binding(10, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg9;
#endif
#if SL_WG_SLOTS > 10
[[vk::binding(11, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg10;
#endif
#if SL_WG_SLOTS > 11
[[vk::binding(12, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg11;
#endif
#if SL_WG_SLOTS > 12
[[vk::binding(13, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg12;
#endif
#if SL_WG_SLOTS > 13
[[vk::binding(14, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg13;
#endif
#if SL_WG_SLOTS > 14
[[vk::binding(15, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg14;
#endif
#if SL_WG_SLOTS > 15
[[vk::binding(16, 0)]] RWStructuredBuffer<Atomic<uint>> sl_wg15;
#endif

#define SL_WG_CASE(n, op) case n: op(sl_wg##n); break;
#define SL_WG_LOAD(buf) r = buf[w].load()
#define SL_WG_STORE(buf) buf[w].store(v)
#define SL_WG_AND(buf) buf[w].and(v)
#define SL_WG_OR(buf) buf[w].or(v)
#define SL_WG_AND_OR(buf) buf[w].and(a); buf[w].or(v)
#define SL_WG_ADD(buf) r = buf[w].add(v)
#define SL_WG_MAX(buf) r = buf[w].max(v)
#define SL_WG_MIN(buf) r = buf[w].min(v)

#define SL_WG_C0(op) SL_WG_CASE(0, op)
#if SL_WG_SLOTS > 1
#define SL_WG_C1(op) SL_WG_CASE(1, op)
#else
#define SL_WG_C1(op)
#endif
#if SL_WG_SLOTS > 2
#define SL_WG_C2(op) SL_WG_CASE(2, op)
#else
#define SL_WG_C2(op)
#endif
#if SL_WG_SLOTS > 3
#define SL_WG_C3(op) SL_WG_CASE(3, op)
#else
#define SL_WG_C3(op)
#endif
#if SL_WG_SLOTS > 4
#define SL_WG_C4(op) SL_WG_CASE(4, op)
#else
#define SL_WG_C4(op)
#endif
#if SL_WG_SLOTS > 5
#define SL_WG_C5(op) SL_WG_CASE(5, op)
#else
#define SL_WG_C5(op)
#endif
#if SL_WG_SLOTS > 6
#define SL_WG_C6(op) SL_WG_CASE(6, op)
#else
#define SL_WG_C6(op)
#endif
#if SL_WG_SLOTS > 7
#define SL_WG_C7(op) SL_WG_CASE(7, op)
#else
#define SL_WG_C7(op)
#endif
#if SL_WG_SLOTS > 8
#define SL_WG_C8(op) SL_WG_CASE(8, op)
#else
#define SL_WG_C8(op)
#endif
#if SL_WG_SLOTS > 9
#define SL_WG_C9(op) SL_WG_CASE(9, op)
#else
#define SL_WG_C9(op)
#endif
#if SL_WG_SLOTS > 10
#define SL_WG_C10(op) SL_WG_CASE(10, op)
#else
#define SL_WG_C10(op)
#endif
#if SL_WG_SLOTS > 11
#define SL_WG_C11(op) SL_WG_CASE(11, op)
#else
#define SL_WG_C11(op)
#endif
#if SL_WG_SLOTS > 12
#define SL_WG_C12(op) SL_WG_CASE(12, op)
#else
#define SL_WG_C12(op)
#endif
#if SL_WG_SLOTS > 13
#define SL_WG_C13(op) SL_WG_CASE(13, op)
#else
#define SL_WG_C13(op)
#endif
#if SL_WG_SLOTS > 14
#define SL_WG_C14(op) SL_WG_CASE(14, op)
#else
#define SL_WG_C14(op)
#endif
#if SL_WG_SLOTS > 15
#define SL_WG_C15(op) SL_WG_CASE(15, op)
#else
#define SL_WG_C15(op)
#endif
#define SL_WG_SWITCH(op) switch (b) { SL_WG_C0(op) SL_WG_C1(op) SL_WG_C2(op) SL_WG_C3(op) SL_WG_C4(op) SL_WG_C5(op) SL_WG_C6(op) SL_WG_C7(op) SL_WG_C8(op) SL_WG_C9(op) SL_WG_C10(op) SL_WG_C11(op) SL_WG_C12(op) SL_WG_C13(op) SL_WG_C14(op) SL_WG_C15(op) default: break; }

/// The 32-bit word at byte offset `o` (a multiple of 4) of slot `b`.
uint sl_wg_load(uint b, uint o)
{
    uint w = o >> 2;
    uint r = 0;
    SL_WG_SWITCH(SL_WG_LOAD)
    return r;
}

void sl_wg_store(uint b, uint o, uint v)
{
    uint w = o >> 2;
    SL_WG_SWITCH(SL_WG_STORE)
}

void sl_wg_and(uint b, uint o, uint v)
{
    uint w = o >> 2;
    SL_WG_SWITCH(SL_WG_AND)
}

void sl_wg_or(uint b, uint o, uint v)
{
    uint w = o >> 2;
    SL_WG_SWITCH(SL_WG_OR)
}

uint sl_wg_add(uint b, uint o, uint v)
{
    uint w = o >> 2;
    uint r = 0;
    SL_WG_SWITCH(SL_WG_ADD)
    return r;
}

uint sl_wg_max(uint b, uint o, uint v)
{
    uint w = o >> 2;
    uint r = 0;
    SL_WG_SWITCH(SL_WG_MAX)
    return r;
}

uint sl_wg_min(uint b, uint o, uint v)
{
    uint w = o >> 2;
    uint r = 0;
    SL_WG_SWITCH(SL_WG_MIN)
    return r;
}

/// Bits [shift, shift + 8 * bytes) of the word at `o & ~3` (bytes 1 or 2, `o` aligned to them).
uint sl_wg_load_narrow(uint b, uint o, uint bytes)
{
    uint shift = (o & 3u) * 8u;
    uint mask = bytes == 1u ? 0xffu : 0xffffu;
    return (sl_wg_load(b, o & ~3u) >> shift) & mask;
}

void sl_wg_store_narrow(uint b, uint o, uint bytes, uint v)
{
    uint shift = (o & 3u) * 8u;
    uint mask = (bytes == 1u ? 0xffu : 0xffffu) << shift;
    // One slot switch for both halves (#2130): two switches per narrow store made SwiftShader's compile time explode (a kernel with four
    // f16 stores in a loop, rope_row, ran into Chrome's GPU process limit).
    uint w = o >> 2;
    uint a = ~mask;
    v = (v << shift) & mask;
    SL_WG_SWITCH(SL_WG_AND_OR)
}

// Workgroup-uniform values (#2146). Tint (Dawn's WGSL compiler: Chrome, Edge) runs WGSL's uniformity analysis, which treats every
// value loaded from read-write storage (all emulated pointer loads are atomic word loads) as non-uniform; a barrier after control flow
// that depends on one (a loop bounded by the row table's n_past, a return of splits past a row's key range) is rejected. SL_UNIFORM(x)
// (common.slang; the identity on other targets) hands x through a workgroup word and workgroupUniformLoad, whose result the analysis
// knows to be uniform. Only for values every invocation of the workgroup computes alike, and only in uniform control flow (it holds two
// barriers). The trailing barrier keeps a fast invocation's next store from overwriting the word before a slow one has read it.
groupshared Atomic<uint> sl_uniform_word;

uint sl_uniform(uint v)
{
    sl_uniform_word.store(v);
    uint r = workgroupUniformLoad(sl_uniform_word);
    GroupMemoryBarrierWithGroupSync();
    return r;
}

int sl_uniform(int v) { return int(sl_uniform(uint(v))); }
bool sl_uniform(bool v) { return sl_uniform(v ? 1u : 0u) != 0u; }
float sl_uniform(float v) { return asfloat(sl_uniform(asuint(v))); }

#define SL_UNIFORM(x) sl_uniform(x)

// SL_UNROLL_IN_LOOP (common.slang, #2147): rolled on WGSL, so SwiftShader does not see many conditional loads in one loop body.
#define SL_UNROLL_IN_LOOP [loop]

// SL_NAN / SL_INF (common.slang, #2176): Tint evaluates bitcast<f32>(u32(0x7FC00000)) as a constant expression and rejects the NaN; the
// bitcast of a function parameter is no constant expression (a call of a user function never is).
float sl_float_bits(uint bits) { return asfloat(bits); }

#define SL_NAN sl_float_bits(0x7FC00000u)
#define SL_INF (1.0 / 0.0)

/// An element type of an emulated pointer: its size in bytes and how a value of type V is loaded and stored.
interface ISlElem
{
    associatedtype SlV;
    static uint slSize();
    static SlV slLoad(uint b, uint o);
    static void slStore(uint b, uint o, SlV v);
}

extension uint : ISlElem
{
    typealias SlV = uint;
    static uint slSize() { return 4; }
    static uint slLoad(uint b, uint o) { return sl_wg_load(b, o); }
    static void slStore(uint b, uint o, uint v) { sl_wg_store(b, o, v); }
}

extension int : ISlElem
{
    typealias SlV = int;
    static uint slSize() { return 4; }
    static int slLoad(uint b, uint o) { return int(sl_wg_load(b, o)); }
    static void slStore(uint b, uint o, int v) { sl_wg_store(b, o, uint(v)); }
}

extension float : ISlElem
{
    typealias SlV = float;
    static uint slSize() { return 4; }
    static float slLoad(uint b, uint o) { return asfloat(sl_wg_load(b, o)); }
    static void slStore(uint b, uint o, float v) { sl_wg_store(b, o, asuint(v)); }
}

extension uint2 : ISlElem
{
    typealias SlV = uint2;
    static uint slSize() { return 8; }
    static uint2 slLoad(uint b, uint o) { return uint2(sl_wg_load(b, o), sl_wg_load(b, o + 4)); }
    static void slStore(uint b, uint o, uint2 v) { sl_wg_store(b, o, v.x); sl_wg_store(b, o + 4, v.y); }
}

extension uint3 : ISlElem
{
    typealias SlV = uint3;
    static uint slSize() { return 12; }
    static uint3 slLoad(uint b, uint o) { return uint3(sl_wg_load(b, o), sl_wg_load(b, o + 4), sl_wg_load(b, o + 8)); }
    static void slStore(uint b, uint o, uint3 v) { sl_wg_store(b, o, v.x); sl_wg_store(b, o + 4, v.y); sl_wg_store(b, o + 8, v.z); }
}

extension uint4 : ISlElem
{
    typealias SlV = uint4;
    static uint slSize() { return 16; }
    static uint4 slLoad(uint b, uint o) { return uint4(sl_wg_load(b, o), sl_wg_load(b, o + 4), sl_wg_load(b, o + 8), sl_wg_load(b, o + 12)); }
    static void slStore(uint b, uint o, uint4 v)
    {
        sl_wg_store(b, o, v.x);
        sl_wg_store(b, o + 4, v.y);
        sl_wg_store(b, o + 8, v.z);
        sl_wg_store(b, o + 12, v.w);
    }
}

extension int2 : ISlElem
{
    typealias SlV = int2;
    static uint slSize() { return 8; }
    static int2 slLoad(uint b, uint o) { return int2(uint2.slLoad(b, o)); }
    static void slStore(uint b, uint o, int2 v) { uint2.slStore(b, o, uint2(v)); }
}

extension int4 : ISlElem
{
    typealias SlV = int4;
    static uint slSize() { return 16; }
    static int4 slLoad(uint b, uint o) { return int4(uint4.slLoad(b, o)); }
    static void slStore(uint b, uint o, int4 v) { uint4.slStore(b, o, uint4(v)); }
}

extension float2 : ISlElem
{
    typealias SlV = float2;
    static uint slSize() { return 8; }
    static float2 slLoad(uint b, uint o) { return asfloat(uint2.slLoad(b, o)); }
    static void slStore(uint b, uint o, float2 v) { uint2.slStore(b, o, asuint(v)); }
}

extension float3 : ISlElem
{
    typealias SlV = float3;
    static uint slSize() { return 12; }
    static float3 slLoad(uint b, uint o) { return asfloat(uint3.slLoad(b, o)); }
    static void slStore(uint b, uint o, float3 v) { uint3.slStore(b, o, asuint(v)); }
}

extension float4 : ISlElem
{
    typealias SlV = float4;
    static uint slSize() { return 16; }
    static float4 slLoad(uint b, uint o) { return asfloat(uint4.slLoad(b, o)); }
    static void slStore(uint b, uint o, float4 v) { uint4.slStore(b, o, asuint(v)); }
}

/// uint8_t: values are uint.
struct SlU8 : ISlElem
{
    typealias SlV = uint;
    static uint slSize() { return 1; }
    static uint slLoad(uint b, uint o) { return sl_wg_load_narrow(b, o, 1); }
    static void slStore(uint b, uint o, uint v) { sl_wg_store_narrow(b, o, 1, v); }
}

/// int8_t: values are sign-extended int.
struct SlI8 : ISlElem
{
    typealias SlV = int;
    static uint slSize() { return 1; }
    static int slLoad(uint b, uint o) { return int(sl_wg_load_narrow(b, o, 1) << 24) >> 24; }
    static void slStore(uint b, uint o, int v) { sl_wg_store_narrow(b, o, 1, uint(v)); }
}

/// uint16_t: values are uint.
struct SlU16 : ISlElem
{
    typealias SlV = uint;
    static uint slSize() { return 2; }
    static uint slLoad(uint b, uint o) { return sl_wg_load_narrow(b, o, 2); }
    static void slStore(uint b, uint o, uint v) { sl_wg_store_narrow(b, o, 2, v); }
}

/// int16_t: values are sign-extended int.
struct SlI16 : ISlElem
{
    typealias SlV = int;
    static uint slSize() { return 2; }
    static int slLoad(uint b, uint o) { return int(sl_wg_load_narrow(b, o, 2) << 16) >> 16; }
    static void slStore(uint b, uint o, int v) { sl_wg_store_narrow(b, o, 2, uint(v)); }
}

/// half: values are half (needs WebGPU's shader-f16); the bits are converted through f32.
struct SlF16 : ISlElem
{
    typealias SlV = half;
    static uint slSize() { return 2; }
    static half slLoad(uint b, uint o) { return half(f16tof32(sl_wg_load_narrow(b, o, 2))); }
    static void slStore(uint b, uint o, half v) { sl_wg_store_narrow(b, o, 2, f32tof16(float(v))); }
}

/// half2: values are half2, one word.
struct SlF16x2 : ISlElem
{
    typealias SlV = half2;
    static uint slSize() { return 4; }
    static half2 slLoad(uint b, uint o)
    {
        uint w = sl_wg_load(b, o);
        return half2(half(f16tof32(w & 0xffffu)), half(f16tof32(w >> 16)));
    }
    static void slStore(uint b, uint o, half2 v) { sl_wg_store(b, o, f32tof16(float(v.x)) | (f32tof16(float(v.y)) << 16)); }
}

/// half4: values are half4, two words.
struct SlF16x4 : ISlElem
{
    typealias SlV = half4;
    static uint slSize() { return 8; }
    static half4 slLoad(uint b, uint o) { return half4(SlF16x2.slLoad(b, o), SlF16x2.slLoad(b, o + 4)); }
    static void slStore(uint b, uint o, half4 v) { SlF16x2.slStore(b, o, v.xy); SlF16x2.slStore(b, o + 4, v.zw); }
}

/// int64_t (#2179): values are int (the rewrite narrows int64_t to int; WGSL has no 64-bit integers). Loads read the low word of the
/// little-endian element, so values outside the int range wrap; stores write the low word and its sign extension as the high word.
/// Generated kernels index with int64 tensors (Gather, ScatterND, elementwise ops over i64 inputs), whose values fit in 32 bits.
struct SlI64 : ISlElem
{
    typealias SlV = int;
    static uint slSize() { return 8; }
    static int slLoad(uint b, uint o) { return int(sl_wg_load(b, o)); }
    static void slStore(uint b, uint o, int v) { sl_wg_store(b, o, uint(v)); sl_wg_store(b, o + 4, v < 0 ? 0xffffffffu : 0u); }
}

/// uint64_t (#2179): values are the element's two words (low, high), so the lowering's bit-exact 8-byte copies (RawType: concat,
/// strided copies, scatter-gather) keep both halves. Kernels that compute with the value would need a uint; none uses uint64_t* so.
struct SlU64 : ISlElem
{
    typealias SlV = uint2;
    static uint slSize() { return 8; }
    static uint2 slLoad(uint b, uint o) { return uint2.slLoad(b, o); }
    static void slStore(uint b, uint o, uint2 v) { uint2.slStore(b, o, v); }
}

// Pointer types spelled with a type-valued kernel macro (`RAW* x` with RAW=uint8_t, #2141) become `SlPtr<SL_PTR_ELEM(RAW)>`: the
// macro expands first, then SL_PE_<type> names the element (a `typealias X = T;` of the library gets its own `SL_PE_X` alias).
#define SL_PTR_ELEM(t) SL_PTR_ELEM_(t)
#define SL_PTR_ELEM_(t) SL_PE_##t
#define SL_PE_float float
#define SL_PE_float2 float2
#define SL_PE_float3 float3
#define SL_PE_float4 float4
#define SL_PE_uint uint
#define SL_PE_unsigned uint
#define SL_PE_uint2 uint2
#define SL_PE_uint3 uint3
#define SL_PE_uint4 uint4
#define SL_PE_int int
#define SL_PE_int2 int2
#define SL_PE_int4 int4
#define SL_PE_uint8_t SlU8
#define SL_PE_char SlI8
#define SL_PE_int8_t SlI8
#define SL_PE_uint16_t SlU16
#define SL_PE_int16_t SlI16
#define SL_PE_int64_t SlI64
#define SL_PE_uint64_t SlU64
#define SL_PE_half SlF16
#define SL_PE_float16_t SlF16
#define SL_PE_half2 SlF16x2
#define SL_PE_half4 SlF16x4

/// An emulated pointer: storage buffer slot `b` (binding 1 + b) and byte offset `o`. Eight bytes, the size of a Vulkan device address.
/// `nullptr` (rewritten to `SlNull()`): converts implicitly to every `SlPtr<E>` as slot 0, offset 0.
struct SlNullPtr
{
    uint unused;
};

SlNullPtr SlNull()
{
    SlNullPtr n;
    n.unused = 0;
    return n;
}

struct SlPtr<SlE : ISlElem>
{
    uint b;
    uint o;

    __init(uint slot, uint offset)
    {
        b = slot;
        o = offset;
    }

    /// `(T*)address` of an integer address (see SL_WG_OFFSET_BITS).
    __init(uint address)
    {
        b = address >> SL_WG_OFFSET_BITS;
        o = address & SL_WG_OFFSET_MASK;
    }

    /// `(T*)address` of an SlAddr (#2482): the slot stays what it was.
    __init(SlAddr address)
    {
        b = address.b;
        o = address.o;
    }

    /// `nullptr`; callees never read through it.
    __implicit_conversion(150)
    __init(SlNullPtr n)
    {
        b = 0;
        o = 0;
    }

    /// A reinterpreting cast `(T*)q`.
    __generic<SlF : ISlElem>
    __init(SlPtr<SlF> q)
    {
        b = q.b;
        o = q.o;
    }

    __subscript(uint i)->SlE.SlV
    {
        get { return SlE.slLoad(b, o + i * SlE.slSize()); }
        [nonmutating] set { SlE.slStore(b, o + i * SlE.slSize(), newValue); }
    }

    __subscript(int i)->SlE.SlV
    {
        get { return SlE.slLoad(b, uint(int(o) + i * int(SlE.slSize()))); }
        [nonmutating] set { SlE.slStore(b, uint(int(o) + i * int(SlE.slSize())), newValue); }
    }
}

__generic<SlE : ISlElem>
SlPtr<SlE> operator +(SlPtr<SlE> p, uint i)
{
    return SlPtr<SlE>(p.b, p.o + i * SlE.slSize());
}

__generic<SlE : ISlElem>
SlPtr<SlE> operator +(SlPtr<SlE> p, int i)
{
    return SlPtr<SlE>(p.b, uint(int(p.o) + i * int(SlE.slSize())));
}

__generic<SlE : ISlElem>
SlPtr<SlE> operator +(uint i, SlPtr<SlE> p)
{
    return p + i;
}

__generic<SlE : ISlElem>
SlPtr<SlE> operator +(int i, SlPtr<SlE> p)
{
    return p + i;
}

__generic<SlE : ISlElem>
SlPtr<SlE> operator -(SlPtr<SlE> p, uint i)
{
    return SlPtr<SlE>(p.b, p.o - i * SlE.slSize());
}

__generic<SlE : ISlElem>
SlPtr<SlE> operator -(SlPtr<SlE> p, int i)
{
    return SlPtr<SlE>(p.b, uint(int(p.o) - i * int(SlE.slSize())));
}

/// The integer address of a pointer (`uint(ptr)`).
extension uint
{
    __generic<SlE : ISlElem>
    __init(SlPtr<SlE> p)
    {
        this = (p.b << SL_WG_OFFSET_BITS) | p.o;
    }
}

/// An integer address that keeps the slot apart from the offset (#2482): `uint64_t(ptr)` (rewritten to `sl_u64(ptr)`) and the kernels'
/// `addr_t` (common.slang). As one word (slot << SL_WG_OFFSET_BITS | offset) the slot of `(T*)(uint64_t(p) + n)` would come back as
/// `(address + n) >> SL_WG_OFFSET_BITS`, which no compiler folds (the add could carry into the slot bits): the constant slots of
/// WgslSlotSpecialization were lost and every load through the result branched over the slots. Adding or subtracting an integer moves
/// the offset only (an address stays inside its binding). Everything else (masks, compares, `%`, passing it as a `uint64_t`) sees the
/// one-word form through the implicit conversion to uint, and a uint converts back the way `(T*)address` does.
struct SlAddr
{
    uint b;
    uint o;

    __init(uint slot, uint offset)
    {
        b = slot;
        o = offset;
    }

    __implicit_conversion(150)
    __init(uint address)
    {
        b = address >> SL_WG_OFFSET_BITS;
        o = address & SL_WG_OFFSET_MASK;
    }

    __implicit_conversion(150)
    __init(int address)
    {
        b = uint(address) >> SL_WG_OFFSET_BITS;
        o = uint(address) & SL_WG_OFFSET_MASK;
    }
}

extension uint
{
    __implicit_conversion(150)
    __init(SlAddr a)
    {
        this = (a.b << SL_WG_OFFSET_BITS) | a.o;
    }
}

SlAddr operator +(SlAddr a, uint n) { return SlAddr(a.b, a.o + n); }
SlAddr operator +(SlAddr a, int n) { return SlAddr(a.b, uint(int(a.o) + n)); }
SlAddr operator +(uint n, SlAddr a) { return SlAddr(a.b, a.o + n); }
SlAddr operator +(int n, SlAddr a) { return SlAddr(a.b, uint(int(a.o) + n)); }
SlAddr operator -(SlAddr a, uint n) { return SlAddr(a.b, a.o - n); }
SlAddr operator -(SlAddr a, int n) { return SlAddr(a.b, uint(int(a.o) - n)); }
/// The distance of two addresses in one binding.
uint operator -(SlAddr a, SlAddr c) { return a.o - c.o; }

/// `uint64_t(x)`: an SlAddr of a pointer or an address, the 32-bit value of a number.
__generic<SlE : ISlElem>
SlAddr sl_u64(SlPtr<SlE> p) { return SlAddr(p.b, p.o); }
SlAddr sl_u64(SlAddr a) { return a; }
uint sl_u64(uint v) { return v; }
uint sl_u64(int v) { return uint(v); }
uint sl_u64(float v) { return uint(v); }
uint sl_u64(bool v) { return v ? 1u : 0u; }

/// The null pointer (slot 0, offset 0): kernels only pass it where the callee does not read it.
__generic<SlE : ISlElem>
SlPtr<SlE> sl_null()
{
    return SlPtr<SlE>(0, 0);
}

// Slang's pointer intrinsics over emulated pointers: the words are atomic already, so alignment and coherence change nothing.
__generic<let SlN : int, SlE : ISlElem>
SlE.SlV loadAligned(SlPtr<SlE> p)
{
    return p[0];
}

__generic<let SlN : int, SlE : ISlElem>
void storeAligned(SlPtr<SlE> p, SlE.SlV v)
{
    p[0] = v;
}

__generic<let SlN : int, let SlS : MemoryScope, SlE : ISlElem>
SlE.SlV loadCoherent(SlPtr<SlE> p)
{
    return p[0];
}

__generic<let SlN : int, let SlS : MemoryScope, SlE : ISlElem>
void storeCoherent(SlPtr<SlE> p, SlE.SlV v)
{
    p[0] = v;
}

// InterlockedOp(q[i], v) through a pointer (WgslSourceRewriter): the word's atomic, returning the original value.
uint sl_atomic_add(SlPtr<uint> q, uint i, uint v) { return sl_wg_add(q.b, q.o + i * 4u, v); }
uint sl_atomic_max(SlPtr<uint> q, uint i, uint v) { return sl_wg_max(q.b, q.o + i * 4u, v); }
uint sl_atomic_min(SlPtr<uint> q, uint i, uint v) { return sl_wg_min(q.b, q.o + i * 4u, v); }
uint sl_atomic_or(SlPtr<uint> q, uint i, uint v) { uint r = sl_wg_load(q.b, q.o + i * 4u); sl_wg_or(q.b, q.o + i * 4u, v); return r; }
uint sl_atomic_and(SlPtr<uint> q, uint i, uint v) { uint r = sl_wg_load(q.b, q.o + i * 4u); sl_wg_and(q.b, q.o + i * 4u, v); return r; }

// Subgroups (#2131). Three modes, picked by the provider per adapter (WebGpuAdapterSummary):
//  * native (SG > 1, SL_WAVE_LOGICAL unset): the adapter runs every compute shader with subgroups of SG lanes; Wave* are WGSL's
//    subgroup builtins.
//  * logical (SL_WAVE_LOGICAL=1): the hardware subgroup size varies between shaders (browsers: 4 to 128; AMD 32 / 64, Intel 8 to 32)
//    but is a power of two >= SG. The kernels see subgroups of SG lanes: each hardware subgroup holds WaveGetLaneCount() / SG
//    aligned logical ones. Lane index / count are logical; reads of a lane add the group's base; reductions, prefix sums and votes run
//    the hardware operation once per logical group with the other groups' lanes contributing the identity (or, for max / min, a value
//    of the group's first active lane), so they stay right in divergent control flow (inactive lanes are never read). When the shader
//    did get SG-lane subgroups, the hardware operation runs alone.
//  * none (SG == 1): the adapter has no subgroups. Every invocation is a subgroup of its own: reductions return their argument,
//    exclusive prefix sums zero, lane index 0. No subgroup builtin is called.
#if SG == 1

// (Kernel macros name many short identifiers, e.g. N, K, T: everything here is prefixed.)
bool sl_wave_is_first_lane() { return true; }
__generic<SlWT : __BuiltinArithmeticType> SlWT sl_wave_zero(SlWT sl_v) { return SlWT(0); }
__generic<SlWT : __BuiltinArithmeticType, let SlWN : int> vector<SlWT, SlWN> sl_wave_zero(vector<SlWT, SlWN> sl_v) { return vector<SlWT, SlWN>(SlWT(0)); }
#define WaveGetLaneIndex() 0u
#define WaveGetLaneCount() 1u
#define WaveReadLaneAt(v, l) (v)
#define WaveReadLaneFirst(v) (v)
#define WaveActiveSum(v) (v)
#define WaveActiveMax(v) (v)
#define WaveActiveMin(v) (v)
#define WaveActiveProduct(v) (v)
#define WaveActiveAllTrue(c) (c)
#define WaveActiveAnyTrue(c) (c)
#define WaveActiveCountBits(c) ((c) ? 1u : 0u)
#define WavePrefixSum(v) sl_wave_zero(v)
#define WavePrefixCountBits(c) 0u

#elif SL_WAVE_LOGICAL

// (Kernel macros name many short identifiers, e.g. N, K, T: everything here is prefixed.)
// The hardware lane of logical lane 0 of the caller's group.
uint sl_wave_base() { return WaveGetLaneIndex() & ~(uint(SG) - 1u); }
// True when the shader runs with SG-lane hardware subgroups (subgroup-uniform).
bool sl_wave_exact() { return WaveGetLaneCount() == uint(SG); }
// Logical groups per hardware subgroup.
uint sl_wave_groups() { return WaveGetLaneCount() / uint(SG); }

// The first active hardware lane of the logical group starting at hardware lane `sl_base`, or 0xffffffff.
uint sl_wave_first_active(uint4 sl_active, uint sl_base)
{
    if (SG < 32)
    {
        uint sl_bits = (sl_active[sl_base >> 5] >> (sl_base & 31u)) & ((1u << uint(SG & 31)) - 1u);
        return sl_bits != 0u ? sl_base + firstbitlow(sl_bits) : 0xffffffffu;
    }
    for (uint sl_w = sl_base >> 5; sl_w < (sl_base >> 5) + uint(SG) / 32u; sl_w++)
    {
        if (sl_active[sl_w] != 0u) return sl_w * 32u + firstbitlow(sl_active[sl_w]);
    }
    return 0xffffffffu;
}

uint sl_wave_my_first() { return sl_wave_first_active(WaveActiveBallot(true), sl_wave_base()); }

bool sl_wave_is_first_lane() { return WaveGetLaneIndex() == sl_wave_my_first(); }

__generic<SlWT : __BuiltinType> SlWT sl_wave_read(SlWT sl_v, uint sl_l) { return WaveReadLaneAt(sl_v, int(sl_wave_base() + sl_l)); }
__generic<SlWT : __BuiltinType, let SlWN : int> vector<SlWT, SlWN> sl_wave_read(vector<SlWT, SlWN> sl_v, uint sl_l) { return WaveReadLaneAt(sl_v, int(sl_wave_base() + sl_l)); }
__generic<SlWT : __BuiltinType> SlWT sl_wave_first(SlWT sl_v) { return WaveReadLaneAt(sl_v, int(sl_wave_my_first())); }
__generic<SlWT : __BuiltinType, let SlWN : int> vector<SlWT, SlWN> sl_wave_first(vector<SlWT, SlWN> sl_v) { return WaveReadLaneAt(sl_v, int(sl_wave_my_first())); }

// Per logical group k: the hardware operation over the group's lanes, the other lanes contributing sl_other (the identity).
#define SL_WAVE_GROUPS(OP) \
    if (sl_wave_exact()) return OP(sl_v); \
    uint sl_mine = WaveGetLaneIndex() / uint(SG); \
    var sl_r = sl_v; \
    for (uint sl_k = 0; sl_k < sl_wave_groups(); sl_k++) \
    { \
        var sl_x = OP(sl_mine == sl_k ? sl_v : sl_other); \
        if (sl_mine == sl_k) sl_r = sl_x; \
    } \
    return sl_r;

// Max / min: the other lanes contribute the value of group k's first active lane (no identity for every type); empty groups are skipped.
#define SL_WAVE_GROUPS_FIRST(OP) \
    if (sl_wave_exact()) return OP(sl_v); \
    uint4 sl_active = WaveActiveBallot(true); \
    uint sl_mine = WaveGetLaneIndex() / uint(SG); \
    var sl_r = sl_v; \
    for (uint sl_k = 0; sl_k < sl_wave_groups(); sl_k++) \
    { \
        uint sl_first = sl_wave_first_active(sl_active, sl_k * uint(SG)); \
        if (sl_first == 0xffffffffu) continue; \
        var sl_f = WaveReadLaneAt(sl_v, int(sl_first)); \
        var sl_x = OP(sl_mine == sl_k ? sl_v : sl_f); \
        if (sl_mine == sl_k) sl_r = sl_x; \
    } \
    return sl_r;

#define SL_WAVE_SCALAR __generic<SlWT : __BuiltinArithmeticType> SlWT
#define SL_WAVE_VECTOR __generic<SlWT : __BuiltinArithmeticType, let SlWN : int> vector<SlWT, SlWN>
#define SL_WAVE_VT vector<SlWT, SlWN>

SL_WAVE_SCALAR sl_wave_sum(SlWT sl_v) { SlWT sl_other = SlWT(0); SL_WAVE_GROUPS(WaveActiveSum) }
SL_WAVE_VECTOR sl_wave_sum(SL_WAVE_VT sl_v) { SL_WAVE_VT sl_other = SL_WAVE_VT(SlWT(0)); SL_WAVE_GROUPS(WaveActiveSum) }
SL_WAVE_SCALAR sl_wave_product(SlWT sl_v) { SlWT sl_other = SlWT(1); SL_WAVE_GROUPS(WaveActiveProduct) }
SL_WAVE_VECTOR sl_wave_product(SL_WAVE_VT sl_v) { SL_WAVE_VT sl_other = SL_WAVE_VT(SlWT(1)); SL_WAVE_GROUPS(WaveActiveProduct) }
SL_WAVE_SCALAR sl_wave_prefix_sum(SlWT sl_v) { SlWT sl_other = SlWT(0); SL_WAVE_GROUPS(WavePrefixSum) }
SL_WAVE_VECTOR sl_wave_prefix_sum(SL_WAVE_VT sl_v) { SL_WAVE_VT sl_other = SL_WAVE_VT(SlWT(0)); SL_WAVE_GROUPS(WavePrefixSum) }
SL_WAVE_SCALAR sl_wave_max(SlWT sl_v) { SL_WAVE_GROUPS_FIRST(WaveActiveMax) }
SL_WAVE_VECTOR sl_wave_max(SL_WAVE_VT sl_v) { SL_WAVE_GROUPS_FIRST(WaveActiveMax) }
SL_WAVE_SCALAR sl_wave_min(SlWT sl_v) { SL_WAVE_GROUPS_FIRST(WaveActiveMin) }
SL_WAVE_VECTOR sl_wave_min(SL_WAVE_VT sl_v) { SL_WAVE_GROUPS_FIRST(WaveActiveMin) }
uint sl_wave_count(bool sl_c) { uint sl_v = sl_c ? 1u : 0u; uint sl_other = 0u; SL_WAVE_GROUPS(WaveActiveSum) }
uint sl_wave_prefix_count(bool sl_c) { uint sl_v = sl_c ? 1u : 0u; uint sl_other = 0u; SL_WAVE_GROUPS(WavePrefixSum) }
bool sl_wave_all(bool sl_c) { return sl_wave_count(!sl_c) == 0u; }
bool sl_wave_any(bool sl_c) { return sl_wave_count(sl_c) != 0u; }

#define WaveGetLaneIndex() (WaveGetLaneIndex() & (uint(SG) - 1u))
#define WaveGetLaneCount() uint(SG)
#define WaveReadLaneAt(v, l) sl_wave_read(v, uint(l))
#define WaveReadLaneFirst(v) sl_wave_first(v)
#define WaveActiveSum(v) sl_wave_sum(v)
#define WaveActiveMax(v) sl_wave_max(v)
#define WaveActiveMin(v) sl_wave_min(v)
#define WaveActiveProduct(v) sl_wave_product(v)
#define WaveActiveAllTrue(c) sl_wave_all(c)
#define WaveActiveAnyTrue(c) sl_wave_any(c)
#define WaveActiveCountBits(c) sl_wave_count(c)
#define WavePrefixSum(v) sl_wave_prefix_sum(v)
#define WavePrefixCountBits(c) sl_wave_prefix_count(c)

#else

// WaveIsFirstLane (WgslSourceRewriter renames it): WGSL's subgroupElect is missing from wgpu's shader compiler.
bool sl_wave_is_first_lane()
{
    return WaveGetLaneIndex() == WaveReadLaneFirst(WaveGetLaneIndex());
}

#endif
