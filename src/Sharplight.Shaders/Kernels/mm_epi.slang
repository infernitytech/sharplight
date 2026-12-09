// Store epilogue of the weight matmuls (matmul.slang, mmvq.slang, mmq.slang), included after the kernel's Params. With MM_EPI the including
// generated source defines `float mm_epi(float m0, float a0, float a1, float a2)`, an elementwise group applied to each result m0
// in the store, which reads up to three extra tensors (Params e0 .. e2, MM_EPI_ARGS of them, access kinds MM_EPI_K0 .. MM_EPI_K2);
// y is the group's output, dense with Y_STRIDE = N. MM_EPI_SCALARS_READ (gemm_mmq, #1704): further arguments of mm_epi after a2
// (", p.c0, p.c1"), the group's one-element constants as kernel parameters. MM_STORE(v, t, n) is the value stored for product v of output (t, n).
// MM_EPI_ARGS 4-6 (gemm_mmq and its splitk_reduce, #1746; Params e3 .. e5): mm_epi takes a0 .. a5.
// MM_EPI_YSPLIT 2 / 3 (gemm_mmq and its splitk_reduce, #1746): the product's columns are 2 or 3 members starting at 0, MM_EPI_YSPLIT_O1 and
// MM_EPI_YSPLIT_O2, each stored dense (rows of its own width) into its own output (Params y, y1, y2) through its own group; the generated
// source defines MM_EPI_SPLIT_FUNCTION, the body of `float mm_epis(uint member, float m0, Params p, uint64_t t, uint n)` (n: the member's
// column), expanded here after Params, which reads Params e0 .. (MM_EPI_ARGS of them) itself (no kinds).
// MM_EPI_YSPLIT_H (#1940): bit m set = member m's values are also stored as f16 (f32tof16, as attention's own conversion of f32 K / V
// tiles) into Params yh<m> (dense rows of the member's width in halves): the K / V members that encoder attention reads as an f16 cache.
// MM_EPI_YSPLIT_HO: those of them whose f32 rows are not stored (every reader takes the copy).
#ifndef MM_EPI
#define MM_EPI 0
#endif
#ifndef MM_EPI_SCALARS_READ
#define MM_EPI_SCALARS_READ
#endif
#ifndef MM_EPI_YSPLIT
#define MM_EPI_YSPLIT 0
#endif
#ifndef MM_EPI_YSPLIT_H
#define MM_EPI_YSPLIT_H 0
#endif
#ifndef MM_EPI_YSPLIT_HO
#define MM_EPI_YSPLIT_HO 0
#endif
#if MM_EPI && MM_EPI_YSPLIT
#if MM_EPI_YSPLIT < 3
#undef MM_EPI_YSPLIT_O2
#define MM_EPI_YSPLIT_O2 N
#endif
MM_EPI_SPLIT_FUNCTION

// The member holding product column n, its first column and its width.
uint mm_member(uint n) { return n >= MM_EPI_YSPLIT_O2 ? 2 : n >= MM_EPI_YSPLIT_O1 ? 1 : 0; }
uint mm_member_start(uint m) { return m == 0 ? 0 : m == 1 ? MM_EPI_YSPLIT_O1 : MM_EPI_YSPLIT_O2; }
uint mm_member_width(uint m) { return (m == 0 ? MM_EPI_YSPLIT_O1 : m == 1 ? MM_EPI_YSPLIT_O2 : N) - mm_member_start(m); }

// Member m's f32 output.
float* mm_member_y(Params p, uint m)
{
#if MM_EPI_YSPLIT > 2
    return m == 0 ? p.y : m == 2 ? p.y2 : p.y1;
#else
    return m == 0 ? p.y : p.y1;
#endif
}

// Member m's f16 copy (MM_EPI_YSPLIT_H bit m set).
uint8_t* mm_member_half(Params p, uint m)
{
#if MM_EPI_YSPLIT_H & 1
    if (m == 0) return p.yh0;
#endif
#if MM_EPI_YSPLIT_H & 2
    if (m == 1) return p.yh1;
#endif
#if MM_EPI_YSPLIT_H & 4
    if (m == 2) return p.yh2;
#endif
    return (uint8_t*)p.y;
}

// Stores value r at element `at` of member m: its f32 output and / or its f16 copy.
void mm_member_put(Params p, uint m, uint64_t at, float r)
{
    if (((MM_EPI_YSPLIT_HO >> m) & 1) == 0)
    {
        mm_member_y(p, m)[at] = r;
    }
    if (((MM_EPI_YSPLIT_H >> m) & 1) != 0)
    {
        *(uint16_t*)(mm_member_half(p, m) + at * 2) = uint16_t(f32tof16(r));
    }
}

// Stores values a, b at elements `at` (even), `at` + 1 of member m as one 8-byte f32 / 4-byte f16 store.
void mm_member_put2(Params p, uint m, uint64_t at, float a, float b)
{
    if (((MM_EPI_YSPLIT_HO >> m) & 1) == 0)
    {
        *(float2*)(mm_member_y(p, m) + at) = float2(a, b);
    }
    if (((MM_EPI_YSPLIT_H >> m) & 1) != 0)
    {
        *(uint*)(mm_member_half(p, m) + at * 2) = f32tof16(a) | (f32tof16(b) << 16);
    }
}

// Stores product v of output (t, n) (n a product column) through its member's group into the member's output.
void mm_store_split(Params p, uint64_t t, uint n, float v)
{
    uint m = mm_member(n);
    uint c = n - mm_member_start(m);
    float r = mm_epis(m, v, p, t, c);
    mm_member_put(p, m, t * mm_member_width(m) + c, r);
}
// Kernels with the split form store through mm_store_split (gemm_mmq, splitk_reduce); MM_STORE keeps the others of the file compiling.
#define MM_STORE(v, t, n) (v)
#elif MM_EPI
// RES16_IN (gemm_sg's unsplit MM_EPI store on tensor operations, #2427: the bf16 residual stream of #1483 on Metal): epilogue tensor e0
// (the residual rows, kind 2) holds bf16 values, element (t, n) at 16-bit word t N + n of its bytes.
#ifndef RES16_IN
#define RES16_IN 0
#endif
// Element of epilogue tensor e for output (t, n): kind 0 one scalar, 1 a row vector over the output columns, 2 a dense
// tensor of the output's shape.
float mm_epi_arg(float* e, uint kind, uint64_t t, uint n)
{
    return kind == 0 ? e[0] : kind == 1 ? e[n] : e[t * N + n];
}

// The product v of output (t, n) through the generated epilogue mm_epi (the fused elementwise group).
float mm_store_value(float v, Params p, uint64_t t, uint n)
{
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
#if MM_EPI_ARGS > 0 && RES16_IN
    a0 = bf2f(((uint16_t*)p.e0)[t * N + n]);
#elif MM_EPI_ARGS > 0
    a0 = mm_epi_arg(p.e0, MM_EPI_K0, t, n);
#endif
#if MM_EPI_ARGS > 1
    a1 = mm_epi_arg(p.e1, MM_EPI_K1, t, n);
#endif
#if MM_EPI_ARGS > 2
    a2 = mm_epi_arg(p.e2, MM_EPI_K2, t, n);
#endif
#if MM_EPI_ARGS > 3
    a3 = mm_epi_arg(p.e3, MM_EPI_K3, t, n);
#endif
#if MM_EPI_ARGS > 4
    a4 = mm_epi_arg(p.e4, MM_EPI_K4, t, n);
#endif
#if MM_EPI_ARGS > 5
    a5 = mm_epi_arg(p.e5, MM_EPI_K5, t, n);
#endif
#if MM_EPI_ARGS > 3
    return mm_epi(v, a0, a1, a2, a3, a4, a5 MM_EPI_SCALARS_READ);
#else
    return mm_epi(v, a0, a1, a2 MM_EPI_SCALARS_READ);
#endif
}
#define MM_STORE(v, t, n) mm_store_value(v, p, t, n)
#else
#define MM_STORE(v, t, n) (v)
#endif
