#pragma once
// Fused elementwise epilogue of the convolution kernels (conv.slang, conv_cm.slang, conv_cl.slang).
// EPI = 1: the including generated source defines `float conv_epi(float m0, float r0, float a0, float a1)` (the fused group applied
//          to the conv result m0, with r0 the residual element and a0 / a1 the extra operands' elements); the final store applies it.
// EPI_RES = 1: the params carry `float* res`, a dense tensor of y's shape read at the output index.
// EPI_ARGS (0-2): the params carry `float* e0` (, `float* e1`) after res, each read per EPI_K0 / EPI_K1: 0 one scalar e[0],
//          1 one value per output channel e[o] (operands [O, 1, 1] / [1, O, 1, 1]).
// Y_GAP: extra elements between the batch items of y (default 0: y dense [N, O, HO, WO]; larger when y is a channel slice of a
//        concatenation, GraphLowerer.ConcatSlices.cs). Only the stores of y add it: the residual (EPI_RES) and split-K
//        workspaces stay dense, and SPLITK > 1 kernels are never given one (their reduce is).
// YS = 1 (#542): the store also writes y's scaled channels-last f16 form, exactly as conv_cl_stage's SCALED form would stage it from
//        the f32 values (params `uint4* ys` and `uint8_t* ye` after e1: items of 8 output channels scaled by 2^(s - 127) in
//        [N][HO][WO][O] and the exponent bytes s in item planes [N][O / 8][HO][WO]), so scaled conv_cl readers of y skip their stage.
//        Needs O and the channels per group multiples of 8; on conv_cl only with SPLITK == 1 (else conv_splitk_reduce writes it).
// YS_ONLY = 1 (with YS): y itself is not stored (only scaled conv_cl convolutions read it).
// YS_PS / YS_EN (#567): the items per pixel of ys and the exponent bytes per batch item of ye (defaults O / 8 and O / 8 * HO * WO).
//        Larger when y's scaled form is a channel range of a concatenation's scaled form (read by scaled conv_cl convolutions): ys
//        and ye then point at the range's first item and item plane.
// YS_PLAIN = 1 (with YS, #575): the plain channels-last 16-bit form instead (reduced precision's plain conv_cl readers): items of 8
//        output channels as f16 (YS_BF16 = 1: bf16), rounded as conv_cl_stage's pack16, without exponent bytes (no `ye` param; YS_EN unused).
// Call sites: CONV_EPI_AT(v, r, o) is conv_epi of value v, residual element r and output channel o (in scope: the params p).
#ifndef Y_GAP
#define Y_GAP 0
#endif
#ifndef EPI
#define EPI 0
#endif
#ifndef EPI_RES
#define EPI_RES 0
#endif
#ifndef EPI_ARGS
#define EPI_ARGS 0
#endif
#ifndef EPI_K0
#define EPI_K0 0
#endif
#ifndef EPI_K1
#define EPI_K1 0
#endif
#if EPI_ARGS > 0
#define CONV_EPI_A0(o) (EPI_K0 == 0 ? p.e0[0] : p.e0[o])
#else
#define CONV_EPI_A0(o) 0.0
#endif
#if EPI_ARGS > 1
#define CONV_EPI_A1(o) (EPI_K1 == 0 ? p.e1[0] : p.e1[o])
#else
#define CONV_EPI_A1(o) 0.0
#endif
#define CONV_EPI_AT(v, r, o) conv_epi(v, r, CONV_EPI_A0(o), CONV_EPI_A1(o))
#if EPI && EPI_RES
#define CONV_EPI(v, idx, o) v = CONV_EPI_AT(v, p.res[idx], o)
#elif EPI
#define CONV_EPI(v, idx, o) v = CONV_EPI_AT(v, 0.0, o)
#else
#define CONV_EPI(v, idx, o)
#endif

#ifndef YS
#define YS 0
#endif
#ifndef YS_ONLY
#define YS_ONLY 0
#endif
#ifndef YS_PLAIN
#define YS_PLAIN 0
#endif
#ifndef YS_BF16
#define YS_BF16 0
#endif
// YS_FIELD_E: the `ye` params field; YS_ARG_E / YS_PARAM_E: ys_pack's exponent argument / parameter; YS_STORE_E(index, e): one exponent byte.
#if YS && !YS_PLAIN
#define YS_FIELD_E uint8_t* ye;
#define YS_ARG_E , p.ye
#define YS_PARAM_E , uint8_t* ye
#define YS_STORE_E(index, e) p.ye[index] = uint8_t(e)
#else
#define YS_FIELD_E
#define YS_ARG_E
#define YS_PARAM_E
#define YS_STORE_E(index, e)
#endif
#if YS && YS_PLAIN
// The plain form of one item (conv_cl_stage's pack16 rounding, bit for bit); returns 0 (no exponent).
uint conv_scaled_item(float v[8], out uint4 packed)
{
    uint h[8];
    [ForceUnroll]
    for (uint j = 0; j < 8; j++)
    {
#if YS_BF16
        uint u = asuint(v[j]);
        h[j] = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
#else
        h[j] = f32tof16(v[j]);
#endif
    }
    packed = uint4(h[0] | (h[1] << 16), h[2] | (h[3] << 16), h[4] | (h[5] << 16), h[6] | (h[7] << 16));
    return 0;
}
#elif YS
// Scales the 8 channels of one item by split_scale of their largest magnitude and packs them as f16 (conv_cl_stage's SCALED
// arithmetic, bit for bit); returns the exponent byte.
uint conv_scaled_item(float v[8], out uint4 packed)
{
    float m = 0;
    [ForceUnroll]
    for (uint j = 0; j < 8; j++)
    {
        m = max(m, abs(v[j]));
    }
    float s = split_scale(m);
    uint h[8];
    [ForceUnroll]
    for (uint j = 0; j < 8; j++)
    {
        h[j] = f32tof16(v[j] * s);
    }
    packed = uint4(h[0] | (h[1] << 16), h[2] | (h[3] << 16), h[4] | (h[5] << 16), h[6] | (h[7] << 16));
    return (asuint(s) >> 23) & 0xFFu;
}
#endif
