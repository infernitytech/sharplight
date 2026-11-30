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
