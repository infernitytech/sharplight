#pragma once
// Fused elementwise epilogue of the convolution kernels (conv.slang, conv_cm.slang).
// EPI = 1: the including generated source defines `float conv_epi(float v, float r)` (the fused group applied to the
//          conv result v, with r the residual element); the final store applies it.
// EPI_RES = 1: the params carry `float* res`, a dense tensor of y's shape read at the output index.
// Y_GAP: extra elements between the batch items of y (default 0: y dense [N, O, HO, WO]; larger when y is a channel slice of a
//        concatenation, GraphLowerer.ConcatSlices.cs). Only the stores of y add it: the residual (EPI_RES) and split-K
//        workspaces stay dense, and SPLITK > 1 kernels are never given one (their reduce is).
#ifndef Y_GAP
#define Y_GAP 0
#endif
#ifndef EPI
#define EPI 0
#endif
#ifndef EPI_RES
#define EPI_RES 0
#endif
#if EPI && EPI_RES
#define CONV_EPI(v, idx) v = conv_epi(v, p.res[idx])
#elif EPI
#define CONV_EPI(v, idx) v = conv_epi(v, 0.0)
#else
#define CONV_EPI(v, idx)
#endif
