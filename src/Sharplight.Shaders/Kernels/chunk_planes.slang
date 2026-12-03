// The f16 operand planes of the chunked delta rule (chunked.slang), shared with the producers that write them
// (conv1d_tokens' QK_PLANES form in recurrent.slang, #1117).
#pragma once

// lo is stored scaled by LO_SCALE: unscaled it would mostly be an f16 subnormal (|x| < 0.1 already gives |lo| < 2^-14),
// which devices may flush to zero.
#define LO_SCALE 2048.0

// The f16 parts of x for `parts` (1 or 2) planes: hi = f16(x), lo = f16((x - hi) * LO_SCALE) (0 for one part).
// hi is x rounded to f16 precision with integer operations: drivers may fold an f32 -> f16 -> f32 round trip into x,
// which would leave lo = 0. Below the f16 normal range everything goes into the scaled lo part.
void split_planes(float x, uint parts, out half hi, out half lo)
{
    if (parts == 1)
    {
        hi = half(x);
        lo = half(0.0);
        return;
    }

    uint u = asuint(x);
    float h = asfloat((u + 0xFFFu + ((u >> 13) & 1u)) & 0xFFFFE000u);
    h = abs(h) < 6.103515625e-5 ? 0.0 : h;
    hi = half(h);
    lo = half((x - h) * LO_SCALE);
}
