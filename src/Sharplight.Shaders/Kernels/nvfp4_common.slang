#pragma once
// NVFP4 fake quantization (RoundNvfp4): the rounding math of one group of 16 values, bit for bit what transformers'
// nvfp4_fake_quantize computes. No entry points; included by nvfp4.slang (and kernels that fuse the rounding).
//   nvfp4_scale(amax)     e4m3(clamp(amax / 6, 2^-9, 448)) as f32, round to nearest even (subnormals included)
//   nvfp4_value(x, scale) sign(x) * e2m1(|x| / scale) * scale; e2m1 rounds to {0, .5, 1, 1.5, 2, 3, 4, 6} with ties to even
// Divisions are corrected to the correctly rounded f32 quotient with fma residuals (Vulkan's a / b is only 2.5 ULP accurate on
// some drivers): the candidates q - 1, q, q + 1 ULP are compared by their exact residual |a - q * b|, three times over.

// The correctly rounded a / b for a, b > 0 and a normal quotient q0 close to a / b (within 3 ULP).
float nvfp4_fix_quotient(float a, float b, float q0)
{
    float q = q0;
    [unroll]
    for (int i = 0; i < 3; i++)
    {
        float up = asfloat(asuint(q) + 1u);
        float dn = asfloat(asuint(q) - 1u);
        float r = abs(fma(-q, b, a));
        float ru = abs(fma(-up, b, a));
        float rd = abs(fma(-dn, b, a));
        if (ru < r)
        {
            q = up;
        }
        else if (rd < r)
        {
            q = dn;
        }
    }
    return q;
}

float nvfp4_scale(float amax)
{
    float q = amax / 6.0;
    if (!(q > 0.0009765625))
    {
        return 0.001953125;   // below 2^-10 (amax = 0 included): clamped to 2^-9
    }
    q = nvfp4_fix_quotient(amax, 6.0, q);
    if (!(q > 0.001953125))
    {
        return 0.001953125;
    }
    if (q >= 448.0)
    {
        return 448.0;
    }
    if (q < 0.015625)
    {
        // Subnormal range: multiples of 2^-9 (a value rounding up to 8 steps is the smallest normal, 2^-6).
        float v = q * 512.0;
        uint i = uint(v);
        float frac = v - float(i);
        if (frac > 0.5 || (frac == 0.5 && (i & 1u) != 0u))
        {
            i++;
        }
        return float(i) * 0.001953125;
    }
    uint bits = asuint(q);
    bits += 0x7FFFFu + ((bits >> 20) & 1u);
    return min(asfloat(bits & ~0xFFFFFu), 448.0);
}

float nvfp4_value(float x, float scale)
{
    float a = abs(x);
    float v = a / scale;
    // Only the quotients near the rounding boundaries (0.25 .. 5) need the exact quotient.
    if (v > 0.2 && v < 8.0)
    {
        v = nvfp4_fix_quotient(a, scale, v);
    }
    float e = v <= 0.25 ? 0.0
        : v < 0.75 ? 0.5
        : v <= 1.25 ? 1.0
        : v < 1.75 ? 1.5
        : v <= 2.5 ? 2.0
        : v < 3.5 ? 3.0
        : v <= 5.0 ? 4.0
        : 6.0;
    return asfloat((asuint(x) & 0x80000000u) | asuint(e * scale));
}
