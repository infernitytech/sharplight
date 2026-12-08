#pragma once
// E4M3 activation quantization: the fp8 GEMM's activation rows (quantize_fp8 in gemm_fp8.slang, row norms writing them
// directly). Included by common.slang.

// E4M3 code of |v| <= 448, rounded to nearest even (subnormals below 2^-6 included).
uint e4m3_code(float v)
{
    uint sign = v < 0 ? 0x80u : 0u;
    float a = abs(v);
    uint code;
    if (a < 0.015625)
    {
        // Subnormals and zero: multiples of 2^-9 (a rounding up to 8 * 2^-9 is the smallest normal, code 8).
        code = uint(round(a * 512.0));
    }
    else
    {
        uint bits = asuint(a);
        bits += 0x7FFFFu + ((bits >> 20) & 1u);
        code = min((bits >> 20) - (120u << 3), 0x7Eu);
    }
    return sign | code;
}

// Scale d = amax / 448 of the 128-value group whose 4 values v this lane holds (a 32-lane subgroup covers the group; every
// lane of it must call this). E4M3_UE8M0: d rounded up to a power of two, 2^ceil(log2(amax / 448)) (exponent clamped to 2^-126 ..
// 2^127; an all-zero group gets 1), the UE8M0 scales of the block-scaled FP8 GEMM (gemm_fp8_tma.cu, F8N_BLOCK_SCALED).
// CUDA (32-lane warps): the maximum through wave_max_f, whose unrolled xor shuffles replace Slang's WaveActiveMax loop over the active
// mask (#2436: Gemma 4 E4B FP8 64-row decode step on the RTX 4090 -0.06-0.08 ms, the row norms' E4M3 copies and quantize_fp8); a
// maximum, so the same value in any order.
float e4m3_group_scale(float4 v)
{
    float m = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
#if SL_TARGET_CUDA && !SL_WAVE64
    float amax = wave_max_f(m);
#else
    float amax = WaveActiveMax(m);
#endif
#ifdef E4M3_UE8M0
    if (!(amax > 0))
    {
        return 1.0;
    }
    uint bits = asuint(amax / 448.0);
    uint e = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0 ? 1u : 0u);
    return asfloat(clamp(e, 1u, 254u) << 23);
#else
    return amax / 448.0;
#endif
}

// The 4 codes of v / d, packed little-endian.
uint e4m3_pack4(float4 v, float d)
{
    float id = d > 0 ? 1.0 / d : 0.0;
    return e4m3_code(v.x * id) | (e4m3_code(v.y * id) << 8) | (e4m3_code(v.z * id) << 16) | (e4m3_code(v.w * id) << 24);
}

// FP4 activation rows (ActivationCode.Fp4, quantize_fp4.cu's arithmetic without its family-specific conversions), written by row norms
// directly (RowNormKernelSource.Fp4Output, #1126).

// The value of an E4M3 code (sign bit clear).
float fp4_e4m3_value(uint code)
{
    uint e = (code >> 3) & 15u, m = code & 7u;
    return e == 0 ? float(m) * (1.0 / 512.0) : asfloat(((e + 120u) << 23) | (m << 20));
}

// E2M1 code of v (round to nearest even, saturating at 6), as cvt.rn.satfinite.e2m1x2.f32 rounds: magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
uint fp4_e2m1(float v)
{
    float a = abs(v);
    uint c = a <= 0.25 ? 0u : a < 0.75 ? 1u : a <= 1.25 ? 2u : a < 1.75 ? 3u : a <= 2.5 ? 4u : a < 3.5 ? 5u : a <= 5.0 ? 6u : 7u;
    return c | ((asuint(v) >> 28) & 8u);
}

// The value of an E2M1 code.
float fp4_e2m1_value(uint c)
{
    float m = float((0xC8643210u >> ((c & 7u) * 4)) & 15u) * 0.5;
    return (c & 8u) != 0 ? -m : m;
}

// The 16-value group v (absolute maximum amax) as quantize_fp4 codes it for a row of global scale gx (toScale = 448 / row maximum): of
// the two E4M3 scales putting amax at 6 and at 4, the one with the smaller squared error; lo / hi the 8 code bytes (value i in the low
// nibble of byte i, value i + 8 in its high nibble), code the scale's E4M3 code.
void fp4_group(float v[16], float amax, float toScale, float gx, out uint lo, out uint hi, out uint code)
{
    float best = 3.4e38;
    lo = 0;
    hi = 0;
    code = 0;
    [ForceUnroll] for (int c = 0; c < 2; c++)
    {
        uint cand = e4m3_code(amax * toScale * (c == 0 ? 1.0 : 1.5));
        float scale = fp4_e4m3_value(cand) * gx;
        float inv = scale > 0 ? 1.0 / scale : 0.0;
        uint l = 0, h = 0;
        float err = 0;
        [ForceUnroll] for (int i = 0; i < 4; i++)
        {
            uint c0 = fp4_e2m1(v[i] * inv), c8 = fp4_e2m1(v[i + 8] * inv), c4 = fp4_e2m1(v[i + 4] * inv), c12 = fp4_e2m1(v[i + 12] * inv);
            l |= (c0 | (c8 << 4)) << (8 * i);
            h |= (c4 | (c12 << 4)) << (8 * i);
            float d0 = v[i] - fp4_e2m1_value(c0) * scale, d1 = v[i + 8] - fp4_e2m1_value(c8) * scale;
            float d2 = v[i + 4] - fp4_e2m1_value(c4) * scale, d3 = v[i + 12] - fp4_e2m1_value(c12) * scale;
            err += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        if (err < best)
        {
            best = err;
            code = cand;
            lo = l;
            hi = h;
        }
    }
}

// A 16-value group as quantize_fp4 codes it for a row of global scale gx (toScale = 448 / row maximum), on the four lanes of a quad
// (lanes 4a .. 4a + 3 of a subgroup; #1209): lane j holds values 2j, 2j + 1, 2j + 8, 2j + 9 of the group (v[0..3]). Of the two E4M3
// scales putting the group's maximum at 6 and at 4, the one with the smaller squared error (ties: at 6); bits the lane's code bytes 2j
// (low byte: value 2j in its low nibble, 2j + 8 in its high one) and 2j + 1, code the scale's E4M3 code (the same on the quad's lanes).
void fp4_quad(float v[4], float toScale, float gx, uint lane, out uint bits, out uint code)
{
    float amax = max(max(abs(v[0]), abs(v[1])), max(abs(v[2]), abs(v[3])));
    amax = max(amax, WaveReadLaneAt(amax, lane ^ 1u));
    amax = max(amax, WaveReadLaneAt(amax, lane ^ 2u));
    uint c6 = e4m3_code(amax * toScale), c4 = e4m3_code(amax * toScale * 1.5);
    float s6 = fp4_e4m3_value(c6) * gx, s4 = fp4_e4m3_value(c4) * gx;
    float i6 = s6 > 0 ? 1.0 / s6 : 0.0, i4 = s4 > 0 ? 1.0 / s4 : 0.0;
    uint b6 = 0, b4 = 0;
    float diff = 0;
    [ForceUnroll] for (int e = 0; e < 4; e++)
    {
        // Value e's nibble: 0 (byte 0 low), 8 (byte 1 low), 4 (byte 0 high), 12 (byte 1 high).
        uint shift = (e & 1) * 8 + (e >> 1) * 4;
        uint q6 = fp4_e2m1(v[e] * i6), q4 = fp4_e2m1(v[e] * i4);
        b6 |= q6 << shift;
        b4 |= q4 << shift;
        float d6 = v[e] - fp4_e2m1_value(q6) * s6, d4 = v[e] - fp4_e2m1_value(q4) * s4;
        diff += d6 * d6 - d4 * d4;
    }
    diff += WaveReadLaneAt(diff, lane ^ 1u);
    diff += WaveReadLaneAt(diff, lane ^ 2u);
    bool four = diff > 0;
    bits = four ? b4 : b6;
    code = four ? c4 : c6;
}
