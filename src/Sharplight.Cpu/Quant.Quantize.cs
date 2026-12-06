using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Quantization of f32 rows into the block formats used for quantized KV caches (the GGUF formats with llama.cpp's reference
// quantizers, and block-scaled FP8).
internal static unsafe partial class Quant
{
    /// <summary>Whether <see cref="Quantize"/> supports the format.</summary>
    public static bool CanQuantize(WeightFormat f) => f is WeightFormat.Q8_0 or WeightFormat.Q4_0 or WeightFormat.Q4_1 or WeightFormat.Q5_0 or
        WeightFormat.Q5_1 or WeightFormat.Q2_K or WeightFormat.Q3_K or WeightFormat.Q4_K or WeightFormat.Q5_K or WeightFormat.Q6_K or
        WeightFormat.IQ4_NL or WeightFormat.IQ4_XS or WeightFormat.F8E4M3_B32 or WeightFormat.F8E4M3;

    /// <summary>
    /// Quantizes <paramref name="count"/> values (a multiple of the format's block size) into blocks at <paramref name="dst"/>. The
    /// GGUF formats are bit-exact ports of ggml: without <paramref name="importance"/> the bytes of quantize_row_*_ref (q8_0, q4_0,
    /// q4_1, q5_0, q5_1, q2_k, q3_k, q4_k, q5_k, q6_k, iq4_nl; iq4_xs's reference is quantize_iq4_xs without weights). Note that ggml's
    /// quantize_iq4_nl without weights (llama-quantize) searches 16 scales where quantize_row_iq4_nl_ref (the KV-cache path) takes
    /// one guess, so their bytes differ. f8e4m3_b32 scales by amax / 448 (an f32 scale) and stores E4M3 codes rounded to nearest even;
    /// f8e4m3 stores each value's code (no scale, saturated at ±448; the per-tensor FP8 KV cache, #1956).
    /// </summary>
    /// <param name="f">The target format (<see cref="CanQuantize"/>).</param>
    /// <param name="src">The f32 values.</param>
    /// <param name="count">The number of values; exactly one row (ggml's n_per_row) when <paramref name="importance"/> is set.</param>
    /// <param name="dst">The output blocks, <paramref name="count"/> / block size × block bytes.</param>
    /// <param name="importance">
    /// Optional importance-matrix weights, one positive float per value of the row: the output is then ggml's
    /// quantize_&lt;type&gt;(src, dst, 1, count, importance) (quantize_row_*_impl; several of them weigh values by the whole row's mean
    /// square). Ignored for the formats where <see cref="UsesImportance"/> is false.
    /// </param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Quantize(WeightFormat f, float* src, long count, byte* dst, float* importance = null)
    {
        if (!CanQuantize(f))
        {
            throw new NotSupportedException($"Quantizing to {f}");
        }

        if (importance != null && UsesImportance(f))
        {
            QuantizeRowWithImportance(f, src, count, dst, importance);
            return;
        }

        byte* iq4Codes = stackalloc byte[32];
        new Span<byte>(iq4Codes, 32).Clear();
        int bs = BlockSize(f);
        int bb = BlockBytes(f);
        long blocks = count / bs;
        for (long b = 0; b < blocks; b++, src += bs, dst += bb)
        {
            switch (f)
            {
                case WeightFormat.Q8_0:
                    QuantizeQ8_0(src, dst);
                    break;
                case WeightFormat.Q4_0:
                    QuantizeQ4_0(src, dst);
                    break;
                case WeightFormat.Q4_1:
                    QuantizeQ4_1(src, dst);
                    break;
                case WeightFormat.Q5_0:
                    QuantizeQ5_0(src, dst);
                    break;
                case WeightFormat.Q5_1:
                    QuantizeQ5_1(src, dst);
                    break;
                case WeightFormat.Q2_K:
                    QuantizeQ2_K(src, dst);
                    break;
                case WeightFormat.Q3_K:
                    QuantizeQ3_K(src, dst);
                    break;
                case WeightFormat.Q4_K:
                    QuantizeQ4_K(src, dst);
                    break;
                case WeightFormat.Q5_K:
                    QuantizeQ5_K(src, dst);
                    break;
                case WeightFormat.Q6_K:
                    QuantizeQ6_K(src, dst, null);
                    break;
                case WeightFormat.IQ4_NL:
                    QuantizeIq4Nl(src, dst, null, -1, iq4Codes);
                    break;
                case WeightFormat.IQ4_XS:
                    QuantizeIq4Xs(src, dst, null);
                    break;
                case WeightFormat.F8E4M3:
                    *dst = FloatToE4m3(*src);
                    break;
                default:
                    QuantizeF8E4M3_B32(src, dst);
                    break;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ8_0(float* x, byte* dst)
    {
        float amax = 0f;
        for (int i = 0; i < 32; i++)
        {
            amax = MathF.Max(amax, MathF.Abs(x[i]));
        }

        float d = amax / 127f;
        float inv = d != 0f ? 1f / d : 0f;
        *(ushort*)dst = Simd.FloatToHalf(d);
        sbyte* q = (sbyte*)(dst + 2);
        for (int i = 0; i < 32; i++)
        {
            q[i] = (sbyte)MathF.Round(x[i] * inv, MidpointRounding.AwayFromZero);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ4_0(float* x, byte* dst)
    {
        float amax = 0f;
        float max = 0f;
        for (int i = 0; i < 32; i++)
        {
            if (MathF.Abs(x[i]) > amax)
            {
                amax = MathF.Abs(x[i]);
                max = x[i];
            }
        }

        float d = max / -8f;
        float inv = d != 0f ? 1f / d : 0f;
        *(ushort*)dst = Simd.FloatToHalf(d);
        byte* q = dst + 2;
        for (int i = 0; i < 16; i++)
        {
            int lo = Math.Min(15, (int)(x[i] * inv + 8.5f));
            int hi = Math.Min(15, (int)(x[i + 16] * inv + 8.5f));
            q[i] = (byte)(lo | (hi << 4));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeF8E4M3_B32(float* x, byte* dst)
    {
        float amax = 0f;
        for (int i = 0; i < 32; i++)
        {
            amax = MathF.Max(amax, MathF.Abs(x[i]));
        }

        float d = amax / 448f;
        float inv = d != 0f ? 1f / d : 0f;
        *(float*)dst = d;
        for (int i = 0; i < 32; i++)
        {
            dst[4 + i] = FloatToE4m3(x[i] * inv);
        }
    }

    /// <summary>
    /// The E4M3FN code of <paramref name="v"/>, rounded to nearest even and saturated at ±448 (subnormals below 2^-6 as multiples of
    /// 2^-9); the encoder of the KV-cache write kernels (e4m3.slang).
    /// </summary>
    internal static byte FloatToE4m3(float v)
    {
        uint sign = v < 0f ? 0x80u : 0u;
        float a = MathF.Abs(v);
        uint code;
        if (a < 0.015625f)
        {
            code = (uint)MathF.Round(a * 512f, MidpointRounding.AwayFromZero);
        }
        else
        {
            uint bits = BitConverter.SingleToUInt32Bits(a);
            bits += 0x7FFFFu + ((bits >> 20) & 1u);
            code = Math.Min((bits >> 20) - (120u << 3), 0x7Eu);
        }

        return (byte)(sign | code);
    }
}
