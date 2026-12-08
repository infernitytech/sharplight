using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

/// <summary>Dequantization of ggml block formats (exact ggml layouts).</summary>
internal static unsafe partial class Quant
{
    public static WeightFormat? FormatOf(DataType t)
    {
        if (Fp8FormatOf(t) is { } fp8)
        {
            return fp8;
        }

        if (GroupedFormatOf(t) is { } grouped)
        {
            return grouped;
        }

        if (t == DataType.F32)
        {
            return WeightFormat.F32;
        }

        if (t == DataType.F16)
        {
            return WeightFormat.F16;
        }

        if (t == DataType.BF16)
        {
            return WeightFormat.BF16;
        }

        if (t == DataType.Q4_0)
        {
            return WeightFormat.Q4_0;
        }

        if (t == DataType.Q4_1)
        {
            return WeightFormat.Q4_1;
        }

        if (t == DataType.Q5_0)
        {
            return WeightFormat.Q5_0;
        }

        if (t == DataType.Q5_1)
        {
            return WeightFormat.Q5_1;
        }

        if (t == DataType.Q8_0)
        {
            return WeightFormat.Q8_0;
        }

        if (t == DataType.Q4_K)
        {
            return WeightFormat.Q4_K;
        }

        if (t == DataType.Q5_K)
        {
            return WeightFormat.Q5_K;
        }

        if (t == DataType.Q6_K)
        {
            return WeightFormat.Q6_K;
        }

        if (t == DataType.IQ4_NL)
        {
            return WeightFormat.IQ4_NL;
        }

        if (t == DataType.IQ4_XS)
        {
            return WeightFormat.IQ4_XS;
        }

        if (t == DataType.Q2_K)
        {
            return WeightFormat.Q2_K;
        }

        if (t == DataType.Q3_K)
        {
            return WeightFormat.Q3_K;
        }

        if (t == DataType.IQ2_XXS)
        {
            return WeightFormat.IQ2_XXS;
        }

        if (t == DataType.IQ2_XS)
        {
            return WeightFormat.IQ2_XS;
        }

        if (t == DataType.IQ2_S)
        {
            return WeightFormat.IQ2_S;
        }

        if (t == DataType.IQ3_XXS)
        {
            return WeightFormat.IQ3_XXS;
        }

        if (t == DataType.IQ3_S)
        {
            return WeightFormat.IQ3_S;
        }

        if (t == DataType.IQ1_S)
        {
            return WeightFormat.IQ1_S;
        }

        if (t == DataType.IQ1_M)
        {
            return WeightFormat.IQ1_M;
        }

        if (t == DataType.MXFP4)
        {
            return WeightFormat.MXFP4;
        }

        if (t == DataType.NVFP4)
        {
            return WeightFormat.NVFP4;
        }

        if (t == DataType.TQ1_0)
        {
            return WeightFormat.TQ1_0;
        }

        if (t == DataType.TQ2_0)
        {
            return WeightFormat.TQ2_0;
        }

        if (t == DataType.Q1_0)
        {
            return WeightFormat.Q1_0;
        }

        if (t == DataType.Q2_0)
        {
            return WeightFormat.Q2_0;
        }

        if (t == DataType.Q2_0_G128)
        {
            return WeightFormat.Q2_0_G128;
        }

        if (t == DataType.Tern1_G128)
        {
            return WeightFormat.Tern1_G128;
        }

        int trellis = Array.IndexOf(s_trellisTypes, t);
        if (trellis >= 0)
        {
            return WeightFormat.TrellisV4K8 + trellis;
        }

        return null;
    }

    public static int BlockSize(WeightFormat f) => f switch
    {
        WeightFormat.Q4_K or WeightFormat.Q5_K or WeightFormat.Q6_K or WeightFormat.IQ4_XS or WeightFormat.Q2_K or WeightFormat.Q3_K or
        WeightFormat.IQ2_XXS or WeightFormat.IQ2_XS or WeightFormat.IQ2_S or WeightFormat.IQ3_XXS or WeightFormat.IQ3_S or
        WeightFormat.IQ1_S or WeightFormat.IQ1_M or WeightFormat.TQ1_0 or WeightFormat.TQ2_0 => 256,
        WeightFormat.NVFP4 or WeightFormat.NVFP4_GS or WeightFormat.NF4_B64 or WeightFormat.FP4_B64 or WeightFormat.Q4_1_G64 or WeightFormat.Q8_1_G64 or WeightFormat.Q8_1B_G64 or WeightFormat.Q6_1_G64 => 64,
        WeightFormat.MXFP4 or WeightFormat.Q4Z_G32 or WeightFormat.Q8Z_G32 or WeightFormat.Q8A_G32 => 32,
        WeightFormat.Q4Z_G128 or WeightFormat.Q8Z_G128 => 128,
        WeightFormat.Q1_0 or WeightFormat.Q2_0_G128 or WeightFormat.Tern1_G128 or WeightFormat.Q2S_G128 => 128,
        >= WeightFormat.TrellisV4K8 and <= WeightFormat.TrellisV2K7 => TrellisBlocks.BlockSize,
        WeightFormat.Q2_0 => 64,
        WeightFormat.F8E4M3_B32 => 32,
        WeightFormat.F8E4M3_B128 => 128,
        WeightFormat.Q4_0 or WeightFormat.Q4_1 or WeightFormat.Q5_0 or WeightFormat.Q5_1 or WeightFormat.Q8_0 or WeightFormat.IQ4_NL => 32,
        _ => 1,
    };

    public static int BlockBytes(WeightFormat f) => f switch
    {
        WeightFormat.F32 => 4,
        WeightFormat.F16 or WeightFormat.BF16 => 2,
        WeightFormat.Q4_0 => 18,
        WeightFormat.Q4_1 => 20,
        WeightFormat.Q5_0 => 22,
        WeightFormat.Q5_1 => 24,
        WeightFormat.Q8_0 => 34,
        WeightFormat.Q4_K => 144,
        WeightFormat.Q5_K => 176,
        WeightFormat.Q6_K => 210,
        WeightFormat.Q1_0 or WeightFormat.Q2_0 or WeightFormat.IQ4_NL => 18,
        WeightFormat.IQ4_XS => 136,
        WeightFormat.Q2_0_G128 => 34,
        WeightFormat.Tern1_G128 => 28,
        >= WeightFormat.TrellisV4K8 and <= WeightFormat.TrellisV2K7 => TrellisType(f).BlockBytes,
        WeightFormat.Q2_K => 84,
        WeightFormat.Q3_K => 110,
        WeightFormat.IQ2_XXS or WeightFormat.TQ2_0 => 66,
        WeightFormat.IQ2_XS => 74,
        WeightFormat.IQ2_S => 82,
        WeightFormat.IQ3_XXS => 98,
        WeightFormat.IQ3_S => 110,
        WeightFormat.IQ1_S => 50,
        WeightFormat.IQ1_M => 56,
        WeightFormat.TQ1_0 => 54,
        WeightFormat.MXFP4 => 17,
        WeightFormat.NVFP4 => 36,
        WeightFormat.NVFP4_GS => 40,
        WeightFormat.Q4Z_G32 => 20,
        WeightFormat.Q4Z_G128 or WeightFormat.Q8_1_G64 or WeightFormat.Q8_1B_G64 => 68,
        WeightFormat.Q8Z_G32 or WeightFormat.NF4_B64 or WeightFormat.FP4_B64 or WeightFormat.Q8A_G32 or WeightFormat.Q2S_G128 or WeightFormat.Q4_1_G64 => 36,
        WeightFormat.Q6_1_G64 => 52,
        WeightFormat.Q8Z_G128 => 132,
        WeightFormat.F8E4M3 or WeightFormat.F8E5M2 => 1,
        WeightFormat.F8E4M3_B32 => 36,
        WeightFormat.F8E4M3_B128 => 132,
        _ => throw new ArgumentOutOfRangeException(nameof(f)),
    };

    /// <summary>
    /// Dequantizes <paramref name="count"/> elements starting at a block boundary. <paramref name="src"/> points at the
    /// first block to convert; <paramref name="count"/> must be a multiple of the block size.
    /// </summary>
    public static void Dequantize(WeightFormat f, byte* src, long count, float* dst)
    {
        long bs = BlockSize(f);
        long nb = count / bs;
        switch (f)
        {
            case WeightFormat.F32:
                Buffer.MemoryCopy(src, dst, count * 4, count * 4);
                break;
            case WeightFormat.F16:
                Simd.HalfToFloat((ushort*)src, dst, count);
                break;
            case WeightFormat.BF16:
                Simd.BFloatToFloat((ushort*)src, dst, count);
                break;
            case WeightFormat.Q4_0:
                Q4_0(src, nb, dst);
                break;
            case WeightFormat.Q4_1:
                Q4_1(src, nb, dst);
                break;
            case WeightFormat.Q5_0:
                Q5_0(src, nb, dst);
                break;
            case WeightFormat.Q5_1:
                Q5_1(src, nb, dst);
                break;
            case WeightFormat.Q8_0:
                Q8_0(src, nb, dst);
                break;
            case WeightFormat.Q4_K:
                Q4_K(src, nb, dst);
                break;
            case WeightFormat.Q5_K:
                Q5_K(src, nb, dst);
                break;
            case WeightFormat.Q6_K:
                Q6_K(src, nb, dst);
                break;
            case WeightFormat.IQ4_NL:
                IQ4_NL(src, nb, dst);
                break;
            case WeightFormat.IQ4_XS:
                IQ4_XS(src, nb, dst);
                break;
            case WeightFormat.Q1_0:
                Q1_0(src, nb, dst);
                break;
            case WeightFormat.Q2_0:
                Q2_0(src, nb, dst, 16);
                break;
            case WeightFormat.Q2_0_G128:
                Q2_0(src, nb, dst, 32);
                break;
            case WeightFormat.Tern1_G128:
                Tern1(src, nb, dst);
                break;
            case >= WeightFormat.TrellisV4K8 and <= WeightFormat.TrellisV2K7:
                Trellis(TrellisType(f), src, nb, dst);
                break;
            case WeightFormat.Q2_K:
                Q2_K(src, nb, dst);
                break;
            case WeightFormat.Q3_K:
                Q3_K(src, nb, dst);
                break;
            case WeightFormat.IQ2_XXS:
                IQ2_XXS(src, nb, dst);
                break;
            case WeightFormat.IQ2_XS:
                IQ2_XS(src, nb, dst);
                break;
            case WeightFormat.IQ2_S:
                IQ2_S(src, nb, dst);
                break;
            case WeightFormat.IQ3_XXS:
                IQ3_XXS(src, nb, dst);
                break;
            case WeightFormat.IQ3_S:
                IQ3_S(src, nb, dst);
                break;
            case WeightFormat.IQ1_S:
                IQ1_S(src, nb, dst);
                break;
            case WeightFormat.IQ1_M:
                IQ1_M(src, nb, dst);
                break;
            case WeightFormat.MXFP4:
                MXFP4(src, nb, dst);
                break;
            case WeightFormat.NVFP4:
                NVFP4(src, nb, dst);
                break;
            case WeightFormat.NVFP4_GS:
                NVFP4_GS(src, nb, dst);
                break;
            case WeightFormat.Q4Z_G32 or WeightFormat.Q4Z_G128:
                Q4Z(src, nb, (int)bs, dst);
                break;
            case WeightFormat.Q8Z_G32 or WeightFormat.Q8Z_G128:
                Q8Z(src, nb, (int)bs, dst);
                break;
            case WeightFormat.NF4_B64:
                NF4_B64(src, nb, dst);
                break;
            case WeightFormat.FP4_B64:
                FP4_B64(src, nb, dst);
                break;
            case WeightFormat.Q8A_G32:
                Q8A_G32(src, nb, dst);
                break;
            case WeightFormat.Q2S_G128:
                Q2S_G128(src, nb, dst);
                break;
            case WeightFormat.Q4_1_G64:
                Q4_1_G64(src, nb, dst);
                break;
            case WeightFormat.Q8_1_G64 or WeightFormat.Q8_1B_G64:
                Q8_1_G64(src, nb, f == WeightFormat.Q8_1_G64, dst);
                break;
            case WeightFormat.Q6_1_G64:
                Q6_1_G64(src, nb, dst);
                break;
            case WeightFormat.TQ1_0:
                TQ1_0(src, nb, dst);
                break;
            case WeightFormat.TQ2_0:
                TQ2_0(src, nb, dst);
                break;
            case WeightFormat.F8E4M3 or WeightFormat.F8E5M2 or WeightFormat.F8E4M3_B32 or WeightFormat.F8E4M3_B128:
                DequantizeFp8(f, src, count, dst);
                break;
            default:
                throw new NotSupportedException(f.ToString());
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float H(byte* p)
    {
        uint h = Unsafe.ReadUnaligned<ushort>(p);
        uint e = h & 0x7C00;
        if (e == 0 || e == 0x7C00)
        {
            return Simd.HalfToFloat((ushort)h); // zero / subnormal / inf / nan
        }

        return BitConverter.UInt32BitsToSingle(((h & 0x8000) << 16) | (((h & 0x7FFF) << 13) + 0x38000000));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q8_0(byte* p, long nb, float* dst)
    {
        for (long b = 0; b < nb; b++, p += 34, dst += 32)
        {
            float d = H(p);
            Simd.StoreI8x16(Vector128.Load((sbyte*)(p + 2)), d, 0f, dst);
            Simd.StoreI8x16(Vector128.Load((sbyte*)(p + 18)), d, 0f, dst + 16);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q4_0(byte* p, long nb, float* dst)
    {
        var mask = Vector128.Create((byte)0x0F);
        for (long b = 0; b < nb; b++, p += 18, dst += 32)
        {
            float d = H(p);
            var q = Vector128.Load(p + 2);
            Simd.StoreU8x16(q & mask, d, -8f * d, dst);
            Simd.StoreU8x16(Vector128.ShiftRightLogical(q, 4), d, -8f * d, dst + 16);
        }
    }

    // ---- non-linear 4-bit formats (ggml IQ4_NL / IQ4_XS): the nibble indexes a fixed 16-entry codebook ----------------------------

    private static readonly sbyte[] s_kvalues = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

    /// <summary>IQ4_NL: 32 values = { f16 d; u8 qs[16] }; value j&lt;16: d·kvalues[lo nibble of qs[j]], j&gt;=16: d·kvalues[hi nibble of qs[j-16]].</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void IQ4_NL(byte* p, long nb, float* dst)
    {
        for (long b = 0; b < nb; b++, p += 18, dst += 32)
        {
            float d = H(p);
            for (int j = 0; j < 16; j++)
            {
                dst[j] = d * s_kvalues[p[2 + j] & 0xF];
                dst[j + 16] = d * s_kvalues[p[2 + j] >> 4];
            }
        }
    }

    /// <summary>IQ4_XS: 256 values = { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] }: eight 32-value sub-blocks with 6-bit scales (ls - 32), each laid out like IQ4_NL.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void IQ4_XS(byte* p, long nb, float* dst)
    {
        for (long b = 0; b < nb; b++, p += 136, dst += 256)
        {
            float d = H(p);
            uint sh = p[2] | (uint)p[3] << 8;
            for (int ib = 0; ib < 8; ib++)
            {
                int ls = ((p[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (int)(((sh >> (2 * ib)) & 3) << 4);
                float dl = d * (ls - 32);
                byte* qs = p + 8 + 16 * ib;
                for (int j = 0; j < 16; j++)
                {
                    dst[ib * 32 + j] = dl * s_kvalues[qs[j] & 0xF];
                    dst[ib * 32 + j + 16] = dl * s_kvalues[qs[j] >> 4];
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q4_1(byte* p, long nb, float* dst)
    {
        var mask = Vector128.Create((byte)0x0F);
        for (long b = 0; b < nb; b++, p += 20, dst += 32)
        {
            float d = H(p);
            float m = H(p + 2);
            var q = Vector128.Load(p + 4);
            Simd.StoreU8x16(q & mask, d, m, dst);
            Simd.StoreU8x16(Vector128.ShiftRightLogical(q, 4), d, m, dst + 16);
        }
    }

    /// <summary>Q4_1_G64: 64 values = { f16 d; f16 m; u8 qs[32] }, two 16-byte runs of Q4_1 codes; value = q * d + m.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q4_1_G64(byte* p, long nb, float* dst)
    {
        var mask = Vector128.Create((byte)0x0F);
        for (long b = 0; b < nb; b++, p += 36, dst += 64)
        {
            float d = H(p);
            float m = H(p + 2);
            for (int run = 0; run < 2; run++)
            {
                var q = Vector128.Load(p + 4 + 16 * run);
                Simd.StoreU8x16(q & mask, d, m, dst + 32 * run);
                Simd.StoreU8x16(Vector128.ShiftRightLogical(q, 4), d, m, dst + 32 * run + 16);
            }
        }
    }

    /// <summary>Q8_1_G64 / Q8_1B_G64: 64 values = { d; m; u8 q[64] } with d and m f16 (<paramref name="half"/>) or bf16; value = q * d + m.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q8_1_G64(byte* p, long nb, bool half, float* dst)
    {
        for (long b = 0; b < nb; b++, p += 68, dst += 64)
        {
            float d = half ? H(p) : BFloat16.ToFloat(*(ushort*)p);
            float m = half ? H(p + 2) : BFloat16.ToFloat(*(ushort*)(p + 2));
            for (int i = 0; i < 64; i += 16)
            {
                Simd.StoreU8x16(Vector128.Load(p + 4 + i), d, m, dst + i);
            }
        }
    }

    /// <summary>Q6_1_G64: 64 values = { f16 d; f16 m; u8 ql[32]; u8 qh[16] } (<see cref="Q6_1G64Codes"/>); value = q * d + m.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q6_1_G64(byte* p, long nb, float* dst)
    {
        for (long b = 0; b < nb; b++, p += 52, dst += 64)
        {
            float d = H(p);
            float m = H(p + 2);
            Q6_1G64Codes(p, out var c0, out var c1, out var c2, out var c3);
            Simd.StoreU8x16(c0, d, m, dst);
            Simd.StoreU8x16(c1, d, m, dst + 16);
            Simd.StoreU8x16(c2, d, m, dst + 32);
            Simd.StoreU8x16(c3, d, m, dst + 48);
        }
    }

    /// <summary>
    /// The 64 codes (0..63) of a Q6_1_G64 block at <paramref name="p"/>, 16 per vector in order: code j is the low (j &lt; 32) or high
    /// nibble of ql[j % 32] (at +4) with bits 2 * (j / 16) of qh[j % 16] (at +36) as its bits 4 and 5.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Q6_1G64Codes(byte* p, out Vector128<byte> c0, out Vector128<byte> c1, out Vector128<byte> c2, out Vector128<byte> c3)
    {
        var low = Vector128.Create((byte)0x0F);
        var two = Vector128.Create((byte)0x30);
        var ql0 = Vector128.Load(p + 4);
        var ql1 = Vector128.Load(p + 20);
        var qh = Vector128.Load(p + 36);
        c0 = (ql0 & low) | (Vector128.ShiftLeft(qh, 4) & two);
        c1 = (ql1 & low) | (Vector128.ShiftLeft(qh, 2) & two);
        c2 = Vector128.ShiftRightLogical(ql0, 4) | (qh & two);
        c3 = Vector128.ShiftRightLogical(ql1, 4) | (Vector128.ShiftRightLogical(qh, 2) & two);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q5_0(byte* p, long nb, float* dst)
    {
        var mask = Vector128.Create((byte)0x0F);
        byte* hb = stackalloc byte[32];
        for (long b = 0; b < nb; b++, p += 22, dst += 32)
        {
            float d = H(p);
            uint qh = Unsafe.ReadUnaligned<uint>(p + 2);
            for (int j = 0; j < 16; j++)
            {
                hb[j] = (byte)(((qh >> j) & 1) << 4);
                hb[j + 16] = (byte)(((qh >> (j + 16)) & 1) << 4);
            }
            var q = Vector128.Load(p + 6);
            Simd.StoreU8x16((q & mask) | Vector128.Load(hb), d, -16f * d, dst);
            Simd.StoreU8x16(Vector128.ShiftRightLogical(q, 4) | Vector128.Load(hb + 16), d, -16f * d, dst + 16);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q5_1(byte* p, long nb, float* dst)
    {
        var mask = Vector128.Create((byte)0x0F);
        byte* hb = stackalloc byte[32];
        for (long b = 0; b < nb; b++, p += 24, dst += 32)
        {
            float d = H(p);
            float m = H(p + 2);
            uint qh = Unsafe.ReadUnaligned<uint>(p + 4);
            for (int j = 0; j < 16; j++)
            {
                hb[j] = (byte)(((qh >> j) & 1) << 4);
                hb[j + 16] = (byte)(((qh >> (j + 16)) & 1) << 4);
            }
            var q = Vector128.Load(p + 8);
            Simd.StoreU8x16((q & mask) | Vector128.Load(hb), d, m, dst);
            Simd.StoreU8x16(Vector128.ShiftRightLogical(q, 4) | Vector128.Load(hb + 16), d, m, dst + 16);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ScaleMin(int j, byte* q, out int sc, out int m)
    {
        if (j < 4)
        {
            sc = q[j] & 63;
            m = q[j + 4] & 63;
        }
        else
        {
            sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q4_K(byte* p, long nb, float* dst)
    {
        var mask = Vector128.Create((byte)0x0F);
        for (long b = 0; b < nb; b++, p += 144, dst += 256)
        {
            float d = H(p);
            float dmin = H(p + 2);
            byte* scales = p + 4;
            byte* qs = p + 16;
            for (int j = 0; j < 4; j++, qs += 32, dst += 64)
            {
                ScaleMin(2 * j, scales, out int sc1, out int m1);
                ScaleMin(2 * j + 1, scales, out int sc2, out int m2);
                float d1 = d * sc1;
                float mm1 = dmin * m1;
                float d2 = d * sc2;
                float mm2 = dmin * m2;
                var a0 = Vector128.Load(qs);
                var a1 = Vector128.Load(qs + 16);
                Simd.StoreU8x16(a0 & mask, d1, -mm1, dst);
                Simd.StoreU8x16(a1 & mask, d1, -mm1, dst + 16);
                Simd.StoreU8x16(Vector128.ShiftRightLogical(a0, 4), d2, -mm2, dst + 32);
                Simd.StoreU8x16(Vector128.ShiftRightLogical(a1, 4), d2, -mm2, dst + 48);
            }
            dst -= 256;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q5_K(byte* p, long nb, float* dst)
    {
        var mask = Vector128.Create((byte)0x0F);
        var one = Vector128.Create((byte)1);
        for (long b = 0; b < nb; b++, p += 176, dst += 256)
        {
            float d = H(p);
            float dmin = H(p + 2);
            byte* scales = p + 4;
            byte* qh = p + 16;
            byte* ql = p + 48;
            var h0 = Vector128.Load(qh);
            var h1 = Vector128.Load(qh + 16);
            for (int j = 0; j < 4; j++, ql += 32, dst += 64)
            {
                ScaleMin(2 * j, scales, out int sc1, out int m1);
                ScaleMin(2 * j + 1, scales, out int sc2, out int m2);
                float d1 = d * sc1;
                float mm1 = dmin * m1;
                float d2 = d * sc2;
                float mm2 = dmin * m2;
                var a0 = Vector128.Load(ql);
                var a1 = Vector128.Load(ql + 16);
                var hl0 = Vector128.ShiftLeft(Vector128.ShiftRightLogical(h0, 2 * j) & one, 4);
                var hl1 = Vector128.ShiftLeft(Vector128.ShiftRightLogical(h1, 2 * j) & one, 4);
                var hh0 = Vector128.ShiftLeft(Vector128.ShiftRightLogical(h0, 2 * j + 1) & one, 4);
                var hh1 = Vector128.ShiftLeft(Vector128.ShiftRightLogical(h1, 2 * j + 1) & one, 4);
                Simd.StoreU8x16((a0 & mask) | hl0, d1, -mm1, dst);
                Simd.StoreU8x16((a1 & mask) | hl1, d1, -mm1, dst + 16);
                Simd.StoreU8x16(Vector128.ShiftRightLogical(a0, 4) | hh0, d2, -mm2, dst + 32);
                Simd.StoreU8x16(Vector128.ShiftRightLogical(a1, 4) | hh1, d2, -mm2, dst + 48);
            }
            dst -= 256;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q6_K(byte* p, long nb, float* dst)
    {
        var mask = Vector128.Create((byte)0x0F);
        var m3 = Vector128.Create((byte)3);
        for (long b = 0; b < nb; b++, p += 210, dst += 256)
        {
            byte* ql = p;
            byte* qh = p + 128;
            sbyte* sc = (sbyte*)(p + 192);
            float d = H(p + 208);
            for (int n = 0; n < 2; n++, ql += 64, qh += 32, sc += 8, dst += 128)
            {
                for (int h = 0; h < 2; h++)
                {
                    var qa = Vector128.Load(ql + 16 * h);
                    var qb = Vector128.Load(ql + 32 + 16 * h);
                    var qq = Vector128.Load(qh + 16 * h);
                    var v1 = (qa & mask) | Vector128.ShiftLeft(qq & m3, 4);
                    var v2 = (qb & mask) | Vector128.ShiftLeft(Vector128.ShiftRightLogical(qq, 2) & m3, 4);
                    var v3 = Vector128.ShiftRightLogical(qa, 4) | Vector128.ShiftLeft(Vector128.ShiftRightLogical(qq, 4) & m3, 4);
                    var v4 = Vector128.ShiftRightLogical(qb, 4) | Vector128.ShiftLeft(Vector128.ShiftRightLogical(qq, 6) & m3, 4);
                    float s1 = d * sc[h];
                    float s2 = d * sc[h + 2];
                    float s3 = d * sc[h + 4];
                    float s4 = d * sc[h + 6];
                    Simd.StoreU8x16(v1, s1, -32f * s1, dst + 16 * h);
                    Simd.StoreU8x16(v2, s2, -32f * s2, dst + 32 + 16 * h);
                    Simd.StoreU8x16(v3, s3, -32f * s3, dst + 64 + 16 * h);
                    Simd.StoreU8x16(v4, s4, -32f * s4, dst + 96 + 16 * h);
                }
            }
            dst -= 256;
        }
    }

    // ---- group-wise 1-bit / ternary formats ------------------------------------------------------------------

    private static readonly float[] s_signLut = BuildSignLut();     // [256][8]: bit i of the byte -> +1 / -1
    private static readonly float[] s_codeLut = BuildCodeLut();     // [256][4]: 2-bit code i of the byte -> code-1

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float[] BuildSignLut()
    {
        var t = new float[256 * 8];
        for (int b = 0; b < 256; b++)
        {
            for (int i = 0; i < 8; i++)
            {
                t[b * 8 + i] = ((b >> i) & 1) != 0 ? 1f : -1f;
            }
        }

        return t;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float[] BuildCodeLut()
    {
        var t = new float[256 * 4];
        for (int b = 0; b < 256; b++)
        {
            for (int i = 0; i < 4; i++)
            {
                t[b * 4 + i] = ((b >> (2 * i)) & 3) - 1;
            }
        }

        return t;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q1_0(byte* p, long nb, float* dst)
    {
        fixed (float* lut = s_signLut)
        {
            for (long b = 0; b < nb; b++, p += 18, dst += 128)
            {
                float d = H(p);
                for (int j = 0; j < 16; j++)
                {
                    (Vector256.Load(lut + p[2 + j] * 8) * d).Store(dst + j * 8);
                }
            }
        }
    }

    /// <summary>2-bit codes, <paramref name="qBytes"/> code bytes per block after the f16 scale.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Q2_0(byte* p, long nb, float* dst, int qBytes)
    {
        fixed (float* lut = s_codeLut)
        {
            for (long b = 0; b < nb; b++, p += 2 + qBytes, dst += qBytes * 4)
            {
                float d = H(p);
                for (int j = 0; j < qBytes; j++)
                {
                    (Vector128.Load(lut + p[2 + j] * 4) * d).Store(dst + j * 4);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tern1(byte* p, long nb, float* dst)
    {
        for (long b = 0; b < nb; b++, p += 28, dst += 128)
        {
            float d = H(p + 26);
            for (int m = 0; m < 16; m++)
            {
                for (int n = 0, pw = 1; n < 5; n++, pw *= 3)
                {
                    dst[n * 16 + m] = (((((p[m] * pw) & 0xFF) * 3) >> 8) - 1) * d;
                }
            }

            for (int m = 0; m < 8; m++)
            {
                for (int n = 0, pw = 1; n < 5; n++, pw *= 3)
                {
                    dst[80 + n * 8 + m] = (((((p[16 + m] * pw) & 0xFF) * 3) >> 8) - 1) * d;
                }
            }

            for (int h = 0; h < 2; h++)
            {
                for (int n = 0, pw = 1; n < 4; n++, pw *= 3)
                {
                    dst[120 + n * 2 + h] = (((((p[24 + h] * pw) & 0xFF) * 3) >> 8) - 1) * d;
                }
            }
        }
    }

    // ---- fused matrix-vector kernels (single token): dequantize in registers, no scratch buffer ------------

    public static bool HasFusedKernel(WeightFormat f) =>
        CpuIsa.Use512 && f is WeightFormat.Q8_0 or WeightFormat.Q4_0;

    /// <summary>Dot products of x[nb*32] with four Q8_0 / Q4_0 rows.</summary>
    public static void DotRows4(WeightFormat f, float* x, byte** rows, long nb, float* res)
    {
        if (f == WeightFormat.Q8_0)
        {
            DotQ8_0x4(x, rows[0], rows[1], rows[2], rows[3], nb, res);
        }
        else
        {
            DotQ4_0x4(x, rows[0], rows[1], rows[2], rows[3], nb, res);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotQ8_0x4(float* x, byte* r0, byte* r1, byte* r2, byte* r3, long nb, float* res)
    {
        var a0 = Vector512<float>.Zero;
        var a1 = a0;
        var a2 = a0;
        var a3 = a0;
        for (long b = 0; b < nb; b++)
        {
            var x0 = Vector512.Load(x + b * 32);
            var x1 = Vector512.Load(x + b * 32 + 16);
            long o = b * 34;
            a0 = Row8(r0 + o, x0, x1, a0);
            a1 = Row8(r1 + o, x0, x1, a1);
            a2 = Row8(r2 + o, x0, x1, a2);
            a3 = Row8(r3 + o, x0, x1, a3);
        }
        res[0] = Vector512.Sum(a0);
        res[1] = Vector512.Sum(a1);
        res[2] = Vector512.Sum(a2);
        res[3] = Vector512.Sum(a3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Row8(byte* p, Vector512<float> x0, Vector512<float> x1, Vector512<float> acc)
    {
        var q0 = Vector512.ConvertToSingle(System.Runtime.Intrinsics.X86.Avx512F.ConvertToVector512Int32(Vector128.Load((sbyte*)(p + 2))));
        var q1 = Vector512.ConvertToSingle(System.Runtime.Intrinsics.X86.Avx512F.ConvertToVector512Int32(Vector128.Load((sbyte*)(p + 18))));
        var s = Vector512.FusedMultiplyAdd(q0, x0, q1 * x1);
        return Vector512.FusedMultiplyAdd(s, Vector512.Create(H(p)), acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotQ4_0x4(float* x, byte* r0, byte* r1, byte* r2, byte* r3, long nb, float* res)
    {
        var a0 = Vector512<float>.Zero;
        var a1 = a0;
        var a2 = a0;
        var a3 = a0;
        var mask = Vector128.Create((byte)0x0F);
        for (long b = 0; b < nb; b++)
        {
            var x0 = Vector512.Load(x + b * 32);
            var x1 = Vector512.Load(x + b * 32 + 16);
            var x8 = (x0 + x1) * Vector512.Create(8f);
            long o = b * 18;
            a0 = Row4(r0 + o, x0, x1, x8, mask, a0);
            a1 = Row4(r1 + o, x0, x1, x8, mask, a1);
            a2 = Row4(r2 + o, x0, x1, x8, mask, a2);
            a3 = Row4(r3 + o, x0, x1, x8, mask, a3);
        }
        res[0] = Vector512.Sum(a0);
        res[1] = Vector512.Sum(a1);
        res[2] = Vector512.Sum(a2);
        res[3] = Vector512.Sum(a3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Row4(byte* p, Vector512<float> x0, Vector512<float> x1, Vector512<float> x8, Vector128<byte> mask, Vector512<float> acc)
    {
        var q = Vector128.Load(p + 2);
        var lo = Vector512.ConvertToSingle(System.Runtime.Intrinsics.X86.Avx512F.ConvertToVector512Int32(q & mask));
        var hi = Vector512.ConvertToSingle(System.Runtime.Intrinsics.X86.Avx512F.ConvertToVector512Int32(Vector128.ShiftRightLogical(q, 4)));
        var s = Vector512.FusedMultiplyAdd(lo, x0, hi * x1) - x8;
        return Vector512.FusedMultiplyAdd(s, Vector512.Create(H(p)), acc);
    }
}
