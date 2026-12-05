using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

// Activation tiles of dynamically quantized products (#1714, DynamicInt8MatMulOp): the uint8 codes of ONNX DynamicQuantizeLinear,
// computed from the f32 rows while packing, as signed codes u - 128 with activation scale 1.
internal static unsafe partial class IntGemm
{
    /// <summary>
    /// Whether the tile sums code products exactly in int32 for any signed activation codes in [-128, 127] times Q8_0 codes: VNNI
    /// <c>vpdpbusd</c> and Arm64 <c>sdot</c>. The <c>pmaddubsw</c> tiers (x86 without VNNI) add pairs of products in saturating int16,
    /// which -128 · -128 twice overflows, and the x86 emulation of <c>sdot</c> is exact only for activations in [-127, 127], so integer
    /// products of arbitrary codes stay off them.
    /// </summary>
    public static bool ExactProducts => s_kind is Kind512Vnni or Kind256Vnni or KindNeonDot;

    /// <summary>Bytes of the <see cref="PackDynamic"/> scratch for rows of <paramref name="k"/> values.</summary>
    public static long PackDynamicScratchBytes(long k) => MR * ((k + 63) & ~63L);

    /// <summary>
    /// Packs <paramref name="rows"/> f32 activation rows (at most <see cref="MR"/>, the rest zero) of <paramref name="k"/> values as one
    /// tile at <paramref name="dst"/> holding the codes c = clip(round(x / <paramref name="scale"/>) + <paramref name="zeroPoint"/>, 0, 255)
    /// - 128: DynamicQuantizeLinear's uint8 codes (a true division, round half to even, as the decomposed graph computes them) shifted
    /// to signed bytes, with activation scale 1 and the exact group sums. <paramref name="zeroPoint"/> must be an integer in [0, 255];
    /// <paramref name="group"/> must be <see cref="IntDot.BlockSize"/> and <paramref name="k"/> a multiple of it.
    /// <paramref name="scratch"/> holds <see cref="PackDynamicScratchBytes"/>(k) bytes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackDynamic(float** x, int rows, long k, int group, float scale, float zeroPoint, byte* dst, byte* scratch)
    {
        long rowBytes = (k + 63) & ~63L;
        long groups = k / group;
        float* dx = (float*)(dst + k * MR);
        float* gs = dx + groups * MR;
        for (int i = 0; i < MR; i++)
        {
            sbyte* codes = (sbyte*)(scratch + i * rowBytes);
            if (i >= rows)
            {
                new Span<byte>(codes, (int)k).Clear();
                for (long g = 0; g < groups; g++)
                {
                    dx[g * MR + i] = 0f;
                    gs[g * MR + i] = 0f;
                }

                continue;
            }

            for (long g = 0; g < groups; g++)
            {
                dx[g * MR + i] = 1f;
                gs[g * MR + i] = QuantizeGroup(x[i] + g * group, scale, zeroPoint, codes + g * group);
            }
        }

        Interleave4((int*)scratch, (int*)(scratch + rowBytes), (int*)(scratch + 2 * rowBytes), (int*)(scratch + 3 * rowBytes), (int)(k / 4), (int*)dst, MR);
    }

    /// <summary>The codes of 32 values (<see cref="PackDynamic"/>) into <paramref name="dst"/>; returns their sum.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int QuantizeGroup(float* x, float scale, float zeroPoint, sbyte* dst)
    {
        if (Vector256.IsHardwareAccelerated)
        {
            var s = Vector256.Create(scale);
            var c0 = Codes256(Vector256.Load(x), s, zeroPoint);
            var c1 = Codes256(Vector256.Load(x + 8), s, zeroPoint);
            var c2 = Codes256(Vector256.Load(x + 16), s, zeroPoint);
            var c3 = Codes256(Vector256.Load(x + 24), s, zeroPoint);
            var bytes = Vector256.Narrow(Vector256.Narrow(c0, c1), Vector256.Narrow(c2, c3));
            bytes.Store(dst);
            return Vector256.Sum(c0 + c1 + c2 + c3);
        }

        if (Vector128.IsHardwareAccelerated)
        {
            var s = Vector128.Create(scale);
            int sum = 0;
            for (int h = 0; h < 32; h += 16)
            {
                var c0 = Codes128(Vector128.Load(x + h), s, zeroPoint);
                var c1 = Codes128(Vector128.Load(x + h + 4), s, zeroPoint);
                var c2 = Codes128(Vector128.Load(x + h + 8), s, zeroPoint);
                var c3 = Codes128(Vector128.Load(x + h + 12), s, zeroPoint);
                Vector128.Narrow(Vector128.Narrow(c0, c1), Vector128.Narrow(c2, c3)).Store(dst + h);
                sum += Vector128.Sum(c0 + c1 + c2 + c3);
            }

            return sum;
        }

        int total = 0;
        for (int i = 0; i < 32; i++)
        {
            int c = (int)(Math.Clamp(MathF.Round(x[i] / scale, MidpointRounding.ToEven) + zeroPoint, 0f, 255f) - 128f);
            dst[i] = (sbyte)c;
            total += c;
        }

        return total;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Codes256(Vector256<float> x, Vector256<float> scale, float zeroPoint)
    {
        var q = Vector256.Round(x / scale) + Vector256.Create(zeroPoint);
        q = Vector256.Min(Vector256.Max(q, Vector256<float>.Zero), Vector256.Create(255f));
        return Vector256.ConvertToInt32(q - Vector256.Create(128f));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> Codes128(Vector128<float> x, Vector128<float> scale, float zeroPoint)
    {
        var q = Vector128.Round(x / scale) + Vector128.Create(zeroPoint);
        q = Vector128.Min(Vector128.Max(q, Vector128<float>.Zero), Vector128.Create(255f));
        return Vector128.ConvertToInt32(q - Vector128.Create(128f));
    }
}
