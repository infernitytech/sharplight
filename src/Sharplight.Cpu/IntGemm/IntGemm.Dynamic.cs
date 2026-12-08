using System.Numerics;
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
    /// <paramref name="k"/> must be a multiple of <see cref="IntDot.BlockSize"/>. <paramref name="group"/> is <see cref="IntDot.BlockSize"/>
    /// (a scale and sum per 32 values, for <see cref="Panels(byte*, long, long, byte*, int, int, bool, IntGemmChunkLayout)"/>) or
    /// <see cref="KC"/> (one per weight chunk of <see cref="KC"/> values, the last one shorter: the tile of
    /// <see cref="Panels.WholeChunk"/>, #1802).
    /// <paramref name="scratch"/> holds <see cref="PackDynamicScratchBytes"/>(k) bytes.
    /// With <paramref name="lowCounts"/> (tiers without <see cref="ExactProducts"/>, #1794) the lowest code -128 is packed as -127, which
    /// every tile multiplies exactly, and <c>lowCounts[i]</c> receives how many of row i's codes were -128 (the caller adds
    /// -1 · w for each of them; <see cref="IsLowCode"/> finds them again).
    /// With <paramref name="codesF32"/> the packed codes of row i are also written as floats to <c>codesF32 + i · ldCodes</c> (the
    /// activation operand of an f32 GEMM of the same codes, #1812). With <paramref name="nativeA"/> row i's codes also go into the packed A
    /// layout of the native int8 kernel (SME #1803 / AMX #2036) as row <paramref name="row0"/> + i (<see cref="NativeInt8.PackRow"/>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackDynamic(float** x, int rows, long k, int group, float scale, float zeroPoint, byte* dst, byte* scratch, int* lowCounts = null,
        float* codesF32 = null, long ldCodes = 0, sbyte* nativeA = null, long row0 = 0)
    {
        float lowest = lowCounts == null ? 0f : 1f;
        long rowBytes = (k + 63) & ~63L;
        long slots = (k + group - 1) / group;
        int perSlot = group / IntDot.BlockSize;
        float* dx = (float*)(dst + k * MR);
        float* gs = dx + slots * MR;
        for (int i = 0; i < MR; i++)
        {
            sbyte* codes = (sbyte*)(scratch + i * rowBytes);
            if (i >= rows)
            {
                new Span<byte>(codes, (int)k).Clear();
                for (long g = 0; g < slots; g++)
                {
                    dx[g * MR + i] = 0f;
                    gs[g * MR + i] = 0f;
                }

                continue;
            }

            int low = 0;
            long blocks = k / IntDot.BlockSize;
            for (long g = 0; g < slots; g++)
            {
                // Exact: at most KC codes of magnitude <= 128 per sum.
                int sum = 0;
                long end = Math.Min(blocks, (g + 1) * perSlot);
                for (long b = g * perSlot; b < end; b++)
                {
                    sum += QuantizeGroup(x[i] + b * IntDot.BlockSize, scale, zeroPoint, lowest, codes + b * IntDot.BlockSize, ref low);
                }

                dx[g * MR + i] = 1f;
                gs[g * MR + i] = sum;
            }

            if (lowCounts != null)
            {
                lowCounts[i] = low;
            }

            if (codesF32 != null)
            {
                CodesToSingle(codes, k, codesF32 + i * ldCodes);
            }

            if (nativeA != null)
            {
                NativeInt8.PackRow(codes, row0 + i, k, nativeA);
            }
        }

        Interleave4((int*)scratch, (int*)(scratch + rowBytes), (int*)(scratch + 2 * rowBytes), (int*)(scratch + 3 * rowBytes), (int)(k / 4), (int*)dst, MR);
    }

    /// <summary>
    /// Whether <paramref name="x"/> gets the lowest code (u = 0, i.e. -128) under <paramref name="scale"/> and <paramref name="zeroPoint"/>:
    /// the same arithmetic as the packing (true division, round half to even), for finding the codes <see cref="PackDynamic"/> raised.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsLowCode(float x, float scale, float zeroPoint) => MathF.Round(x / scale, MidpointRounding.ToEven) + zeroPoint < 1f;

    /// <summary>
    /// The codes of 32 values (<see cref="PackDynamic"/>, clamped to [<paramref name="lowest"/>, 255] before the shift) into
    /// <paramref name="dst"/>; returns their sum and adds the number of values below <paramref name="lowest"/> to <paramref name="low"/>
    /// when <paramref name="lowest"/> is above 0.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int QuantizeGroup(float* x, float scale, float zeroPoint, float lowest, sbyte* dst, ref int low)
    {
        if (Vector256.IsHardwareAccelerated)
        {
            var s = Vector256.Create(scale);
            var z = Vector256.Create(zeroPoint);
            var q0 = Vector256.Round(Vector256.Load(x) / s) + z;
            var q1 = Vector256.Round(Vector256.Load(x + 8) / s) + z;
            var q2 = Vector256.Round(Vector256.Load(x + 16) / s) + z;
            var q3 = Vector256.Round(Vector256.Load(x + 24) / s) + z;
            if (lowest > 0f)
            {
                var l = Vector256.Create(lowest);
                low += BitOperations.PopCount(Vector256.LessThan(q0, l).ExtractMostSignificantBits()) + BitOperations.PopCount(Vector256.LessThan(q1, l).ExtractMostSignificantBits())
                    + BitOperations.PopCount(Vector256.LessThan(q2, l).ExtractMostSignificantBits()) + BitOperations.PopCount(Vector256.LessThan(q3, l).ExtractMostSignificantBits());
            }

            var c0 = Codes256(q0, lowest);
            var c1 = Codes256(q1, lowest);
            var c2 = Codes256(q2, lowest);
            var c3 = Codes256(q3, lowest);
            var bytes = Vector256.Narrow(Vector256.Narrow(c0, c1), Vector256.Narrow(c2, c3));
            bytes.Store(dst);
            return Vector256.Sum(c0 + c1 + c2 + c3);
        }

        if (Vector128.IsHardwareAccelerated)
        {
            var s = Vector128.Create(scale);
            var z = Vector128.Create(zeroPoint);
            var l = Vector128.Create(lowest);
            int sum = 0;
            for (int h = 0; h < 32; h += 16)
            {
                var q0 = Vector128.Round(Vector128.Load(x + h) / s) + z;
                var q1 = Vector128.Round(Vector128.Load(x + h + 4) / s) + z;
                var q2 = Vector128.Round(Vector128.Load(x + h + 8) / s) + z;
                var q3 = Vector128.Round(Vector128.Load(x + h + 12) / s) + z;
                if (lowest > 0f)
                {
                    low += BitOperations.PopCount(Vector128.LessThan(q0, l).ExtractMostSignificantBits()) + BitOperations.PopCount(Vector128.LessThan(q1, l).ExtractMostSignificantBits())
                        + BitOperations.PopCount(Vector128.LessThan(q2, l).ExtractMostSignificantBits()) + BitOperations.PopCount(Vector128.LessThan(q3, l).ExtractMostSignificantBits());
                }

                var c0 = Codes128(q0, lowest);
                var c1 = Codes128(q1, lowest);
                var c2 = Codes128(q2, lowest);
                var c3 = Codes128(q3, lowest);
                Vector128.Narrow(Vector128.Narrow(c0, c1), Vector128.Narrow(c2, c3)).Store(dst + h);
                sum += Vector128.Sum(c0 + c1 + c2 + c3);
            }

            return sum;
        }

        int total = 0;
        for (int i = 0; i < 32; i++)
        {
            float q = MathF.Round(x[i] / scale, MidpointRounding.ToEven) + zeroPoint;
            if (q < lowest)
            {
                low++;
            }

            int c = (int)(Math.Clamp(q, lowest, 255f) - 128f);
            dst[i] = (sbyte)c;
            total += c;
        }

        return total;
    }

    /// <summary>Signed byte codes as floats.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void CodesToSingle(sbyte* codes, long k, float* dst)
    {
        long i = 0;
        if (Vector128.IsHardwareAccelerated)
        {
            for (; i + 16 <= k; i += 16)
            {
                var (lo, hi) = Vector128.Widen(Vector128.Load(codes + i));
                var (a, b) = Vector128.Widen(lo);
                var (c, d) = Vector128.Widen(hi);
                Vector128.ConvertToSingle(a).Store(dst + i);
                Vector128.ConvertToSingle(b).Store(dst + i + 4);
                Vector128.ConvertToSingle(c).Store(dst + i + 8);
                Vector128.ConvertToSingle(d).Store(dst + i + 12);
            }
        }

        for (; i < k; i++)
        {
            dst[i] = codes[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Codes256(Vector256<float> q, float lowest)
    {
        q = Vector256.Min(Vector256.Max(q, Vector256.Create(lowest)), Vector256.Create(255f));
        return Vector256.ConvertToInt32(q - Vector256.Create(128f));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> Codes128(Vector128<float> q, float lowest)
    {
        q = Vector128.Min(Vector128.Max(q, Vector128.Create(lowest)), Vector128.Create(255f));
        return Vector128.ConvertToInt32(q - Vector128.Create(128f));
    }
}
