using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

// Fused integer dots of Q8_0, Q4_0, Q5_0, Q4_K and Q6_K for Arm64 (#302; Q4_1, Q5_1, Q5_K, IQ4_NL and IQ4_XS in IntDot.FusedNeonExt.cs, #328), llama.cpp's NEON approach: the weight codes are decoded in
// registers as signed bytes (Q8_0 as stored, Q4_0 q - 8, Q5_0 q - 16, Q6_K q - 32; Q4_K's codes 0..15 as they are, its mins from the
// activation row's group sums), multiplied with the activations by sdot into int32 lanes of four, and per 32 values (one activation
// scale) converted to float once and scaled. No decoded row is written, unlike Decode + Dot. The kernels are generic over the sdot form
// (IIntDotSdotOps: neondot, the neon widening form, an SSSE3 emulation for x86 tests); the float order is the same for every form.
internal static unsafe partial class IntDot
{
    private const int SdotNone = 0;
    private const int SdotNeonDot = 1;
    private const int SdotNeonWiden = 2;
    private const int SdotEmulated = 3;
    private const int SdotV128 = 4;

    /// <summary>
    /// The fused sdot form this process uses: the Arm64 forms on <c>neon</c> / <c>neondot</c>, <see cref="IntDotSdotV128"/> on the generic
    /// <c>v128</c> tier without SSSE3 (WebAssembly, SSE2-only x86; #2124), else <see cref="SdotNone"/> unless the SSSE3 emulation is switched on.
    /// </summary>
    private static readonly int s_sdotKind = SelectSdotKind();

    /// <summary>Whether <paramref name="f"/> has an Arm64 fused dot (<see cref="FusedDotSdot{TOps}"/>).</summary>
    public static bool HasSdotFusedDot(WeightFormat f) =>
        f is WeightFormat.Q8_0 or WeightFormat.Q4_0 or WeightFormat.Q5_0 or WeightFormat.Q4_K or WeightFormat.Q6_K or WeightFormat.Q4_1
            or WeightFormat.Q5_1 or WeightFormat.Q5_K or WeightFormat.IQ4_NL or WeightFormat.IQ4_XS or WeightFormat.Q4_1_G64;

    /// <summary>Whether this process runs the sdot-form fused dots (the <c>neon</c> / <c>neondot</c> tiers, their x86 emulation, <see cref="IntDotSdotV128"/>).</summary>
    public static bool UsesSdotFusedDot => s_sdotKind != SdotNone;

    /// <summary>Whether this process runs the fused dots on <see cref="IntDotSdotV128"/> (WebAssembly, the generic 128-bit tier without SSSE3).</summary>
    public static bool UsesPairDotForm => s_sdotKind == SdotV128;

    /// <summary>
    /// Dot product of one weight row in format <paramref name="f"/> (<see cref="HasSdotFusedDot"/>) with a quantized activation row,
    /// decoded in registers and multiplied by the sdot form <typeparamref name="TOps"/>.
    /// </summary>
    /// <param name="f">The weight format.</param>
    /// <param name="row">The weight row, <paramref name="k"/> values.</param>
    /// <param name="x">The activation row.</param>
    /// <param name="k">Row length, a multiple of the format's block (32; 64 for Q4_1_G64; 256 for Q4_K / Q5_K / Q6_K / IQ4_XS).</param>
    public static float FusedDotSdot<TOps>(WeightFormat f, byte* row, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps => f switch
        {
            WeightFormat.Q8_0 => DotQ8_0Sdot<TOps>(row, x, k),
            WeightFormat.Q4_0 => DotQ4_0Sdot<TOps>(row, x, k),
            WeightFormat.Q5_0 => DotQ5_0Sdot<TOps>(row, x, k),
            WeightFormat.Q4_K => DotQ4KSdot<TOps>(row, x, k),
            WeightFormat.Q6_K => DotQ6KSdot<TOps>(row, x, k),
            WeightFormat.Q4_1 => DotBlocks32Sdot<TOps, Q4_1SdotBlock>(row, x, k),
            WeightFormat.Q4_1_G64 => DotQ4_1G64Sdot<TOps>(row, x, k),
            WeightFormat.Q5_1 => DotQ5_1Sdot<TOps>(row, x, k),
            WeightFormat.IQ4_NL => DotBlocks32Sdot<TOps, Iq4NlSdotBlock>(row, x, k),
            WeightFormat.Q5_K => DotQ5KSdot<TOps>(row, x, k),
            WeightFormat.IQ4_XS => DotIq4XsSdot<TOps>(row, x, k),
            _ => throw new NotSupportedException($"{f} has no Arm64 fused integer dot."),
        };

    /// <summary>
    /// <see cref="FusedDotSdot{TOps}"/> of two rows (any <see cref="HasSdotFusedDot"/> format) with one activation row in one pass: the
    /// activation codes and scales loaded once for both rows, each result the same bit for bit as alone.
    /// </summary>
    public static void FusedDot2Sdot<TOps>(WeightFormat f, byte* row0, byte* row1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
    {
        switch (f)
        {
            case WeightFormat.Q8_0:
                DotQ8_0Sdotx2<TOps>(row0, row1, x, k, out r0, out r1);
                break;
            case WeightFormat.Q4_0:
                DotQ4_0Sdotx2<TOps>(row0, row1, x, k, out r0, out r1);
                break;
            case WeightFormat.Q5_0:
                DotQ5_0Sdotx2<TOps>(row0, row1, x, k, out r0, out r1);
                break;
            case WeightFormat.Q4_K:
                DotQ4KSdotx2<TOps>(row0, row1, x, k, out r0, out r1);
                break;
            case WeightFormat.Q6_K:
                DotQ6KSdotx2<TOps>(row0, row1, x, k, out r0, out r1);
                break;
            case WeightFormat.Q4_1:
                DotBlocks32Sdotx2<TOps, Q4_1SdotBlock>(row0, row1, x, k, out r0, out r1);
                break;
            case WeightFormat.Q4_1_G64:
                DotQ4_1G64Sdotx2<TOps>(row0, row1, x, k, out r0, out r1);
                break;
            case WeightFormat.Q5_1:
                DotQ5_1Sdotx2<TOps>(row0, row1, x, k, out r0, out r1);
                break;
            case WeightFormat.IQ4_NL:
                DotBlocks32Sdotx2<TOps, Iq4NlSdotBlock>(row0, row1, x, k, out r0, out r1);
                break;
            case WeightFormat.Q5_K:
                DotQ5KSdotx2<TOps>(row0, row1, x, k, out r0, out r1);
                break;
            case WeightFormat.IQ4_XS:
                DotIq4XsSdotx2<TOps>(row0, row1, x, k, out r0, out r1);
                break;
            default:
                throw new NotSupportedException($"{f} has no two-row Arm64 fused integer dot.");
        }
    }

    /// <summary><see cref="FusedDotSdot{TOps}"/> on this process's sdot form (<see cref="UsesSdotFusedDot"/>).</summary>
    private static float FusedDotSdotHost(WeightFormat f, byte* row, Q8Row x, int k) => s_sdotKind switch
    {
        SdotNeonDot => FusedDotSdot<IntDotSdotNeon>(f, row, x, k),
        SdotNeonWiden => FusedDotSdot<IntDotSdotWidenNeon>(f, row, x, k),
        SdotV128 => FusedDotSdot<IntDotSdotV128>(f, row, x, k),
        _ => FusedDotSdot<IntDotSdotSsse3>(f, row, x, k),
    };

    /// <summary><see cref="FusedDot2Sdot{TOps}"/> on this process's sdot form.</summary>
    private static void FusedDot2SdotHost(WeightFormat f, byte* row0, byte* row1, Q8Row x, int k, out float r0, out float r1)
    {
        switch (s_sdotKind)
        {
            case SdotNeonDot:
                FusedDot2Sdot<IntDotSdotNeon>(f, row0, row1, x, k, out r0, out r1);
                break;
            case SdotNeonWiden:
                FusedDot2Sdot<IntDotSdotWidenNeon>(f, row0, row1, x, k, out r0, out r1);
                break;
            case SdotV128:
                FusedDot2Sdot<IntDotSdotV128>(f, row0, row1, x, k, out r0, out r1);
                break;
            default:
                FusedDot2Sdot<IntDotSdotSsse3>(f, row0, row1, x, k, out r0, out r1);
                break;
        }
    }

    private static int SelectSdotKind()
    {
        if (CpuIsa.UseNeonDot && Dp.IsSupported)
        {
            return SdotNeonDot;
        }

        if (CpuIsa.UseNeon && AdvSimd.Arm64.IsSupported)
        {
            return SdotNeonWiden;
        }

        // The emulation runs on the v128 tier only (slow; for checking the Arm64 kernels' logic end to end on x86).
        if (FeatureToggles.ReadBool("SHARPLIGHT_CPU_INT_DOT_EMULATE_SDOT") is true && Ssse3.IsSupported
            && Vector128.IsHardwareAccelerated && CpuIsa.Level == CpuIsaLevel.Vector128)
        {
            return SdotEmulated;
        }

        // The generic 128-bit tier without SSSE3 (WebAssembly SIMD128, an x86 host without SSSE3 or capped by DOTNET_EnableSSSE3=0):
        // widening 16-bit pair dots (#2124). With SSSE3 the tier keeps Decode + DotSsse3.
        if (CpuIsa.Level == CpuIsaLevel.Vector128 && !Ssse3.IsSupported && IntDotSdotV128.IsSupported)
        {
            return SdotV128;
        }

        return SdotNone;
    }

    /// <summary>The activation scale of 32-value block <paramref name="blk"/> in all four lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> BlockScale(Q8Row x, int blk) => Vector128.Load(x.LaneScales + 8 * blk);

    /// <summary>Q8_0 { f16 d; i8 q[32] }: the stored codes are the signed weights; two blocks per iteration on their own accumulators.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float DotQ8_0Sdot<TOps>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps
    {
        var acc0 = Vector128<float>.Zero;
        var acc1 = Vector128<float>.Zero;
        int blocks = k / BlockSize;
        int blk = 0;
        for (; blk + 2 <= blocks; blk += 2, p += 68)
        {
            acc0 = Q8_0BlockSdot<TOps>(p, x, blk, acc0);
            acc1 = Q8_0BlockSdot<TOps>(p + 34, x, blk + 1, acc1);
        }

        if (blk < blocks)
        {
            acc0 = Q8_0BlockSdot<TOps>(p, x, blk, acc0);
        }

        return Vector128.Sum(acc0 + acc1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Q8_0BlockSdot<TOps>(byte* p, Q8Row x, int blk, Vector128<float> acc)
        where TOps : struct, IIntDotSdotOps
    {
        sbyte* q = x.Q + BlockSize * blk;
        return Q8_0BlockSdot<TOps>(p, Vector128.Load(q), Vector128.Load(q + 16), BlockScale(x, blk), acc);
    }

    /// <summary>One Q8_0 block against activation codes <paramref name="qa"/>, <paramref name="qb"/> with lane scale <paramref name="xs"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Q8_0BlockSdot<TOps>(byte* p, Vector128<sbyte> qa, Vector128<sbyte> qb, Vector128<float> xs, Vector128<float> acc)
        where TOps : struct, IIntDotSdotOps
    {
        var lanes = TOps.Dot(Vector128<int>.Zero, Vector128.Load((sbyte*)p + 2), qa);
        lanes = TOps.Dot(lanes, Vector128.Load((sbyte*)p + 18), qb);
        return Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(lanes), xs * Quant.H(p), acc);
    }

    /// <summary>Two rows of <see cref="DotQ8_0Sdot{TOps}"/> in one pass: the activation codes and scales loaded once per block pair, each row on its own two accumulators as alone.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotQ8_0Sdotx2<TOps>(byte* p0, byte* p1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
    {
        var acc00 = Vector128<float>.Zero;
        var acc01 = Vector128<float>.Zero;
        var acc10 = Vector128<float>.Zero;
        var acc11 = Vector128<float>.Zero;
        int blocks = k / BlockSize;
        int blk = 0;
        for (; blk + 2 <= blocks; blk += 2, p0 += 68, p1 += 68)
        {
            sbyte* q = x.Q + BlockSize * blk;
            var qa = Vector128.Load(q);
            var qb = Vector128.Load(q + 16);
            var qc = Vector128.Load(q + 32);
            var qd = Vector128.Load(q + 48);
            var s0 = BlockScale(x, blk);
            var s1 = BlockScale(x, blk + 1);
            acc00 = Q8_0BlockSdot<TOps>(p0, qa, qb, s0, acc00);
            acc10 = Q8_0BlockSdot<TOps>(p1, qa, qb, s0, acc10);
            acc01 = Q8_0BlockSdot<TOps>(p0 + 34, qc, qd, s1, acc01);
            acc11 = Q8_0BlockSdot<TOps>(p1 + 34, qc, qd, s1, acc11);
        }

        if (blk < blocks)
        {
            sbyte* q = x.Q + BlockSize * blk;
            var qa = Vector128.Load(q);
            var qb = Vector128.Load(q + 16);
            var s0 = BlockScale(x, blk);
            acc00 = Q8_0BlockSdot<TOps>(p0, qa, qb, s0, acc00);
            acc10 = Q8_0BlockSdot<TOps>(p1, qa, qb, s0, acc10);
        }

        r0 = Vector128.Sum(acc00 + acc01);
        r1 = Vector128.Sum(acc10 + acc11);
    }

    /// <summary>Q4_0 { f16 d; u8 qs[16] }: low nibbles are values 0..15, high nibbles 16..31, the weights q - 8.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float DotQ4_0Sdot<TOps>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps
    {
        var acc0 = Vector128<float>.Zero;
        var acc1 = Vector128<float>.Zero;
        int blocks = k / BlockSize;
        int blk = 0;
        for (; blk + 2 <= blocks; blk += 2, p += 36)
        {
            acc0 = Q4_0BlockSdot<TOps>(p, x, blk, acc0);
            acc1 = Q4_0BlockSdot<TOps>(p + 18, x, blk + 1, acc1);
        }

        if (blk < blocks)
        {
            acc0 = Q4_0BlockSdot<TOps>(p, x, blk, acc0);
        }

        return Vector128.Sum(acc0 + acc1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Q4_0BlockSdot<TOps>(byte* p, Q8Row x, int blk, Vector128<float> acc)
        where TOps : struct, IIntDotSdotOps
    {
        sbyte* q = x.Q + BlockSize * blk;
        return Q4_0BlockSdot<TOps>(p, Vector128.Load(q), Vector128.Load(q + 16), BlockScale(x, blk), acc);
    }

    /// <summary>One Q4_0 block against activation codes <paramref name="qa"/>, <paramref name="qb"/> with lane scale <paramref name="xs"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Q4_0BlockSdot<TOps>(byte* p, Vector128<sbyte> qa, Vector128<sbyte> qb, Vector128<float> xs, Vector128<float> acc)
        where TOps : struct, IIntDotSdotOps
    {
        var mask = Vector128.Create((byte)0x0F);
        var eight = Vector128.Create((sbyte)8);
        var bits = Vector128.Load(p + 2);
        var w0 = (bits & mask).AsSByte() - eight;
        var w1 = Vector128.ShiftRightLogical(bits, 4).AsSByte() - eight;
        var lanes = TOps.Dot(TOps.Dot(Vector128<int>.Zero, w0, qa), w1, qb);
        return Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(lanes), xs * Quant.H(p), acc);
    }

    /// <summary>Two rows of <see cref="DotQ4_0Sdot{TOps}"/> in one pass: the activation codes and scales loaded once per block pair, each row on its own two accumulators as alone.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotQ4_0Sdotx2<TOps>(byte* p0, byte* p1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
    {
        var acc00 = Vector128<float>.Zero;
        var acc01 = Vector128<float>.Zero;
        var acc10 = Vector128<float>.Zero;
        var acc11 = Vector128<float>.Zero;
        int blocks = k / BlockSize;
        int blk = 0;
        for (; blk + 2 <= blocks; blk += 2, p0 += 36, p1 += 36)
        {
            sbyte* q = x.Q + BlockSize * blk;
            var qa = Vector128.Load(q);
            var qb = Vector128.Load(q + 16);
            var qc = Vector128.Load(q + 32);
            var qd = Vector128.Load(q + 48);
            var s0 = BlockScale(x, blk);
            var s1 = BlockScale(x, blk + 1);
            acc00 = Q4_0BlockSdot<TOps>(p0, qa, qb, s0, acc00);
            acc10 = Q4_0BlockSdot<TOps>(p1, qa, qb, s0, acc10);
            acc01 = Q4_0BlockSdot<TOps>(p0 + 18, qc, qd, s1, acc01);
            acc11 = Q4_0BlockSdot<TOps>(p1 + 18, qc, qd, s1, acc11);
        }

        if (blk < blocks)
        {
            sbyte* q = x.Q + BlockSize * blk;
            var qa = Vector128.Load(q);
            var qb = Vector128.Load(q + 16);
            var s0 = BlockScale(x, blk);
            acc00 = Q4_0BlockSdot<TOps>(p0, qa, qb, s0, acc00);
            acc10 = Q4_0BlockSdot<TOps>(p1, qa, qb, s0, acc10);
        }

        r0 = Vector128.Sum(acc00 + acc01);
        r1 = Vector128.Sum(acc10 + acc11);
    }

    /// <summary>
    /// Q5_0 { f16 d; u32 qh; u8 qs[16] }: the nibbles minus 16 where the fifth bit of qh is clear (llama.cpp's
    /// <c>ggml_vec_dot_q5_0_q8_0</c>), i.e. the weights q - 16. The fifth-bit spread is the register form <see cref="Q5SpreadCompare"/>
    /// on the <c>sdot</c> forms and the offset table <see cref="Q5SpreadTable"/> on the widening <c>neon</c> form, the faster one of each
    /// on the Neoverse N2 and the M1 (#342, benchmarks §181: <c>neondot</c> 1.3x / 2.2x, <c>neon</c> 1.2x / 1.1x the other);
    /// <c>SHARPLIGHT_CPU_Q5_SPREAD=table|cmtst</c> forces one on every form.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotQ5_0Sdot<TOps>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps => UsesQ5SpreadCompare<TOps>()
            ? DotQ5_0Sdot<TOps, Q5SpreadCompare>(p, x, k)
            : DotQ5_0Sdot<TOps, Q5SpreadTable>(p, x, k);

    /// <summary>Whether the Q5_0 / Q5_1 dots of form <typeparamref name="TOps"/> take <see cref="Q5SpreadCompare"/> (else <see cref="Q5SpreadTable"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool UsesQ5SpreadCompare<TOps>()
        where TOps : struct, IIntDotSdotOps => s_q5Spread ?? typeof(TOps) != typeof(IntDotSdotWidenNeon);

    /// <summary>
    /// <c>SHARPLIGHT_CPU_Q5_SPREAD</c>: <c>cmtst</c> = true (<see cref="Q5SpreadCompare"/> on every form), <c>table</c> = false
    /// (<see cref="Q5SpreadTable"/> on every form), unset = null (per form, see <see cref="DotQ5_0Sdot{TOps}"/>; A/B, #326 / #342; Q5_1 alike, #348).
    /// </summary>
    private static readonly bool? s_q5Spread = FeatureToggles.Read("SHARPLIGHT_CPU_Q5_SPREAD") switch
    {
        "cmtst" => true,
        "table" => false,
        _ => null,
    };

    /// <summary><see cref="DotQ5_0Sdot{TOps}"/> with the fifth-bit spread <typeparamref name="TSpread"/> (every spread gives the same bits).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float DotQ5_0Sdot<TOps, TSpread>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps
        where TSpread : struct, IQ5Spread
    {
        var acc0 = Vector128<float>.Zero;
        var acc1 = Vector128<float>.Zero;
        int blocks = k / BlockSize;
        int blk = 0;
        for (; blk + 2 <= blocks; blk += 2, p += 44)
        {
            acc0 = Q5_0BlockSdot<TOps, TSpread>(p, x, blk, acc0);
            acc1 = Q5_0BlockSdot<TOps, TSpread>(p + 22, x, blk + 1, acc1);
        }

        if (blk < blocks)
        {
            acc0 = Q5_0BlockSdot<TOps, TSpread>(p, x, blk, acc0);
        }

        return Vector128.Sum(acc0 + acc1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Q5_0BlockSdot<TOps, TSpread>(byte* p, Q8Row x, int blk, Vector128<float> acc)
        where TOps : struct, IIntDotSdotOps
        where TSpread : struct, IQ5Spread
    {
        sbyte* q = x.Q + BlockSize * blk;
        return Q5_0BlockSdot<TOps, TSpread>(p, Vector128.Load(q), Vector128.Load(q + 16), BlockScale(x, blk), acc);
    }

    /// <summary>One Q5_0 block against activation codes <paramref name="qa"/>, <paramref name="qb"/> with lane scale <paramref name="xs"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Q5_0BlockSdot<TOps, TSpread>(byte* p, Vector128<sbyte> qa, Vector128<sbyte> qb, Vector128<float> xs, Vector128<float> acc)
        where TOps : struct, IIntDotSdotOps
        where TSpread : struct, IQ5Spread
    {
        var mask = Vector128.Create((byte)0x0F);
        TSpread.Spread(p + 2, out var offLow, out var offHigh);
        var bits = Vector128.Load(p + 6);
        var w0 = (bits & mask).AsSByte() - offLow;
        var w1 = Vector128.ShiftRightLogical(bits, 4).AsSByte() - offHigh;
        var lanes = TOps.Dot(TOps.Dot(Vector128<int>.Zero, w0, qa), w1, qb);
        return Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(lanes), xs * Quant.H(p), acc);
    }

    /// <summary>Two rows of <see cref="DotQ5_0Sdot{TOps}"/> in one pass (the same spread as one row).</summary>
    private static void DotQ5_0Sdotx2<TOps>(byte* p0, byte* p1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
    {
        if (UsesQ5SpreadCompare<TOps>())
        {
            DotQ5_0Sdotx2<TOps, Q5SpreadCompare>(p0, p1, x, k, out r0, out r1);
        }
        else
        {
            DotQ5_0Sdotx2<TOps, Q5SpreadTable>(p0, p1, x, k, out r0, out r1);
        }
    }

    /// <summary>
    /// Two rows of <see cref="DotQ5_0Sdot{TOps, TSpread}"/> in one pass: the activation codes and scales loaded once per block pair, each
    /// row on its own two accumulators as alone.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotQ5_0Sdotx2<TOps, TSpread>(byte* p0, byte* p1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
        where TSpread : struct, IQ5Spread
    {
        var acc00 = Vector128<float>.Zero;
        var acc01 = Vector128<float>.Zero;
        var acc10 = Vector128<float>.Zero;
        var acc11 = Vector128<float>.Zero;
        int blocks = k / BlockSize;
        int blk = 0;
        for (; blk + 2 <= blocks; blk += 2, p0 += 44, p1 += 44)
        {
            sbyte* q = x.Q + BlockSize * blk;
            var qa = Vector128.Load(q);
            var qb = Vector128.Load(q + 16);
            var qc = Vector128.Load(q + 32);
            var qd = Vector128.Load(q + 48);
            var s0 = BlockScale(x, blk);
            var s1 = BlockScale(x, blk + 1);
            acc00 = Q5_0BlockSdot<TOps, TSpread>(p0, qa, qb, s0, acc00);
            acc10 = Q5_0BlockSdot<TOps, TSpread>(p1, qa, qb, s0, acc10);
            acc01 = Q5_0BlockSdot<TOps, TSpread>(p0 + 22, qc, qd, s1, acc01);
            acc11 = Q5_0BlockSdot<TOps, TSpread>(p1 + 22, qc, qd, s1, acc11);
        }

        if (blk < blocks)
        {
            sbyte* q = x.Q + BlockSize * blk;
            var qa = Vector128.Load(q);
            var qb = Vector128.Load(q + 16);
            var s0 = BlockScale(x, blk);
            acc00 = Q5_0BlockSdot<TOps, TSpread>(p0, qa, qb, s0, acc00);
            acc10 = Q5_0BlockSdot<TOps, TSpread>(p1, qa, qb, s0, acc10);
        }

        r0 = Vector128.Sum(acc00 + acc01);
        r1 = Vector128.Sum(acc10 + acc11);
    }

    /// <summary>
    /// Q4_K { f16 d; f16 dmin; u8 scales[12]; u8 qs[128] } per 256 values: per 32-value sub-block the codes (0..15) times the activations
    /// by sdot, times the sub-block's 6-bit scale in int32, converted and scaled by the activation scale, by d once per 256 values; the
    /// mins term dmin * m * sum(x) from the activation row's group sums.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float DotQ4KSdot<TOps>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps
    {
        var total = Vector128<float>.Zero;
        var mins = Vector128<float>.Zero;
        for (int blk = 0; blk < k / 256; blk++)
        {
            Q4KBlockSdot<TOps>(p + blk * 144, x, blk, ref total, ref mins);
        }

        return Vector128.Sum(total - mins);
    }

    /// <summary>Two rows of <see cref="DotQ4KSdot{TOps}"/> in one pass (each row's arithmetic as alone).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotQ4KSdotx2<TOps>(byte* p0, byte* p1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
    {
        var total0 = Vector128<float>.Zero;
        var mins0 = Vector128<float>.Zero;
        var total1 = Vector128<float>.Zero;
        var mins1 = Vector128<float>.Zero;
        for (int blk = 0; blk < k / 256; blk++)
        {
            Q4KBlockSdot<TOps>(p0 + blk * 144, x, blk, ref total0, ref mins0);
            Q4KBlockSdot<TOps>(p1 + blk * 144, x, blk, ref total1, ref mins1);
        }

        r0 = Vector128.Sum(total0 - mins0);
        r1 = Vector128.Sum(total1 - mins1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Q4KBlockSdot<TOps>(byte* p, Q8Row x, int blk, ref Vector128<float> total, ref Vector128<float> mins)
        where TOps : struct, IIntDotSdotOps
    {
        var mask = Vector128.Create((byte)0x0F);
        sbyte* q = x.Q + blk * 256;
        float* laneScales = x.LaneScales + blk * 64;
        float d = Quant.H(p);
        KMinsSdot(p, x.GroupSums + blk * 16, ref mins, out ulong scaleBytes);

        byte* qs = p + 16;
        var acc0 = Vector128<float>.Zero;
        var acc1 = Vector128<float>.Zero;
        for (int j = 0; j < 4; j++, qs += 32, q += 64, laneScales += 16, scaleBytes >>= 16)
        {
            // 32 code bytes: the low nibbles are sub-block 2j, the high nibbles sub-block 2j + 1.
            var b0 = Vector128.Load(qs);
            var b1 = Vector128.Load(qs + 16);
            var lanes0 = TOps.Dot(TOps.Dot(Vector128<int>.Zero, (b0 & mask).AsSByte(), Vector128.Load(q)), (b1 & mask).AsSByte(), Vector128.Load(q + 16));
            var lanes1 = TOps.Dot(TOps.Dot(Vector128<int>.Zero, Vector128.ShiftRightLogical(b0, 4).AsSByte(), Vector128.Load(q + 32)),
                Vector128.ShiftRightLogical(b1, 4).AsSByte(), Vector128.Load(q + 48));
            int sc0 = (int)(scaleBytes & 0xFF);
            int sc1 = (int)((scaleBytes >> 8) & 0xFF);
            acc0 = Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(lanes0 * sc0), Vector128.Load(laneScales), acc0);
            acc1 = Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(lanes1 * sc1), Vector128.Load(laneScales + 8), acc1);
        }

        total = Vec128.FusedMultiplyAdd(acc0 + acc1, Vector128.Create(d), total);
    }

    /// <summary>
    /// The mins term of a Q4_K / Q5_K block at <paramref name="p"/> (dmin * m * sum(x) per 16-value group from the activation row's group
    /// sums <paramref name="groupSums"/>) added to <paramref name="mins"/>; <paramref name="scaleBytes"/> the eight 6-bit sub-block scales.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void KMinsSdot(byte* p, float* groupSums, ref Vector128<float> mins, out ulong scaleBytes)
    {
        float dmin = Quant.H(p + 2);
        KScales(p + 4, out scaleBytes, out ulong minBytes);

        // The mins term per 16-value group: sub-block j's min for groups 2j and 2j + 1.
        var minPairs = Vector128.Shuffle(Vector128.CreateScalar(minBytes).AsByte(),
            Vector128.Create((byte)0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7));
        var m03 = Vector128.WidenLower(minPairs);
        var m47 = Vector128.WidenUpper(minPairs);
        var m = Vector128.ConvertToSingle(Vector128.WidenLower(m03).AsInt32()) * Vector128.Load(groupSums);
        m = Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(Vector128.WidenUpper(m03).AsInt32()), Vector128.Load(groupSums + 4), m);
        m = Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(Vector128.WidenLower(m47).AsInt32()), Vector128.Load(groupSums + 8), m);
        m = Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(Vector128.WidenUpper(m47).AsInt32()), Vector128.Load(groupSums + 12), m);
        mins = Vec128.FusedMultiplyAdd(m, Vector128.Create(dmin), mins);
    }

    /// <summary>
    /// Q6_K { u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d } per 256 values: the 6-bit codes minus 32 as signed weights, per 16-value group
    /// sdot times the group's scale in int32, both groups of 32 values converted once and scaled by the activation scale, by d once per
    /// 256 values.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float DotQ6KSdot<TOps>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps
    {
        var total = Vector128<float>.Zero;
        for (int blk = 0; blk < k / 256; blk++)
        {
            total = Q6KBlockSdot<TOps>(p + blk * 210, x, blk, total);
        }

        return Vector128.Sum(total);
    }

    /// <summary>Two rows of <see cref="DotQ6KSdot{TOps}"/> in one pass (each row's arithmetic as alone).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotQ6KSdotx2<TOps>(byte* p0, byte* p1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
    {
        var total0 = Vector128<float>.Zero;
        var total1 = Vector128<float>.Zero;
        for (int blk = 0; blk < k / 256; blk++)
        {
            total0 = Q6KBlockSdot<TOps>(p0 + blk * 210, x, blk, total0);
            total1 = Q6KBlockSdot<TOps>(p1 + blk * 210, x, blk, total1);
        }

        r0 = Vector128.Sum(total0);
        r1 = Vector128.Sum(total1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Q6KBlockSdot<TOps>(byte* p, Q8Row x, int blk, Vector128<float> total)
        where TOps : struct, IIntDotSdotOps
    {
        float d = Quant.H(p + 208);
        sbyte* sc = (sbyte*)(p + 192);
        var acc0 = Vector128<float>.Zero;
        var acc1 = Vector128<float>.Zero;
        for (int n = 0; n < 2; n++)
        {
            byte* ql = p + 64 * n;
            byte* qh = p + 128 + 32 * n;
            sbyte* q = x.Q + blk * 256 + 128 * n;
            float* laneScales = x.LaneScales + blk * 64 + 32 * n;
            sbyte* s = sc + 8 * n;
            var qa0 = Vector128.Load(ql);
            var qa1 = Vector128.Load(ql + 16);
            var qb0 = Vector128.Load(ql + 32);
            var qb1 = Vector128.Load(ql + 48);
            var qq0 = Vector128.Load(qh);
            var qq1 = Vector128.Load(qh + 16);
            // Values 0-31 (groups 0, 1), 32-63 (2, 3), 64-95 (4, 5) and 96-127 (6, 7) of these 128: one activation scale each.
            acc0 = Q6KPartSdot<TOps>(Q6KLow(qa0, Vector128.ShiftLeft(qq0, 4)), Q6KLow(qa1, Vector128.ShiftLeft(qq1, 4)), q, s[0], s[1], laneScales, acc0);
            acc1 = Q6KPartSdot<TOps>(Q6KLow(qb0, Vector128.ShiftLeft(qq0, 2)), Q6KLow(qb1, Vector128.ShiftLeft(qq1, 2)), q + 32, s[2], s[3], laneScales + 8, acc1);
            acc0 = Q6KPartSdot<TOps>(Q6KHigh(qa0, qq0), Q6KHigh(qa1, qq1), q + 64, s[4], s[5], laneScales + 16, acc0);
            acc1 = Q6KPartSdot<TOps>(Q6KHigh(qb0, Vector128.ShiftRightLogical(qq0, 2)), Q6KHigh(qb1, Vector128.ShiftRightLogical(qq1, 2)), q + 96, s[6], s[7],
                laneScales + 24, acc1);
        }

        return Vec128.FusedMultiplyAdd(acc0 + acc1, Vector128.Create(d), total);
    }

    /// <summary>Low nibbles of <paramref name="ql"/> with bits 4-5 of <paramref name="high"/> (the qh pair already shifted there), minus 32.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<sbyte> Q6KLow(Vector128<byte> ql, Vector128<byte> high) =>
        ((ql & Vector128.Create((byte)0x0F)) | (high & Vector128.Create((byte)0x30))).AsSByte() - Vector128.Create((sbyte)32);

    /// <summary>High nibbles of <paramref name="ql"/> with bits 4-5 of <paramref name="high"/>, minus 32.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<sbyte> Q6KHigh(Vector128<byte> ql, Vector128<byte> high) =>
        (Vector128.ShiftRightLogical(ql, 4) | (high & Vector128.Create((byte)0x30))).AsSByte() - Vector128.Create((sbyte)32);

    /// <summary>32 values of a Q6_K block: two 16-value groups' sdot lanes weighted by their scales in int32, converted and scaled once.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Q6KPartSdot<TOps>(Vector128<sbyte> w0, Vector128<sbyte> w1, sbyte* q, int s0, int s1, float* laneScales, Vector128<float> acc)
        where TOps : struct, IIntDotSdotOps
    {
        var lanes = TOps.Dot(Vector128<int>.Zero, w0, Vector128.Load(q)) * s0 + TOps.Dot(Vector128<int>.Zero, w1, Vector128.Load(q + 16)) * s1;
        return Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(lanes), Vector128.Load(laneScales), acc);
    }
}
