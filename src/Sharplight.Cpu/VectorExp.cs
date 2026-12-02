using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// e^x of float lanes: Cephes' <c>expf</c> (x = n ln 2 + r with |r| ≤ ln 2 / 2, a degree-6 polynomial for e^r, 2^n from the exponent bits),
/// within 2 ulp of the exact value over the normal range. The runtime's <c>Vector256.Exp</c> takes ~27 ns per value on AVX2 hosts (it runs
/// scalar), which made every SiLU, sigmoid and softmax of the CPU kernels slower than the products around them.
/// </summary>
/// <remarks>Results below e^-87.3 flush to zero; above e^88.72 they are +∞; NaN stays NaN.</remarks>
internal static class VectorExp
{
    private const float Log2E = 1.44269504088896341f;
    private const float Ln2High = 0.693359375f;
    private const float Ln2Low = -2.12194440e-4f;
    private const float Lowest = -87.3365448f;
    private const float Highest = 88.7228394f;
    private const float P0 = 1.9875691500e-4f;
    private const float P1 = 1.3981999507e-3f;
    private const float P2 = 8.3334519073e-3f;
    private const float P3 = 4.1665795894e-2f;
    private const float P4 = 1.6666665459e-1f;
    private const float P5 = 5.0000001201e-1f;

    // ExpNonPositive: e^r on r in [-ln 2 / 2, ln 2 / 2], degree-5 minimax for the relative error (the 2^f fit of [-1/2, 1/2] rescaled: 7.5e-8, 2.1e-7 with f32 steps).
    private const float Q0 = 1.000000119e+00f;
    private const float Q1 = 9.999996424e-01f;
    private const float Q2 = 4.999889731e-01f;
    private const float Q3 = 1.666757464e-01f;
    private const float Q4 = 4.191537946e-02f;
    private const float Q5 = 8.297655731e-03f;

    /// <summary>-127 ln 2: the lowest x <see cref="ExpNonPositive(Vector512{float})"/> evaluates, where n = -127 gives the scale 0.</summary>
    private const float LowestNonPositive = -88.0296936f;

    /// <summary>1.5 * 2^23 + 127: adding it rounds x log2(e) to the integer n and leaves n + 127 in the low mantissa bits.</summary>
    private const float Shifter = 12583039f;

    /// <summary>
    /// e^x of one value: lane 0 of <see cref="Exp(Vector128{float})"/>. The CPU kernels' scalar softmax / activation paths call this
    /// instead of <c>MathF.Exp</c>, which a NativeAOT build takes from the C library's libm: glibc, Android 15's bionic and termux-docker's
    /// older bionic round some inputs differently, which moved an x64 Android run's greedy ids at the same tier (#1014, #1019). Within
    /// 2 ulp like the vector form, the same bits on every OS of an instruction set (fused multiply-adds with FMA3 / NEON, separate on SSE).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Exp(float x) => Exp(Vector128.CreateScalar(x)).ToScalar();

    /// <summary>e^x of eight lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Exp(Vector256<float> x)
    {
        var clamped = Vector256.MinNative(Vector256.MaxNative(x, Vector256.Create(Lowest)), Vector256.Create(Highest));
        var n = Vector256.Round(clamped * Log2E);
        var r = Vector256.FusedMultiplyAdd(n, Vector256.Create(-Ln2Low), Vector256.FusedMultiplyAdd(n, Vector256.Create(-Ln2High), clamped));
        var p = Vector256.FusedMultiplyAdd(Vector256.Create(P0), r, Vector256.Create(P1));
        p = Vector256.FusedMultiplyAdd(p, r, Vector256.Create(P2));
        p = Vector256.FusedMultiplyAdd(p, r, Vector256.Create(P3));
        p = Vector256.FusedMultiplyAdd(p, r, Vector256.Create(P4));
        p = Vector256.FusedMultiplyAdd(p, r, Vector256.Create(P5));
        p = Vector256.FusedMultiplyAdd(p, r * r, r + Vector256<float>.One);
        // 2^n for n in [-126, 128]: n = 128 only at the top of the range, as two factors so the exponent stays in range.
        var exponents = Vector256.ConvertToInt32(n);
        var bias = Vector256.Create(127);
        var half = exponents >> 1;
        var scaleHigh = ((half + bias) << 23).AsSingle();
        var scaleLow = ((exponents - half + bias) << 23).AsSingle();
        var result = p * scaleHigh * scaleLow;
        result = Vector256.ConditionalSelect(Vector256.LessThan(x, Vector256.Create(Lowest)), Vector256<float>.Zero, result);
        result = Vector256.ConditionalSelect(Vector256.GreaterThan(x, Vector256.Create(Highest)), Vector256.Create(float.PositiveInfinity), result);
        return Vector256.ConditionalSelect(Vector256.Equals(x, x), result, x);
    }

    /// <summary>
    /// e^x of four lanes. The multiply-adds are fused with FMA3 / NEON and separate on an SSE-only host (<see cref="Vec128.MultiplyAdd"/>;
    /// the split ln 2 keeps n * Ln2High exact either way).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Exp(Vector128<float> x)
    {
        var clamped = Vector128.MinNative(Vector128.MaxNative(x, Vector128.Create(Lowest)), Vector128.Create(Highest));
        var n = Vector128.Round(clamped * Log2E);
        var r = Vec128.MultiplyAdd(n, Vector128.Create(-Ln2Low), Vec128.MultiplyAdd(n, Vector128.Create(-Ln2High), clamped));
        var p = Vec128.MultiplyAdd(Vector128.Create(P0), r, Vector128.Create(P1));
        p = Vec128.MultiplyAdd(p, r, Vector128.Create(P2));
        p = Vec128.MultiplyAdd(p, r, Vector128.Create(P3));
        p = Vec128.MultiplyAdd(p, r, Vector128.Create(P4));
        p = Vec128.MultiplyAdd(p, r, Vector128.Create(P5));
        p = Vec128.MultiplyAdd(p, r * r, r + Vector128<float>.One);
        var exponents = Vector128.ConvertToInt32(n);
        var bias = Vector128.Create(127);
        var half = exponents >> 1;
        var scaleHigh = ((half + bias) << 23).AsSingle();
        var scaleLow = ((exponents - half + bias) << 23).AsSingle();
        var result = p * scaleHigh * scaleLow;
        result = Vector128.ConditionalSelect(Vector128.LessThan(x, Vector128.Create(Lowest)), Vector128<float>.Zero, result);
        result = Vector128.ConditionalSelect(Vector128.GreaterThan(x, Vector128.Create(Highest)), Vector128.Create(float.PositiveInfinity), result);
        return Vector128.ConditionalSelect(Vector128.Equals(x, x), result, x);
    }

    /// <summary>e^x of sixteen lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Exp(Vector512<float> x)
    {
        var clamped = Vector512.MinNative(Vector512.MaxNative(x, Vector512.Create(Lowest)), Vector512.Create(Highest));
        var n = Vector512.Round(clamped * Log2E);
        var r = Vector512.FusedMultiplyAdd(n, Vector512.Create(-Ln2Low), Vector512.FusedMultiplyAdd(n, Vector512.Create(-Ln2High), clamped));
        var p = Vector512.FusedMultiplyAdd(Vector512.Create(P0), r, Vector512.Create(P1));
        p = Vector512.FusedMultiplyAdd(p, r, Vector512.Create(P2));
        p = Vector512.FusedMultiplyAdd(p, r, Vector512.Create(P3));
        p = Vector512.FusedMultiplyAdd(p, r, Vector512.Create(P4));
        p = Vector512.FusedMultiplyAdd(p, r, Vector512.Create(P5));
        p = Vector512.FusedMultiplyAdd(p, r * r, r + Vector512<float>.One);
        var exponents = Vector512.ConvertToInt32(n);
        var bias = Vector512.Create(127);
        var half = exponents >> 1;
        var scaleHigh = ((half + bias) << 23).AsSingle();
        var scaleLow = ((exponents - half + bias) << 23).AsSingle();
        var result = p * scaleHigh * scaleLow;
        result = Vector512.ConditionalSelect(Vector512.LessThan(x, Vector512.Create(Lowest)), Vector512<float>.Zero, result);
        result = Vector512.ConditionalSelect(Vector512.GreaterThan(x, Vector512.Create(Highest)), Vector512.Create(float.PositiveInfinity), result);
        return Vector512.ConditionalSelect(Vector512.Equals(x, x), result, x);
    }

    /// <summary>
    /// e^x of eight lanes for x &lt;= 0 (softmax probabilities of max-shifted scores): x clamped at -127 ln 2, n = round(x log2(e))
    /// by the shifter trick, r = x - n ln 2 (split ln 2, as in <see cref="Exp(Vector256{float})"/>), a degree-5 polynomial for e^r and 2^n
    /// from n + 127 shifted into the exponent. Within 3e-7 relative; results below about e^-87.7 are 0 (denormal from e^-87.34), -∞ gives exactly 0, NaN stays NaN.
    /// About half the instructions of <see cref="Exp(Vector256{float})"/> (no upper range, no select chain).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> ExpNonPositive(Vector256<float> x)
    {
        // The constant is the first operand so that a NaN lane passes through (maxps returns its second operand on NaN).
        var clamped = Vector256.MaxNative(Vector256.Create(LowestNonPositive), x);
        var j = Vector256.FusedMultiplyAdd(clamped, Vector256.Create(Log2E), Vector256.Create(Shifter));
        var n = j - Vector256.Create(Shifter);
        var r = Vector256.FusedMultiplyAdd(n, Vector256.Create(-Ln2Low), Vector256.FusedMultiplyAdd(n, Vector256.Create(-Ln2High), clamped));
        var p = Vector256.FusedMultiplyAdd(Vector256.Create(Q5), r, Vector256.Create(Q4));
        p = Vector256.FusedMultiplyAdd(p, r, Vector256.Create(Q3));
        p = Vector256.FusedMultiplyAdd(p, r, Vector256.Create(Q2));
        p = Vector256.FusedMultiplyAdd(p, r, Vector256.Create(Q1));
        p = Vector256.FusedMultiplyAdd(p, r, Vector256.Create(Q0));
        return p * (j.AsInt32() << 23).AsSingle();
    }

    /// <summary>
    /// e^x of four lanes for x &lt;= 0 (softmax probabilities of max-shifted scores): x clamped at -127 ln 2, n = round(x log2(e))
    /// by the shifter trick, r = x - n ln 2 (split ln 2, as in <see cref="Exp(Vector128{float})"/>), a degree-5 polynomial for e^r and 2^n
    /// from n + 127 shifted into the exponent. Within 3e-7 relative; results below about e^-87.7 are 0 (denormal from e^-87.34), -∞ gives exactly 0, NaN stays NaN.
    /// About half the instructions of <see cref="Exp(Vector128{float})"/> (no upper range, no select chain).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> ExpNonPositive(Vector128<float> x)
    {
        // The constant is the first operand so that a NaN lane passes through (maxps returns its second operand on NaN).
        var clamped = Vector128.MaxNative(Vector128.Create(LowestNonPositive), x);
        var j = Vec128.MultiplyAdd(clamped, Vector128.Create(Log2E), Vector128.Create(Shifter));
        var n = j - Vector128.Create(Shifter);
        var r = Vec128.MultiplyAdd(n, Vector128.Create(-Ln2Low), Vec128.MultiplyAdd(n, Vector128.Create(-Ln2High), clamped));
        var p = Vec128.MultiplyAdd(Vector128.Create(Q5), r, Vector128.Create(Q4));
        p = Vec128.MultiplyAdd(p, r, Vector128.Create(Q3));
        p = Vec128.MultiplyAdd(p, r, Vector128.Create(Q2));
        p = Vec128.MultiplyAdd(p, r, Vector128.Create(Q1));
        p = Vec128.MultiplyAdd(p, r, Vector128.Create(Q0));
        return p * (j.AsInt32() << 23).AsSingle();
    }

    /// <summary>
    /// e^x of sixteen lanes for x &lt;= 0 (softmax probabilities of max-shifted scores): x clamped at -127 ln 2, n = round(x log2(e))
    /// by the shifter trick, r = x - n ln 2 (split ln 2, as in <see cref="Exp(Vector512{float})"/>), a degree-5 polynomial for e^r and 2^n
    /// from n + 127 shifted into the exponent. Within 3e-7 relative; results below about e^-87.7 are 0 (denormal from e^-87.34), -∞ gives exactly 0, NaN stays NaN.
    /// About half the instructions of <see cref="Exp(Vector512{float})"/> (no upper range, no select chain).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> ExpNonPositive(Vector512<float> x)
    {
        // The constant is the first operand so that a NaN lane passes through (maxps returns its second operand on NaN).
        var clamped = Vector512.MaxNative(Vector512.Create(LowestNonPositive), x);
        var j = Vector512.FusedMultiplyAdd(clamped, Vector512.Create(Log2E), Vector512.Create(Shifter));
        var n = j - Vector512.Create(Shifter);
        var r = Vector512.FusedMultiplyAdd(n, Vector512.Create(-Ln2Low), Vector512.FusedMultiplyAdd(n, Vector512.Create(-Ln2High), clamped));
        var p = Vector512.FusedMultiplyAdd(Vector512.Create(Q5), r, Vector512.Create(Q4));
        p = Vector512.FusedMultiplyAdd(p, r, Vector512.Create(Q3));
        p = Vector512.FusedMultiplyAdd(p, r, Vector512.Create(Q2));
        p = Vector512.FusedMultiplyAdd(p, r, Vector512.Create(Q1));
        p = Vector512.FusedMultiplyAdd(p, r, Vector512.Create(Q0));
        return p * (j.AsInt32() << 23).AsSingle();
    }
}
