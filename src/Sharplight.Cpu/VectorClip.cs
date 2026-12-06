using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// Chooses the <see cref="IVectorClip"/> for a pair of bounds (#1936, shared since #1939). .NET's IEEE <c>Vector*.Min</c> / <c>Max</c> lower to
/// <c>vrangeps</c> + 2× <c>vfixupimmps</c> each with AVX-512 (blend sequences with AVX2 / SSE); the x86 <c>vmaxps</c> / <c>vminps</c> with the
/// bound as first operand give the same bits for every non-NaN bound pair except lo = +0 (one extra <c>+ 0</c>, <see cref="NativeZeroClip"/>)
/// and hi = -0 (IEEE kept). Callers choose once per op / call and pass the struct as a generic argument.
/// </summary>
internal static class VectorClip
{
    private static readonly bool s_native = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NATIVE_CLIP") is not false;

    /// <summary>
    /// The clip for <paramref name="lo"/>, <paramref name="hi"/>: <see cref="ClipKind.Unbounded"/> for (-∞, +∞), the x86 <c>vmaxps</c> / <c>vminps</c>
    /// wherever they give what IEEE max / min give for every k (NaN included) — any non-NaN lo with hi not NaN or -0, lo = +0 with one extra
    /// <c>+ 0</c> — and the IEEE operations otherwise (see <see cref="NativeClip"/>). <c>SHARPLIGHT_CPU_NATIVE_CLIP=0</c> picks the IEEE clip
    /// everywhere (A/B).
    /// </summary>
    public static ClipKind Choose(float lo, float hi) => s_native ? Choose(lo, hi, native: true) : ClipKind.Ieee;

    /// <summary><see cref="Choose(float, float)"/>, the IEEE clip for every pair when <paramref name="native"/> is false (tests and benchmarks compare both).</summary>
    public static ClipKind Choose(float lo, float hi, bool native)
    {
        if (!native || float.IsNaN(lo) || float.IsNaN(hi) || hi == 0 && float.IsNegative(hi))
        {
            return ClipKind.Ieee;
        }

        if (float.IsNegativeInfinity(lo) && float.IsPositiveInfinity(hi))
        {
            return ClipKind.Unbounded;
        }

        return lo == 0 && !float.IsNegative(lo) ? ClipKind.NativeZero : ClipKind.Native;
    }
}
