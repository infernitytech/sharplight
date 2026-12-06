using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>
/// The x86 clip <c>vminps(hi, vmaxps(lo, k))</c> (#1936; shared by every CPU clip since #1939, <see cref="VectorClip"/>). <c>vmaxps(a, b)</c> is <c>a &gt; b ? a : b</c> and <c>vminps(a, b)</c>
/// <c>a &lt; b ? a : b</c>, so with the bound first a NaN k is the second operand and comes out unchanged, as with IEEE max / min; the
/// results differ from IEEE only for the ±0 pairs where the bound is the zero IEEE would not pick: lo = +0 with k = -0 (gives -0, IEEE +0; see
/// <see cref="NativeZeroClip"/>) and hi = -0 with k = +0 (gives +0, IEEE -0; the IEEE clip is used). So it is bit-identical for every
/// non-NaN lo other than +0 and every non-NaN hi other than -0 (infinite bounds included). Without SSE (Arm) the IEEE operations, which are
/// single instructions there (<c>fmax</c> / <c>fmin</c>).
/// </summary>
internal readonly struct NativeClip : IVectorClip
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Clip(Vector512<float> k, Vector512<float> lo, Vector512<float> hi)
        => Avx512F.IsSupported ? Avx512F.Min(hi, Avx512F.Max(lo, k)) : Vector512.Min(Vector512.Max(k, lo), hi);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Clip(Vector256<float> k, Vector256<float> lo, Vector256<float> hi)
        => Avx.IsSupported ? Avx.Min(hi, Avx.Max(lo, k)) : Vector256.Min(Vector256.Max(k, lo), hi);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Clip(Vector128<float> k, Vector128<float> lo, Vector128<float> hi)
        => Sse.IsSupported ? Sse.Min(hi, Sse.Max(lo, k)) : Vector128.Min(Vector128.Max(k, lo), hi);
}
