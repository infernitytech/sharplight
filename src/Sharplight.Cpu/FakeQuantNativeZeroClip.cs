using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>
/// <see cref="FakeQuantNativeClip"/> for lo = +0 (the [0, 127] / [0, 255] codes, #1936): <c>vminps(hi, vmaxps(+0, k) + 0)</c>. The max gives
/// -0 for k = -0 where IEEE gives +0; adding +0 turns that -0 into +0 (round to nearest: -0 + +0 = +0) and leaves every other max result —
/// positive values, +0, NaN (same payload, already quiet) — unchanged. hi must not be -0 (see <see cref="FakeQuantNativeClip"/>).
/// </summary>
internal readonly struct FakeQuantNativeZeroClip : IFakeQuantClip
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Clip(Vector512<float> k, Vector512<float> lo, Vector512<float> hi)
        => Avx512F.IsSupported ? Avx512F.Min(hi, Avx512F.Max(lo, k) + Vector512<float>.Zero) : Vector512.Min(Vector512.Max(k, lo), hi);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Clip(Vector256<float> k, Vector256<float> lo, Vector256<float> hi)
        => Avx.IsSupported ? Avx.Min(hi, Avx.Max(lo, k) + Vector256<float>.Zero) : Vector256.Min(Vector256.Max(k, lo), hi);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Clip(Vector128<float> k, Vector128<float> lo, Vector128<float> hi)
        => Sse.IsSupported ? Sse.Min(hi, Sse.Max(lo, k) + Vector128<float>.Zero) : Vector128.Min(Vector128.Max(k, lo), hi);
}
