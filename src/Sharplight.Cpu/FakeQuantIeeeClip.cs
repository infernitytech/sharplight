using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// The IEEE 754:2019 clip (<see cref="Vector512.Max{T}(Vector512{T}, Vector512{T})"/> / <c>Min</c>; with AVX-512 <c>vrangeps</c> + 2×
/// <c>vfixupimmps</c> each): right for every pair of bounds — the fallback for NaN bounds and hi = -0 (#1936).
/// </summary>
internal readonly struct FakeQuantIeeeClip : IFakeQuantClip
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Clip(Vector512<float> k, Vector512<float> lo, Vector512<float> hi) => Vector512.Min(Vector512.Max(k, lo), hi);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Clip(Vector256<float> k, Vector256<float> lo, Vector256<float> hi) => Vector256.Min(Vector256.Max(k, lo), hi);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Clip(Vector128<float> k, Vector128<float> lo, Vector128<float> hi) => Vector128.Min(Vector128.Max(k, lo), hi);
}
