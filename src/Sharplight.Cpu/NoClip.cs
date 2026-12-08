using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// The clip to (-∞, +∞) (#1939): k unchanged. IEEE max(k, -∞) / min(k, +∞) give k for every k, ±0 and quiet NaNs (payload and sign) included;
/// only a signaling NaN would be quieted there, and the values clipped (accumulator sums, rounded quotients) are never signaling.
/// </summary>
internal readonly struct NoClip : IVectorClip
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Clip(Vector512<float> k, Vector512<float> lo, Vector512<float> hi) => k;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Clip(Vector256<float> k, Vector256<float> lo, Vector256<float> hi) => k;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Clip(Vector128<float> k, Vector128<float> lo, Vector128<float> hi) => k;
}
