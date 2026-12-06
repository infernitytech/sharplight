using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// A clip <c>min(max(k, lo), hi)</c> for one vector width each (#1936, shared since #1939): implemented by value types so every loop or
/// micro-kernel that takes one as a generic argument is specialized and the clip inlined. Every implementation stores what
/// <see cref="Math.Min(float, float)"/> / <see cref="Math.Max(float, float)"/> give for the bounds <see cref="VectorClip.Choose(float, float)"/> picks it for,
/// for every k that is not a signaling NaN (arithmetic results never are).
/// </summary>
internal interface IVectorClip
{
    public static abstract Vector512<float> Clip(Vector512<float> k, Vector512<float> lo, Vector512<float> hi);

    public static abstract Vector256<float> Clip(Vector256<float> k, Vector256<float> lo, Vector256<float> hi);

    public static abstract Vector128<float> Clip(Vector128<float> k, Vector128<float> lo, Vector128<float> hi);
}
