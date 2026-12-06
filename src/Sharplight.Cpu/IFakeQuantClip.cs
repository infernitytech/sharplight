using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// The clip <c>min(max(k, lo), hi)</c> of <see cref="FakeQuantKernel"/>'s division loops for one vector width each (#1936): implemented by
/// value types so every loop is specialized and the clip inlined. Every implementation stores what <see cref="Math.Min(float, float)"/> /
/// <see cref="Math.Max(float, float)"/> give for the bounds it is chosen for (<see cref="FakeQuantKernel.ChooseClip"/>), NaN k included.
/// </summary>
internal interface IFakeQuantClip
{
    public static abstract Vector512<float> Clip(Vector512<float> k, Vector512<float> lo, Vector512<float> hi);

    public static abstract Vector256<float> Clip(Vector256<float> k, Vector256<float> lo, Vector256<float> hi);

    public static abstract Vector128<float> Clip(Vector128<float> k, Vector128<float> lo, Vector128<float> hi);
}
