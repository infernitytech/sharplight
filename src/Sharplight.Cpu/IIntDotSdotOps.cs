using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// The int8 dot product of the Arm64 fused integer dots (<see cref="IntDot.FusedDotSdot{TOps}"/>, #302): Arm64 <c>sdot</c>, signed weight
/// codes times signed activations. Implemented by structs so each kernel is compiled once per form with every call inlined; every form
/// gives the same int32 lanes.
/// </summary>
internal interface IIntDotSdotOps
{
    /// <summary>
    /// <paramref name="acc"/> plus, per int32 lane j, the sum over bytes 4j .. 4j + 3 of <paramref name="w"/> times <paramref name="q"/>
    /// (weights in [-128, 127], activations in [-127, 127]).
    /// </summary>
    public static abstract Vector128<int> Dot(Vector128<int> acc, Vector128<sbyte> w, Vector128<sbyte> q);
}
