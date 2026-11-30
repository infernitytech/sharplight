using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>One element-wise unary operation on 512-, 256- and 128-bit float lanes (a struct, so <c>LaneUnaryLoops.Run</c> is specialized and inlined per operation).</summary>
internal interface ILaneUnary
{
    /// <summary>Whether the 128-bit form is worth running on this host (false where the runtime would emulate an instruction per lane).</summary>
    public bool Has128 { get; }

    /// <summary>The operation on sixteen lanes.</summary>
    public Vector512<float> Apply(Vector512<float> x);

    /// <summary>The operation on eight lanes.</summary>
    public Vector256<float> Apply(Vector256<float> x);

    /// <summary>The operation on four lanes.</summary>
    public Vector128<float> Apply(Vector128<float> x);
}
