using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// The Q5_0 fifth-bit spread of the Arm64 fused dot (<c>IntDot.DotQ5_0Sdot</c>, #326): per value j of a block, 16 where bit j of the
/// block's <c>qh</c> is clear, else 0 (the signed weight is the nibble minus that). Every implementation gives the same bytes.
/// </summary>
internal interface IQ5Spread
{
    /// <summary>The offsets of values 0..15 (<paramref name="low"/>, bits 0..15) and 16..31 (<paramref name="high"/>).</summary>
    /// <param name="qh">The block's 4 <c>qh</c> bytes.</param>
    /// <param name="low">Offsets of values 0..15.</param>
    /// <param name="high">Offsets of values 16..31.</param>
    public static abstract unsafe void Spread(byte* qh, out Vector128<sbyte> low, out Vector128<sbyte> high);
}
