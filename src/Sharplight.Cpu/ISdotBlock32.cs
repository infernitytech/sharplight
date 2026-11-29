using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// A 32-value block format of the Arm64 fused dots (<c>IntDot.DotBlocks32Sdot</c>, #328): the block's signed weight codes times the
/// activations by sdot (int32 lanes of four), scaled by <see cref="Scale"/>, plus <see cref="Min"/> times the block's activation sum
/// where <see cref="HasMin"/>.
/// </summary>
internal unsafe interface ISdotBlock32
{
    /// <summary>Bytes per block.</summary>
    public static abstract int Bytes { get; }

    /// <summary>Whether the block has an offset term (value = scale * code + min).</summary>
    public static abstract bool HasMin { get; }

    /// <summary>The sdot lanes of the block at <paramref name="p"/> against activation codes <paramref name="qa"/> (values 0..15), <paramref name="qb"/> (16..31).</summary>
    public static abstract Vector128<int> Lanes<TOps>(byte* p, Vector128<sbyte> qa, Vector128<sbyte> qb)
        where TOps : struct, IIntDotSdotOps;

    /// <summary>The multiplier of the block's codes.</summary>
    public static abstract float Scale(byte* p);

    /// <summary>The block's offset per value (<see cref="HasMin"/> formats only).</summary>
    public static abstract float Min(byte* p);
}
