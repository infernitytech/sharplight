using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>IQ4_NL { f16 d; u8 qs[16] } for the Arm64 fused dot: a nibble indexes the signed codebook (<c>tbl</c>), value d * kvalues[q].</summary>
internal readonly unsafe struct Iq4NlSdotBlock : ISdotBlock32
{
    /// <inheritdoc/>
    public static int Bytes => 18;

    /// <inheritdoc/>
    public static bool HasMin => false;

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Lanes<TOps>(byte* p, Vector128<sbyte> qa, Vector128<sbyte> qb)
        where TOps : struct, IIntDotSdotOps
    {
        var bits = Vector128.Load(p + 2);
        var table = IntDot.Iq4Codebook;
        var w0 = IntDot.Lookup16(table, bits & Vector128.Create((byte)0x0F));
        var w1 = IntDot.Lookup16(table, Vector128.ShiftRightLogical(bits, 4));
        return TOps.Dot(TOps.Dot(Vector128<int>.Zero, w0, qa), w1, qb);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Scale(byte* p) => Quant.H(p);

    /// <inheritdoc/>
    public static float Min(byte* p) => 0f;
}
