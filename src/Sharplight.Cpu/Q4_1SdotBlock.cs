using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>Q4_1 { f16 d; f16 m; u8 qs[16] } for the Arm64 fused dot: the nibbles 0..15 as signed codes, value d * q + m.</summary>
internal readonly unsafe struct Q4_1SdotBlock : ISdotBlock32
{
    /// <inheritdoc/>
    public static int Bytes => 20;

    /// <inheritdoc/>
    public static bool HasMin => true;

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Lanes<TOps>(byte* p, Vector128<sbyte> qa, Vector128<sbyte> qb)
        where TOps : struct, IIntDotSdotOps
    {
        var bits = Vector128.Load(p + 4);
        var w0 = (bits & Vector128.Create((byte)0x0F)).AsSByte();
        var w1 = Vector128.ShiftRightLogical(bits, 4).AsSByte();
        return TOps.Dot(TOps.Dot(Vector128<int>.Zero, w0, qa), w1, qb);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Scale(byte* p) => Quant.H(p);

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Min(byte* p) => Quant.H(p + 2);
}
