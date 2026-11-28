using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>512-bit <see cref="IntGemm"/> tier: <c>pmaddubsw</c> of |u - 128| with q negated where the packed sign s = ±1 is negative + <c>pmaddwd</c>, for codes up to 255 (the 128 · a · sum(q) goes into the offsets).</summary>
internal readonly unsafe struct IntGemmOps512Signed : IIntGemmOps<Vector512<int>, Vector512<float>>
{
    /// <inheritdoc/>
    public static int Lanes => 16;

    /// <inheritdoc/>
    public static Vector512<int> Zero => Vector512<int>.Zero;

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Dot(Vector512<int> acc, byte* b, byte* signs, int x)
    {
        var q = Vector512.Create(x).AsSByte();
        var signed = Vector512.ConditionalSelect(Vector512.LessThan(Vector512.Load((sbyte*)signs), Vector512<sbyte>.Zero), -q, q);
        var pairs = Avx512BW.MultiplyAddAdjacent(Vector512.Load(b), signed);
        return acc + Avx512BW.MultiplyAddAdjacent(pairs, Vector512.Create((short)1));
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Scale(Vector512<int> sums, Vector512<float> scale, float dx, Vector512<float> acc)
    {
        return Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(sums), scale * Vector512.Create(dx), acc);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Offset(Vector512<float> offset, float sum, Vector512<float> acc)
    {
        return Vector512.FusedMultiplyAdd(offset, Vector512.Create(sum), acc);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Load(float* p) => Vector512.Load(p);

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(float* p, Vector512<float> v) => v.Store(p);
}
