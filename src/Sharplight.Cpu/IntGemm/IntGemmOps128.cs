using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>128-bit <see cref="IntGemm"/> tier: <c>pmaddubsw</c> + <c>pmaddwd</c> for codes below 128 (pairs cannot saturate).</summary>
internal readonly unsafe struct IntGemmOps128 : IIntGemmOps<Vector128<int>, Vector128<float>>
{
    /// <inheritdoc/>
    public static int Lanes => 4;

    /// <inheritdoc/>
    public static Vector128<int> Zero => Vector128<int>.Zero;

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Dot(Vector128<int> acc, byte* b, byte* signs, int x)
    {
        var pairs = Ssse3.MultiplyAddAdjacent(Vector128.Load(b), Vector128.Create(x).AsSByte());
        return acc + Sse2.MultiplyAddAdjacent(pairs, Vector128.Create((short)1));
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Scale(Vector128<int> sums, Vector128<float> scale, float dx, Vector128<float> acc)
    {
        return Vec128.MultiplyAdd(Vector128.ConvertToSingle(sums), scale * Vector128.Create(dx), acc);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Offset(Vector128<float> offset, float sum, Vector128<float> acc)
    {
        return Vec128.MultiplyAdd(offset, Vector128.Create(sum), acc);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Load(float* p) => Vector128.Load(p);

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(float* p, Vector128<float> v) => v.Store(p);
}
