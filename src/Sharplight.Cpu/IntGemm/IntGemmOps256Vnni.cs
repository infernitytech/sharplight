using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>256-bit <see cref="IntGemm"/> tier: VNNI <c>vpdpbusd</c> (codes up to 255, no saturation).</summary>
internal readonly unsafe struct IntGemmOps256Vnni : IIntGemmOps<Vector256<int>, Vector256<float>>
{
    /// <inheritdoc/>
    public static int Lanes => 8;

    /// <inheritdoc/>
    public static Vector256<int> Zero => Vector256<int>.Zero;

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<int> Dot(Vector256<int> acc, byte* b, byte* signs, int x)
    {
        return AvxVnni.MultiplyWideningAndAdd(acc, Vector256.Load(b), Vector256.Create(x).AsSByte());
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Scale(Vector256<int> sums, Vector256<float> scale, float dx, Vector256<float> acc)
    {
        return Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(sums), scale * Vector256.Create(dx), acc);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Offset(Vector256<float> offset, float sum, Vector256<float> acc)
    {
        return Vector256.FusedMultiplyAdd(offset, Vector256.Create(sum), acc);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Load(float* p) => Vector256.Load(p);

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(float* p, Vector256<float> v) => v.Store(p);
}
