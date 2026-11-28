using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>512-bit <see cref="IntGemm"/> tier: VNNI <c>vpdpbusd</c> (codes up to 255, no saturation).</summary>
internal readonly unsafe struct IntGemmOps512Vnni : IIntGemmOps<Vector512<int>, Vector512<float>>
{
    /// <inheritdoc/>
    public static int Lanes => 16;

    /// <inheritdoc/>
    public static Vector512<int> Zero => Vector512<int>.Zero;

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Dot(Vector512<int> acc, byte* b, byte* signs, int x)
    {
        return AvxVnni.V512.MultiplyWideningAndAdd(acc, Vector512.Load(b), Vector512.Create(x).AsSByte());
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
