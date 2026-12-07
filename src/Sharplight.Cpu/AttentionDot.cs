using System.Numerics;
using System.Runtime.CompilerServices;

namespace Sharplight.Cpu;

/// <summary>Portable <see cref="Vector{T}"/> dot product shared by the attention ops.</summary>
internal static unsafe class AttentionDot
{
    /// <summary>Dot product of two f32 rows of <paramref name="length"/> elements.</summary>
    /// <param name="a">The first row.</param>
    /// <param name="b">The second row.</param>
    /// <param name="length">Element count.</param>
    /// <returns>The sum of the element-wise products.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(float* a, float* b, int length)
    {
        int width = Vector<float>.Count;
        var sum = Vector<float>.Zero;
        int d = 0;
        for (; d + width <= length; d += width)
        {
            sum += Unsafe.ReadUnaligned<Vector<float>>(a + d) * Unsafe.ReadUnaligned<Vector<float>>(b + d);
        }

        float result = Vector.Sum(sum);
        for (; d < length; d++)
        {
            result += a[d] * b[d];
        }

        return result;
    }
}
