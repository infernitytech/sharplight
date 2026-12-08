namespace Sharplight.Architectures;

/// <summary>
/// A dense 4-D f32 tensor [D0, D1, D2, D3] on the host with the slicing, concatenation and linear blending that tiled / chunked VAEs
/// apply between graph runs (<see cref="MiniMaxH3VideoVae"/>).
/// </summary>
internal sealed class FrameBlock
{
    /// <summary>Wraps <paramref name="data"/> (not copied) as [d0, d1, d2, d3].</summary>
    public FrameBlock(float[] data, int d0, int d1, int d2, int d3)
    {
        ArgumentNullException.ThrowIfNull(data);
        if ((long)d0 * d1 * d2 * d3 != data.Length)
        {
            throw new ArgumentException($"{data.Length} values are not [{d0}, {d1}, {d2}, {d3}].", nameof(data));
        }

        Data = data;
        D0 = d0;
        D1 = d1;
        D2 = d2;
        D3 = d3;
    }

    /// <summary>The values, row-major.</summary>
    public float[] Data { get; }

    /// <summary>Size of axis 0.</summary>
    public int D0 { get; }

    /// <summary>Size of axis 1.</summary>
    public int D1 { get; }

    /// <summary>Size of axis 2.</summary>
    public int D2 { get; }

    /// <summary>Size of axis 3.</summary>
    public int D3 { get; }

    /// <summary>The size of an axis.</summary>
    public int Size(int axis) => axis switch
    {
        0 => D0,
        1 => D1,
        2 => D2,
        3 => D3,
        _ => throw new ArgumentOutOfRangeException(nameof(axis)),
    };

    /// <summary>Entries [start, start + length) of an axis, as a copy.</summary>
    public FrameBlock Slice(int axis, int start, int length)
    {
        int size = Size(axis);
        if (start < 0 || length < 0 || start + length > size)
        {
            throw new ArgumentOutOfRangeException(nameof(length), $"[{start}, {start + length}) is outside axis {axis} of size {size}.");
        }

        var (outer, inner) = Split(axis);
        var result = new float[outer * length * inner];
        for (int o = 0; o < outer; o++)
        {
            Data.AsSpan(((o * size) + start) * inner, length * inner).CopyTo(result.AsSpan(o * length * inner));
        }

        return WithAxis(result, axis, length);
    }

    /// <summary>Joins blocks along an axis (the other sizes must match).</summary>
    public static FrameBlock Concat(int axis, IReadOnlyList<FrameBlock> parts)
    {
        ArgumentNullException.ThrowIfNull(parts);
        if (parts.Count == 1)
        {
            return parts[0];
        }

        var first = parts[0];
        int total = parts.Sum(p => p.Size(axis));
        var (outer, inner) = first.Split(axis);
        var result = new float[outer * total * inner];
        int offset = 0;
        foreach (var part in parts)
        {
            int length = part.Size(axis);
            for (int o = 0; o < outer; o++)
            {
                part.Data.AsSpan(o * length * inner, length * inner).CopyTo(result.AsSpan(((o * total) + offset) * inner));
            }

            offset += length;
        }

        return first.WithAxis(result, axis, total);
    }

    /// <summary>
    /// diffusers' <c>_blend</c>: the first e = min(extent, sizes) entries of <paramref name="b"/> along the axis become
    /// a[−e + i] · (1 − i / e) + b[i] · i / e; the rest of <paramref name="b"/> is kept.
    /// </summary>
    public static FrameBlock Blend(FrameBlock a, FrameBlock b, int extent, int axis)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        int sizeA = a.Size(axis);
        int sizeB = b.Size(axis);
        extent = Math.Min(Math.Min(sizeA, sizeB), extent);
        var data = (float[])b.Data.Clone();
        if (extent <= 0)
        {
            return b.WithAxis(data, axis, sizeB);
        }

        var (outer, inner) = b.Split(axis);
        for (int o = 0; o < outer; o++)
        {
            for (int i = 0; i < extent; i++)
            {
                float weightB = (float)i / extent;
                float weightA = 1f - weightB;
                var from = a.Data.AsSpan(((o * sizeA) + sizeA - extent + i) * inner, inner);
                var to = data.AsSpan(((o * sizeB) + i) * inner, inner);
                for (int k = 0; k < inner; k++)
                {
                    to[k] = (from[k] * weightA) + (to[k] * weightB);
                }
            }
        }

        return b.WithAxis(data, axis, sizeB);
    }

    private (int Outer, int Inner) Split(int axis) => axis switch
    {
        0 => (1, D1 * D2 * D3),
        1 => (D0, D2 * D3),
        2 => (D0 * D1, D3),
        3 => (D0 * D1 * D2, 1),
        _ => throw new ArgumentOutOfRangeException(nameof(axis)),
    };

    private FrameBlock WithAxis(float[] data, int axis, int size) => axis switch
    {
        0 => new FrameBlock(data, size, D1, D2, D3),
        1 => new FrameBlock(data, D0, size, D2, D3),
        2 => new FrameBlock(data, D0, D1, size, D3),
        _ => new FrameBlock(data, D0, D1, D2, size),
    };
}
