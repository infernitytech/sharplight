namespace Sharplight.Models;

/// <summary>
/// The per-head row permutation between the two RoPE layouts of q / k projections (#1536): <em>interleaved</em> (llama.cpp's GGUF convert
/// permutation, Meta's original checkpoints, Kyutai's Moshi: rows <c>[a₀ b₀ a₁ b₁ …]</c>, pairs adjacent) and <em>rotate-half</em>
/// (transformers' layout and the canonical one: rows <c>[a₀ a₁ … b₀ b₁ …]</c>). Rows are moved whole, so the reorders work for every
/// storage type including block-quantized ones.
/// </summary>
internal static class RopePermutation
{
    /// <summary>For every rotate-half row, the interleaved row it comes from (per head <c>r &lt; d/2 → 2r</c>, else <c>2(r - d/2) + 1</c>).</summary>
    /// <param name="heads">The number of heads.</param>
    /// <param name="headRows">Rows per head (the head dimension).</param>
    public static int[] RotateHalfRows(int heads, int headRows)
    {
        var rows = new int[checked(heads * headRows)];
        int half = headRows / 2;
        for (int h = 0; h < heads; h++)
        {
            for (int r = 0; r < headRows; r++)
            {
                rows[h * headRows + r] = h * headRows + (r < half ? 2 * r : 2 * (r - half) + 1);
            }
        }

        return rows;
    }

    /// <summary>For every interleaved row, the rotate-half row it comes from (llama.cpp's <c>LlamaModel.permute</c>: rows <c>i, i + d/2</c> become <c>2i, 2i + 1</c>).</summary>
    /// <param name="heads">The number of heads.</param>
    /// <param name="headRows">Rows per head (the head dimension).</param>
    public static int[] InterleavedRows(int heads, int headRows)
    {
        var rows = new int[checked(heads * headRows)];
        int half = headRows / 2;
        for (int h = 0; h < heads; h++)
        {
            for (int i = 0; i < half; i++)
            {
                rows[h * headRows + 2 * i] = h * headRows + i;
                rows[h * headRows + 2 * i + 1] = h * headRows + half + i;
            }
        }

        return rows;
    }

    /// <summary>An interleaved q / k weight or bias (dimension 0 = <paramref name="heads"/> heads) in rotate-half order, reordered on first read.</summary>
    /// <param name="w">The weight.</param>
    /// <param name="heads">The number of heads along dimension 0.</param>
    /// <param name="name">The name of the result, or <see langword="null"/> for the weight's own.</param>
    public static WeightInfo ToRotateHalf(WeightInfo w, int heads, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(w);
        return Reorder(w, name ?? w.Name, RotateHalfRows(heads, HeadRows(w, heads)));
    }

    /// <summary>A rotate-half q / k weight or bias (dimension 0 = <paramref name="heads"/> heads) in interleaved order, reordered on first read.</summary>
    /// <param name="w">The weight.</param>
    /// <param name="heads">The number of heads along dimension 0.</param>
    /// <param name="name">The name of the result, or <see langword="null"/> for the weight's own.</param>
    public static WeightInfo ToInterleaved(WeightInfo w, int heads, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(w);
        return Reorder(w, name ?? w.Name, InterleavedRows(heads, HeadRows(w, heads)));
    }

    private static int HeadRows(WeightInfo w, int heads)
    {
        long rows = w.Shape[0].Fixed;
        if (heads <= 0 || rows % heads != 0 || rows / heads % 2 != 0)
        {
            throw new ArgumentException($"{w.Name}: {rows} rows are not {heads} heads of an even size.", nameof(heads));
        }

        return checked((int)(rows / heads));
    }

    // dst row i = src row sourceRows[i], whole rows of bytes.
    private static WeightInfo Reorder(WeightInfo w, string name, int[] sourceRows)
        => WeightInfo.Derived(name, w.Type, w.Shape, () =>
        {
            using var pooled = w.ReadPooled();
            ReadOnlySpan<byte> src = pooled.Span;
            int rowBytes = src.Length / sourceRows.Length;
            var dst = new byte[src.Length];
            for (int r = 0; r < sourceRows.Length; r++)
            {
                src.Slice(sourceRows[r] * rowBytes, rowBytes).CopyTo(dst.AsSpan(r * rowBytes, rowBytes));
            }

            return dst;
        });
}
