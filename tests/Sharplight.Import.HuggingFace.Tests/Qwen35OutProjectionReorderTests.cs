using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// The Gated DeltaNet out projection of a Qwen3.5 / 3.8 checkpoint with more value heads than key heads: its column groups are
/// reordered at import, and a quantized weight (AWQ / compressed-tensors Q4Z_G32) must keep the facts about its blocks, or the backends
/// miss the integer zero point forms (compact Q4Z_G32C blocks, int8 GEMM; #2442).
/// </summary>
public sealed class Qwen35OutProjectionReorderTests
{
    private const int Rows = 3;
    private const int KeyHeads = 2;
    private const int ValueHeads = 4;
    private const int ValueHeadDim = 32;
    private const int Columns = ValueHeads * ValueHeadDim;

    /// <summary>Output group g takes source group g % numK * vPerK + g / numK.</summary>
    private static readonly int[] s_order = [0, 2, 1, 3];

    private static readonly Qwen35HfMapping.LinearAttentionShape s_shape = new(KeyHeads, ValueHeads, KeyHeadDim: 32, ValueHeadDim, Grouped: false);

    [Fact]
    public void AQuantizedOutProjectionKeepsItsBlockFacts()
    {
        var source = Quantized(inputOrder: null);

        var mapped = Qwen35HfMapping.ReorderCols(source, "out", s_shape);

        Assert.Equal("out", mapped.Name);
        Assert.Equal(DataType.Q4Z_G32, mapped.Type);
        Assert.True(mapped.IntegerZero);
        Assert.True(mapped.SymmetricZero);
        Assert.Equal(ActivationScheme.Unquantized, mapped.Activations);
        Assert.Null(mapped.InputOrder);
        // One 20-byte block per value head and row: the blocks move whole.
        byte[] before = Bytes(source);
        byte[] after = Bytes(mapped);
        int blockBytes = (int)DataType.Q4Z_G32.ByteSize(ValueHeadDim);
        for (int r = 0; r < Rows; r++)
        {
            for (int g = 0; g < ValueHeads; g++)
            {
                Assert.Equal(before.AsSpan((r * ValueHeads + s_order[g]) * blockBytes, blockBytes), after.AsSpan((r * ValueHeads + g) * blockBytes, blockBytes));
            }
        }
    }

    [Fact]
    public void AnInputOrderIsRenumberedInsteadOfDropped()
    {
        // Stored column j multiplies channel (j * 37) mod 128 (a permutation: 37 is odd).
        int[] stored = [.. Enumerable.Range(0, Columns).Select(j => j * 37 % Columns)];
        var source = Quantized(stored);

        var mapped = Qwen35HfMapping.ReorderCols(source, "out", s_shape);

        Assert.True(mapped.IntegerZero);
        Assert.True(mapped.SymmetricZero);
        Assert.NotNull(mapped.InputOrder);
        Assert.Equal(Bytes(source), Bytes(mapped));
        // The value that multiplied source channel s now multiplies the reordered channel that takes s.
        for (int j = 0; j < Columns; j++)
        {
            Assert.Equal(stored[j], SourceChannel(mapped.InputOrder[j]));
        }
    }

    [Fact]
    public void EqualHeadCountsRenameOnly()
    {
        var source = Quantized(inputOrder: null);

        var mapped = Qwen35HfMapping.ReorderCols(source, "out", s_shape with { KeyHeads = ValueHeads });

        Assert.True(mapped.IntegerZero);
        Assert.Equal(Bytes(source), Bytes(mapped));
    }

    private static byte[] Bytes(WeightInfo w)
    {
        byte[] bytes = new byte[w.ByteSize];
        w.Source.Read(0, bytes);
        return bytes;
    }

    private static int SourceChannel(int channel) => s_order[channel / ValueHeadDim] * ValueHeadDim + channel % ValueHeadDim;

    private static WeightInfo Quantized(int[]? inputOrder)
    {
        var rng = new Random(2442);
        // Bytes below 0x7C: whatever a block's layout, its f16 scale is finite.
        byte[] bytes = [.. Enumerable.Range(0, (int)DataType.Q4Z_G32.ByteSize(Rows * Columns)).Select(_ => (byte)rng.Next(1, 0x60))];
        return new WeightInfo
        {
            Name = "linear_attn.out_proj.weight", Type = DataType.Q4Z_G32, Shape = new Shape(Rows, Columns), Source = new DerivedWeightSource(bytes.Length, () => bytes),
            InputOrder = inputOrder, Activations = ActivationScheme.Unquantized, IntegerZero = true, SymmetricZero = true,
        };
    }
}
