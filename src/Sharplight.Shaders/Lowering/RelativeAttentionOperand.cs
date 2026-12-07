using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The f16 rows of one operand (qc, qp, k, v or the positions) of a tensor-operation RelativeAttention (#1481, #1837), in an allocation of
/// their own with room around them: <see cref="Lead"/> rows before the operand's rows and <c>RelativeTmPad</c> after the largest row count.
/// The operand's producer writes them where it can (#1837): a fused elementwise group stores its output there as f16 instead of f32
/// (<see cref="Always"/>), a split-K reduction writes them with its store (<c>Y_HALF</c> 2, <see cref="Served"/>); the attention converts the
/// f32 rows at the other steps. The rows around the operand's are never written by the producers: the kernel only reads them for scores of
/// rows or keys outside the operand, which it masks or does not store, and it zeroes the rows after the values itself.
/// </summary>
internal sealed class RelativeAttentionOperand
{
    /// <summary>The RelativeAttention node reading the operand.</summary>
    public required Node Attention { get; init; }

    /// <summary>The node input the operand is (0 qc, 1 qp, 2 k, 3 v, 4 positions).</summary>
    public required int Input { get; init; }

    /// <summary>The whole allocation: f16 rows of <see cref="RowElements"/> values (lead rows, the operand's rows at their largest count, padding).</summary>
    public required TensorRef Region { get; init; }

    /// <summary>Rows before the operand's first row.</summary>
    public required long Lead { get; init; }

    /// <summary>Values per row (heads x head size).</summary>
    public required long RowElements { get; init; }

    /// <summary>True when the producer writes the operand's f16 rows at every step (a fused elementwise group storing them, not f32 rows).</summary>
    public bool Always { get; set; }

    /// <summary>The steps at which a split-K reduction wrote the operand's f16 rows (and no f32 rows).</summary>
    public List<Func<Bindings, bool>> Served { get; } = [];

    /// <summary>True at the steps where the producer wrote the f16 rows.</summary>
    public bool ServedAt(Bindings b) => Always || Served.Any(s => s(b));

    /// <summary>The operand's rows in <see cref="Region"/> as a dense f16 view of <paramref name="shape"/> with outermost symbol <paramref name="symbol"/>.</summary>
    public TensorRef Rows(long[] shape, string? symbol)
        => new(Region.Buffer, Region.ByteOffset + (Lead * RowElements * 2), Sharplight.Tensors.DataType.F16, shape, TensorRef.DenseStrides(shape), symbol);
}
