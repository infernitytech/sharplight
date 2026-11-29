using System.Runtime.CompilerServices;
using Sharplight.Graph;

namespace Sharplight.Cpu;

// Permuted-dense layouts: a value stored densely in another axis order (a transposed view of a dense buffer, the
// flattened spatial axes of a channels-last tensor). Concat and unary ops keep such a layout instead of transposing
// into row-major order, so the transposes of a detection head ([N, C, H·W] → [N, H·W, C]) are done once, by the reader
// that needs them, or never when that reader is a Transpose back into the stored order.
internal sealed unsafe partial class CpuCompiledSegment
{
    /// <summary>
    /// The axis order of <paramref name="r"/>'s strides (outermost first) when its innermost axis is not the last one: the
    /// non-unit axes sorted by stride with unit axes in place, the innermost of unit stride, the symbolic leading axis
    /// outermost. Null when the last axis is contiguous (row-major order) or the strides do not allow such an order.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int[]? StrideOrder(TRef r)
    {
        int rank = r.Rank;
        if (rank < 2 || r.LastContiguous)
        {
            return null;
        }

        bool Kept(int k) => r.Dims[k] != 1 || (k == 0 && r.Sym is not null);
        var sorted = Enumerable.Range(0, rank).Where(Kept).OrderByDescending(k => r.Strides[k]).ThenBy(k => k).ToArray();
        if (sorted.Length < 2 || r.Strides[sorted[^1]] != 1 || (r.Sym is not null && sorted[0] != 0))
        {
            return null;
        }

        var order = new int[rank];
        for (int k = 0, j = 0; k < rank; k++)
        {
            order[k] = Kept(k) ? sorted[j++] : k;
        }

        return order;
    }

    /// <summary>Strides of <paramref name="dims"/> stored densely in axis order <paramref name="order"/> (outermost first).</summary>
    private static long[] PermutedStrides(long[] dims, int[] order)
    {
        var strides = new long[dims.Length];
        long s = 1;
        for (int i = order.Length - 1; i >= 0; i--)
        {
            strides[order[i]] = s;
            s *= dims[order[i]];
        }

        return strides;
    }

    /// <summary>A new buffer for <paramref name="v"/> stored densely in axis order <paramref name="order"/>.</summary>
    private TRef NewPermuted(Value v, int[] order)
    {
        var dims = DimsOf(v.Shape);
        return Register(new TRef
        {
            Type = v.Type,
            Dims = dims,
            Strides = PermutedStrides(dims, order),
            Sym = v.Shape.Symbol,
            Buf = NewArenaBuf(ElementCount(dims) * v.Type.BlockBytes, v.Name),
        });
    }

    /// <summary><paramref name="r"/> with its axes in <paramref name="order"/>.</summary>
    private TRef PermutedView(TRef r, int[] order)
        => View(r, order.Select(k => r.Dims[k]).ToArray(), order.Select(k => r.Strides[k]).ToArray(), 0, order[0] == 0 ? r.Sym : null);

    /// <summary>
    /// The layout of a Concat output: the stride order of its largest input when that input's rows are not contiguous and it
    /// holds at least half of the output (its copy is then contiguous runs); null for row-major.
    /// </summary>
    private int[]? ConcatOrder(Node n, TRef[] xs, int axis)
    {
        if (!ChannelsLastEnabled || _segment.Outputs.Contains(n.Output) || n.Output.Shape.Rank < 2 || axis == 0 || n.Output.Type.IsQuantized)
        {
            return null;
        }

        var largest = xs.MaxBy(x => ElementCount(x.Dims))!;
        if (2 * ElementCount(largest.Dims) < ElementCount(DimsOf(n.Output.Shape)) || largest.Sym != n.Output.Shape.Symbol)
        {
            return null;
        }

        return StrideOrder(largest);
    }

    /// <summary>
    /// A float unary op on an input whose rows are not contiguous (a transposed view, a slice of one) writes its output densely
    /// in the input's stride order instead of transposing it; false otherwise.
    /// </summary>
    private bool TryPermutedUnary(Node n, TRef x, UnaryKind kind, float scale, float bias)
    {
        if (!ChannelsLastEnabled || _segment.Outputs.Contains(n.Output) || StrideOrder(x) is not { } order)
        {
            return false;
        }

        var y = NewPermuted(n.Output, order);
        var xs = PermutedView(x, order);
        var ys = PermutedView(y, order);
        AddStep(new UnaryOp(kind, xs, ys, scale, bias), xs, ys);
        _refs[n.Output] = y;
        return true;
    }
}
