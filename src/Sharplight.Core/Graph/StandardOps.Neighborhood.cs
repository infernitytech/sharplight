using Sharplight.Tensors;

namespace Sharplight.Graph;

// Neighborhood attention.
public static partial class StandardOps
{
    /// <summary>
    /// Dilated 2-D neighborhood attention as NATTEN computes it (DiNAT / NAT, #1280): queries q, keys k and values v f32 <c>[H·W, C]</c> (rows in row-major grid
    /// order, <c>heads</c> heads of C / heads channels side by side) and the relative position bias rpb <c>[heads, 2k − 1, 2k − 1]</c>. Every query attends to the
    /// kernel × kernel keys of its window on the grid dilated by <c>dilation</c> (<see cref="NeighborhoodWindows.Start"/>: centred where possible, shifted inwards
    /// at the borders), with the score <c>scale · q·k + rpb[h, pi + ki, pj + kj]</c> (<see cref="NeighborhoodWindows.BiasStart"/>). Attributes <c>height</c>,
    /// <c>width</c>, <c>kernel</c> (odd), <c>dilation</c> (default 1), <c>heads</c>, <c>scale</c> (default 1 / √(C / heads)); height and width are at least
    /// kernel × dilation (callers zero-pad smaller grids, as transformers' <c>maybe_pad</c>). Output <c>[H·W, C]</c>.
    /// </summary>
    public static readonly OpSchema NeighborhoodAttention2D = new("NeighborhoodAttention2D", OpCategory.Composite, 4, 4, (i, a) =>
    {
        var q = i[0].Shape;
        long height = a.Get<long>("height");
        long width = a.Get<long>("width");
        long kernel = a.Get<long>("kernel");
        long dilation = a.Get("dilation", 1L);
        long heads = a.Get<long>("heads");
        long side = (2 * kernel) - 1;
        if (q.Rank != 2 || i[1].Shape.Rank != 2 || i[2].Shape.Rank != 2 || q[0].IsSymbolic || q[0].Fixed != height * width || q[1].IsSymbolic
            || q[1].Fixed % heads != 0)
        {
            throw new ArgumentException($"NeighborhoodAttention2D expects q, k, v [{height}·{width}, C] with C divisible by {heads} heads, got {q}, {i[1].Shape}, {i[2].Shape}.");
        }

        if (kernel < 1 || kernel % 2 == 0 || dilation < 1 || height < kernel * dilation || width < kernel * dilation)
        {
            throw new ArgumentException($"NeighborhoodAttention2D needs an odd kernel and a grid of at least kernel × dilation, got kernel {kernel}, dilation {dilation}, grid {height} x {width}.");
        }

        var rpb = i[3].Shape;
        if (rpb.Rank != 3 || rpb[0].Fixed != heads || rpb[1].Fixed != side || rpb[2].Fixed != side)
        {
            throw new ArgumentException($"NeighborhoodAttention2D expects rpb [{heads}, {side}, {side}], got {rpb}.");
        }

        return [new(DataType.F32, q)];
    });
}
