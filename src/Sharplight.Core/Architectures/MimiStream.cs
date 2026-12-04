using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The streaming state of a Mimi step graph (<see cref="MimiGraph.BuildEncoderStep"/>, <see cref="MimiGraph.BuildDecoderStep"/>) while it is built, as the moshi package's
/// <c>mimi.streaming()</c>: every causal convolution keeps its last input rows, every transposed convolution its overlap-add tail and every transformer layer its last keys and
/// values in f32 graph states (zeros after <see cref="Runtime.CompiledModel.ResetState"/>, the package's left zero padding). A state is updated by a
/// <c>CacheWrite</c> at row <see cref="StateRowScalar"/> (always 0) of rows that depend on the state's readers, so no lowering can move the write before a read.
/// </summary>
/// <param name="b">The graph builder.</param>
/// <param name="prefix">The prefix of the state names (unique per graph within a model definition).</param>
internal sealed class MimiStream(GraphBuilder b, string prefix)
{
    /// <summary>The runtime scalar of the state writes' first row: always 0 (the states are replaced as a whole).</summary>
    public const string StateRowScalar = "state_row";

    /// <summary>
    /// The f32 input [1] of a step graph that is 1 for the first frame of a stream and 0 after it: the replicate-padded downsampling convolution then starts its state as copies
    /// of its first input row.
    /// </summary>
    public const string FreshInput = "fresh";

    private Value? _fresh;

    /// <summary>The states declared so far (to add to the model definition).</summary>
    public List<StateDefinition> States { get; } = [];

    /// <summary>
    /// The window of a causal operation over the new rows <paramref name="x"/> [T, ...]: the last <paramref name="rows"/> rows of earlier input (a state, zeros at the start)
    /// followed by <paramref name="x"/>; the state keeps the window's last <paramref name="rows"/> rows for the next run.
    /// </summary>
    /// <param name="x">The new rows (a fixed row count).</param>
    /// <param name="name">The state's name within the graph.</param>
    /// <param name="rows">The earlier rows the operation sees (0: none, <paramref name="x"/> is returned).</param>
    public Value Window(Value x, string name, long rows)
    {
        if (rows == 0)
        {
            return x;
        }

        var state = b.State(Define(name, x.Shape, rows));
        var window = b.Concat(0, state, x);
        Keep(state, window, x.Shape[0].Fixed, rows);
        return window;
    }

    /// <summary>
    /// As <see cref="Window"/>, but the first run of a stream (<see cref="FreshInput"/> 1) sees copies of the first new row instead of zeros (the package's
    /// <c>pad_mode='replicate'</c>).
    /// </summary>
    /// <param name="x">The new rows (a fixed row count).</param>
    /// <param name="name">The state's name within the graph.</param>
    /// <param name="rows">The earlier rows the operation sees (at least 1).</param>
    public Value ReplicateWindow(Value x, string name, long rows)
    {
        var state = b.State(Define(name, x.Shape, rows));
        _fresh ??= b.Input(FreshInput, InputRole.Other, DataType.F32, new Shape(1));
        var first = b.Slice(x, 0, 0, 1);
        var replicated = rows == 1 ? first : b.Concat(0, Enumerable.Repeat(first, (int)rows).ToArray());

        // state + fresh · (replicated − state): the state itself after the first run, the replicated row in the first (the state is zeros then).
        var earlier = b.Add(state, b.Mul(b.Sub(replicated, state), _fresh));
        var window = b.Concat(0, earlier, x);
        Keep(state, window, x.Shape[0].Fixed, rows);
        return window;
    }

    /// <summary>
    /// Overlap-add of a transposed convolution's full output <paramref name="y"/> [T·stride + tail, C] (no cropping, no bias): the tail of the previous run (a state, zeros at
    /// the start) is added to the first rows, the first <paramref name="length"/> rows are the output, and the last rows (the part later input still adds to, the package's
    /// <c>partial</c>) become the state.
    /// </summary>
    /// <param name="y">The transposed convolution's output of the new rows.</param>
    /// <param name="name">The state's name within the graph.</param>
    /// <param name="length">The output rows (T · stride, at least the tail).</param>
    public Value OverlapAdd(Value y, string name, long length)
    {
        long tail = y.Shape[0].Fixed - length;
        if (tail == 0)
        {
            return y;
        }

        var state = b.State(Define(name, y.Shape, tail));
        var head = b.Add(b.Slice(y, 0, 0, tail), state);
        var added = b.Concat(0, head, b.Slice(y, 0, tail, y.Shape[0].Fixed - tail));
        Keep(state, added, length, tail);
        return b.Slice(added, 0, 0, length);
    }

    private StateDefinition Define(string name, Shape rowShape, long rows)
    {
        var dims = new Dim[rowShape.Rank];
        dims[0] = Dim.Of(rows);
        for (int i = 1; i < dims.Length; i++)
        {
            dims[i] = rowShape[i];
        }

        string full = prefix + name;
        var state = new StateDefinition { Name = full, Type = DataType.F32, Shape = new Shape(dims), Kind = StateKind.Other, Group = full };
        States.Add(state);
        return state;
    }

    // Writes rows [start, start + rows) of the window (computed from the state's old value) as the state's new value.
    private void Keep(Value state, Value window, long start, long rows) => b.CacheWrite(state, b.Slice(window, 0, start, rows), StateRowScalar);
}
