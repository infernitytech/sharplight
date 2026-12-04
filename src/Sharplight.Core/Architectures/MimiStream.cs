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
/// <para>
/// A graph of several frames per run built with <c>partialRuns</c> (#1435) also runs fewer frames than it is built for: the host sets the valid frames in
/// <see cref="FrameMaskInput"/> and the rows each state keeps in the <see cref="KeepRowsInput"/> inputs, the padded frames' inputs are zeroed before every transposed
/// convolution (so they add nothing to its overlap-add tail), and the states keep the rows after the valid frames instead of after all of them. The valid frames' outputs
/// equal those of a run built for exactly that many frames: every operation is causal, so the padded frames after them change nothing before them.
/// </para>
/// </summary>
/// <param name="b">The graph builder.</param>
/// <param name="prefix">The prefix of the state names (unique per graph within a model definition).</param>
/// <param name="frames">The frames of one run.</param>
/// <param name="partialRuns">Whether a run may have fewer valid frames than <paramref name="frames"/> (<see cref="FrameMaskInput"/>, <see cref="KeepRowsInput"/>).</param>
internal sealed class MimiStream(GraphBuilder b, string prefix, int frames = 1, bool partialRuns = false)
{
    /// <summary>
    /// The f32 input [frames, 1] of a graph built for partial runs: 1 for the run's valid frames (the first ones), 0 for the padding after them.
    /// </summary>
    public const string FrameMaskInput = "frame_mask";

    /// <summary>The prefix of <see cref="KeepRowsInput"/>'s names.</summary>
    public const string KeepRowsPrefix = "keep_rows_";

    private readonly Dictionary<(long Rate, long Rows), Value> _keepRows = [];
    private Value? _frameMask;
    /// <summary>The runtime scalar of the state writes' first row: always 0 (the states are replaced as a whole).</summary>
    public const string StateRowScalar = "state_row";

    /// <summary>
    /// The f32 input [1] of a step graph that is 1 for the first frame of a stream and 0 after it: the replicate-padded downsampling convolution then starts its state as copies
    /// of its first input row.
    /// </summary>
    public const string FreshInput = "fresh";

    private Value? _fresh;

    /// <summary>
    /// The name of the i32 input [<paramref name="rows"/>] of a graph built for partial runs that picks the rows a state of <paramref name="rows"/> rows keeps from its window,
    /// whose new rows come at <paramref name="rate"/> rows per frame: <c>valid · rate + j</c> for j below <paramref name="rows"/> (the window's last rows when every frame
    /// is valid).
    /// </summary>
    /// <param name="rate">The window's new rows per frame.</param>
    /// <param name="rows">The state's rows.</param>
    public static string KeepRowsInput(long rate, long rows) => FormattableString.Invariant($"{KeepRowsPrefix}{rate}_{rows}");

    /// <summary>
    /// The rows per frame and state rows of a <see cref="KeepRowsInput"/> name, or <see langword="null"/> when <paramref name="name"/> is not one.
    /// </summary>
    /// <param name="name">An input name.</param>
    public static (long Rate, long Rows)? ParseKeepRowsInput(string name)
    {
        if (!name.StartsWith(KeepRowsPrefix, StringComparison.Ordinal))
        {
            return null;
        }

        string[] parts = name[KeepRowsPrefix.Length..].Split('_');
        return parts.Length == 2 && long.TryParse(parts[0], System.Globalization.CultureInfo.InvariantCulture, out long rate)
            && long.TryParse(parts[1], System.Globalization.CultureInfo.InvariantCulture, out long rows) ? (rate, rows) : null;
    }

    /// <summary>
    /// The new rows <paramref name="x"/> [frames · rate, ...] of a transposed convolution with the padded frames' rows zeroed (graphs built for partial runs; otherwise
    /// <paramref name="x"/> itself).
    /// </summary>
    /// <param name="x">The transposed convolution's input.</param>
    public Value MaskPadding(Value x)
    {
        if (!partialRuns)
        {
            return x;
        }

        _frameMask ??= b.Input(FrameMaskInput, InputRole.Other, DataType.F32, new Shape(frames, 1));
        long rows = x.Shape[0].Fixed;
        long rest = x.Shape.Elements() / rows;
        var shape = new long[x.Shape.Rank];
        for (int i = 0; i < shape.Length; i++)
        {
            shape[i] = x.Shape[i].Fixed;
        }

        return b.Reshape(b.Mul(b.Reshape(x, frames, rows / frames * rest), _frameMask), shape);
    }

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

    // Writes rows [start, start + rows) of the window (computed from the state's old value) as the state's new value; start is the frames' new rows (frames · rate), so
    // with partial runs the rows after the valid frames' new rows are picked instead (KeepRowsInput).
    private void Keep(Value state, Value window, long start, long rows)
    {
        if (!partialRuns)
        {
            b.CacheWrite(state, b.Slice(window, 0, start, rows), StateRowScalar);
            return;
        }

        long rate = start / frames;
        if (!_keepRows.TryGetValue((rate, rows), out var picked))
        {
            picked = b.Input(KeepRowsInput(rate, rows), InputRole.Other, DataType.I32, new Shape(rows));
            _keepRows[(rate, rows)] = picked;
        }

        long width = window.Shape.Elements() / window.Shape[0].Fixed;
        var kept = b.Gather(b.Reshape(window, window.Shape[0].Fixed, width), picked);
        b.CacheWrite(state, window.Shape.Rank == 2 ? kept : b.Reshape(kept, state.Shape.Dims.Select(d => d.Fixed).ToArray()), StateRowScalar);
    }
}
