using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// token2wav's whole flow for one streamed chunk as one graph over device-resident caches (#1575): all Euler steps, each running the conditional and the
/// unconditional estimator evaluation as one batch of 2F rows, and the guided Euler update between them, so a chunk's flow is one submission instead of
/// 2 · steps passes whose block caches went through the host (#1566: ~330 MB copied into the inputs per chunk, and a command-buffer wait per pass that sat
/// behind the language model's decode steps).
/// <para>
/// Caches (<see cref="MiniCpmoToken2WavFlowStates"/>): a step's block keeps its keys and values in two regions of R rows (conditional, unconditional). The
/// cache's C rows sit at [A, A + C) of a region in the reference's order (the newest chunk first). A chunk writes its F rows at [A − F, A) and attends
/// [A − F, A + C) through row spans, the order the reference concatenates them in (its rows, then the cache). After the attention the cache is trimmed as
/// <see cref="MiniCpmoToken2WavStream"/> trims it: the host passes the rows to keep and where they go (<see cref="KeepConditionalInput"/>, the keep
/// scalars), gathered and written back after the attention read them. Usually that moves only the last <see cref="MiniCpmoToken2WavStream.HistoryFrames"/>
/// rows behind the first P; when the cache came too close to the region's start for the next chunk, the whole kept cache moves to the region's end.
/// The convolution rows are states too ([4, 2 · hidden]: conditional, unconditional).
/// </para>
/// <para>
/// <see cref="BuildInit"/> loads a voice's prompt cache into the states, the conformer's included (one run when a stream of a voice that is not the resident
/// one starts; #1583: it also writes the resident copy that later streams of the voice start from with a device copy).
/// </para>
/// </summary>
internal static class MiniCpmoToken2WavFlowGraph
{
    /// <summary>The flow graph's name.</summary>
    public const string FlowGraph = "t2w_flow";

    /// <summary>The prompt-cache loading graph's name.</summary>
    public const string InitGraph = "t2w_flow_init";

    /// <summary>The starting noise [F, 80].</summary>
    public const string SampleInput = "x";

    /// <summary>The encoder's mean, then zeros (the unconditional evaluation's) [2F, 80].</summary>
    public const string MeanInput = "mu2";

    /// <summary>The speaker condition on every conditional row, then zeros [2F, 80].</summary>
    public const string SpeakerInput = "speaker2";

    /// <summary>The mel condition (zero after a prompt) [2F, 80].</summary>
    public const string CondInput = "cond2";

    /// <summary>0 … F − 1 [F]: the conditional rows of the batch.</summary>
    public const string ConditionalRowsInput = "rows_c";

    /// <summary>F … 2F − 1 [F]: the unconditional rows of the batch.</summary>
    public const string UnconditionalRowsInput = "rows_u";

    /// <summary>The key rows every conditional query row attends [F, 2] (first, count): from A − F, F + C rows.</summary>
    public const string ConditionalSpansInput = "spans_c";

    /// <summary>The key rows every unconditional query row attends [F, 2]: from R + A − F, F + C rows.</summary>
    public const string UnconditionalSpansInput = "spans_u";

    /// <summary>The conditional region's rows that stay in the cache after the chunk, in order [H] (written from <see cref="KeepConditionalScalar"/> on).</summary>
    public const string KeepConditionalInput = "keep_c";

    /// <summary>The unconditional region's rows that stay [H].</summary>
    public const string KeepUnconditionalInput = "keep_u";

    /// <summary>F, F + 1 [2]: the rows of [cached rows, convolution input] that become a block's next convolution rows.</summary>
    public const string ConvTailInput = "conv_tail";

    /// <summary>The chunk's mel [F, 80] after the last step.</summary>
    public const string MelOutput = "mel";

    /// <summary>The kept rows (symbol).</summary>
    public const string KeepSymbol = "H";

    /// <summary>The first conditional row the chunk's keys and values go to (A − F).</summary>
    public const string WriteConditionalScalar = "t2w_write_c";

    /// <summary>The first unconditional row the chunk's keys and values go to (R + A − F).</summary>
    public const string WriteUnconditionalScalar = "t2w_write_u";

    /// <summary>The first conditional row the kept rows go to.</summary>
    public const string KeepConditionalScalar = "t2w_keep_c";

    /// <summary>The first unconditional row the kept rows go to.</summary>
    public const string KeepUnconditionalScalar = "t2w_keep_u";

    /// <summary>Always 0 (the convolution rows' offset).</summary>
    public const string ZeroScalar = "t2w_zero";

    /// <summary>The prompt rows of <see cref="BuildInit"/> (symbol).</summary>
    public const string PromptSymbol = "P";

    /// <summary>The first conditional row of the prompt cache (R − P).</summary>
    public const string InitConditionalScalar = "t2w_init_c";

    /// <summary>The first unconditional row of the prompt cache (2R − P).</summary>
    public const string InitUnconditionalScalar = "t2w_init_u";

    /// <summary>The prompt tokens of <see cref="BuildInit"/> (symbol: rows of a token-rate conformer layer's prompt cache).</summary>
    public const string PromptTokenSymbol = "PT";

    /// <summary>The first row of the conditional resident prompt cache (2R).</summary>
    public const string InitPristineConditionalScalar = "t2w_init_pc";

    /// <summary>The first row of the unconditional resident prompt cache (2R + pristine rows).</summary>
    public const string InitPristineUnconditionalScalar = "t2w_init_pu";

    /// <summary>The first row of the convolution states' resident copy (4).</summary>
    public const string InitPristineConvScalar = "t2w_init_pconv";

    /// <summary>The first row of a token-rate conformer layer's resident prompt cache (its cache rows).</summary>
    public const string InitPristineLayerScalar = "t2w_init_player";

    /// <summary>The first row of a frame-rate conformer layer's resident prompt cache (its cache rows).</summary>
    public const string InitPristineUpLayerScalar = "t2w_init_pup";

    private const int Hidden = MiniCpmoToken2WavGraphs.Hidden;
    private const int Heads = MiniCpmoToken2WavGraphs.Heads;
    private const int HeadDim = MiniCpmoToken2WavGraphs.HeadDim;
    private const int MelBins = MiniCpmoToken2WavGraphs.MelBins;

    /// <summary>A prompt cache's keys | values of a step's block and evaluation [P, heads, 2 · head dim] (<see cref="BuildInit"/>).</summary>
    /// <param name="batch">0 conditional, 1 unconditional.</param>
    /// <param name="step">The Euler step.</param>
    /// <param name="block">The block.</param>
    public static string InitKvInput(int batch, int step, int block) => $"init_kv.{batch}.{step}.{block}";

    /// <summary>A prompt cache's convolution rows of a step's block [4, 2 · hidden] (conditional, unconditional) (<see cref="BuildInit"/>).</summary>
    /// <param name="step">The Euler step.</param>
    /// <param name="block">The block.</param>
    public static string InitConvInput(int step, int block) => $"init_conv.{step}.{block}";

    /// <summary>A voice's prompt cache of a conformer layer [PT or 2 · PT, heads, 2 · head dim] (<see cref="BuildInit"/>).</summary>
    /// <param name="layer">The layer (token-rate layers first).</param>
    public static string InitLayerInput(int layer) => $"init_layer.{layer}";

    /// <summary>
    /// The guided Euler schedule: per step the flow time and the step width, computed in single precision exactly as the host loop of
    /// <see cref="MiniCpmoToken2Wav.MelChunk"/> did, so the device's update uses the same constants.
    /// </summary>
    /// <param name="steps">Euler steps.</param>
    public static (float Time, float Width)[] Schedule(int steps)
    {
        var span = MiniCpmoToken2Wav.TimeSpan(steps);
        var schedule = new (float, float)[steps];
        float t = span[0];
        float dt = span[1] - span[0];
        for (int step = 1; step <= steps; step++)
        {
            schedule[step - 1] = (t, dt);
            t += dt;
            if (step < steps)
            {
                dt = span[step + 1] - t;
            }
        }

        return schedule;
    }

    /// <summary>Builds the flow graph.</summary>
    /// <param name="weights">Looks up the weights.</param>
    /// <param name="states">The caches.</param>
    /// <param name="guidance">The classifier-free guidance weight (0.7): velocity = (1 + g) · cond − g · uncond.</param>
    public static ComputeGraph BuildFlow(Func<string, WeightInfo?> weights, MiniCpmoToken2WavFlowStates states, float guidance)
    {
        var b = new GraphBuilder(FlowGraph, weights);
        var F = Dim.Sym(MiniCpmoToken2WavGraphs.FrameSymbol);
        var H = Dim.Sym(KeepSymbol);
        var x = b.Input(SampleInput, InputRole.Other, DataType.F32, new Shape(F, MelBins));
        var mu = b.Input(MeanInput, InputRole.Other, DataType.F32, new Shape(F + F, MelBins));
        var speaker = b.Input(SpeakerInput, InputRole.Other, DataType.F32, new Shape(F + F, MelBins));
        var cond = b.Input(CondInput, InputRole.Other, DataType.F32, new Shape(F + F, MelBins));
        var rows = new[]
        {
            b.Input(ConditionalRowsInput, InputRole.Other, DataType.I32, new Shape(F)),
            b.Input(UnconditionalRowsInput, InputRole.Other, DataType.I32, new Shape(F)),
        };
        var spans = new[]
        {
            b.Input(ConditionalSpansInput, InputRole.RowSpans, DataType.I32, new Shape(F, 2)),
            b.Input(UnconditionalSpansInput, InputRole.RowSpans, DataType.I32, new Shape(F, 2)),
        };
        var keep = new[]
        {
            b.Input(KeepConditionalInput, InputRole.Other, DataType.I32, new Shape(H)),
            b.Input(KeepUnconditionalInput, InputRole.Other, DataType.I32, new Shape(H)),
        };
        var convTail = b.Input(ConvTailInput, InputRole.Other, DataType.I32, new Shape(2));
        var convRows = new[] { IntConstant(b, "t2w.conv_rows_c", [0, 1]), IntConstant(b, "t2w.conv_rows_u", [2, 3]) };
        foreach (string scalar in (string[])[WriteConditionalScalar, WriteUnconditionalScalar, KeepConditionalScalar, KeepUnconditionalScalar, ZeroScalar])
        {
            b.RuntimeScalar(scalar);
        }

        const string e = "flow.decoder.estimator.";
        float conditionalWeight = (float)(1.0 + guidance);
        var schedule = Schedule(states.Steps);
        for (int s = 0; s < states.Steps; s++)
        {
            var (time, width) = schedule[s];
            var activated = MiniCpmoToken2WavGraphs.TimeCondition(b, b.Constant($"t2w.flow_time.{s}", new Shape(1, 1), [time]), e);
            var h = b.Linear(b.Concat(1, b.Concat(0, x, x), mu, speaker, cond), e + "in_proj.weight", e + "in_proj.bias");
            for (int i = 0; i < states.Blocks; i++)
            {
                int index = states.Index(s, i);
                var io = new BlockIo(b.State(states.Keys[index]), b.State(states.Values[index]), b.State(states.Conv[index]), rows, spans, keep, convRows, convTail);
                h = Block(b, h, activated, io, $"{e}blocks.{i}.");
            }

            var velocity = MiniCpmoToken2WavGraphs.FinalLayer(b, h, activated, e);
            var guided = b.Sub(b.Scale(b.Gather(velocity, rows[0]), conditionalWeight), b.Scale(b.Gather(velocity, rows[1]), guidance));
            x = b.Add(x, b.Scale(guided, width));
        }

        b.Output(MelOutput, x);
        return b.Build();
    }

    /// <summary>
    /// Builds the graph that writes a voice's prompt cache into the states: the flow's P rows from row R − P of each region on, the convolution rows, the
    /// conformer layers' PT (2 · PT) rows from row 0 on, and with a resident copy (<see cref="MiniCpmoToken2WavFlowStates.HasPristine"/>) all of them
    /// once more into the copy's rows.
    /// </summary>
    /// <param name="states">The caches.</param>
    public static ComputeGraph BuildInit(MiniCpmoToken2WavFlowStates states)
    {
        var b = new GraphBuilder(InitGraph, _ => null);
        var P = Dim.Sym(PromptSymbol);
        var PT = Dim.Sym(PromptTokenSymbol);
        b.RuntimeScalar(ZeroScalar);
        bool pristine = states.HasPristine;
        string[] offsets = [InitConditionalScalar, InitUnconditionalScalar];
        string[] pristineOffsets = [InitPristineConditionalScalar, InitPristineUnconditionalScalar];
        Value? last = null;
        for (int s = 0; s < states.Steps; s++)
        {
            for (int i = 0; i < states.Blocks; i++)
            {
                int index = states.Index(s, i);
                var keys = b.State(states.Keys[index]);
                var values = b.State(states.Values[index]);
                for (int batch = 0; batch < 2; batch++)
                {
                    var kv = b.Input(InitKvInput(batch, s, i), InputRole.Other, DataType.F32, new Shape(P, Heads, 2 * HeadDim));
                    var k = b.Contiguous(b.Slice(kv, 2, 0, HeadDim));
                    var v = b.Contiguous(b.Slice(kv, 2, HeadDim, HeadDim));
                    b.CacheWrite(keys, k, offsets[batch]);
                    b.CacheWrite(values, v, offsets[batch]);
                    if (pristine)
                    {
                        b.CacheWrite(keys, k, pristineOffsets[batch]);
                        b.CacheWrite(values, v, pristineOffsets[batch]);
                    }
                }

                var conv = b.Input(InitConvInput(s, i), InputRole.Other, DataType.F32, new Shape(4, 2 * Hidden));
                var convState = b.State(states.Conv[index]);
                b.CacheWrite(convState, conv, ZeroScalar);
                if (pristine)
                {
                    b.CacheWrite(convState, conv, InitPristineConvScalar);
                }

                last = conv;
            }
        }

        for (int l = 0; l < states.Layers.Length; l++)
        {
            bool up = states.LayerScale(l) == 2;
            var layer = b.Input(InitLayerInput(l), InputRole.Other, DataType.F32, new Shape(up ? PT + PT : PT, Heads, 2 * HeadDim));
            var state = b.State(states.Layers[l]);
            b.CacheWrite(state, layer, ZeroScalar);
            if (pristine)
            {
                b.CacheWrite(state, layer, up ? InitPristineUpLayerScalar : InitPristineLayerScalar);
            }
        }

        // A graph needs an output; the convolution rows of the last block are a few KB.
        b.Output("done", b.Scale(last!, 1f));
        return b.Build();
    }

    // DiTBlock.forward_chunk over the batch [2F, hidden] (conditional rows, then unconditional): the projections, LayerNorms and MLP run over both
    // evaluations at once; each evaluation's attention attends its region through the spans; the causal convolutions run per evaluation.
    private static Value Block(GraphBuilder b, Value x, Value activated, BlockIo io, string p)
    {
        using var _ = b.Group(p.TrimEnd('.'));
        var modulation = b.Linear(activated, p + "adaLN_modulation.1.weight", p + "adaLN_modulation.1.bias");
        Value Chunk(int i) => b.Slice(modulation, 1, (long)i * Hidden, Hidden);
        var layerNorm = Attributes.From(("eps", 1e-6f));

        var h = MiniCpmoToken2WavGraphs.Modulate(b, b.Emit1("LayerNorm", [x], layerNorm), Chunk(0), Chunk(1));
        var q = MiniCpmoToken2WavGraphs.HeadNorm(b, b.Reshape(b.Linear(h, p + "attn.to_q.weight", p + "attn.to_q.bias"), 0, Heads, HeadDim), p + "attn.q_norm");
        var k = MiniCpmoToken2WavGraphs.HeadNorm(b, b.Reshape(b.Linear(h, p + "attn.to_k.weight", p + "attn.to_k.bias"), 0, Heads, HeadDim), p + "attn.k_norm");
        var v = b.Reshape(b.Linear(h, p + "attn.to_v.weight", p + "attn.to_v.bias"), 0, Heads, HeadDim);
        string[] writes = [WriteConditionalScalar, WriteUnconditionalScalar];
        for (int batch = 0; batch < 2; batch++)
        {
            b.CacheWrite(io.Keys, b.Gather(k, io.Rows[batch]), writes[batch]);
            b.CacheWrite(io.Values, b.Gather(v, io.Rows[batch]), writes[batch]);
        }

        // One attention per evaluation over its region: one op over both batches would give the 64-query block holding rows of both
        // evaluations the union of both regions as its key range (about three times each region's keys). (#1575 split them for Metal's NaN
        // rows there, fixed by #1582.)
        var scale = Attributes.From(("scale", 1f / MathF.Sqrt(HeadDim)), ("causal", false));
        var attention = b.Concat(0,
            b.Emit1("Attention", [b.Gather(q, io.Rows[0]), io.Keys, io.Values, io.Spans[0]], scale, p + "attn"),
            b.Emit1("Attention", [b.Gather(q, io.Rows[1]), io.Keys, io.Values, io.Spans[1]], scale, p + "attn_u"));
        // The trim: the kept rows, gathered once the attention read the cache, then written back.
        string[] keeps = [KeepConditionalScalar, KeepUnconditionalScalar];
        for (int batch = 0; batch < 2; batch++)
        {
            var kept = b.After(io.Keep[batch], attention);
            b.CacheWrite(io.Keys, b.Gather(io.Keys, kept), keeps[batch]);
            b.CacheWrite(io.Values, b.Gather(io.Values, kept), keeps[batch]);
        }

        attention = b.Linear(b.Reshape(attention, 0, Hidden), p + "attn.proj.weight", p + "attn.proj.bias");
        x = b.Add(x, b.Mul(Chunk(2), attention));

        h = MiniCpmoToken2WavGraphs.Modulate(b, b.Emit1("LayerNorm", [x], layerNorm), Chunk(6), Chunk(7));
        var outputs = new Value[2];
        var tails = new Value[2];
        for (int batch = 0; batch < 2; batch++)
        {
            var cached = b.Gather(io.Conv, io.ConvRows[batch]);
            var c = b.Concat(0, b.Slice(cached, 1, 0, Hidden), b.Gather(h, io.Rows[batch]));
            var tail = b.Gather(c, io.ConvTail);
            c = b.Conv1dModule(c, p + "conv.block.1", 0, 0);
            c = b.Unary("Mish", b.LayerNormModule(c, p + "conv.block.3", 1e-5f));
            c = b.Concat(0, b.Slice(cached, 1, Hidden, Hidden), c);
            tails[batch] = b.Concat(1, tail, b.Gather(c, io.ConvTail));
            outputs[batch] = b.Conv1dModule(c, p + "conv.block.6", 0, 0);
        }

        b.CacheWrite(io.Conv, b.Concat(0, tails[0], tails[1]), ZeroScalar);
        x = b.Add(x, b.Mul(Chunk(8), b.Concat(0, outputs[0], outputs[1])));

        h = MiniCpmoToken2WavGraphs.Modulate(b, b.Emit1("LayerNorm", [x], layerNorm), Chunk(3), Chunk(4));
        h = b.Linear(b.Unary("GeluTanh", b.Linear(h, p + "mlp.fc1.weight", p + "mlp.fc1.bias")), p + "mlp.fc2.weight", p + "mlp.fc2.bias");
        return b.Add(x, b.Mul(Chunk(5), h));
    }

    private static Value IntConstant(GraphBuilder b, string name, int[] values)
        => b.Constant(name, DataType.I32, new Shape(values.Length), MemoryMarshal.AsBytes(values.AsSpan()).ToArray());

    private sealed record BlockIo(Value Keys, Value Values, Value Conv, Value[] Rows, Value[] Spans, Value[] Keep, Value[] ConvRows, Value ConvTail);
}
