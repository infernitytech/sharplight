using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Emits the audio tower graph (<see cref="ChunkedAudioTowerGraph.AudioEncodeGraph"/>) of a causal streaming audio language model (Voxtral
/// Realtime, <see cref="AudioTowerParameters.Causal"/>): log-mel frames [F, mel bins] (F even, a symbol) through two causally padded <c>Conv1d</c>
/// layers (strides 1 and 2, GELU), pre-norm transformer layers with RMS norms, rotary positions, SwiGLU MLPs and attention that sees only the last
/// <see cref="AudioTowerParameters.SlidingWindow"/> rows (row spans), the output RMS norm, then every <see cref="AudioTowerParameters.Downsample"/>
/// consecutive rows concatenated and the two-layer projector (no biases) into the language model's width. Because the attention is causal, the output
/// of an earlier row never depends on later audio: a recording can be encoded in pieces with the same result as in one pass.
/// </summary>
internal static class CausalAudioTowerGraph
{
    /// <summary>The f32 kernel views of the convolutions (same as the Whisper tower's).</summary>
    /// <param name="p">The tower parameters.</param>
    /// <param name="weight">Looks up a weight.</param>
    public static IEnumerable<WeightInfo> DerivedWeights(AudioTowerParameters p, Func<string, WeightInfo?> weight) => WhisperAudioTowerGraph.DerivedWeights(p, weight);

    /// <summary>Builds the graph.</summary>
    /// <param name="p">The tower parameters.</param>
    /// <param name="weights">Looks up the canonical and derived weights.</param>
    public static ComputeGraph Build(AudioTowerParameters p, Func<string, WeightInfo?> weights)
    {
        var b = new GraphBuilder(ChunkedAudioTowerGraph.AudioEncodeGraph, weights);
        Value x;
        Value positions;
        Value spans;
        using (b.Group("audio.stem"))
        {
            x = Stem(b, p);
            positions = b.Input(ChunkedAudioTowerGraph.PositionsInput, InputRole.Positions, DataType.I32, new Shape(x.Shape[0], 1));
            spans = b.Input(ChunkedAudioTowerGraph.SpansInput, InputRole.RowSpans, DataType.I32, new Shape(x.Shape[0], 2));
        }

        x = Layers(b, x, p, positions, spans, states: null);
        b.Output(ChunkedAudioTowerGraph.EmbeddingsOutput, Head(b, x, p));
        return b.Build();
    }

    /// <summary>
    /// The graph of the convolution stem alone (<see cref="StemGraph"/>): log-mel frames [F, mel bins] (F even) to the rows [F / 2, hidden] after both
    /// convolutions (output <see cref="StemOutput"/>). The convolutions are causal, so given four frames of left context the rows of the frames after
    /// them equal a whole recording's; the first two rows of such a pass (the context's) are dropped by the caller.
    /// </summary>
    /// <param name="p">The tower parameters.</param>
    /// <param name="weights">Looks up the canonical and derived weights.</param>
    public static ComputeGraph BuildStem(AudioTowerParameters p, Func<string, WeightInfo?> weights)
    {
        var b = new GraphBuilder(StemGraph, weights);
        Value x;
        using (b.Group("audio.stem"))
        {
            x = Stem(b, p);
        }

        b.Output(StemOutput, x);
        return b.Build();
    }

    /// <summary>
    /// The states of <see cref="BuildStream"/>: per layer the rotated keys and the values of every row of a window
    /// (<see cref="AudioTowerParameters.WindowFrames"/> / 2 rows, f32, so cached rows equal the one-pass graph's).
    /// </summary>
    /// <param name="p">The tower parameters.</param>
    public static StateDefinition[] StreamStates(AudioTowerParameters p)
    {
        var shape = new Shape(p.WindowFrames / 2, p.Heads, p.HeadSize);
        var states = new StateDefinition[2 * p.Layers];
        for (int il = 0; il < p.Layers; il++)
        {
            string g = $"{AudioTowerParameters.WeightPrefix}layers.{il}";
            states[2 * il] = new StateDefinition { Name = $"{g}.stream_k", Type = DataType.F32, Shape = shape, Kind = StateKind.Other, Group = g };
            states[(2 * il) + 1] = new StateDefinition { Name = $"{g}.stream_v", Type = DataType.F32, Shape = shape, Kind = StateKind.Other, Group = g };
        }

        return states;
    }

    /// <summary>
    /// The incremental form of the tower after the stem (<see cref="StreamGraph"/>): new stem rows [R, hidden] (R a multiple of
    /// <see cref="AudioTowerParameters.Downsample"/>, symbol <see cref="WellKnown.AudioFrameSymbol"/>) at the window's rows from
    /// <see cref="WellKnown.PastScalar"/> on, with their positions and row spans; every layer writes the new rows' keys and values into its
    /// <see cref="StreamStates"/> and attends over the cached rows by the spans, so the embeddings (<see cref="WellKnown.EncoderSymbol"/> rows) equal the
    /// one-pass graph's rows of the same window.
    /// </summary>
    /// <param name="p">The tower parameters.</param>
    /// <param name="weights">Looks up the canonical and derived weights.</param>
    /// <param name="states">The states of <see cref="StreamStates"/>.</param>
    public static ComputeGraph BuildStream(AudioTowerParameters p, Func<string, WeightInfo?> weights, StateDefinition[] states)
    {
        var b = new GraphBuilder(StreamGraph, weights);
        var rows = Dim.Sym(WellKnown.AudioFrameSymbol);
        var x = b.Input(StreamRowsInput, InputRole.HiddenStates, DataType.F32, new Shape(rows, p.Hidden));
        var positions = b.Input(ChunkedAudioTowerGraph.PositionsInput, InputRole.Positions, DataType.I32, new Shape(rows, 1));
        var spans = b.Input(ChunkedAudioTowerGraph.SpansInput, InputRole.RowSpans, DataType.I32, new Shape(rows, 2));
        x = Layers(b, x, p, positions, spans, states);
        b.Output(ChunkedAudioTowerGraph.EmbeddingsOutput, Head(b, x, p));
        return b.Build();
    }

    /// <summary>The graph of the convolution stem (<see cref="BuildStem"/>).</summary>
    public const string StemGraph = "audio_encode_stem";

    /// <summary>The output of <see cref="StemGraph"/>: the rows after the convolutions.</summary>
    public const string StemOutput = "stem_rows";

    /// <summary>The incremental tower graph (<see cref="BuildStream"/>).</summary>
    public const string StreamGraph = "audio_encode_stream";

    /// <summary>The stem rows input of <see cref="StreamGraph"/>.</summary>
    public const string StreamRowsInput = "stem_rows";

    private static Value Stem(GraphBuilder b, AudioTowerParameters p)
    {
        const string P = AudioTowerParameters.WeightPrefix;
        var x = b.Input(ChunkedAudioTowerGraph.FeaturesInput, InputRole.AudioFeatures, DataType.F32, new Shape(Dim.Sym(WellKnown.AudioFrameSymbol), p.MelBins));
        for (int i = 0; i < p.ConvCount; i++)
        {
            string bias = $"{P}conv.{i}.bias";
            Value[] inputs = b.HasWeight(bias) ? [x, b.Weight(WhisperAudioTowerGraph.KernelName(i)), b.Weight(bias)] : [x, b.Weight(WhisperAudioTowerGraph.KernelName(i))];
            long stride = i == 0 ? 1L : 2L;
            var attributes = Attributes.From(("stride", stride), ("pad_left", 3L - stride), ("pad_right", 0L));
            x = TowerBlocks.Activation(b, b.Emit1("Conv1d", inputs, attributes, $"audio.conv{i}"), "gelu");
        }

        return x;
    }

    private static Value Head(GraphBuilder b, Value x, AudioTowerParameters p)
    {
        const string P = AudioTowerParameters.WeightPrefix;
        x = b.RmsNorm(x, b.Weight(P + "output_norm.weight"), p.Eps, "audio.output_norm");
        x = b.Emit1("Reshape", [x], Attributes.From(("shape", new long[] { 0, (long)p.Hidden * p.Downsample }), ("outer_symbol", WellKnown.EncoderSymbol)));
        x = AudioTowerLayers.Linear(b, x, P + "projector.1", "audio.projector1");
        x = TowerBlocks.Activation(b, x, p.Activation);
        return AudioTowerLayers.Linear(b, x, P + "projector.2", ChunkedAudioTowerGraph.EmbeddingsOutput);
    }

    private static Value Layers(GraphBuilder b, Value x, AudioTowerParameters p, Value positions, Value spans, StateDefinition[]? states)
    {
        const string P = AudioTowerParameters.WeightPrefix;
        int inner = p.Heads * p.HeadSize;
        float scale = 1f / MathF.Sqrt(p.HeadSize);
        var rope = Attributes.From(("dims", p.HeadSize), ("base", p.RopeBase), ("style", "neox"));
        for (int il = 0; il < p.Layers; il++)
        {
            using var _ = b.Group($"{P}layers.{il}");
            string l = $"{P}layers.{il}.";
            var h = b.RmsNorm(x, b.Weight(l + "input_norm.weight"), p.Eps);
            var q = b.Emit1("Rope", [b.Reshape(AudioTowerLayers.Linear(b, h, l + "attention.q"), 0, p.Heads, p.HeadSize), positions], rope);
            var k = b.Emit1("Rope", [b.Reshape(AudioTowerLayers.Linear(b, h, l + "attention.k"), 0, p.Heads, p.HeadSize), positions], rope);
            var v = b.Reshape(AudioTowerLayers.Linear(b, h, l + "attention.v"), 0, p.Heads, p.HeadSize);
            if (states is not null)
            {
                var kc = b.State(states[2 * il]);
                var vc = b.State(states[(2 * il) + 1]);
                b.CacheWrite(kc, k);
                b.CacheWrite(vc, v);
                (k, v) = (kc, vc);
            }

            var attention = b.Emit1("Attention", [q, k, v, spans], Attributes.From(("scale", scale), ("causal", false)), $"{l}attn");
            x = b.Add(x, AudioTowerLayers.Linear(b, b.Reshape(attention, 0, inner), l + "attention.o"), $"{l}attn_residual");
            h = b.RmsNorm(x, b.Weight(l + "post_attention_norm.weight"), p.Eps);
            var gate = TowerBlocks.Activation(b, AudioTowerLayers.Linear(b, h, l + "mlp.gate"), "silu");
            var mlp = AudioTowerLayers.Linear(b, b.Mul(gate, AudioTowerLayers.Linear(b, h, l + "mlp.up")), l + "mlp.down");
            x = b.Add(x, mlp, $"{l}out");
        }

        return x;
    }
}
