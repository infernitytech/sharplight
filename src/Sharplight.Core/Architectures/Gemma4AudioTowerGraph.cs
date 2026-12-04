using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Emits the audio tower graph (<see cref="ChunkedAudioTowerGraph.AudioEncodeGraph"/>) of Gemma 4 E2B / E4B's conformer
/// (<see cref="AudioTowerParameters.Gemma4Conformer"/>, llama.cpp's <c>mtmd_graph_gemma4a</c>) over one segment of log-mel frames.
/// </summary>
/// <remarks>
/// <para>Stem: the features [F, mel bins] through two <c>SequenceConv2d</c> (3×3, stride 2, padding 1, no bias in the released files), each followed by
/// a LayerNorm over its channels (weight only, eps 1e-6) and ReLU; the rows flattened (frequency, channel) and projected by <c>conv_out</c>.</para>
/// <para>Blocks (<c>audio.layers.{i}.</c>): a half-step FFN (<c>mlp</c>: RMS norm, up, SiLU, down, RMS norm, ×0.5), chunked local self-attention (RMS
/// norm, q / k / v, then per block of <see cref="BlockRows"/> query rows the <see cref="ContextRows"/> keys of the previous and its own block; queries
/// scaled by 1/(√d · ln 2) and <c>attention.q_scale</c>, keys by softplus(1)/ln 2; the relative position term q · W_rel · sinusoid(i − j) for the
/// distances 0 … <see cref="BlockRows"/>; logits soft-capped at 50; the host's mask keeps the 12 keys i − 11 … i), <c>o</c>, an RMS norm, the
/// convolution module (RMS norm, <c>pointwise1</c>, GLU, a causal depthwise convolution, RMS norm, SiLU, <c>pointwise2</c>), a second half-step FFN
/// (<c>mlp2</c>) and the block's output RMS norm. All norms use eps 1e-6 (llama.cpp hard-codes it). Every linear takes the optional clamp bounds
/// <c>{linear}.input_min/max</c> and <c>.output_min/max</c> (Gemma 3n's clippable linears).</para>
/// <para>Head: <c>output_proj</c> (with bias), a weightless RMS norm (times <c>projector_norm</c> when present) and <c>projector</c> into the
/// language model's width.</para>
/// <para>Shapes: the host pads the segment's frames to F = <see cref="BlockFrames"/> · E (E = <see cref="WellKnown.EncoderSymbol"/>, the attention
/// blocks; 4 frames per row), so the stem yields 12 · E rows. The model is causal in time after the stem, so the padded rows after the real ones
/// change nothing; the stem's second convolution reads one row past the real ones, which the input <see cref="ConvMaskInput"/> zeroes (llama.cpp's
/// zero padding). Inputs <see cref="PreviousBlocksInput"/> (i32 [E]: b, the index of block b − 1 in the zero-prefixed blocks) and
/// <see cref="AttentionMaskInput"/> (f32 [E, heads, 12, 24], 0 or −1e9) complete the blocked attention. Output [12 · E, width]; the host keeps the
/// real rows. Host side: <see cref="Speech.Gemma4AudioEncoder"/>.</para>
/// </remarks>
internal static class Gemma4AudioTowerGraph
{
    /// <summary>Query rows per attention block (llama.cpp's <c>chunk_size</c>).</summary>
    public const int BlockRows = 12;

    /// <summary>Keys per attention block: the previous block and its own (<c>chunk_size + max_past</c>).</summary>
    public const int ContextRows = 2 * BlockRows;

    /// <summary>Log-mel frames per attention block (two stride-2 convolutions: 4 frames per row).</summary>
    public const int BlockFrames = 4 * BlockRows;

    /// <summary>The f32 [rows after the first convolution, 1, 1] mask of the stem's real rows.</summary>
    public const string ConvMaskInput = "conv_row_mask";

    /// <summary>The i32 [E] index of each block's previous block in the zero-prefixed block list (block b: b).</summary>
    public const string PreviousBlocksInput = "previous_blocks";

    /// <summary>The f32 [E, heads, <see cref="BlockRows"/>, <see cref="ContextRows"/>] additive attention mask.</summary>
    public const string AttentionMaskInput = "attention_mask";

    /// <summary>The logit soft cap of the attention.</summary>
    private const float SoftCap = 50f;

    /// <summary>The rows expression of the blocked sequence.</summary>
    private const string Rows = BlockRowsExpression;

    /// <summary>The expression of the stem's output rows in terms of the block symbol.</summary>
    internal const string BlockRowsExpression = "12*" + WellKnown.EncoderSymbol;

    /// <summary>Builds the graph.</summary>
    /// <param name="p">The tower parameters.</param>
    /// <param name="weights">Looks up the canonical weights.</param>
    public static ComputeGraph Build(AudioTowerParameters p, Func<string, WeightInfo?> weights)
    {
        const string P = AudioTowerParameters.WeightPrefix;
        const float eps = 1e-6f;
        var b = new GraphBuilder(ChunkedAudioTowerGraph.AudioEncodeGraph, weights);
        int heads = p.Heads;
        int headSize = p.Hidden / p.Heads;
        Value x;
        using (b.Group("audio.stem"))
        {
            var features = b.Input(ChunkedAudioTowerGraph.FeaturesInput, InputRole.AudioFeatures, DataType.F32, new Shape(Dim.Sym(WellKnown.AudioFrameSymbol), p.MelBins));
            x = b.Reshape(features, 0, 1, p.MelBins);                                                           // [F, 1, mel]
            for (int i = 0; i < p.ConvCount; i++)
            {
                string c = $"{P}conv.{i}.";
                var attributes = Attributes.From(("strides", new long[] { 2, 2 }), ("pads", new long[] { 1, 1, 1, 1 }), ("groups", 1L));
                x = b.Emit1("SequenceConv2d", b.TryWeight(c + "bias") is { } bias ? [x, b.Weight(c + "weight"), bias] : [x, b.Weight(c + "weight")], attributes, $"audio.conv{i}");
                x = b.Contiguous(b.Permute(x, 0, 2, 1));                                                       // [T, W, C]
                x = b.TryWeight(c + "norm.weight") is { } norm ? b.Emit1("LayerNorm", [x, norm], Attributes.From(("eps", eps))) : x;
                x = b.Unary("Relu", x);
                if (i + 1 < p.ConvCount)
                {
                    var mask = b.Input(ConvMaskInput, InputRole.Other, DataType.F32, new Shape(x.Shape[0], 1, 1));
                    x = b.Contiguous(b.Permute(b.Mul(x, mask), 0, 2, 1));                                      // [T, C, W]
                }
            }

            // [rows, W, C] → [rows, W·C] in (frequency, channel) order, the rows renamed to the blocked sequence's 12·E.
            x = b.Emit1("Reshape", [x], Attributes.From(("shape", new long[] { 0, x.Shape[1].Fixed * x.Shape[2].Fixed }), ("outer_symbol", Rows)));
            x = Linear(b, x, P + "conv_out", "audio.conv_out");
        }

        var previous = b.Input(PreviousBlocksInput, InputRole.Other, DataType.I32, new Shape(Dim.Sym(WellKnown.EncoderSymbol)));
        var attentionMask = b.Input(AttentionMaskInput, InputRole.Other, DataType.F32, new Shape(Dim.Sym(WellKnown.EncoderSymbol), heads, BlockRows, ContextRows));
        var positions = PositionTable(b, p.Hidden);
        var zeroBlock = b.Constant("audio.zero_block", DataType.F32, new Shape(1, BlockRows, p.Hidden), new byte[BlockRows * p.Hidden * sizeof(float)]);
        for (int il = 0; il < p.Layers; il++)
        {
            string l = $"{P}layers.{il}.";
            using var _ = b.Group($"{P}layers.{il}");
            x = HalfStepFfn(b, x, l + "mlp.", eps);
            x = b.Add(x, Attention(b, x, l + "attention.", heads, headSize, eps, positions, zeroBlock, previous, attentionMask), $"{l}attn_residual");
            x = b.Add(x, ConvolutionModule(b, x, l + "conv.", p.Hidden, eps), $"{l}conv_residual");
            x = HalfStepFfn(b, x, l + "mlp2.", eps);
            x = b.RmsNorm(x, b.Weight(l + "output_norm.weight"), eps, $"{l}out");
        }

        if (b.HasWeight(P + "output_proj.weight"))
        {
            x = Linear(b, x, P + "output_proj", "audio.output_proj");
        }

        x = b.RmsNorm(x, b.TryWeight(P + "projector_norm.weight"), eps, "audio.projector_norm");
        x = Linear(b, x, P + "projector", ChunkedAudioTowerGraph.EmbeddingsOutput);
        b.Output(ChunkedAudioTowerGraph.EmbeddingsOutput, x);
        return b.Build();
    }

    // x + 0.5 · post_norm(down(silu(up(norm(x))))).
    private static Value HalfStepFfn(GraphBuilder b, Value x, string m, float eps)
    {
        var h = b.RmsNorm(x, b.Weight(m + "norm.weight"), eps);
        h = Linear(b, h, m + "up");
        h = Linear(b, b.Silu(h), m + "down");
        h = b.RmsNorm(h, b.TryWeight(m + "post_norm.weight"), eps);
        return b.Add(x, b.Scale(h, 0.5f), $"{m}residual");
    }

    // Chunked local self-attention (llama.cpp's blocked form): block e's queries see the keys of blocks e − 1 and e, the mask keeps the causal window.
    private static Value Attention(GraphBuilder b, Value x, string a, int heads, int headSize, float eps, Value positions, Value zeroBlock, Value previous, Value mask)
    {
        int hidden = heads * headSize;
        const string E = WellKnown.EncoderSymbol;
        var h = b.RmsNorm(x, b.Weight(a + "norm.weight"), eps);
        var q = b.Reshape(Linear(b, h, a + "q"), 0, heads, headSize);
        var k = b.Reshape(Linear(b, h, a + "k"), 0, heads, headSize);
        var v = Linear(b, h, a + "v");
        q = b.Scale(q, 1f / MathF.Sqrt(headSize) / MathF.Log(2f));
        if (b.TryWeight(a + "q_scale") is { } qScale)
        {
            q = b.Mul(q, qScale);
        }

        k = b.Scale(k, MathF.Log(1f + MathF.E) / MathF.Log(2f));
        if (b.TryWeight(a + "k_scale") is { } kScale)
        {
            k = b.Mul(k, kScale);
        }

        // Each block's keys and values: the previous block (zeros before the first) then its own, [E, 24, hidden].
        Value Context(Value t)
        {
            var blocks = Outer(b, t, E, BlockRows, hidden);
            var before = b.Gather(b.Concat(0, zeroBlock, blocks), previous);
            return b.Concat(1, before, blocks);
        }

        // Keys plus the relative position term: key s of query c in a block is k_s + W_rel · sinusoid(12 + c − s) (zero outside 0 … 12).
        var keys = Outer(b, Context(k), E, ContextRows, heads, headSize);
        keys = b.Contiguous(b.Permute(keys, 0, 2, 1, 3));                                                      // [E, H, 24, D]
        keys = Outer(b, keys, E, heads, 1, ContextRows, headSize);                                             // [E, H, 1, 24, D]
        keys = b.Add(keys, RelativeKeys(b, a, positions, heads, headSize));                                    // [E, H, 12, 24, D]
        var queries = b.Contiguous(b.Permute(Outer(b, q, E, BlockRows, heads, headSize), 0, 2, 1, 3));          // [E, H, 12, D]
        queries = Outer(b, queries, E, heads, BlockRows, 1, headSize);
        var scores = b.Emit1("BatchMatMul", [queries, keys], Attributes.From(("trans_b", true)));              // [E, H, 12, 1, 24]
        scores = Outer(b, scores, E, heads, BlockRows, ContextRows);
        scores = b.Scale(b.Unary("Tanh", b.Scale(scores, 1f / SoftCap)), SoftCap);
        var probs = b.Emit1("Softmax", [b.Add(scores, mask)]);
        var values = b.Contiguous(b.Permute(Outer(b, Context(v), E, ContextRows, heads, headSize), 0, 2, 1, 3)); // [E, H, 24, D]
        var attended = b.Emit1("BatchMatMul", [probs, values]);                                               // [E, H, 12, D]
        attended = b.Contiguous(b.Permute(attended, 0, 2, 1, 3));                                              // [E, 12, H, D]
        var o = Linear(b, Outer(b, attended, Rows, hidden), a + "o");
        return b.RmsNorm(o, b.TryWeight(a + "post_norm.weight"), eps);
    }

    // The relative key term [H, 12, 24, D]: entry (c, s) is W_rel · sinusoid(d) for d = 12 + c − s in 0 … 12, zero otherwise.
    private static Value RelativeKeys(GraphBuilder b, string a, Value positions, int heads, int headSize)
    {
        var projected = b.MatMul(positions, b.Weight(a + "relative_k.weight"));                                // [14, H·D], row 13 zero
        var index = new int[BlockRows * ContextRows];
        for (int c = 0; c < BlockRows; c++)
        {
            for (int s = 0; s < ContextRows; s++)
            {
                int d = BlockRows + c - s;
                index[(c * ContextRows) + s] = d >= 0 && d <= BlockRows ? d : BlockRows + 1;
            }
        }

        var indices = b.Constant($"{a}relative_index", DataType.I32, new Shape(index.Length), MemoryMarshal.AsBytes(index.AsSpan()).ToArray());
        var table = b.Reshape(b.Gather(projected, indices), BlockRows, ContextRows, heads, headSize);
        return b.Contiguous(b.Permute(table, 2, 0, 1, 3));
    }

    // RMS norm, pointwise1, GLU, causal depthwise convolution, RMS norm, SiLU, pointwise2.
    private static Value ConvolutionModule(GraphBuilder b, Value x, string c, int hidden, float eps)
    {
        var h = b.RmsNorm(x, b.Weight(c + "norm.weight"), eps);
        h = Linear(b, h, c + "pointwise1");
        h = b.Mul(b.Slice(h, 1, 0, hidden), b.Sigmoid(b.Slice(h, 1, hidden, hidden)));
        var kernel = b.Weight(c + "depthwise.weight");                                                         // [C, 1, K]
        long taps = kernel.Shape[2].Fixed;
        var attributes = Attributes.From(("pad_left", taps - 1), ("pad_right", 0L), ("groups", (long)hidden));
        h = b.Emit1("Conv1d", b.TryWeight(c + "depthwise.bias") is { } bias ? [h, kernel, bias] : [h, kernel], attributes);
        if (b.TryWeight(c + "depthwise_norm.weight") is { } norm)
        {
            h = b.RmsNorm(h, norm, eps);
        }

        return Linear(b, b.Silu(h), c + "pointwise2");
    }

    // Reshape with the outer dimension given as a symbol or expression and fixed inner dimensions.
    private static Value Outer(GraphBuilder b, Value x, string outer, params long[] inner)
        => b.Emit1("Reshape", [x], Attributes.From(("shape", (long[])[0, .. inner]), ("outer_symbol", outer)));

    // A linear (stem.weight, optional stem.bias) with Gemma's optional input / output clamp bounds around the product.
    private static Value Linear(GraphBuilder b, Value x, string stem, string? name = null)
    {
        x = Clamp(b, x, b.TryWeight(stem + ".input_min"), b.TryWeight(stem + ".input_max"), null);
        var lo = b.TryWeight(stem + ".output_min");
        var hi = b.TryWeight(stem + ".output_max");
        bool clampOutput = lo is not null || hi is not null;
        var y = b.Linear(x, stem + ".weight", b.HasWeight(stem + ".bias") ? stem + ".bias" : null, clampOutput ? null : name);
        return clampOutput ? Clamp(b, y, lo, hi, name) : y;
    }

    private static Value Clamp(GraphBuilder b, Value x, Value? lo, Value? hi, string? name)
    {
        if (lo is not null)
        {
            x = b.Binary("Max", x, lo, hi is null ? name : null);
        }

        if (hi is not null)
        {
            x = b.Binary("Min", x, hi, name);
        }

        return x;
    }

    // Sinusoids of the distances 0 … 12 (sines of all timescales, then cosines; llama.cpp's pos_emb) and a zero row 13, [14, hidden].
    private static Value PositionTable(GraphBuilder b, int hidden)
    {
        int rows = BlockRows + 2;
        int half = hidden / 2;
        double increment = Math.Log(10000.0) / Math.Max(half - 1, 1);
        var table = new float[rows * hidden];
        for (int d = 0; d <= BlockRows; d++)
        {
            for (int i = 0; i < half; i++)
            {
                float inverse = MathF.Exp(-(float)i * (float)increment);
                float angle = d * inverse;
                table[(d * hidden) + i] = MathF.Sin(angle);
                table[(d * hidden) + half + i] = MathF.Cos(angle);
            }
        }

        return b.Constant("audio.relative_positions", DataType.F32, new Shape(rows, hidden), MemoryMarshal.AsBytes(table.AsSpan()).ToArray());
    }
}
