using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.TimeSeries;

namespace Sharplight.Architectures;

/// <summary>
/// Emits the Moirai forecasters (see <see cref="TimeSeriesGraphs"/>): uni2ts' pre-norm transformer (RMS norms, query / key RMS norms per head, rotary time
/// positions on the first half of every head with GPT-J pairs, a SiLU-gated feed-forward block, a final RMS norm) between
/// <list type="bullet">
/// <item><description>Moirai 1.x (<see cref="TimeSeriesGraphs.MaskedEncoderGraph"/>): the linear patch projection of one patch size, the learned mask embedding
/// on the horizon rows, bidirectional attention, and the fused distribution head of that patch size on the read rows;</description></item>
/// <item><description>Moirai 2.0 (<see cref="TimeSeriesGraphs.QuantileDecoderGraph"/>): residual-block input and output projections around attention that
/// the host's spans make causal in time;</description></item>
/// <item><description>Moirai-MoE (<see cref="TimeSeriesGraphs.MixtureDecoderGraph"/>): the input projection silu(in(x)) through <c>feat_proj</c> plus the residual
/// projection <c>res_proj</c>, attention the host's spans make causal in time, a mixture-of-experts feed-forward block routed by the Euclidean distance of
/// every row to the layer's 32 centroids (the 2 farthest experts, mixed by the softmax of their distances, as uni2ts' <c>MoEFeedForward</c>), and the
/// distribution head on the read rows (each the next patch's mixture).</description></item>
/// </list>
/// Graphs built for several variates (<c>variateColumns</c> &gt; 0, the dimension <see cref="TimeSeriesGraphs.VariateColumnsDimension"/>; every form)
/// read the one-hot variate id of every row (<see cref="TimeSeriesGraphs.VariatesInput"/>) and add uni2ts' binary variate attention bias
/// (<c>self_attn.var_attn_bias.emb.weight</c> [2, heads]: row 0 for keys of another variate, row 1 for keys of the same variate) to the scores through
/// extra query / key columns: the keys carry the one-hot id, the queries per head <c>w0 + onehot · (w1 − w0)</c> divided by the score scale, so the
/// product of a query and a key is exactly the bias of the pair. Without variates the bias is not emitted: within one univariate series it adds the same
/// value to every score of a head.
/// </summary>
internal static class MoiraiGraph
{
    /// <summary>Builds the masked-encoder graph of patch size <paramref name="patchSize"/> (Moirai 1.x).</summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="patchSize">The patch size.</param>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="variateColumns">The variate columns (a multiple of 8, the most variates one pass packs), or 0 for univariate passes without the variate bias.</param>
    public static ComputeGraph BuildEncoder(MoiraiParameters p, int patchSize, Func<string, WeightInfo?> weights, int variateColumns = 0)
    {
        var b = new GraphBuilder(TimeSeriesGraphs.MaskedEncoderGraph(patchSize), weights);
        var rows = Dim.Sym(TimeSeriesGraphs.PatchSymbol);
        var patches = b.Input(TimeSeriesGraphs.PatchesInput, InputRole.Other, DataType.F32, new Shape(rows, patchSize));
        var predict = b.Input(TimeSeriesGraphs.PredictMaskInput, InputRole.Other, DataType.F32, new Shape(rows, 1));
        var (positions, spans, read) = Common(b);
        var variates = Variates(b, variateColumns);
        Value x;
        using (b.Group("input"))
        {
            x = Linear(b, patches, $"in_proj.p{patchSize}");
            x = b.Add(b.Mul(x, b.Scale(predict, -1f, 1f)), b.Mul(predict, b.Weight("mask_encoding.weight")));
        }

        x = Encoder(b, x, positions, spans, p, variates);
        using (b.Group("output"))
        {
            b.Output(TimeSeriesGraphs.DistributionOutput, Linear(b, b.Gather(x, read), $"param_proj.p{patchSize}"));
        }

        return b.Build();
    }

    /// <summary>Builds the quantile-decoder graph (Moirai 2.0).</summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="variateColumns">As for <see cref="BuildEncoder"/>.</param>
    public static ComputeGraph BuildDecoder(MoiraiParameters p, Func<string, WeightInfo?> weights, int variateColumns = 0)
    {
        var b = new GraphBuilder(TimeSeriesGraphs.QuantileDecoderGraph, weights);
        var rows = Dim.Sym(TimeSeriesGraphs.PatchSymbol);
        var patches = b.Input(TimeSeriesGraphs.PatchesInput, InputRole.Other, DataType.F32, new Shape(rows, 2 * p.PatchSize));
        var (positions, spans, read) = Common(b);
        var variates = Variates(b, variateColumns);
        Value x;
        using (b.Group("input"))
        {
            x = ResidualBlock(b, patches, "in_proj");
        }

        x = Encoder(b, x, positions, spans, p, variates);
        using (b.Group("output"))
        {
            b.Output(TimeSeriesGraphs.TokenQuantilesOutput, ResidualBlock(b, b.Gather(x, read), "out_proj"));
        }

        return b.Build();
    }

    /// <summary>Builds the mixture-decoder graph (Moirai-MoE).</summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="variateColumns">As for <see cref="BuildEncoder"/>.</param>
    public static ComputeGraph BuildMixtureDecoder(MoiraiParameters p, Func<string, WeightInfo?> weights, int variateColumns = 0)
    {
        var b = new GraphBuilder(TimeSeriesGraphs.MixtureDecoderGraph, weights);
        var rows = Dim.Sym(TimeSeriesGraphs.PatchSymbol);
        int ps = p.PatchSize;
        var patches = b.Input(TimeSeriesGraphs.PatchesInput, InputRole.Other, DataType.F32, new Shape(rows, ps));
        var (positions, spans, read) = Common(b);
        var variates = Variates(b, variateColumns);
        Value x;
        using (b.Group("input"))
        {
            x = b.Add(Linear(b, b.Silu(Linear(b, patches, $"in_proj.p{ps}")), $"feat_proj.p{ps}"), Linear(b, patches, $"res_proj.p{ps}"));
        }

        x = Encoder(b, x, positions, spans, p, variates);
        using (b.Group("output"))
        {
            b.Output(TimeSeriesGraphs.DistributionOutput, Linear(b, b.Gather(x, read), $"param_proj.p{ps}"));
        }

        return b.Build();
    }

    private static (Value Positions, Value Spans, Value Read) Common(GraphBuilder b)
    {
        var rows = Dim.Sym(TimeSeriesGraphs.PatchSymbol);
        var positions = b.Input(TimeSeriesGraphs.PositionsInput, InputRole.Positions, DataType.I32, new Shape(rows, 1));
        var spans = b.Input(TimeSeriesGraphs.SpansInput, InputRole.RowSpans, DataType.I32, new Shape(rows, 2));
        var read = b.Input(TimeSeriesGraphs.ReadRowsInput, InputRole.Other, DataType.I32, new Shape(Dim.Sym(TimeSeriesGraphs.ReadSymbol)));
        return (positions, spans, read);
    }

    // The one-hot variate ids [rows, C], or null for univariate graphs.
    private static Value? Variates(GraphBuilder b, int columns)
    {
        if (columns == 0)
        {
            return null;
        }

        if (columns < 0 || columns % 8 != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(columns), $"The variate columns ({columns}) must be a positive multiple of 8.");
        }

        var rows = Dim.Sym(TimeSeriesGraphs.PatchSymbol);
        return b.Input(TimeSeriesGraphs.VariatesInput, InputRole.Other, DataType.F32, new Shape(rows, columns));
    }

    private static Value Encoder(GraphBuilder b, Value x, Value positions, Value spans, MoiraiParameters p, Value? variates = null)
    {
        // [rows, 1, C] one-hot ids for the queries, [rows, heads, C] key columns.
        (Value OneHot, Value KeyColumns)? columns = null;
        if (variates is not null)
        {
            using var _ = b.Group("variates");
            int c = (int)variates.Shape[1].Fixed;
            var oneHot = b.Reshape(variates, 0, 1, c);
            var ones = new float[p.HeadCount * c];
            Array.Fill(ones, 1f);
            var keys = b.Mul(oneHot, b.Constant("variate_heads", DataType.F32, new Shape(1, p.HeadCount, c), MemoryMarshal.AsBytes<float>(ones).ToArray()));
            columns = (oneHot, keys);
        }

        for (int layer = 0; layer < p.LayerCount; layer++)
        {
            using var _ = b.Group($"layers.{layer}");
            x = Layer(b, x, $"encoder.layers.{layer}.", positions, spans, p, columns);
        }

        using (b.Group("norm"))
        {
            return b.RmsNorm(x, b.Weight("encoder.norm.weight"), p.NormEps);
        }
    }

    // x + out(attention(rms(x))), then x + fc2(silu(gate(rms(x))) · fc1(rms(x))).
    private static Value Layer(GraphBuilder b, Value x, string n, Value positions, Value spans, MoiraiParameters p, (Value OneHot, Value KeyColumns)? variates)
    {
        var h = b.RmsNorm(x, b.Weight(n + "norm1.weight"), p.NormEps);
        string a = n + "self_attn.";
        var rope = Attributes.From(("dims", (long)(p.HeadDim / 2)), ("base", p.RopeBase), ("style", "gptj"));
        var q = b.Emit1("Rope", [b.RmsNorm(Heads(b, Linear(b, h, a + "q_proj"), p), b.Weight(a + "q_norm.weight"), p.NormEps), positions], rope);
        var k = b.Emit1("Rope", [b.RmsNorm(Heads(b, Linear(b, h, a + "k_proj"), p), b.Weight(a + "k_norm.weight"), p.NormEps), positions], rope);
        var v = Heads(b, Linear(b, h, a + "v_proj"), p);
        float scoreScale = 1f / MathF.Sqrt(p.HeadDim);
        if (variates is { } columns)
        {
            // uni2ts' BinaryAttentionBias: w0 (other variate) + onehot · (w1 − w0) per head, over the score scale (applied to the whole product).
            var table = b.Weight(a + "var_attn_bias.emb.weight");                                                           // [2, heads]
            var other = b.Reshape(b.Slice(table, 0, 0, 1), 1, p.HeadCount, 1);
            var same = b.Reshape(b.Slice(table, 0, 1, 1), 1, p.HeadCount, 1);
            var queries = b.Scale(b.Add(b.Mul(columns.OneHot, b.Add(same, b.Scale(other, -1f))), other), 1f / scoreScale);  // [rows, heads, C]
            q = b.Concat(2, q, queries);
            k = b.Concat(2, k, columns.KeyColumns);
        }

        var attended = b.Emit1("Attention", [q, k, v, spans], Attributes.From(("scale", scoreScale), ("causal", false)));
        x = b.Add(x, Linear(b, b.Reshape(attended, 0, p.HiddenSize), a + "out_proj"));
        var f = b.RmsNorm(x, b.Weight(n + "norm2.weight"), p.NormEps);
        if (p.IsMoe)
        {
            return b.Add(x, Experts(b, f, n, p));
        }

        var gated = b.Mul(b.Silu(Linear(b, f, n + "ffn.fc_gate")), Linear(b, f, n + "ffn.fc1"));
        return b.Add(x, Linear(b, gated, n + "ffn.fc2"));
    }

    private static readonly UnaryMlpActivation s_silu = new("Silu");

    // uni2ts' MoEFeedForward: distances d = sqrt(max(|f|² + |c|² − 2 f·c, 0)) to the centroids c (torch.cdist's matrix-product form), the top-k largest,
    // their softmax as the mixing weights of SiLU-gated experts.
    private static Value Experts(GraphBuilder b, Value f, string n, MoiraiParameters p)
    {
        var centroid = b.Weight(n + "ffn.centroid");                                                                  // [E, H]
        var rowNorms = b.Emit1("ReduceSum", [b.Mul(f, f)]);                                                         // [T, 1]
        var centroidNorms = b.Reshape(b.Emit1("ReduceSum", [b.Mul(centroid, centroid)]), 1, p.ExpertCount);       // [1, E]
        var dots = b.Emit1("MatMul", [f, centroid], Attributes.From((StandardOps.F32ActivationsAttribute, true)));   // [T, E]
        var squared = b.Add(b.Add(rowNorms, centroidNorms), b.Scale(dots, -2f));
        var distances = b.Unary("Sqrt", b.Unary("Relu", squared));
        var top = b.Emit("TopK", [distances], Attributes.From(("k", (long)p.ExpertsUsed)), n + "ffn.router_topk");
        var mixing = b.Emit1("Softmax", [top[0]]);
        var options = new MoeOptions(p.ExpertCount, p.ExpertsUsed, MoeScoreFunction.Softmax, NormalizeWeights: false, WeightsScale: 1f, NormEps: p.NormEps);
        return MoeBlock.Build(b, f, n, "ffn.", options, p.HiddenSize, s_silu, route: (mixing, top[1]));
    }

    private static Value Heads(GraphBuilder b, Value x, MoiraiParameters p) => b.Reshape(x, 0, p.HeadCount, p.HeadDim);

    // uni2ts' ResidualBlock: output(silu(hidden(x))) + residual(x).
    private static Value ResidualBlock(GraphBuilder b, Value x, string module)
        => b.Add(Linear(b, b.Silu(Linear(b, x, module + ".hidden_layer")), module + ".output_layer"), Linear(b, x, module + ".residual_layer"));

    private static Value Linear(GraphBuilder b, Value x, string module)
    {
        var y = b.Emit1("MatMul", [x, b.Weight(module + ".weight")], Attributes.From((StandardOps.F32ActivationsAttribute, true)));
        return b.TryWeight(module + ".bias") is { } bias ? b.Add(y, bias) : y;
    }
}
