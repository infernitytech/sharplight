using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Builds the <see cref="WellKnown.DraftGraph"/> of a model with multi-token-prediction (MTP / NextN) layers, the part every
/// family shares: row <c>i</c> combines the embedding of the token after position <c>i</c> with the target's hidden state at
/// <c>i</c>, <c>fc(concat(norm_e(embed(x_{i+1})), norm_h(h_i)))</c>, runs the family's decoder layers (supplied by the adapter, with
/// their own KV caches), and predicts the token two positions ahead through the output norm and the (shared) LM head.
/// </summary>
/// <remarks>
/// Canonical weights: <c>mtp.fc.weight</c> [H, 2H] (input order embedding | hidden), <c>mtp.embedding_norm.weight</c>,
/// <c>mtp.hidden_norm.weight</c>, <c>mtp.output_norm.weight</c>, optional <c>mtp.token_embedding.weight</c> /
/// <c>mtp.lm_head.weight</c> (default: the trunk's <c>token_embedding.weight</c> and <c>lm_head.weight</c>, else the tied
/// embedding) and the layers' weights below <c>mtp.layers.{j}.</c>. Each of the three norms may carry a low-rank gate
/// (<c>{norm}.gate_up.weight</c> / <c>{norm}.gate_down.weight</c>, GigaChat4's GatedNorm, see <c>normGateScale</c> of <see cref="Build"/>).
/// <para>
/// The target's hidden state is its <see cref="WellKnown.HiddenOutput"/> (after the final norm), and the graph's own
/// <see cref="WellKnown.HiddenOutput"/>, which the next chained draft step feeds back, is taken after the output norm too
/// (<c>chainNormalized</c>): Qwen3.5 / Qwen3-Next and the NextN heads of DeepSeek-V3 / GLM-4.5 alike (vLLM, SGLang and llama.cpp
/// feed these heads the normed states).
/// </para>
/// </remarks>
internal static class MtpDraftHead
{
    private const string FirstModule = "mtp.layers.0.";
    private static readonly string[] s_moduleWeights = ["fc.weight", "embedding_norm.weight", "hidden_norm.weight", "output_norm.weight"];

    /// <summary>The low-rank gates of the head's norms (<see cref="GatedRmsNorm"/>, GigaChat4), served like the norm weights.</summary>
    private static readonly string[] s_moduleGates = [.. new[] { "embedding_norm", "hidden_norm", "output_norm" }
        .SelectMany(n => new[] { n + ".gate_up.weight", n + ".gate_down.weight" })];

    /// <summary>
    /// True for a source with multi-token-prediction layers (<c>mtp.layers.*</c>) but no trunk layers (<c>layers.*</c>): the NextN
    /// layers of a model stored on their own (an <c>mtp-*</c> draft file).
    /// </summary>
    /// <param name="source">The source.</param>
    public static bool IsSidecar(ModelSource source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return source.Weights.Keys.Any(k => k.StartsWith("mtp.layers.", StringComparison.Ordinal))
               && !source.Weights.Keys.Any(k => k.StartsWith("layers.", StringComparison.Ordinal));
    }

    /// <summary>The error for an MTP draft file loaded as a model of its own (see <see cref="IsSidecar"/>).</summary>
    /// <param name="source">The draft file.</param>
    public static NotSupportedException SidecarAsModelError(ModelSource source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return new NotSupportedException($"'{source.Path}' holds only multi-token-prediction layers (an MTP draft file), not a model of its own: "
            + $"load it as the '{AuxiliaryRoles.Draft}' auxiliary source of the model it was made for.");
    }

    /// <summary>True when <paramref name="lookup"/> has the shared MTP weights (fc and the two input norms).</summary>
    public static bool IsPresent(Func<string, WeightInfo?> lookup)
        => lookup("mtp.fc.weight") is not null && lookup("mtp.embedding_norm.weight") is not null && lookup("mtp.hidden_norm.weight") is not null;

    /// <summary>
    /// The NextN layout (DeepSeek-V3, GLM-4.5): every MTP module <c>j</c> is one decoder layer with its own fc, input norms and
    /// optional output norm, all below <c>mtp.layers.{j}.</c> (<c>fc.weight</c>, <c>embedding_norm.weight</c>,
    /// <c>hidden_norm.weight</c>, <c>output_norm.weight</c>, else the trunk's <c>output_norm.weight</c>). A single module is a complete
    /// draft step (chained for further drafts, as vLLM and llama.cpp do); this returns a lookup that serves module 0 under the shared
    /// names <see cref="Build"/> reads, for a head of one layer (weights below <c>mtp.layers.0.</c>), or null when the model has no
    /// such module. The embedding and LM head stay the trunk's: the modules share them with the main model (the copies a checkpoint
    /// carries per module are not used, so no second copy is loaded).
    /// </summary>
    /// <param name="lookup">Weight lookup of the model.</param>
    public static Func<string, WeightInfo?>? FirstNextnModule(Func<string, WeightInfo?> lookup)
    {
        if (s_moduleWeights.Take(3).Any(n => lookup(FirstModule + n) is null))
        {
            return null;
        }

        return name =>
        {
            if (name is "mtp.token_embedding.weight" or "mtp.lm_head.weight")
            {
                return null;
            }

            string suffix = name.StartsWith("mtp.", StringComparison.Ordinal) ? name["mtp.".Length..] : "";
            if (s_moduleGates.Contains(suffix))
            {
                // A gate goes with its norm: the module's own, or the trunk's when the module has no output norm.
                bool own = !suffix.StartsWith("output_norm.", StringComparison.Ordinal) || lookup(FirstModule + "output_norm.weight") is not null;
                return own ? lookup(FirstModule + suffix) : lookup(suffix);
            }

            if (!s_moduleWeights.Contains(suffix))
            {
                return lookup(name);
            }

            return lookup(FirstModule + suffix) ?? (suffix == "output_norm.weight" ? lookup("output_norm.weight") : null);
        };
    }

    /// <summary>Model properties of a NextN head (<see cref="FirstNextnModule"/>): one draft layer; empty without a head.</summary>
    /// <param name="present">Whether the model has the head.</param>
    public static IReadOnlyDictionary<string, object> NextnProperties(bool present) => present
        ? new Dictionary<string, object> { [WellKnown.DraftLayers] = 1 }
        : new Dictionary<string, object>();

    /// <summary>
    /// True when <paramref name="lookup"/> has the weights of a hyper-connected MTP head (<see cref="BuildHyperConnected"/>): the input
    /// norms, the input projection (fused <c>mtp.fc.weight</c> or the pair <c>mtp.fc_embedding.weight</c> / <c>mtp.fc_hidden.weight</c>)
    /// and the head's own stream mixer <c>mtp.output_hc.*</c>.
    /// </summary>
    /// <param name="lookup">Weight lookup of the model.</param>
    public static bool IsHyperConnectedPresent(Func<string, WeightInfo?> lookup)
    {
        ArgumentNullException.ThrowIfNull(lookup);
        bool projection = lookup("mtp.fc.weight") is not null || (lookup("mtp.fc_embedding.weight") is not null && lookup("mtp.fc_hidden.weight") is not null);
        return projection && lookup("mtp.embedding_norm.weight") is not null && lookup("mtp.hidden_norm.weight") is not null
               && lookup("mtp.output_hc.norm.weight") is not null;
    }

    /// <summary>
    /// Builds the draft graph of a model with hyper-connections (Qwen3.8-Flash-Next): the target's hidden state is its whole residual
    /// [T, streams·H] before the final stream mixer (the decode graph's <c>hidden_streams</c> output). Every stream s starts as
    /// <c>fc(concat(norm_e(embed(x_{i+1})), norm_h(h_i)_s))</c> (<c>norm_h</c> per stream, weight [streams·H]), the layers run
    /// hyper-connected, and the head's own mixer <c>mtp.output_hc.*</c> takes the place of the output norm before the (shared) LM head.
    /// The chained <see cref="WellKnown.HiddenOutput"/> is the layers' residual [T, streams·H], as llama.cpp feeds it to the next draft step.
    /// </summary>
    /// <param name="lookup">Weight lookup of the model.</param>
    /// <param name="hiddenSize">Hidden size H of one stream.</param>
    /// <param name="streams">Residual streams.</param>
    /// <param name="positionAxes">Position axes of the decode graph (1, or 4 for M-RoPE).</param>
    /// <param name="eps">RMS norm epsilon.</param>
    /// <param name="layers">Number of MTP layers.</param>
    /// <param name="layer">Builds hyper-connected MTP layer <c>j</c> on the residual x [T, streams·H] and returns the new residual.</param>
    public static ComputeGraph BuildHyperConnected(Func<string, WeightInfo?> lookup, int hiddenSize, int streams, int positionAxes, float eps, int layers,
        Func<GraphBuilder, Value, int, Value, Value> layer)
    {
        ArgumentNullException.ThrowIfNull(layer);
        var b = new GraphBuilder(WellKnown.DraftGraph, lookup);
        var T = Dim.Sym(WellKnown.TokenSymbol);
        long width = (long)streams * hiddenSize;
        Value x;
        using (b.Group("input"))
        {
            var tokens = b.Input("tokens", InputRole.TokenIds, DataType.I32, new Shape(T));
            var hidden = b.Input("hidden_states", InputRole.HiddenStates, DataType.F32, new Shape(T, width));
            var table = b.TryWeight("mtp.token_embedding.weight") ?? b.Weight("token_embedding.weight");
            var e = b.RmsNorm(b.Gather(table, tokens, "mtp_embd"), b.Weight("mtp.embedding_norm.weight"), eps, "mtp_embd_norm");
            var h = HyperConnections.StreamNorm(b, hidden, b.Weight("mtp.hidden_norm.weight"), streams, hiddenSize, eps);
            Value projected;
            if (b.TryWeight("mtp.fc.weight") is not null)
            {
                var spread = b.Reshape(HyperConnections.Expand(b, e, streams), 0, streams, hiddenSize);
                projected = b.Linear(b.Concat(2, spread, h), "mtp.fc.weight", name: "mtp_fc");
            }
            else
            {
                var fromEmbedding = b.Reshape(b.Linear(e, "mtp.fc_embedding.weight", name: "mtp_fc_embedding"), 0, 1, hiddenSize);
                projected = b.Add(b.Linear(h, "mtp.fc_hidden.weight", name: "mtp_fc_hidden"), fromEmbedding, "mtp_fc");
            }

            x = b.Reshape(projected, 0, width);
        }

        var positions = b.Input("positions", InputRole.Positions, DataType.I32, new Shape(T, positionAxes));
        var outRows = b.Input("output_rows", InputRole.OutputRows, DataType.I32, new Shape(Dim.Sym("R")));
        for (int j = 0; j < layers; j++)
        {
            using var _ = b.Group($"mtp.layers.{j}");
            x = layer(b, x, j, positions);
        }

        using (b.Group("output"))
        {
            var mixed = HyperConnections.Mix(b, x, "mtp.output_hc.", streams, hiddenSize, eps).Mixed;
            var rows = b.Gather(mixed, outRows, "selected_rows");
            var head = b.TryWeight("mtp.lm_head.weight") ?? b.TryWeight("lm_head.weight") ?? b.Weight("token_embedding.weight");
            b.Output("logits", b.MatMul(rows, head, "logits"));
            b.Output(WellKnown.HiddenOutput, x);
        }

        return b.Build();
    }

    /// <summary>Builds the draft graph.</summary>
    /// <param name="lookup">Weight lookup of the model.</param>
    /// <param name="hiddenSize">Hidden size H (of the target's hidden states and of the MTP layers).</param>
    /// <param name="positionAxes">Position axes of the decode graph (1, or 4 for M-RoPE).</param>
    /// <param name="eps">RMS norm epsilon.</param>
    /// <param name="layers">Number of MTP layers.</param>
    /// <param name="layer">Builds MTP layer <c>j</c> (weights below <c>mtp.layers.{j}.</c>) on <c>x</c> with the positions input and returns its output.</param>
    /// <param name="chainNormalized">Whether the <see cref="WellKnown.HiddenOutput"/> is taken after the output norm.</param>
    /// <param name="mediaWidth">
    /// Above 0: build the <see cref="WellKnown.DraftMultimodalGraph"/>, whose rows can take a media embedding (the first
    /// <paramref name="hiddenSize"/> columns of an embeddings input [T, <paramref name="mediaWidth"/>], selected by a row mask [T, 1], as in the
    /// <see cref="WellKnown.DecodeMultimodalGraph"/>) in place of their token's embedding.
    /// </param>
    /// <param name="normGateScale">
    /// The factor of gated norms: a head norm with gate weights (<c>{norm}.gate_up.weight</c> / <c>{norm}.gate_down.weight</c> next to
    /// <c>{norm}.weight</c>, GigaChat4's GatedNorm) is RMS norm · scale · sigmoid of its low-rank gate; norms without them are plain.
    /// </param>
    /// <param name="logitSoftCap">Above 0: the logits are soft-capped, <c>cap · tanh(logits / cap)</c>, as the target's are.</param>
    public static ComputeGraph Build(Func<string, WeightInfo?> lookup, int hiddenSize, int positionAxes, float eps, int layers,
        Func<GraphBuilder, Value, int, Value, Value> layer, bool chainNormalized, int mediaWidth = 0, float normGateScale = 1f, float logitSoftCap = 0f)
    {
        var b = new GraphBuilder(mediaWidth > 0 ? WellKnown.DraftMultimodalGraph : WellKnown.DraftGraph, lookup);
        var T = Dim.Sym(WellKnown.TokenSymbol);
        Value x;
        using (b.Group("input"))
        {
            var tokens = b.Input("tokens", InputRole.TokenIds, DataType.I32, new Shape(T));
            var hidden = b.Input("hidden_states", InputRole.HiddenStates, DataType.F32, new Shape(T, hiddenSize));
            var table = b.TryWeight("mtp.token_embedding.weight") ?? b.Weight("token_embedding.weight");
            var embedded = b.Gather(table, tokens, "mtp_embd");
            if (mediaWidth > 0)
            {
                // Media rows: x = tok·(1 − mask) + emb·mask.
                var emb = b.Input("embeddings", InputRole.Embeddings, DataType.F32, new Shape(T, mediaWidth));
                var mask = b.Input("embedding_mask", InputRole.EmbeddingMask, DataType.F32, new Shape(T, 1));
                var media = mediaWidth == hiddenSize ? emb : b.Slice(emb, 1, 0, hiddenSize);
                embedded = b.Add(b.Mul(embedded, b.Scale(mask, -1f, 1f)), b.Mul(media, mask), "mtp_embd_mixed");
            }

            var e = GatedRmsNorm.Apply(b, embedded, "mtp.embedding_norm.weight", eps, normGateScale, "mtp_embd_norm");
            var h = GatedRmsNorm.Apply(b, hidden, "mtp.hidden_norm.weight", eps, normGateScale, "mtp_hidden_norm");
            x = b.Linear(b.Concat(1, e, h), "mtp.fc.weight", name: "mtp_fc");
        }

        var positions = b.Input("positions", InputRole.Positions, DataType.I32, new Shape(T, positionAxes));
        var outRows = b.Input("output_rows", InputRole.OutputRows, DataType.I32, new Shape(Dim.Sym("R")));
        for (int j = 0; j < layers; j++)
        {
            using var _ = b.Group($"mtp.layers.{j}");
            x = layer(b, x, j, positions);
        }

        using (b.Group("output"))
        {
            var normed = GatedRmsNorm.Apply(b, x, "mtp.output_norm.weight", eps, normGateScale, "mtp_result_norm");
            var rows = b.Gather(normed, outRows, "selected_rows");
            var head = b.TryWeight("mtp.lm_head.weight") ?? b.TryWeight("lm_head.weight") ?? b.Weight("token_embedding.weight");
            var logits = b.MatMul(rows, head, "logits");
            if (logitSoftCap > 0f)
            {
                logits = b.Scale(b.Unary("Tanh", b.Scale(logits, 1f / logitSoftCap)), logitSoftCap, 0f, "logits_capped");
            }

            b.Output("logits", logits);
            b.Output(WellKnown.HiddenOutput, chainNormalized ? normed : x);
        }

        return b.Build();
    }
}
