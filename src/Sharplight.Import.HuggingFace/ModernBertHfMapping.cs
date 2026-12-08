using System.Text.RegularExpressions;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face <c>modernbert</c> (ModernBERT, modernbert-embed, Granite Embedding R2): a pre-norm bidirectional encoder with layer norms
/// (usually without biases), rotary embeddings, a GeGLU MLP and global attention every <c>global_attn_every_n_layers</c>-th layer (the first one
/// included) while the others attend within a symmetric local window. It maps onto the canonical decoder with <c>attention.causal</c> = false:
/// the window of <c>local_attention</c> keys becomes the exclusive bound <c>local_attention / 2 + 1</c>, local layers use
/// <c>local_rope_theta</c>, the fused <c>Wqkv</c> and <c>Wi</c> (activated half first) projections are split, and the first layer has no norm in
/// front of its attention. The masked-LM head (<c>head.*</c>, <c>decoder.*</c>) is kept as <c>mlm_head.*</c> for sparse models only: a
/// sentence-transformers SpladePooling, or Linkup SparseUp's remote-code <c>SpladeModel</c> (logit shift / scale, per-position top-k, prompt
/// rows left out of the pooling, <c>vocab_fold_index</c>). A sequence classifier (<c>ModernBertForSequenceClassification</c>, cross-encoders such
/// as hs-rerank-1) keeps its head: <c>head.dense</c>, <c>head.norm</c> and <c>classifier</c> become <c>classifier.pre</c>, <c>classifier.pre_norm</c> and
/// <c>classifier.out</c>, read after <c>classifier_pooling</c> (cls or mean) with <c>classifier_activation</c>; a token classifier
/// (<c>ModernBertForTokenClassification</c>) maps the same modules onto <c>token_classifier.pre</c>, <c>token_classifier.pre_norm</c> and
/// <c>token_classifier</c>, applied to every row.
/// </summary>
internal sealed partial class ModernBertHfMapping : HfDecoderFamilyMapping
{
    private const int DefaultGlobalEvery = 3;
    private const double DefaultGlobalRopeBase = 160000.0;
    private const double DefaultLocalRopeBase = 10000.0;
    private const int DefaultLocalAttention = 128;

    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["attn_norm.weight"] = "input_norm.weight",
        ["attn_norm.bias"] = "input_norm.bias",
        ["attn.Wo.weight"] = "attention.o.weight",
        ["attn.Wo.bias"] = "attention.o.bias",
        ["mlp_norm.weight"] = "post_attention_norm.weight",
        ["mlp_norm.bias"] = "post_attention_norm.bias",
        ["mlp.Wo.weight"] = "mlp.down.weight",
        ["mlp.Wo.bias"] = "mlp.down.bias",
    };

    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["model.embeddings.tok_embeddings.weight"] = "token_embedding.weight",
        ["model.embeddings.norm.weight"] = "embedding_norm.weight",
        ["model.embeddings.norm.bias"] = "embedding_norm.bias",
        ["model.final_norm.weight"] = "output_norm.weight",
        ["model.final_norm.bias"] = "output_norm.bias",
    };

    private static readonly Dictionary<string, string> s_classifier = new(StringComparer.Ordinal)
    {
        ["head.dense.weight"] = "classifier.pre.weight",
        ["head.dense.bias"] = "classifier.pre.bias",
        ["head.norm.weight"] = "classifier.pre_norm.weight",
        ["head.norm.bias"] = "classifier.pre_norm.bias",
        ["classifier.weight"] = "classifier.out.weight",
        ["classifier.bias"] = "classifier.out.bias",
    };

    private static readonly Dictionary<string, string> s_tokenClassifier = new(StringComparer.Ordinal)
    {
        ["head.dense.weight"] = "token_classifier.pre.weight",
        ["head.dense.bias"] = "token_classifier.pre.bias",
        ["head.norm.weight"] = "token_classifier.pre_norm.weight",
        ["head.norm.bias"] = "token_classifier.pre_norm.bias",
        ["classifier.weight"] = "token_classifier.weight",
        ["classifier.bias"] = "token_classifier.bias",
    };

    [GeneratedRegex(@"^model\.layers\.(\d+)\.(.+)$")]
    private static partial Regex ModernBertLayerName();

    /// <inheritdoc/>
    public override IReadOnlyList<string> ModelTypes { get; } = ["modernbert"];

    /// <inheritdoc/>
    protected override bool LayerNorm => true;

    /// <inheritdoc/>
    protected override IReadOnlyDictionary<string, string> LayerTensors => s_layer;

    /// <inheritdoc/>
    protected override IReadOnlyDictionary<string, string> GlobalTensors => s_global;

    /// <inheritdoc/>
    protected override Regex LayerName => ModernBertLayerName();

    /// <inheritdoc/>
    protected override string BareTrunkMarker => "embeddings.tok_embeddings.weight";

    /// <inheritdoc/>
    protected override float NormEpsilon(HfConfig c) => (float)(c.GetDouble("norm_eps") ?? 1e-5);

    /// <inheritdoc/>
    protected override float RopeBase(HfConfig c) => (float)(c.LayerTypeRopeDouble("full_attention", "rope_theta") ?? c.GetDouble("global_rope_theta") ?? DefaultGlobalRopeBase);

    /// <summary>The masked-LM head of ModernBertForMaskedLM, kept for sparse (SPLADE) models.</summary>
    private static readonly Dictionary<string, string> s_mlmHead = new(StringComparer.Ordinal)
    {
        ["head.dense.weight"] = "mlm_head.dense.weight",
        ["head.dense.bias"] = "mlm_head.dense.bias",
        ["head.norm.weight"] = "mlm_head.norm.weight",
        ["head.norm.bias"] = "mlm_head.norm.bias",
        ["decoder.weight"] = "mlm_head.decoder.weight",
        ["decoder.bias"] = "mlm_head.decoder.bias",
    };

    /// <summary>
    /// Linkup SparseUp (<c>SpladeModel</c>, remote code over ModernBertForMaskedLM): log1p(relu(logits − logit_shift) / logit_sigma), each
    /// position's <c>position_top_k</c> largest weights, max over the tokens without the query / document prefix, then the vocabulary folding.
    /// </summary>
    private static bool IsSparseUp(HfConfig c) => c.Architectures.Contains("SpladeModel") && c.Get("logit_shift") is not null;

    private static bool IsSparse(HfConfig c) => IsSparseUp(c) || HfSentenceTransformers.IsSplade(c.Directory);

    /// <inheritdoc/>
    protected override bool TryMapSpecialGlobalTensor(HfConfig c, string name, WeightInfo w, HfWeightCollector collector)
    {
        string bare = name.StartsWith("model.head.", StringComparison.Ordinal) || name.StartsWith("model.classifier.", StringComparison.Ordinal)
            || name.StartsWith("model.decoder.", StringComparison.Ordinal) ? name["model.".Length..] : name;
        if (name == "vocab_fold_index")
        {
            if (IsSparseUp(c) && c.GetString("vocab_fold") is not null)
            {
                collector.Add(WeightTransforms.Plain(w, WellKnown.SparseFoldIndexWeight));
            }

            return true;
        }

        if (IsSparse(c) && s_mlmHead.TryGetValue(bare, out var mlm))
        {
            collector.Add(WeightTransforms.Plain(w, mlm));
            return true;
        }

        if (bare.StartsWith("decoder.", StringComparison.Ordinal))
        {
            return true;   // the masked-LM head's vocabulary projection, used by sparse models only
        }

        if (!bare.StartsWith("head.", StringComparison.Ordinal) && !bare.StartsWith("classifier.", StringComparison.Ordinal))
        {
            return false;
        }

        // The masked-LM head (head.* next to decoder.*) is not used.
        if (IsSequenceClassifier(c) && s_classifier.TryGetValue(bare, out var canonical))
        {
            collector.Add(WeightTransforms.Plain(w, canonical));
        }
        else if (HfClassifierLabels.IsTokenClassifier(c) && s_tokenClassifier.TryGetValue(bare, out var tokenCanonical))
        {
            collector.Add(WeightTransforms.Plain(w, tokenCanonical));
        }

        return true;
    }

    private static string HeadActivation(HfConfig c) => (c.GetString("classifier_activation") ?? c.GetString("hidden_activation") ?? "gelu") switch
    {
        "gelu" => "gelu",
        "gelu_new" or "gelu_pytorch_tanh" or "gelu_fast" => "gelu_tanh",
        "relu" => "relu",
        "silu" or "swish" => "silu",
        var other => throw new NotSupportedException($"modernbert: classifier activation '{other}' is not supported."),
    };

    private static bool IsSequenceClassifier(HfConfig c) => c.Architectures.Any(a => a.EndsWith("ForSequenceClassification", StringComparison.Ordinal));

    /// <inheritdoc/>
    protected override void AddHyperParameters(Dictionary<string, object> md, HfConfig c)
    {
        int layers = LayerCount(c);
        int every = c.GetInt("global_attn_every_n_layers") ?? DefaultGlobalEvery;
        int[] sliding = c.GetStringArray("layer_types") is { } layerTypes
            ? HfMappingHelpers.SlidingFlags(layerTypes)
            : [.. Enumerable.Range(0, layers).Select(il => il % every == 0 ? 0 : 1)];
        md["decoder.attention.causal"] = false;
        md["decoder.attention.sliding_window"] = (c.GetInt("local_attention") ?? DefaultLocalAttention) / 2 + 1;
        md["decoder.attention.sliding_layers"] = sliding;
        HfClassifierLabels.Add(md, c);
        if (HfClassifierLabels.IsTokenClassifier(c))
        {
            md[CanonicalKeys.ClassifierHeadActivation] = HeadActivation(c);
        }

        if (IsSequenceClassifier(c))
        {
            md[CanonicalKeys.ClassifierPooling] = c.GetString("classifier_pooling") ?? "cls";
            md[CanonicalKeys.ClassifierHeadActivation] = HeadActivation(c);
        }

        if (IsSparse(c))
        {
            md[CanonicalKeys.SparseHeadActivation] = HeadActivation(c);
        }

        if (IsSparseUp(c))
        {
            md[CanonicalKeys.SparseActivation] = "log1p_relu";
            md[CanonicalKeys.SparseLogitShift] = (float)(c.GetDouble("logit_shift") ?? 0);
            md[CanonicalKeys.SparseLogitScale] = (float)(c.GetDouble("logit_sigma") ?? 1);
            if (c.GetInt("position_top_k") is > 0 and int topK)
            {
                md[CanonicalKeys.SparsePositionTopK] = topK;
            }

            md[CanonicalKeys.SparsePoolPrompt] = false;
            md[CanonicalKeys.SparseTextPrefixSpace] = c.GetBool("add_prefix_space") ?? false;
            md[CanonicalKeys.EmbeddingPrompts] = new[] { $"query={c.GetString("query_prefix") ?? ""}", $"document={c.GetString("document_prefix") ?? ""}" };
        }

        md["decoder.rope.local_base"] = (float)(c.LayerTypeRopeDouble("sliding_attention", "rope_theta") ?? c.GetDouble("local_rope_theta") ?? DefaultLocalRopeBase);
    }

    /// <inheritdoc/>
    protected override bool TryMapSpecialLayerTensor(HfConfig c, string layerPrefix, string suffix, WeightInfo w, HfWeightCollector collector)
    {
        string parameter = suffix.EndsWith(".bias", StringComparison.Ordinal) ? "bias" : "weight";
        int hidden = HiddenSize(c);
        int ffn = FeedForwardSize(c);
        switch (suffix)
        {
            case "attn.Wqkv.weight" or "attn.Wqkv.bias":
                collector.Add(WeightTransforms.Plain(w.RowSlice($"{layerPrefix}attention.q.{parameter}", 0, hidden), $"{layerPrefix}attention.q.{parameter}"));
                collector.Add(WeightTransforms.Plain(w.RowSlice($"{layerPrefix}attention.k.{parameter}", hidden, hidden), $"{layerPrefix}attention.k.{parameter}"));
                collector.Add(WeightTransforms.Plain(w.RowSlice($"{layerPrefix}attention.v.{parameter}", 2 * hidden, hidden), $"{layerPrefix}attention.v.{parameter}"));
                return true;
            case "mlp.Wi.weight" or "mlp.Wi.bias":
                // chunk(2): the first half goes through the activation (the canonical gate), the second multiplies it.
                collector.Add(WeightTransforms.Plain(w.RowSlice($"{layerPrefix}mlp.gate.{parameter}", 0, ffn), $"{layerPrefix}mlp.gate.{parameter}"));
                collector.Add(WeightTransforms.Plain(w.RowSlice($"{layerPrefix}mlp.up.{parameter}", ffn, ffn), $"{layerPrefix}mlp.up.{parameter}"));
                return true;
            default:
                return false;
        }
    }
}
