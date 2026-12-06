using System.Text.RegularExpressions;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face <c>esm</c> with rotary positions (ESM-2: <c>EsmForMaskedLM</c>, <c>EsmModel</c>): a pre-norm bidirectional encoder with biased
/// layer norms, rotary embeddings over the whole head (rotate-half pairing, base 10000), a plain GELU (erf) MLP and a final layer norm
/// (<c>emb_layer_norm_after</c>). It maps onto the canonical decoder with <c>attention.causal</c> = false: <c>attention.LayerNorm</c> is the norm in
/// front of the attention, the layer's own <c>LayerNorm</c> the one in front of the MLP. The masked-LM head (<c>lm_head.dense</c>, GELU,
/// <c>lm_head.layer_norm</c>, the vocabulary projection tied to the token embeddings plus <c>lm_head.bias</c>) becomes <c>mlm_head.*</c>, and
/// <see cref="CanonicalKeys.BioSequenceAlphabet"/> ("protein") marks the model as a biological sequence model, which gives it the
/// <see cref="WellKnown.PredictMaskedGraph"/>. ESM's token dropout (<c>token_dropout</c>: mask-token embeddings zeroed, every embedding scaled by
/// 0.88 / (1 − the sequence's mask ratio)) becomes <c>decoder.token_dropout.mask_id</c> / <c>.ratio</c>. The unused absolute position table and
/// the contact-prediction head are not imported. ESM-1b / ESM-1v (absolute positions), ESMFold and the classification heads are not supported yet.
/// <para>The Nucleotide Transformer v2 (InstaDeepAI's remote <c>modeling_esm.py</c>; its config carries <c>add_bias_fnn</c>) is ESM-2 with a SwiGLU
/// MLP: <c>intermediate.dense</c> projects to twice the intermediate size, SiLU of the first half times the second half (the gate and up rows of
/// the canonical gated MLP), without MLP biases when <c>add_bias_fnn</c> is false, and an untied <c>lm_head.decoder</c>. Its 6-mer vocabulary makes
/// <see cref="CanonicalKeys.BioSequenceAlphabet"/> "dna" (<see cref="HfBioAlphabet"/>); protein vocabularies keep "protein".</para>
/// </summary>
internal sealed partial class EsmHfMapping : HfDecoderFamilyMapping
{
    /// <summary>The share of tokens ESM training masked out at the input (15 % chosen, 80 % of those replaced by the mask token).</summary>
    private const float TrainingMaskRatio = 0.15f * 0.8f;

    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["attention.self.query.weight"] = "attention.q.weight",
        ["attention.self.query.bias"] = "attention.q.bias",
        ["attention.self.key.weight"] = "attention.k.weight",
        ["attention.self.key.bias"] = "attention.k.bias",
        ["attention.self.value.weight"] = "attention.v.weight",
        ["attention.self.value.bias"] = "attention.v.bias",
        ["attention.output.dense.weight"] = "attention.o.weight",
        ["attention.output.dense.bias"] = "attention.o.bias",
        ["attention.LayerNorm.weight"] = "input_norm.weight",
        ["attention.LayerNorm.bias"] = "input_norm.bias",
        ["intermediate.dense.weight"] = "mlp.up.weight",
        ["intermediate.dense.bias"] = "mlp.up.bias",
        ["output.dense.weight"] = "mlp.down.weight",
        ["output.dense.bias"] = "mlp.down.bias",
        ["LayerNorm.weight"] = "post_attention_norm.weight",
        ["LayerNorm.bias"] = "post_attention_norm.bias",
    };

    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["esm.embeddings.word_embeddings.weight"] = "token_embedding.weight",
        ["embeddings.word_embeddings.weight"] = "token_embedding.weight",
        ["esm.encoder.emb_layer_norm_after.weight"] = "output_norm.weight",
        ["esm.encoder.emb_layer_norm_after.bias"] = "output_norm.bias",
        ["encoder.emb_layer_norm_after.weight"] = "output_norm.weight",
        ["encoder.emb_layer_norm_after.bias"] = "output_norm.bias",
        ["lm_head.dense.weight"] = "mlm_head.dense.weight",
        ["lm_head.dense.bias"] = "mlm_head.dense.bias",
        ["lm_head.layer_norm.weight"] = "mlm_head.norm.weight",
        ["lm_head.layer_norm.bias"] = "mlm_head.norm.bias",
        ["lm_head.decoder.weight"] = "mlm_head.decoder.weight",
        ["lm_head.bias"] = "mlm_head.decoder.bias",
    };

    [GeneratedRegex(@"^(?:esm\.)?encoder\.layer\.(\d+)\.(.+)$")]
    private static partial Regex EsmLayerName();

    /// <inheritdoc/>
    public override IReadOnlyList<string> ModelTypes { get; } = ["esm"];

    /// <inheritdoc/>
    protected override bool LayerNorm => true;

    /// <inheritdoc/>
    protected override bool Gated => false;

    /// <inheritdoc/>
    protected override IReadOnlyDictionary<string, string> LayerTensors => s_layer;

    /// <inheritdoc/>
    protected override IReadOnlyDictionary<string, string> GlobalTensors => s_global;

    /// <inheritdoc/>
    protected override Regex LayerName => EsmLayerName();

    /// <inheritdoc/>
    protected override string BareTrunkMarker => "";   // no "model." prefix to add: the names above carry both the esm.-prefixed and the bare form

    /// <inheritdoc/>
    protected override float NormEpsilon(HfConfig c) => (float)(c.GetDouble("layer_norm_eps") ?? 1e-12);

    /// <inheritdoc/>
    protected override float RopeBase(HfConfig c) => 10000f;   // fixed in ESM's rotary embedding

    /// <summary>Whether the config is the Nucleotide Transformer v2's (remote code with a SwiGLU MLP; only its config has <c>add_bias_fnn</c>).</summary>
    private static bool HasGluMlp(HfConfig c) => c.Get("add_bias_fnn") is not null;

    /// <inheritdoc/>
    protected override string Activation(HfConfig c) => HasGluMlp(c) ? "silu" : base.Activation(c);

    /// <inheritdoc/>
    protected override bool TryMapSpecialLayerTensor(HfConfig c, string layerPrefix, string suffix, WeightInfo w, HfWeightCollector collector)
    {
        if (!HasGluMlp(c) || suffix is not ("intermediate.dense.weight" or "intermediate.dense.bias"))
        {
            return false;
        }

        // [2·ffn, H]: SiLU of the first half times the second half.
        int ffn = c.Int("intermediate_size");
        string parameter = suffix[(suffix.LastIndexOf('.') + 1)..];
        collector.Add(WeightTransforms.Plain(w.RowSlice("", 0, ffn), layerPrefix + "mlp.gate." + parameter));
        collector.Add(WeightTransforms.Plain(w.RowSlice("", ffn, ffn), layerPrefix + "mlp.up." + parameter));
        return true;
    }

    /// <inheritdoc/>
    protected override bool IsIgnored(string name)
        => name.EndsWith("rotary_embeddings.inv_freq", StringComparison.Ordinal)
        || name.EndsWith("position_ids", StringComparison.Ordinal)
        || name.EndsWith("embeddings.position_embeddings.weight", StringComparison.Ordinal)   // allocated but unused with rotary positions
        || name.Contains("contact_head.", StringComparison.Ordinal);

    /// <inheritdoc/>
    public override IEnumerable<string> Validate(HfConfig config)
    {
        if ((config.GetString("position_embedding_type") ?? "absolute") != "rotary")
        {
            yield return $"esm: position_embedding_type '{config.GetString("position_embedding_type") ?? "absolute"}' (ESM-1b / ESM-1v) is not supported; ESM-2 (rotary) is.";
        }

        if (config.GetBool("is_folding_model") == true)
        {
            yield return "esm: ESMFold (EsmForProteinFolding) is not supported.";
        }

        if (config.GetBool("emb_layer_norm_before") == true)
        {
            yield return "esm: emb_layer_norm_before is not supported.";
        }
    }

    /// <inheritdoc/>
    protected override void AddHyperParameters(Dictionary<string, object> md, HfConfig c)
    {
        md["decoder.attention.causal"] = false;
        if (HasGluMlp(c))
        {
            md["decoder.mlp.gated"] = true;
        }

        if (!HfBioAlphabet.AddNucleotide(md, c.Directory))
        {
            md[CanonicalKeys.BioSequenceAlphabet] = "protein";
        }

        if (c.GetBool("token_dropout") == true && c.GetInt("mask_token_id") is int mask)
        {
            md["decoder.token_dropout.mask_id"] = mask;
            md["decoder.token_dropout.ratio"] = TrainingMaskRatio;
        }
    }
}
