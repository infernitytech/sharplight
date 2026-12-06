using System.Text.RegularExpressions;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face <c>esm</c> (ESM-2, ESM-1b, ESM-1v: <c>EsmForMaskedLM</c>, <c>EsmModel</c>, <c>EsmForSequenceClassification</c>,
/// <c>EsmForTokenClassification</c>): a pre-norm bidirectional encoder with biased layer norms, rotary embeddings over the whole head
/// (rotate-half pairing, base 10000; ESM-2) or learned absolute positions (ESM-1b / ESM-1v), a plain GELU (erf) MLP and a final layer norm
/// (<c>emb_layer_norm_after</c>). It maps onto the canonical decoder with <c>attention.causal</c> = false: <c>attention.LayerNorm</c> is the norm in
/// front of the attention, the layer's own <c>LayerNorm</c> the one in front of the MLP. The masked-LM head (<c>lm_head.dense</c>, GELU,
/// <c>lm_head.layer_norm</c>, the vocabulary projection tied to the token embeddings plus <c>lm_head.bias</c>) becomes <c>mlm_head.*</c>, and
/// <see cref="CanonicalKeys.BioSequenceAlphabet"/> ("protein") marks the model as a biological sequence model, which gives it the
/// <see cref="WellKnown.PredictMaskedGraph"/>. ESM's token dropout (<c>token_dropout</c>: mask-token embeddings zeroed, every embedding scaled by
/// 0.88 / (1 − the sequence's mask ratio)) becomes <c>decoder.token_dropout.mask_id</c> / <c>.ratio</c>. Absolute positions
/// (<c>position_embedding_type</c> "absolute") count from padding_idx + 1 like RoBERTa, so the table is imported from that row on as
/// <c>position_embedding.weight</c>; with rotary positions the table is unused and left out. <c>emb_layer_norm_before</c> (ESM-1b / ESM-1v) is
/// the layer norm <c>embeddings.layer_norm</c> after the token dropout and the positions: <c>embedding_norm</c> with
/// <c>decoder.embedding_norm.after_positions</c>. The contact-prediction head (<c>contact_head.regression</c>, a logistic regression over every
/// layer's and head's symmetrized, APC-corrected attention map) becomes <c>contact_head.regression.*</c>, which gives a masked-LM model the
/// <see cref="WellKnown.PredictContactsGraph"/>. A sequence classifier's <c>classifier.dense</c> / <c>classifier.out_proj</c> (on the
/// <c>&lt;cls&gt;</c> row, tanh between them) become <c>classifier.pre</c> / <c>classifier.out</c>, a token classifier's <c>classifier</c>
/// <c>token_classifier</c>; their <c>id2label</c> are the label names.
/// <para>ESMFold (<c>EsmForProteinFolding</c>, <c>is_folding_model</c>): the ESM-2 trunk under <c>esm.*</c> maps as above (it has no masked-LM
/// head); every other tensor (<c>esm_s_combine</c>, <c>esm_s_mlp</c>, <c>embedding</c>, <c>trunk.*</c> with the structure module, the distogram /
/// pTM / pLDDT heads) keeps its name under <c>esmfold.</c>, which gives the model the <see cref="WellKnown.PredictStructureGraph"/>
/// (<c>ProteinFoldingHead</c>), and <c>esmfold_config</c> becomes the <see cref="CanonicalKeys.BioFoldingPrefix"/> keys, with the ESM token of every
/// residue type (<c>vocab_list</c>; the checkpoint's own tokenizer writes AlphaFold residue indices, not ESM tokens).</para>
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
        ["esm.embeddings.layer_norm.weight"] = "embedding_norm.weight",
        ["esm.embeddings.layer_norm.bias"] = "embedding_norm.bias",
        ["embeddings.layer_norm.weight"] = "embedding_norm.weight",
        ["embeddings.layer_norm.bias"] = "embedding_norm.bias",
        ["esm.contact_head.regression.weight"] = "contact_head.regression.weight",
        ["esm.contact_head.regression.bias"] = "contact_head.regression.bias",
        ["contact_head.regression.weight"] = "contact_head.regression.weight",
        ["contact_head.regression.bias"] = "contact_head.regression.bias",
    };

    private static readonly Dictionary<string, string> s_sequenceClassifier = new(StringComparer.Ordinal)
    {
        ["classifier.dense.weight"] = "classifier.pre.weight",
        ["classifier.dense.bias"] = "classifier.pre.bias",
        ["classifier.out_proj.weight"] = "classifier.out.weight",
        ["classifier.out_proj.bias"] = "classifier.out.bias",
    };

    private static readonly Dictionary<string, string> s_tokenClassifier = new(StringComparer.Ordinal)
    {
        ["classifier.weight"] = "token_classifier.weight",
        ["classifier.bias"] = "token_classifier.bias",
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
    /// <remarks>transformers' <c>EsmIntermediate</c> always applies ESM's erf GELU and never reads <c>hidden_act</c>, which the Nucleotide Transformer v1
    /// configs leave out (the generic default would be SiLU).</remarks>
    protected override string Activation(HfConfig c) => HasGluMlp(c) ? "silu" : "gelu";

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

    private static string PositionType(HfConfig c) => c.GetString("position_embedding_type") ?? "absolute";

    private static bool AbsolutePositions(HfConfig c) => PositionType(c) == "absolute";

    // ESM counts learned positions from padding_idx + 1 (fairseq's LearnedPositionalEmbedding, HF create_position_ids_from_input_ids).
    private static int PositionOffset(HfConfig c) => (c.GetInt("pad_token_id") ?? 1) + 1;

    /// <inheritdoc/>
    protected override bool IsIgnored(string name)
        => name.EndsWith("rotary_embeddings.inv_freq", StringComparison.Ordinal)
        || name.EndsWith("position_ids", StringComparison.Ordinal)
        || name == "af2_to_esm";   // ESMFold's residue-index → ESM-token table, rebuilt from vocab_list (BioFoldingResidueTokens)

    private static bool IsFolding(HfConfig c) => c.GetBool("is_folding_model") == true;

    /// <inheritdoc/>
    protected override bool TryMapSpecialGlobalTensor(HfConfig c, string name, WeightInfo w, HfWeightCollector collector)
    {
        if (IsFolding(c) && !name.StartsWith("esm.", StringComparison.Ordinal))
        {
            collector.Add(WeightTransforms.Plain(w, Architectures.ProteinFoldingHead.Prefix + name));   // the folding head runs on the host
            return true;
        }

        if (name.EndsWith("embeddings.position_embeddings.weight", StringComparison.Ordinal))
        {
            if (AbsolutePositions(c))
            {
                int offset = PositionOffset(c);
                collector.Add(w.RowSlice("position_embedding.weight", offset, w.Shape[0].Fixed - offset));
            }

            return true;   // with rotary positions the table is allocated but unused
        }

        if (HfClassifierLabels.IsSequenceClassifier(c) && s_sequenceClassifier.TryGetValue(name, out var sequenceName))
        {
            collector.Add(WeightTransforms.Plain(w, sequenceName));
            return true;
        }

        if (HfClassifierLabels.IsTokenClassifier(c) && s_tokenClassifier.TryGetValue(name, out var tokenName))
        {
            collector.Add(WeightTransforms.Plain(w, tokenName));
            return true;
        }

        return false;
    }

    /// <inheritdoc/>
    protected override int? ContextLength(HfConfig c)
        => c.GetInt("max_position_embeddings") is int positions && AbsolutePositions(c) ? positions - PositionOffset(c) : c.GetInt("max_position_embeddings");

    /// <inheritdoc/>
    public override IEnumerable<string> Validate(HfConfig config)
    {
        if (PositionType(config) is not ("rotary" or "absolute"))
        {
            yield return $"esm: position_embedding_type '{PositionType(config)}' is not supported (rotary: ESM-2, absolute: ESM-1b / ESM-1v).";
        }

        if (IsFolding(config))
        {
            var esmfold = config.Get("esmfold_config");
            if (esmfold is not { ValueKind: System.Text.Json.JsonValueKind.Object } folding)
            {
                yield return "esm: ESMFold (is_folding_model) without esmfold_config.";
            }
            else if (folding.Bool("bypass_lm", false) || folding.Bool("use_esm_attn_map", false) || folding.Bool("esm_ablate_sequence", false))
            {
                yield return "esm: ESMFold variants with bypass_lm, use_esm_attn_map or esm_ablate_sequence are not supported.";
            }

            if (config.GetStringArray("vocab_list") is not { } vocabulary || !FoldingVocabularyComplete(vocabulary))
            {
                yield return "esm: ESMFold's vocab_list lacks <cls>, <eos> or a residue letter.";
            }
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

        if (AbsolutePositions(c))
        {
            md["decoder.rope.layers"] = new int[LayerCount(c)];
        }

        if (c.GetBool("emb_layer_norm_before") == true)
        {
            md["decoder.embedding_norm.after_positions"] = true;   // HF EsmEmbeddings: token dropout, + positions, then the layer norm
        }

        HfClassifierLabels.Add(md, c);
        if (HfClassifierLabels.IsSequenceClassifier(c))
        {
            md[CanonicalKeys.ClassifierPooling] = "cls";
            md[CanonicalKeys.ClassifierHeadActivation] = "tanh";
        }

        if (IsFolding(c))
        {
            AddFolding(md, c);
        }

        if (c.GetBool("token_dropout") == true && c.GetInt("mask_token_id") is int mask)
        {
            md["decoder.token_dropout.mask_id"] = mask;
            md["decoder.token_dropout.ratio"] = TrainingMaskRatio;
        }
    }

    // The residue letters of ESMFold's residue types (AlphaFold's order, then the unknown residue X).
    private const string FoldingResidues = "ARNDCQEGHILKMFPSTWYVX";

    private static bool FoldingVocabularyComplete(string[] vocabulary)
        => vocabulary.Contains("<cls>") && vocabulary.Contains("<eos>") && FoldingResidues.All(r => vocabulary.Contains(r.ToString()));

    // esmfold_config → bio.folding.*: the hyper-parameters the host-side folding trunk and structure module need (the widths come from the weights).
    private static void AddFolding(Dictionary<string, object> md, HfConfig c)
    {
        var vocabulary = c.GetStringArray("vocab_list")!;
        md[CanonicalKeys.BioFoldingResidueTokens] = FoldingResidues.Select(r => Array.IndexOf(vocabulary, r.ToString())).ToArray();
        md[CanonicalKeys.BioFoldingPrefix + "cls_token"] = Array.IndexOf(vocabulary, "<cls>");
        md[CanonicalKeys.BioFoldingPrefix + "eos_token"] = Array.IndexOf(vocabulary, "<eos>");
        var folding = c.Get("esmfold_config")!.Value;
        var trunk = folding.Property("trunk") ?? default;
        var structure = trunk.ValueKind == System.Text.Json.JsonValueKind.Object ? trunk.Property("structure_module") ?? default : default;
        md[CanonicalKeys.BioFoldingPrefix + "recycles"] = Int(trunk, "max_recycles", 4);
        md[CanonicalKeys.BioFoldingPrefix + "blocks"] = Int(trunk, "num_blocks", 48);
        md[CanonicalKeys.BioFoldingPrefix + "sequence_head_width"] = Int(trunk, "sequence_head_width", 32);
        md[CanonicalKeys.BioFoldingPrefix + "pairwise_head_width"] = Int(trunk, "pairwise_head_width", 32);
        md[CanonicalKeys.BioFoldingPrefix + "position_bins"] = Int(trunk, "position_bins", 32);
        md[CanonicalKeys.BioFoldingPrefix + "structure.blocks"] = Int(structure, "num_blocks", 8);
        md[CanonicalKeys.BioFoldingPrefix + "structure.ipa_dim"] = Int(structure, "ipa_dim", 16);
        md[CanonicalKeys.BioFoldingPrefix + "structure.heads"] = Int(structure, "num_heads_ipa", 12);
        md[CanonicalKeys.BioFoldingPrefix + "structure.qk_points"] = Int(structure, "num_qk_points", 4);
        md[CanonicalKeys.BioFoldingPrefix + "structure.v_points"] = Int(structure, "num_v_points", 8);
        md[CanonicalKeys.BioFoldingPrefix + "structure.resnet_blocks"] = Int(structure, "num_resnet_blocks", 2);
        md[CanonicalKeys.BioFoldingPrefix + "structure.transition_layers"] = Int(structure, "num_transition_layers", 1);
        md[CanonicalKeys.BioFoldingPrefix + "structure.translation_scale"] = Float(structure, "trans_scale_factor", 10f);
        md[CanonicalKeys.BioFoldingPrefix + "structure.epsilon"] = Float(structure, "epsilon", 1e-8f);
        md[CanonicalKeys.BioFoldingPrefix + "structure.inf"] = Float(structure, "inf", 1e5f);
    }

    private static int Int(System.Text.Json.JsonElement e, string key, int fallback) => e.ValueKind == System.Text.Json.JsonValueKind.Object ? e.Int(key, fallback) : fallback;

    private static float Float(System.Text.Json.JsonElement e, string key, float fallback)
        => e.ValueKind == System.Text.Json.JsonValueKind.Object ? (float)e.Double(key, fallback) : fallback;
}
