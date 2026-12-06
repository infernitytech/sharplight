using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face bidirectional encoders (<c>bert</c>, <c>roberta</c>, <c>xlm-roberta</c>, <c>nomic_bert</c>, <c>jina_embeddings_v3</c>) → canonical <c>encoder</c>
/// (vocabulary documented on <c>EncoderAdapter</c>). Base models (<c>BertModel</c>, embedding checkpoints) and sequence
/// classifiers (<c>*ForSequenceClassification</c>, cross-encoder rerankers) and token classifiers (<c>*ForTokenClassification</c>, NER: the
/// <c>classifier</c> becomes <c>token_classifier</c>) are handled, their <c>id2label</c> kept as the label names; model prefixes (<c>bert.</c>,
/// <c>roberta.</c>) are dropped, RoBERTa's position table is cut to start at position 0 (its first padding_idx + 1 rows are never
/// used), nomic-bert's and jina-embeddings-v3's fused qkv is split zero-copy. jina-embeddings-v3 (transformers' native form, saved under the
/// original names <c>encoder.layers.N.mixer.*</c>) is XLM-RoBERTa with rope instead of absolute positions and post-norm GELU layers.
/// <c>distilbert</c> is BERT without token types and with other module names (<c>transformer.layer.N.attention.q_lin</c>, <c>sa_layer_norm</c>,
/// <c>ffn.lin1</c>, ...). Sparse (SPLADE) checkpoints keep their masked-LM head as <c>mlm_head.*</c>: BERT's <c>cls.predictions.*</c>,
/// RoBERTa's <c>lm_head.*</c> (GELU) and DistilBERT's <c>vocab_transform</c> / <c>vocab_layer_norm</c> / <c>vocab_projector</c>.
/// <para>BERT checkpoints with a nucleotide vocabulary (<see cref="HfBioAlphabet"/>: DNABERT's k-mers, DNABERT-2's BPE pieces) are DNA language models:
/// <see cref="CanonicalKeys.BioSequenceAlphabet"/> (and <see cref="CanonicalKeys.BioSequenceKmer"/> for overlapping k-mers) is set and the masked-LM head
/// kept, which gives them the <see cref="WellKnown.PredictMaskedGraph"/>. MosaicBERT (DNABERT-2's remote <c>bert_layers.py</c>; its config has
/// <c>alibi_starting_size</c>) is post-norm BERT with symmetric ALiBi instead of a position table (slopes of max bias 8), a fused
/// <c>attention.self.Wqkv</c> and a GeGLU MLP: <c>mlp.gated_layers</c> [2·ffn, H] (exact GELU of the first half times the second half, no bias),
/// <c>mlp.wo</c> and <c>mlp.layernorm</c>.</para>
/// </summary>
internal sealed partial class EncoderHfMapping : IHfArchitectureMapping
{
    private const int DefaultPaddingIndex = 1;

    /// <summary>MosaicBERT's ALiBi slopes: those of BLOOM / MPT (geometric from 2^(-8/heads), interleaved beyond a power of two).</summary>
    private const float MosaicAlibiMaxBias = 8f;

    /// <summary>Prefixes the base model is saved under in task-specific checkpoints; dropped so names are uniform.</summary>
    private static readonly string[] s_modelPrefixes = ["bert.", "roberta.", "distilbert.", "model."];

    /// <inheritdoc/>
    public string Architecture => "encoder";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["bert", "roberta", "xlm-roberta", "nomic_bert", "jina_embeddings_v3", "distilbert"];

    private static bool IsRoberta(HfConfig c) => c.ModelType is "roberta" or "xlm-roberta";

    private static bool IsNomic(HfConfig c) => c.ModelType == "nomic_bert";

    private static bool IsJinaV3(HfConfig c) => c.ModelType == "jina_embeddings_v3";

    private static bool IsDistilBert(HfConfig c) => c.ModelType == "distilbert";

    /// <summary>MosaicBERT (DNABERT-2): ALiBi, fused qkv, GeGLU; only its config has <c>alibi_starting_size</c>.</summary>
    private static bool IsMosaic(HfConfig c) => c.ModelType == "bert" && c.Get("alibi_starting_size") is not null;

    /// <summary>A BERT DNA language model (nucleotide vocabulary): keeps its masked-LM head for the predict_masked graph.</summary>
    private static bool IsNucleotide(HfConfig c) => c.ModelType == "bert" && HfBioAlphabet.FromDirectory(c.Directory).Alphabet is not null;

    private static string Activation(HfConfig c, string? name) => (name ?? "gelu") switch
    {
        "gelu" => "gelu",
        "gelu_new" or "gelu_pytorch_tanh" or "gelu_fast" => "gelu_tanh",
        "relu" => "relu",
        "silu" or "swish" => "silu",
        var other => throw new NotSupportedException($"{c.ModelType}: activation '{other}' is not supported."),
    };

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        var md = MapEncoderHyperParameters(c);
        HfClassifierLabels.Add(md, c);
        if (HfSentenceTransformers.IsSplade(c.Directory))
        {
            // BERT's transform uses hidden_act, RoBERTa's lm_head always GELU, DistilBERT's vocab_transform its activation.
            md[CanonicalKeys.SparseHeadActivation] = IsRoberta(c) ? "gelu" : (string)md[Architecture + ".mlp.activation"];
        }
        else if (c.ModelType == "bert")
        {
            HfBioAlphabet.AddNucleotide(md, c.Directory);
        }

        return md;
    }

    private Dictionary<string, object> MapEncoderHyperParameters(HfConfig c)
    {
        string a = Architecture + ".";
        var md = new Dictionary<string, object>(StringComparer.Ordinal);
        if (IsNomic(c))
        {
            AddNomicHyperParameters(md, a, c);
            return md;
        }

        if (IsDistilBert(c))
        {
            if (c.GetBool("sinusoidal_pos_embds") == true)
            {
                throw new NotSupportedException("distilbert: sinusoidal position embeddings are not supported.");
            }

            md[a + "layer_count"] = c.Int("n_layers");
            md[a + "hidden_size"] = c.Int("dim");
            md[a + "ffn_hidden_size"] = c.Int("hidden_dim");
            md[a + "attention.head_count"] = c.Int("n_heads");
            md[a + "norm_eps"] = 1e-12f;   // fixed in DistilBERT's modules
            md[a + "context_length"] = c.GetInt("max_position_embeddings") ?? 512;
            md[a + "mlp.activation"] = Activation(c, c.GetString("activation"));
            return md;
        }

        md[a + "layer_count"] = c.Int("num_hidden_layers");
        md[a + "hidden_size"] = c.Int("hidden_size");
        md[a + "ffn_hidden_size"] = c.Int("intermediate_size");
        md[a + "attention.head_count"] = c.Int("num_attention_heads");
        md[a + "norm_eps"] = (float)(c.GetDouble("layer_norm_eps") ?? 1e-12);
        int maxPositions = c.GetInt("max_position_embeddings") ?? 512;
        md[a + "context_length"] = IsRoberta(c) ? maxPositions - (c.GetInt("pad_token_id") ?? DefaultPaddingIndex) - 1 : maxPositions;
        md[a + "mlp.activation"] = Activation(c, c.GetString("hidden_act"));
        if (IsJinaV3(c))
        {
            // Rope over the whole head (rotate-half pairing), no position table.
            md[a + "rope.dim"] = c.Int("hidden_size") / c.Int("num_attention_heads");
            md[a + "rope.base"] = (float)(c.RopeDouble("rope_theta", "rope_theta") ?? 20000.0);
            md[a + "rope.style"] = "neox";
            md[a + "context_length"] = maxPositions;
            return md;
        }

        if (IsMosaic(c))
        {
            md[a + "attention.alibi_max_bias"] = MosaicAlibiMaxBias;
            md[a + "mlp.gated"] = true;
        }

        if ((c.GetString("position_embedding_type") ?? "absolute") != "absolute")
        {
            throw new NotSupportedException($"{c.ModelType}: position_embedding_type '{c.GetString("position_embedding_type")}' is not supported.");
        }

        return md;
    }

    private static void AddNomicHyperParameters(Dictionary<string, object> md, string a, HfConfig c)
    {
        md[a + "layer_count"] = c.Int("n_layer", "num_hidden_layers");
        md[a + "hidden_size"] = c.Int("n_embd", "hidden_size");
        md[a + "ffn_hidden_size"] = c.Int("n_inner", "intermediate_size");
        md[a + "attention.head_count"] = c.Int("n_head", "num_attention_heads");
        md[a + "norm_eps"] = (float)(c.GetDouble("layer_norm_epsilon", "layer_norm_eps") ?? 1e-12);
        md[a + "context_length"] = c.GetInt("max_trained_positions", "n_positions") ?? 2048;
        if (c.GetBool("prenorm") == true)
        {
            throw new NotSupportedException("nomic_bert: pre-norm checkpoints are not supported.");
        }

        string activation = c.GetString("activation_function") ?? "swiglu";
        if (activation is not ("swiglu" or "gelu"))
        {
            throw new NotSupportedException($"nomic_bert: activation '{activation}' is not supported.");
        }

        md[a + "mlp.activation"] = activation == "swiglu" ? "silu" : "gelu";
        md[a + "mlp.gated"] = activation == "swiglu";
        int headDim = c.Int("n_embd", "hidden_size") / c.Int("n_head", "num_attention_heads");
        md[a + "rope.dim"] = (int)(headDim * (c.GetDouble("rotary_emb_fraction") ?? 1.0));
        md[a + "rope.base"] = (float)(c.GetDouble("rotary_emb_base") ?? 10000.0);
        md[a + "rope.style"] = c.GetBool("rotary_emb_interleaved") == true ? "gptj" : "neox";
    }

    [GeneratedRegex(@"^(?:encoder\.layers?|transformer\.layer)\.(\d+)\.(.+)$")]
    private static partial Regex LayerName();

    /// <summary>BERT / RoBERTa per-layer modules, HF module path to canonical module.</summary>
    private static readonly Dictionary<string, string> s_bertLayer = new(StringComparer.Ordinal)
    {
        ["attention.self.query"] = "attention.q",
        ["attention.self.key"] = "attention.k",
        ["attention.self.value"] = "attention.v",
        ["attention.output.dense"] = "attention.o",
        ["attention.output.LayerNorm"] = "attention_norm",
        ["intermediate.dense"] = "mlp.up",
        ["output.dense"] = "mlp.down",
        ["output.LayerNorm"] = "mlp_norm",
        ["mlp.wo"] = "mlp.down",               // MosaicBERT
        ["mlp.layernorm"] = "mlp_norm",
    };

    /// <summary>DistilBERT per-layer modules, HF module path to canonical module.</summary>
    private static readonly Dictionary<string, string> s_distilLayer = new(StringComparer.Ordinal)
    {
        ["attention.q_lin"] = "attention.q",
        ["attention.k_lin"] = "attention.k",
        ["attention.v_lin"] = "attention.v",
        ["attention.out_lin"] = "attention.o",
        ["sa_layer_norm"] = "attention_norm",
        ["ffn.lin1"] = "mlp.up",
        ["ffn.lin2"] = "mlp.down",
        ["output_layer_norm"] = "mlp_norm",
    };

    /// <summary>nomic-bert per-layer modules, HF module path to canonical module.</summary>
    private static readonly Dictionary<string, string> s_nomicLayer = new(StringComparer.Ordinal)
    {
        ["attn.out_proj"] = "attention.o",
        ["mixer.out_proj"] = "attention.o",
        ["norm1"] = "attention_norm",
        ["mlp.fc11"] = "mlp.up",
        ["mlp.fc12"] = "mlp.gate",
        ["mlp.fc1"] = "mlp.up",
        ["mlp.fc2"] = "mlp.down",
        ["norm2"] = "mlp_norm",
    };

    /// <summary>
    /// Embedding, pooler and classifier tensors outside the layers, HF name to canonical name. BertForSequenceClassification has a pooler
    /// (dense + tanh) then a classifier; RoBERTa has classifier.dense (+ tanh) then out_proj.
    /// </summary>
    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["embeddings.word_embeddings.weight"] = "token_embedding.weight",
        ["embeddings.token_type_embeddings.weight"] = "token_type_embedding.weight",
        ["embeddings.LayerNorm.weight"] = "embedding_norm.weight",
        ["emb_ln.weight"] = "embedding_norm.weight",
        ["embeddings.LayerNorm.bias"] = "embedding_norm.bias",
        ["emb_ln.bias"] = "embedding_norm.bias",
        ["pooler.dense.weight"] = "classifier.pre.weight",
        ["classifier.dense.weight"] = "classifier.pre.weight",
        ["pooler.dense.bias"] = "classifier.pre.bias",
        ["classifier.dense.bias"] = "classifier.pre.bias",
        ["classifier.weight"] = "classifier.out.weight",
        ["classifier.out_proj.weight"] = "classifier.out.weight",
        ["classifier.bias"] = "classifier.out.bias",
        ["classifier.out_proj.bias"] = "classifier.out.bias",
    };

    /// <summary>The masked-LM head of BertForMaskedLM, kept for SPLADE models (sparse output over the vocabulary).</summary>
    private static readonly Dictionary<string, string> s_mlmHead = new(StringComparer.Ordinal)
    {
        ["cls.predictions.transform.dense.weight"] = "mlm_head.dense.weight",
        ["cls.predictions.transform.dense.bias"] = "mlm_head.dense.bias",
        ["cls.predictions.transform.LayerNorm.weight"] = "mlm_head.norm.weight",
        ["cls.predictions.transform.LayerNorm.bias"] = "mlm_head.norm.bias",
        ["cls.predictions.decoder.weight"] = "mlm_head.decoder.weight",
        ["cls.predictions.decoder.bias"] = "mlm_head.decoder.bias",
        ["lm_head.dense.weight"] = "mlm_head.dense.weight",
        ["lm_head.dense.bias"] = "mlm_head.dense.bias",
        ["lm_head.layer_norm.weight"] = "mlm_head.norm.weight",
        ["lm_head.layer_norm.bias"] = "mlm_head.norm.bias",
        ["lm_head.decoder.weight"] = "mlm_head.decoder.weight",
        ["lm_head.decoder.bias"] = "mlm_head.decoder.bias",
        ["vocab_transform.weight"] = "mlm_head.dense.weight",
        ["vocab_transform.bias"] = "mlm_head.dense.bias",
        ["vocab_layer_norm.weight"] = "mlm_head.norm.weight",
        ["vocab_layer_norm.bias"] = "mlm_head.norm.bias",
        ["vocab_projector.weight"] = "mlm_head.decoder.weight",
        ["vocab_projector.bias"] = "mlm_head.decoder.bias",
    };

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var collector = new HfWeightCollector();
        int positionOffset = IsRoberta(c) ? (c.GetInt("pad_token_id") ?? DefaultPaddingIndex) + 1 : 0;
        int hidden = c.Int("n_embd", "hidden_size", "dim");
        bool isSequenceClassifier = c.Architectures.Any(x => x.Contains("SequenceClassification"));
        bool isTokenClassifier = HfClassifierLabels.IsTokenClassifier(c);
        bool splade = HfSentenceTransformers.IsSplade(c.Directory);
        bool keepMlmHead = splade || IsNucleotide(c);
        int ffn = c.GetInt("n_inner", "intermediate_size", "hidden_dim") ?? 0;

        foreach (var (rawName, tensor) in tensors)
        {
            string name = NormalizeName(rawName);
            var info = tensor.ToWeightInfo();

            if (keepMlmHead && name is "cls.predictions.bias" or "lm_head.bias")
            {
                // Tied to {cls.predictions,lm_head}.decoder.bias when both are saved.
                string head = name[..name.LastIndexOf('.')];
                if (!tensors.ContainsKey(rawName.Replace(name, head + ".decoder.bias", StringComparison.Ordinal)))
                {
                    collector.Add(info.As("mlm_head.decoder.bias"));
                }

                continue;
            }

            if (keepMlmHead && s_mlmHead.TryGetValue(name, out var mlmName))
            {
                collector.Add(info.As(mlmName));
                continue;
            }

            if (name == "linear.weight" && c.Architectures.Contains("HF_ColBERT"))
            {
                // Stanford ColBERT's projection of every token row (no bias).
                collector.Add(info.As("embedding_projection.0.weight"));
                continue;
            }

            if (IsIgnored(name, isSequenceClassifier))
            {
                continue;   // buffers, masked-LM heads and the unused pooler of base models
            }

            if (isTokenClassifier && name is "classifier.weight" or "classifier.bias")
            {
                // BertForTokenClassification / RobertaForTokenClassification: one linear layer on every token row.
                collector.Add(info.As("token_classifier." + name["classifier.".Length..]));
                continue;
            }

            if (s_global.TryGetValue(name, out var globalName))
            {
                collector.Add(info.As(globalName));
                continue;
            }

            if (name == "embeddings.position_embeddings.weight")
            {
                // RoBERTa counts positions from padding_idx + 1; canonical position 0 is the first real one.
                collector.Add(positionOffset == 0
                    ? info.As("position_embedding.weight")
                    : info.RowSlice("position_embedding.weight", positionOffset, info.Shape[0].Fixed - positionOffset));
                continue;
            }

            MapLayerTensor(c, rawName, name, info, hidden, ffn, collector);
        }

        return collector.Weights;
    }

    /// <summary>Drops the base-model prefix and renames old-style LayerNorm parameters (gamma / beta).</summary>
    private static string NormalizeName(string rawName)
    {
        string name = rawName;
        foreach (var prefix in s_modelPrefixes)
        {
            if (name.StartsWith(prefix, StringComparison.Ordinal))
            {
                name = name[prefix.Length..];
                break;
            }
        }

        if (name.EndsWith(".gamma", StringComparison.Ordinal))
        {
            return name[..^".gamma".Length] + ".weight";
        }

        if (name.EndsWith(".beta", StringComparison.Ordinal))
        {
            return name[..^".beta".Length] + ".bias";
        }

        return name;
    }

    private static bool IsIgnored(string name, bool isSequenceClassifier)
        => name.EndsWith("position_ids", StringComparison.Ordinal)
        || name.StartsWith("lm_head.", StringComparison.Ordinal)
        || name.StartsWith("vocab_", StringComparison.Ordinal)
        || name.StartsWith("cls.", StringComparison.Ordinal)
        || name.StartsWith("pooler.", StringComparison.Ordinal) && !isSequenceClassifier;

    private static void MapLayerTensor(HfConfig c, string rawName, string name, WeightInfo info, int hidden, int ffn, HfWeightCollector collector)
    {
        var m = LayerName().Match(name);
        if (!m.Success)
        {
            throw new NotSupportedException($"{c.ModelType}: tensor '{rawName}' has no canonical mapping.");
        }

        string prefix = $"layers.{m.Groups[1].Value}.";
        string rest = m.Groups[2].Value;
        if (rest is "attn.Wqkv.weight" or "attn.Wqkv.bias" or "mixer.Wqkv.weight" or "mixer.Wqkv.bias" or "attention.self.Wqkv.weight" or "attention.self.Wqkv.bias")
        {
            // nomic-bert's / jina-embeddings-v3's / MosaicBERT's fused qkv: q rows first, then k, then v.
            string parameter = rest[(rest.LastIndexOf('.') + 1)..];
            collector.Add(info.RowSlice(prefix + "attention.q." + parameter, 0, hidden));
            collector.Add(info.RowSlice(prefix + "attention.k." + parameter, hidden, hidden));
            collector.Add(info.RowSlice(prefix + "attention.v." + parameter, 2 * hidden, hidden));
            return;
        }

        if (rest == "mlp.gated_layers.weight")
        {
            // MosaicBERT's GeGLU: act(first half) · second half.
            collector.Add(info.RowSlice(prefix + "mlp.gate.weight", 0, ffn));
            collector.Add(info.RowSlice(prefix + "mlp.up.weight", ffn, ffn));
            return;
        }

        int dot = rest.LastIndexOf('.');
        string module = rest[..dot];
        string parameterName = rest[(dot + 1)..];
        var table = IsNomic(c) || IsJinaV3(c) ? s_nomicLayer : IsDistilBert(c) ? s_distilLayer : s_bertLayer;
        if (!table.TryGetValue(module, out var canonicalModule))
        {
            throw new NotSupportedException($"{c.ModelType}: tensor '{rawName}' has no canonical mapping.");
        }

        string canonicalName = prefix + canonicalModule + "." + parameterName;
        collector.Add(info.As(canonicalName));
    }
}
