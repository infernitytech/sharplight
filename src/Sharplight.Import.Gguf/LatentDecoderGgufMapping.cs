using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp architectures with multi-head latent attention → canonical <c>latent_decoder</c> (vocabulary documented on
/// <c>LatentDecoderAdapter</c>): <c>deepseek2</c> (DeepSeek-V2/V2-Lite/V3/R1, Kimi-K2, GLM-4.7-Flash, Moonlight) and
/// <c>minicpm3</c>, and <c>mistral4</c> (Mistral Small 4: softmax routing with group scores of the two best experts, fused gate+up experts, query
/// temperature, which Mistral Large 3 <c>deepseek2</c> files carry too) and <c>plm</c> (PLM-1.8B: direct query projection, ungated squared-ReLU MLP,
/// output head tied to the embedding). Files written by older converters store the key/value up-projection as one <c>attn_kv_b</c> tensor, which is
/// split (and its key half transposed per head) into the canonical absorbed form; newer files carry <c>attn_k_b</c> /
/// <c>attn_v_b</c> directly. <c>deepseek32</c> and <c>glm-dsa</c> (DeepSeek-V3.2, GLM-5: the DSA indexer, <c>attention.indexer.top_k</c>). <c>kimi-linear</c> and <c>bailingmoe3</c> add delta-attention layers (see the DeltaAttention part),
/// <c>glm5-next</c> (GLM-5.3-Flash) also hyper-connections (see the Glm5Next part), <c>mistral-large4</c> per-layer NoPE, shared caches and SSMax (see
/// the MistralLarge4 part), <c>dots3note</c> sliding-window layers of a second geometry (see the Dots3Note part), <c>xing4_0</c> (Xing4.0) its
/// variant of the hyper-connections (see the Xing40 part), <c>kimi-k3</c> / <c>kimi-k31</c> attention residuals, situ and latent MoE on
/// Kimi-Linear (see the KimiK3 part), <c>hy_v4_flash</c> (Hy4-flash: hyper-connections, sliding and pooled-indexer layers, sandwich norms,
/// latent MoE and Engram; see the HyV4Flash part), <c>raon1</c> (Raon-1 mini: RDA, NoPE gated latent attention and Raon_mHC, see the Raon1
/// part), <c>raon1nano</c> (Raon-1 nano, KRAFTON's llama.cpp fork: fused tensors, per-layer embeddings and an MTP block, see the Raon1 part)
/// and <c>gigachat4</c> (GigaChat4, ai-sage's converter: Gated DeltaNet layers and gated norms, see the GigaChat4 part).
/// </summary>
internal sealed partial class LatentDecoderGgufMapping : IGgufArchitectureMapping, IGgufSplitMapping
{
    // MiniCPM3 constants llama.cpp hard-codes because its GGUFs do not store them (HF config: scale_emb, scale_depth, dim_model_base).
    private const float MiniCpmEmbeddingScale = 12f;
    private const float MiniCpmDepthScale = 1.4f;
    private const float MiniCpmBaseWidth = 256f;

    // llama.cpp expert_gating_func values.
    private const int GatingSigmoid = 2;

    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["deepseek2", "minicpm3", "mistral4", "plm", "kimi-linear", "bailingmoe3", "deepseek32", "glm-dsa", "glm5-next", "mistral-large4", "dots3note", "xing4_0", "kimi-k3", "kimi-k31", "hy_v4_flash", "raon1", "raon1nano", "gigachat4"];

    /// <inheritdoc/>
    public string Architecture => "latent_decoder";

    private static bool IsMiniCpm(GgufMetadataView g) => g.GgufArchitecture == "minicpm3";

    /// <summary>Query/key head size (non-rotary + rotary); newer converters store the absorbed sizes as key_length and the real ones as key_length_mla.</summary>
    private static int QueryKeyDims(GgufMetadataView g) => g.Int("attention.key_length_mla", g.Int("attention.key_length"));

    private static int ValueDims(GgufMetadataView g)
        => g.Int("attention.value_length_mla", g.Int("attention.value_length", g.Int("embedding_length") / HeadCount(g)));

    private static int TrunkLayers(GgufMetadataView g) => g.Int("block_count") - g.Int("nextn_predict_layers", 0);

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        string a = Architecture + ".";
        int ropeDims = g.Int("rope.dimension_count");
        int layers = TrunkLayers(g);
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "layer_count"] = layers,
            [a + "hidden_size"] = g.Int("embedding_length"),
            [a + "norm_eps"] = g.Float("attention.layer_norm_rms_epsilon"),
            [a + "attention.head_count"] = HeadCount(g),
            [a + "attention.q_rank"] = g.Int("attention.q_lora_rank", 0),
            [a + "attention.latent_rank"] = g.Int("attention.kv_lora_rank"),
            [a + "attention.nope_dim"] = QueryKeyDims(g) - ropeDims,
            [a + "attention.rope_dim"] = ropeDims,
            [a + "attention.value_dim"] = ValueDims(g),
            [a + "attention.scale"] = AttentionScale(g),
            [a + "rope.base"] = g.Float("rope.freq_base", GgufMappingHelpers.DefaultRopeBase),
            [a + "rope.style"] = IsMiniCpm(g) ? "neox" : "gptj",
        };
        GgufMappingHelpers.AddContextLength(md, a, g);

        if (g.GgufArchitecture == "plm")
        {
            md[a + "mlp.activation"] = "relu2";
            md[a + "mlp.gated"] = false;
        }

        if (IsMiniCpm(g))
        {
            md[a + "embedding_scale"] = MiniCpmEmbeddingScale;
            md[a + "residual_scale"] = MiniCpmDepthScale / MathF.Sqrt(layers);
            md[a + "logit_scale"] = MiniCpmBaseWidth / g.Int("embedding_length");
            md[a + "rope.original_context_length"] = g.Int("rope.scaling.original_context_length", g.Int("context_length"));
        }

        if (g.Has("expert_count"))
        {
            AddMixtureOfExperts(md, a, g);
        }

        if (IsDeltaHybrid(g))
        {
            AddDeltaHyperParameters(md, a, g);
        }

        if (g.Has("attention.indexer.top_k"))
        {
            // DSA (deepseek32, glm-dsa): llama.cpp rotates the indexer's rope dimensions with NEOX pairs for DeepSeek-V3.2 and NORM pairs for GLM-5.
            md[a + "attention.indexer.token_budget"] = g.Int("attention.indexer.top_k");
            md[a + "attention.indexer.rope_style"] = g.GgufArchitecture == "glm-dsa" ? "gptj" : "neox";
        }

        if (IsGlm5Next(g))
        {
            AddGlm5NextHyperParameters(md, a, g);
        }

        if (IsXing40(g))
        {
            AddXing40HyperParameters(md, a, g);
        }

        if (IsKimiK3(g))
        {
            AddKimiK3HyperParameters(md, a, g);
        }

        if (IsRaon1(g))
        {
            AddRaon1HyperParameters(md, a, g);
        }

        if (IsMistralLarge4(g))
        {
            AddMistralLarge4HyperParameters(md, a, g);
        }

        if (IsDots3Note(g))
        {
            AddDots3NoteHyperParameters(md, a, g);
        }

        if (IsHyV4Flash(g))
        {
            AddHyV4FlashHyperParameters(md, a, g);
        }

        if (IsGigaChat4(g))
        {
            AddGigaChat4HyperParameters(md, a, g);
        }

        // Mistral 4 / Mistral Large 3: Llama-4-style query temperature beyond the original context.
        if (g.Float("attention.temperature_scale", 0f) is var temperature && temperature != 0f)
        {
            int length = g.Int("attention.temperature_length", g.Int("rope.scaling.original_context_length", 0));
            if (length <= 0)
            {
                throw new InvalidDataException($"{g.GgufArchitecture}: attention.temperature_scale needs attention.temperature_length.");
            }

            md[a + "attention.temperature_scale"] = temperature;
            md[a + "attention.temperature_length"] = (float)length;
        }

        return md;
    }

    /// <summary>1/sqrt(query/key head size), times yarn's squared magnitude correction (DeepSeek folds it into the softmax scale).</summary>
    private static float AttentionScale(GgufMetadataView g)
    {
        float scale = 1f / MathF.Sqrt(QueryKeyDims(g));
        if (g.Raw("rope.scaling.type") is "yarn" && g.Has("rope.scaling.yarn_log_multiplier") && !IsMistralLarge4(g))
        {
            float mscale = 1f + g.Float("rope.scaling.yarn_log_multiplier") * MathF.Log(g.Float("rope.scaling.factor"));
            scale *= mscale * mscale;
        }

        return scale;
    }

    private static void AddMixtureOfExperts(Dictionary<string, object> md, string a, GgufMetadataView g)
    {
        bool sigmoid = g.Int("expert_gating_func", 1) == GatingSigmoid;
        md[a + "moe.expert_count"] = g.Int("expert_count");
        md[a + "moe.expert_used_count"] = g.Int("expert_used_count");
        md[a + "moe.router_activation"] = sigmoid ? "sigmoid" : "softmax";
        md[a + "moe.normalize_weights"] = g.Bool("expert_weights_norm", false);
        md[a + "moe.weights_scale"] = g.Float("expert_weights_scale", 1f);
        int defaultGroups = DefaultExpertGroups(g);
        int groups = g.Int("expert_group_count", defaultGroups);
        md[a + "moe.group_count"] = groups;
        md[a + "moe.group_used_count"] = g.Int("expert_group_used_count", g.Has("expert_group_count") || defaultGroups == 1 ? groups : DeepSeekV3GroupsUsed);
        // Mistral 4 / Large 4 score their groups by the two best softmax scores (transformers' Mistral4TopkRouter, as llama.cpp does for Mistral 4);
        // DeepSeek-V2's softmax groups use their best score.
        md[a + "moe.group_score"] = sigmoid || g.GgufArchitecture is "mistral4" or "mistral-large4" ? "top2_sum" : "max";
    }

    // DeepSeek-V3's group-limited routing (HF config n_group / topk_group of DeepSeek-V3, R1, V3.1).
    private const int DeepSeekV3Groups = 8;
    private const int DeepSeekV3GroupsUsed = 4;
    private const int DeepSeekV3Experts = 256;
    private const int DeepSeekV3ExpertsUsed = 8;

    /// <summary>
    /// The expert group count of a file without <c>expert_group_count</c>: llama.cpp's converters wrote the key only from late 2025 on, so earlier
    /// <c>deepseek2</c> files of DeepSeek-V3 / R1 / V3.1 (unsloth's among them) lack it, and llama.cpp then routes over all experts. Those
    /// checkpoints are the <c>deepseek2</c> ones with 256 sigmoid-scored experts, 8 per token (Kimi-K2 has 384, Moonlight 64, DeepSeek-V2 softmax
    /// scores), and their HF config routes in 8 groups of which the best 4 are kept: that default matches the float32 transformers model on the
    /// real weights (benchmarks.md section 87). Every other file routes over all experts (1).
    /// </summary>
    private static int DefaultExpertGroups(GgufMetadataView g)
        => g.GgufArchitecture == "deepseek2" && g.Int("expert_gating_func", 1) == GatingSigmoid && g.Int("expert_count", 0) == DeepSeekV3Experts
            && g.Int("expert_used_count", 0) == DeepSeekV3ExpertsUsed ? DeepSeekV3Groups : 1;

    /// <summary>The latent decoder's per-layer tensors (GGUF suffix to canonical suffix), for the importance matrix's name inversion (<see cref="GgufLayerNames"/>).</summary>
    internal static IReadOnlyDictionary<string, string> LayerTensors => s_layer;

    /// <summary>
    /// The per-layer tables <paramref name="ggufArchitecture"/> reads outside its delta layers before <see cref="LayerTensors"/>, in
    /// <see cref="MapWeightName"/>'s order (GGUF suffix to canonical suffix; the importance matrix's llama.cpp names, <see cref="GgufLayerNames"/>).
    /// </summary>
    /// <param name="ggufArchitecture">The lower-case GGUF architecture.</param>
    internal static IEnumerable<IReadOnlyDictionary<string, string>> ArchitectureLayerTensors(string ggufArchitecture)
    {
        if (ggufArchitecture == "raon1nano")
        {
            yield return s_raon1Nano;
        }

        if (ggufArchitecture is "glm5-next" or "xing4_0" or "hy_v4_flash" or "raon1" or "raon1nano")
        {
            yield return s_hyperConnections;
        }

        switch (ggufArchitecture)
        {
            case "glm5-next":
                yield return s_poolIndexer;
                break;
            case "hy_v4_flash":
                yield return s_hyV4Flash;
                break;
            case "kimi-k3" or "kimi-k31":
                yield return s_kimiK3;
                break;
            case "raon1" or "raon1nano":
                yield return s_raon1;
                break;
            case "mistral-large4":
                yield return s_mistralLarge4;
                break;
            case "dots3note":
                yield return s_dots3Note;
                break;
            case "bailingmoe3":
                yield return s_bailing3Gate;
                break;
        }
    }

    /// <summary>Ling 3's one sigmoid gate per head (<see cref="MapWeightName"/> reads it before <see cref="LayerTensors"/>).</summary>
    private static readonly Dictionary<string, string> s_bailing3Gate = new(StringComparer.Ordinal) { ["attn_gate.weight"] = "attention.gate.weight" };

    /// <summary>Per-layer tensors, GGUF suffix to canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["attn_norm.weight"] = "input_norm.weight",
        ["ffn_norm.weight"] = "post_attention_norm.weight",
        ["attn_q.weight"] = "attention.q.weight",
        ["attn_q_a.weight"] = "attention.q_down.weight",
        ["attn_q_a_norm.weight"] = "attention.q_down_norm.weight",
        ["attn_q_b.weight"] = "attention.q_up.weight",
        ["attn_kv_a_mqa.weight"] = "attention.kv_down.weight",
        ["attn_kv_a_norm.weight"] = "attention.kv_down_norm.weight",
        ["attn_k_b.weight"] = "attention.k_up.weight",
        ["attn_v_b.weight"] = "attention.v_up.weight",
        ["attn_output.weight"] = "attention.o.weight",
        ["ffn_gate.weight"] = "mlp.gate.weight",
        ["ffn_up.weight"] = "mlp.up.weight",
        ["ffn_down.weight"] = "mlp.down.weight",
        ["ffn_gate_inp.weight"] = "mlp.router.weight",
        ["exp_probs_b.bias"] = "mlp.router_bias",
        ["ffn_gate_exps.weight"] = "mlp.experts.gate.weight",
        ["ffn_up_exps.weight"] = "mlp.experts.up.weight",
        ["ffn_down_exps.weight"] = "mlp.experts.down.weight",
        ["ffn_gate_up_exps.weight"] = "mlp.experts.gate_up.weight",
        ["ffn_gate_shexp.weight"] = "mlp.shared.gate.weight",
        ["ffn_up_shexp.weight"] = "mlp.shared.up.weight",
        ["ffn_down_shexp.weight"] = "mlp.shared.down.weight",
        // DSA indexer.
        ["indexer.attn_q_b.weight"] = "attention.indexer.q_up.weight",
        ["indexer.attn_k.weight"] = "attention.indexer.k.weight",
        ["indexer.k_norm.weight"] = "attention.indexer.k_norm.weight",
        ["indexer.k_norm.bias"] = "attention.indexer.k_norm.bias",
        ["indexer.proj.weight"] = "attention.indexer.head_weights.weight",
    };

    /// <summary>Rope frequency tensors outside the layers.</summary>
    private static readonly Dictionary<string, string> s_ropeFactors = new(StringComparer.Ordinal)
    {
        ["rope_freqs.weight"] = "rope.freq_factors",
        ["rope_factors_short.weight"] = "rope.freq_factors",
        ["rope_factors_long.weight"] = "rope.freq_factors_long",
    };

    /// <inheritdoc/>
    public string? MapWeightName(string name, GgufMetadataView g)
    {
        if (IsGigaChat4(g) && MapGigaChat4Name(name, g) is { } gigaChat4)
        {
            return gigaChat4;
        }

        if (GgufTensorNames.MapGlobal(name) is { } globalName)
        {
            return globalName;
        }

        if (s_ropeFactors.TryGetValue(name, out var ropeName))
        {
            return ropeName;
        }

        if (IsRaon1Nano(g) && s_raon1NanoGlobal.TryGetValue(name, out var raonGlobal))
        {
            return raonGlobal;
        }

        if (IsHyV4Flash(g) && s_hyV4FlashGlobal.TryGetValue(name, out var hyGlobal))
        {
            return hyGlobal;
        }

        if (name == "output_res_score.weight" && IsKimiK3(g))
        {
            return "output_res.score.weight";
        }

        var m = GgufTensorNames.Block().Match(name);
        if (!m.Success)
        {
            return null;
        }

        int layer = int.Parse(m.Groups[1].Value);
        string suffix = m.Groups[2].Value;
        if (layer >= TrunkLayers(g))
        {
            // Multi-token-prediction (NextN) layers follow the trunk: ordinary layers plus the NextN tensors, below mtp.layers.{j}.
            string mtpPrefix = $"mtp.layers.{layer - TrunkLayers(g)}.";
            if (IsRaon1Nano(g) && MapRaon1NanoMtpSuffix(suffix) is { } raonMtp)
            {
                return mtpPrefix + raonMtp;
            }

            return GgufDecoderFamilyMapping.NextnTensors.TryGetValue(suffix, out var nextn) || s_layer.TryGetValue(suffix, out nextn)
                ? mtpPrefix + nextn
                : mtpPrefix + suffix;   // unknown to the head: kept under its GGUF name
        }

        if (IsDeltaHybrid(g) && IsDeltaLayer(g, layer) && MapDeltaSuffix(g, suffix) is { } delta)
        {
            return $"layers.{layer}.{delta}";
        }

        if (IsRaon1Nano(g) && s_raon1Nano.TryGetValue(suffix, out var raonNano))
        {
            return $"layers.{layer}.{raonNano}";
        }

        if ((IsGlm5Next(g) || IsXing40(g) || IsHyV4Flash(g) || IsRaon1(g)) && s_hyperConnections.TryGetValue(suffix, out var hyperConnection))
        {
            return $"layers.{layer}.{hyperConnection}";
        }

        if (IsGlm5Next(g) && s_poolIndexer.TryGetValue(suffix, out var glm5Next))
        {
            return $"layers.{layer}.{glm5Next}";
        }

        if (IsHyV4Flash(g) && s_hyV4Flash.TryGetValue(suffix, out var hyFlash))
        {
            return $"layers.{layer}.{hyFlash}";
        }

        if (IsKimiK3(g) && s_kimiK3.TryGetValue(suffix, out var kimi))
        {
            return $"layers.{layer}.{kimi}";
        }

        if (IsRaon1(g) && s_raon1.TryGetValue(suffix, out var raon))
        {
            return $"layers.{layer}.{raon}";
        }

        if (IsMistralLarge4(g) && s_mistralLarge4.TryGetValue(suffix, out var mistral))
        {
            return $"layers.{layer}.{mistral}";
        }

        if (IsDots3Note(g) && s_dots3Note.TryGetValue(suffix, out var dots))
        {
            return $"layers.{layer}.{dots}";
        }

        if (IsBailing3(g) && s_bailing3Gate.TryGetValue(suffix, out var gate))
        {
            return $"layers.{layer}.{gate}";   // one sigmoid gate per head
        }

        return s_layer.TryGetValue(suffix, out var canonical) ? $"layers.{layer}.{canonical}" : null;
    }

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g)
    {
        if (weight.Name == "rope.freq_factors" && g.Raw("rope.scaling.type") is "yarn")
        {
            return YarnLearnedFactors(weight, g);
        }

        if (IsRaon1(g) && Raon1Vector(weight) is { } steering)
        {
            return steering;
        }

        if (IsRaon1Nano(g) && Raon1NanoChartScale(weight, g) is { } chartScale)
        {
            return chartScale;
        }

        return IsDeltaHybrid(g) ? DeltaVector(weight, g) ?? weight : weight;
    }

    /// <summary>
    /// Older files: the combined key/value up-projection splits into the per-head key (transposed) and value projections.
    /// </summary>
    public IReadOnlyList<WeightInfo>? Split(string name, WeightInfo t, GgufMetadataView g)
    {
        var m = GgufTensorNames.Block().Match(name);
        if (!m.Success || m.Groups[2].Value != "attn_kv_b.weight")
        {
            return null;
        }

        int layer = int.Parse(m.Groups[1].Value);
        string prefix = layer < TrunkLayers(g) ? $"layers.{layer}." : $"mtp.layers.{layer - TrunkLayers(g)}.";
        int ropeDims = g.Int("rope.dimension_count");
        var (keyUp, valueUp) = LatentAttentionWeights.SplitKeyValueUp(
            t, HeadCount(g), QueryKeyDims(g) - ropeDims, ValueDims(g),
            prefix + "attention.k_up.weight", prefix + "attention.v_up.weight",
            static w =>
            {
                using var pooled = w.ReadPooled();
                return GgmlBlockDecoder.Decode(w.Type, pooled.Span);
            });
        return [keyUp, valueUp];
    }

    /// <inheritdoc/>
    public IEnumerable<WeightInfo> SyntheticWeights(GgufMetadataView g, IReadOnlyDictionary<string, WeightInfo> weights)
    {
        foreach (var joined in JoinedConvolutions(weights))
        {
            yield return joined;
        }

        foreach (var rates in Raon1NanoDecayRates(g, weights))
        {
            yield return rates;
        }

        if (SlidingYarnFactors(g) is { } sliding)
        {
            yield return sliding;
        }

        if (weights.ContainsKey("rope.freq_factors") || g.Raw("rope.scaling.type") is not "yarn")
        {
            yield break;
        }

        var factors = YarnFactors(g);
        yield return WeightInfo.Derived("rope.freq_factors", DataType.F32, new Shape(factors.Length), () =>
        {
            var bytes = new byte[factors.Length * 4];
            Buffer.BlockCopy(factors, 0, bytes, 0, bytes.Length);
            return bytes;
        });
    }
}
