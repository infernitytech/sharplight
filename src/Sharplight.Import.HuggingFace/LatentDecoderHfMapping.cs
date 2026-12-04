using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face checkpoints with multi-head latent attention → canonical <c>latent_decoder</c> (vocabulary documented on
/// <c>LatentDecoderAdapter</c>): <c>deepseek_v2</c>, <c>deepseek_v3</c> / <c>kimi_k2</c>, <c>glm4_moe_lite</c> (GLM-4.7-Flash),
/// <c>minicpm3</c>, <c>hy_v4</c> (Hunyuan v4, <c>LatentDecoderHfMapping.HyV4.cs</c>), <c>hy_v4_flash</c> (Hy4-flash, <c>LatentDecoderHfMapping.HyV4Flash.cs</c>), <c>glm5_next</c> (GLM-5.3-Flash, <c>LatentDecoderHfMapping.Glm5Next.cs</c>), <c>xing4_0</c> (Xing4.0, <c>LatentDecoderHfMapping.Xing40.cs</c>), <c>gigachat4</c> (GigaChat4, <c>LatentDecoderHfMapping.GigaChat4.cs</c>), <c>mistral_large4</c> (Mistral Large 4, also in Mistral's native tensor names, <c>LatentDecoderHfMapping.MistralLarge4.cs</c>) and <c>mistral4</c> (softmax routing over groups scored by their two best experts, Llama-4-style query temperature). The combined <c>kv_b_proj</c> is split into the per-head absorbed key/value up-projections; per-expert
/// tensors are stacked; multi-token-prediction layers (after <c>num_hidden_layers</c>) map like decoder layers below
/// <c>mtp.layers.{j}.</c>, with their NextN tensors (<see cref="HfNextnTensors"/>).
/// </summary>
internal sealed partial class LatentDecoderHfMapping : IHfArchitectureMapping
{
    /// <inheritdoc/>
    public string Architecture => "latent_decoder";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } =
        ["deepseek_v2", "deepseek_v3", "kimi_k2", "glm4_moe_lite", "minicpm3", "mistral4", "hy_v4", "kimi_linear", "bailing_hybrid", "deepseek_v32", "glm_moe_dsa", "glm5_next", "glm5_next_text", "xing4_0", "kimi_k3", "kimi_k31", "hy_v4_flash", "raon1_mini", "raon1_nano", "gigachat4", "mistral_large4", "mistral_large4_text"];

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config) => IsHyV4Flash(config) ? ValidateHyV4Flash(config) : IsGigaChat4(config) ? ValidateGigaChat4(config) : [];

    private static bool IsMiniCpm(HfConfig c) => c.ModelType == "minicpm3";

    private static int RopeDims(HfConfig c) => c.Int("qk_rope_head_dim");

    private static int NopeDims(HfConfig c) => c.Int("qk_nope_head_dim");

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        int layers = c.Int("num_hidden_layers");
        int hidden = c.Int("hidden_size");
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "layer_count"] = layers,
            [a + "hidden_size"] = hidden,
            [a + "norm_eps"] = (float)(c.GetDouble("rms_norm_eps") ?? 1e-6),
            [a + "attention.head_count"] = c.Int("num_attention_heads"),
            [a + "attention.q_rank"] = c.GetInt("q_lora_rank") ?? 0,
            [a + "attention.latent_rank"] = c.Int("kv_lora_rank"),
            [a + "attention.nope_dim"] = NopeDims(c),
            [a + "attention.rope_dim"] = RopeDims(c),
            [a + "attention.value_dim"] = c.Int("v_head_dim"),
            [a + "attention.scale"] = AttentionScale(c),
            [a + "rope.base"] = (float)(c.RopeDouble("rope_theta", "rope_theta") ?? 10000.0),
            [a + "rope.style"] = Interleaved(c) ? "gptj" : "neox",
        };
        HfMappingHelpers.AddContextLength(md, a, c);

        if (Yarn(c) is { } yarn && yarn.AttentionScale != 1f)
        {
            md[a + "rope.attention_scale"] = yarn.AttentionScale;
        }

        if (IsMiniCpm(c))
        {
            md[a + "embedding_scale"] = (float)(c.GetDouble("scale_emb") ?? 1.0);
            md[a + "residual_scale"] = (float)((c.GetDouble("scale_depth") ?? 1.0) / Math.Sqrt(layers));
            md[a + "logit_scale"] = (float)((c.GetDouble("dim_model_base") ?? hidden) / hidden);
            if (LongRope(c) is { } longRope)
            {
                md[a + "rope.original_context_length"] = longRope.OriginalContext;
                if (longRope.AttentionScale != 1f)
                {
                    md[a + "rope.attention_scale"] = longRope.AttentionScale;
                }
            }
        }

        if ((c.GetInt("n_routed_experts") ?? (IsDeltaHybrid(c) ? c.GetInt("num_experts") : null)) is { } experts)
        {
            AddMixtureOfExperts(md, a, c, experts);
        }

        if (IsDeltaHybrid(c))
        {
            AddDeltaHyperParameters(md, a, c);
        }

        AddTemperature(md, a, c);
        if (IsKimiK3(c))
        {
            AddKimiK3HyperParameters(md, a, c);
            KimiVisionHfMapping.AddVisionHyperParameters(c, md, Architecture, hidden, 65536);
        }
        else if (IsRaon1(c))
        {
            AddRaon1HyperParameters(md, a, c);
        }
        else if (IsGlm5Next(c))
        {
            AddGlm5NextHyperParameters(md, a, c);
        }
        else if (IsXing40(c))
        {
            AddXing40HyperParameters(md, a, c);
        }
        else if (IsHyV4Flash(c))
        {
            AddHyV4FlashHyperParameters(md, a, c);
            HyV4FlashVisionHfMapping.AddVisionHyperParameters(c, md, Architecture, hidden);
        }
        else if (IsHyV4(c))
        {
            AddHyV4HyperParameters(md, a, c);
        }
        else if (IsGigaChat4(c))
        {
            AddGigaChat4HyperParameters(md, a, c);
        }
        else if (IsMistralLarge4(c))
        {
            AddMistralLarge4HyperParameters(md, a, c);
            AddMistralLarge4Vision(c, md, Architecture, hidden);
        }
        else if (HasIndexer(c) && !IsGlm5Next(c))
        {
            md[a + "attention.indexer.token_budget"] = c.Int("index_topk");
            // DeepSeek-V3.2 rotates the indexer's rope dimensions in rotate-half pairs, GLM-5 in interleaved ones (like its attention).
            md[a + "attention.indexer.rope_style"] = c.ModelType == "glm_moe_dsa" ? "gptj" : "neox";
        }

        return md;
    }

    /// <summary>
    /// DeepSeek-V3.2 and GLM-5 (DSA): a sparse-attention indexer picks <c>index_topk</c> tokens per query (Hunyuan v4 has one too, see
    /// <c>AddHyV4HyperParameters</c>).
    /// </summary>
    private static bool HasIndexer(HfConfig c) => c.ModelType is "deepseek_v32" or "glm_moe_dsa" || IsGlm5Next(c) || (IsKimiK3(c) && DsaConfig(c) is not null)
        || (IsGigaChat4(c) && c.GetInt("index_topk") is not null) || IsMistralLarge4(c);

    /// <summary>The DSA indexer tensors below <c>self_attn.indexer.</c>, HF suffix to canonical suffix (norm and head weights in f32).</summary>
    private static readonly Dictionary<string, string> s_indexerTensors = new(StringComparer.Ordinal)
    {
        ["wq_b.weight"] = "attention.indexer.q_up.weight",
        ["wk.weight"] = "attention.indexer.k.weight",
        ["k_norm.weight"] = "attention.indexer.k_norm.weight",
        ["k_norm.bias"] = "attention.indexer.k_norm.bias",
        ["weights_proj.weight"] = "attention.indexer.head_weights.weight",
        ["index_kpool_compress_gate"] = "attention.indexer.pool_gate.weight",       // GLM-5.3 k-pool indexer
        ["index_kpool_compress_ape"] = "attention.indexer.pool_position.weight",
        ["q_input_norm.weight"] = "attention.indexer.q_norm.weight",                  // Mistral Large 4: LayerNorm'ed query input and SSMax
        ["q_input_norm.bias"] = "attention.indexer.q_norm.bias",
        ["softmax_scaling.scale"] = "attention.indexer.ssmax.weight",
        ["softmax_scaling.bias"] = "attention.indexer.ssmax.bias",
    };

    /// <summary>
    /// Maps a DSA indexer tensor of a trunk layer; the NextN layers' indexers are dropped (the draft layer attends densely). False when the
    /// suffix is not an indexer tensor.
    /// </summary>
    private static bool TryMapIndexer(string prefix, string suffix, WeightInfo w, HfWeightCollector collector)
    {
        const string Indexer = "self_attn.indexer.";
        if (!suffix.StartsWith(Indexer, StringComparison.Ordinal))
        {
            return false;
        }

        if (prefix.StartsWith("mtp.", StringComparison.Ordinal))
        {
            return true;
        }

        if (!s_indexerTensors.TryGetValue(suffix[Indexer.Length..], out var canonical))
        {
            return false;
        }

        collector.Add(canonical.Contains("q_up", StringComparison.Ordinal) || canonical.EndsWith("k.weight", StringComparison.Ordinal)
            || canonical.EndsWith("pool_gate.weight", StringComparison.Ordinal)
            ? WeightTransforms.Plain(w, prefix + canonical)
            : WeightValues.ToF32(w, prefix + canonical));
        return true;
    }

    /// <summary>DeepSeek-V2 lays the rotary dimensions out in interleaved pairs; V3-style configs say so with rope_interleave (default true).</summary>
    private static bool Interleaved(HfConfig c) => !IsMiniCpm(c) && !IsHyV4(c) && (c.GetBool("rope_interleave") ?? true);

    private static double YarnMagnitude(double factor, double mscale) => factor <= 1 ? 1.0 : 0.1 * mscale * Math.Log(factor) + 1.0;

    /// <summary>1/sqrt(nope + rope), times DeepSeek's yarn mscale(factor, mscale_all_dim)².</summary>
    private static float AttentionScale(HfConfig c)
    {
        double scale = 1.0 / Math.Sqrt(NopeDims(c) + RopeDims(c));
        if (YarnJson(c) is { } json && HfMappingHelpers.OptionalNumber(json, "mscale_all_dim") is { } allDims and not 0)
        {
            double mscale = YarnMagnitude(json.GetProperty("factor").GetDouble(), allDims);
            scale *= mscale * mscale;
        }

        return (float)scale;
    }

    private static JsonElement? YarnJson(HfConfig c)
        => c.RopeParameters is { } rp && (TypeOf(rp) == "yarn") ? rp : null;

    private static string? TypeOf(JsonElement rope)
        => rope.TryGetProperty("rope_type", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString()
         : rope.TryGetProperty("type", out var t2) && t2.ValueKind == JsonValueKind.String ? t2.GetString() : null;

    /// <summary>YaRN frequency factors and the cos/sin magnitude mscale(factor, mscale) / mscale(factor, mscale_all_dim).</summary>
    private static RopeScaling.Result? Yarn(HfConfig c)
    {
        if (YarnJson(c) is not { } json)
        {
            return null;
        }

        double factor = json.GetProperty("factor").GetDouble();
        double? mscale = HfMappingHelpers.OptionalNumber(json, "mscale");
        double? allDims = HfMappingHelpers.OptionalNumber(json, "mscale_all_dim");
        double magnitude = mscale is { } m and not 0 && allDims is { } d and not 0
            ? YarnMagnitude(factor, m) / YarnMagnitude(factor, d)
            : YarnMagnitude(factor, 1.0);
        int originalContext = (int)(HfMappingHelpers.OptionalNumber(json, "original_max_position_embeddings") ?? c.GetInt("max_position_embeddings") ?? 4096);
        return RopeScaling.Yarn(
            RopeDims(c),
            (float)(c.RopeDouble("rope_theta", "rope_theta") ?? 10000.0),
            (float)factor,
            originalContext,
            (float)HfMappingHelpers.NumberOr(json, "beta_fast", 32),
            (float)HfMappingHelpers.NumberOr(json, "beta_slow", 1),
            (float)magnitude);
    }

    /// <summary>MiniCPM3 longrope: short/long per-frequency factors and the cos/sin magnitude sqrt(1 + ln(ctx/orig)/ln(orig)).</summary>
    private sealed record LongRopeFactors(float[] Short, float[] Long, int OriginalContext, float AttentionScale);

    private static LongRopeFactors? LongRope(HfConfig c)
    {
        if (c.RopeParameters is not { } rp || TypeOf(rp) is not ("longrope" or "su"))
        {
            return null;
        }

        float[] Factors(string key) => [.. rp.GetProperty(key).EnumerateArray().Select(e => (float)e.GetDouble())];
        int context = c.GetInt("max_position_embeddings") ?? 4096;
        int original = (int)(HfMappingHelpers.OptionalNumber(rp, "original_max_position_embeddings") ?? context);
        double ratio = (double)context / original;
        float magnitude = ratio <= 1 ? 1f : (float)Math.Sqrt(1 + Math.Log(ratio) / Math.Log(original));
        return new LongRopeFactors(Factors("short_factor"), Factors("long_factor"), original, magnitude);
    }

    /// <summary>Mistral 4: Llama-4-style query temperature (<c>llama_4_scaling_beta</c> over <c>original_max_position_embeddings</c>).</summary>
    /// <exception cref="InvalidDataException">The temperature beta is set without an original context length.</exception>
    private static void AddTemperature(Dictionary<string, object> md, string a, HfConfig c)
    {
        double beta = HfMappingHelpers.NumberOr(c.RopeParameters, "llama_4_scaling_beta", 0);
        if (beta == 0)
        {
            return;
        }

        double length = HfMappingHelpers.NumberOr(c.RopeParameters, "original_max_position_embeddings", 0);
        if (length <= 0)
        {
            throw new InvalidDataException($"{c.ModelType}: llama_4_scaling_beta needs rope original_max_position_embeddings.");
        }

        md[a + "attention.temperature_scale"] = (float)beta;
        md[a + "attention.temperature_length"] = (float)length;
    }

    private static void AddMixtureOfExperts(Dictionary<string, object> md, string a, HfConfig c, int experts)
    {
        string modelType = c.ModelType ?? "";
        string topkMethod = c.GetString("topk_method") ?? (modelType == "deepseek_v2" ? "greedy" : "noaux_tc");
        bool sigmoid = (c.GetString("scoring_func") ?? (modelType is "deepseek_v2" or "mistral4" || IsMistralLarge4(c) ? "softmax" : "sigmoid")) == "sigmoid";
        // Mistral Large 4's router always normalizes the selected weights (MistralLarge4TextTopkRouter).
        bool normalize = c.GetBool("norm_topk_prob", "moe_renormalize") ?? IsMistralLarge4(c);
        double scale = c.GetDouble("routed_scaling_factor") ?? 1.0;
        md[a + "moe.expert_count"] = experts;
        md[a + "moe.expert_used_count"] = c.Int("num_experts_per_tok", "num_experts_per_token");
        md[a + "moe.router_activation"] = sigmoid ? "sigmoid" : "softmax";
        md[a + "moe.normalize_weights"] = normalize;

        // DeepSeek-V2 scales only unnormalized weights; V3-style routing normalizes and then scales.
        md[a + "moe.weights_scale"] = (float)(modelType == "deepseek_v2" && normalize ? 1.0 : scale);
        if (topkMethod is "group_limited_greedy" or "noaux_tc")
        {
            md[a + "moe.group_count"] = c.GetInt("n_group", "num_expert_group") ?? 1;
            md[a + "moe.group_used_count"] = c.GetInt("topk_group") ?? c.GetInt("n_group", "num_expert_group") ?? 1;
            md[a + "moe.group_score"] = topkMethod == "noaux_tc" ? "top2_sum" : "max";
        }
    }

    // The text model's layers, alone or inside a multimodal checkpoint (model.language_model.layers).
    [GeneratedRegex(@"^model\.(?:language_model\.)?layers\.(\d+)\.(.+)$")]
    private static partial Regex LayerName();

    [GeneratedRegex(@"^mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")]
    private static partial Regex ExpertName();

    /// <summary>Per-layer tensors that are only renamed, HF suffix to canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["input_layernorm.weight"] = "input_norm.weight",
        ["post_attention_layernorm.weight"] = "post_attention_norm.weight",
        ["self_attn.q_proj.weight"] = "attention.q.weight",
        ["self_attn.q_a_proj.weight"] = "attention.q_down.weight",
        ["self_attn.q_a_layernorm.weight"] = "attention.q_down_norm.weight",
        ["self_attn.q_b_proj.weight"] = "attention.q_up.weight",
        ["self_attn.kv_a_proj_with_mqa.weight"] = "attention.kv_down.weight",
        ["self_attn.kv_a_layernorm.weight"] = "attention.kv_down_norm.weight",
        ["self_attn.o_proj.weight"] = "attention.o.weight",
        ["mlp.gate_proj.weight"] = "mlp.gate.weight",
        ["mlp.up_proj.weight"] = "mlp.up.weight",
        ["mlp.down_proj.weight"] = "mlp.down.weight",
        ["mlp.gate.weight"] = "mlp.router.weight",
        // Experts stored stacked (Mistral 4): [E, 2I, H] gate rows first, and [E, H, I].
        ["mlp.experts.gate_up_proj"] = "mlp.experts.gate_up.weight",
        ["mlp.experts.down_proj"] = "mlp.experts.down.weight",
        ["mlp.shared_experts.gate_proj.weight"] = "mlp.shared.gate.weight",
        ["mlp.shared_experts.up_proj.weight"] = "mlp.shared.up.weight",
        ["mlp.shared_experts.down_proj.weight"] = "mlp.shared.down.weight",
    };

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var collector = new HfWeightCollector();
        var experts = new SortedDictionary<(string Prefix, string Kind), SortedDictionary<int, WeightInfo>>();
        var convolutions = new SortedDictionary<string, WeightInfo?[]>(StringComparer.Ordinal);
        var residualScores = new Dictionary<string, (WeightInfo? Norm, WeightInfo? Projection)>(StringComparer.Ordinal);
        var raonMhc = new Dictionary<string, Dictionary<string, WeightInfo>>(StringComparer.Ordinal);
        var engram = new Dictionary<int, Dictionary<string, WeightInfo>>();
        int layers = c.Int("num_hidden_layers");
        WeightInfo? lerope = null;
        foreach (var (fullName, tensor) in tensors.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            var w = tensor.ToWeightInfo();
            if (IsKimiK3(c) && KimiVisionHfMapping.IsVisionTensor(fullName))
            {
                // Kimi K3.1's MoonViT tower and patchmergerv2 projector (KimiVisionHfMapping); a tower of another kind is not imported.
                if (KimiVisionHfMapping.VisionConfig(c) is not { } vc)
                {
                    continue;
                }

                if (KimiVisionHfMapping.MapVisionTensor(fullName, tensor, KimiVisionHfMapping.Heads(vc)) is not { } mapped)
                {
                    collector.AddUnmapped(fullName);
                    continue;
                }

                foreach (var v in mapped)
                {
                    collector.Add(v);
                }

                continue;
            }

            if (IsHyV4Flash(c) && HyV4FlashVisionHfMapping.IsVisionTensor(fullName))
            {
                // Hy4-flash's tower and rmsnorm_mlp_adapter projector; a tower with another projector is not imported.
                if (HyV4FlashVisionHfMapping.VisionConfig(c) is null)
                {
                    continue;
                }

                if (HunyuanVlVisionHfMapping.MapVisionTensor(fullName, tensor) is { } mapped)
                {
                    collector.Add(mapped);
                }
                else
                {
                    collector.AddUnmapped(fullName);
                }

                continue;
            }

            if (IsMistralLarge4(c) && Mistral3VisionHfMapping.IsVisionTensor(fullName, nativeNames: true))
            {
                // Mistral Large 4's Pixtral tower and projector, in transformers' or the release's native names; without a pixtral
                // vision_config it is not imported.
                if (Mistral3VisionHfMapping.HasTower(c))
                {
                    if (Mistral3VisionHfMapping.MapVisionTensor(c, fullName, w) is { } mapped)
                    {
                        collector.Add(mapped);
                    }
                    else
                    {
                        collector.AddUnmapped(fullName);
                    }
                }

                continue;
            }

            // Kimi K3: the text model below language_model; Mistral Large 4: native names translated, drafter skipped.
            if ((IsKimiK3(c) ? KimiK3TextName(fullName) : IsMistralLarge4(c) ? MistralLarge4TextName(fullName) : fullName) is not { } name)
            {
                continue;
            }

            if (IsMistralLarge4(c) && name == MistralLarge4Alpha)
            {
                lerope = w;
                continue;
            }

            if (IsKimiK3(c) && TryCollectResidualScore(name, w, residualScores))
            {
                continue;
            }

            if (TryMapGlobal(c, name, w, collector) || (IsGigaChat4(c) && TryMapGigaChat4Global(name, w, collector)) || (IsRaon1(c) && TryMapRaon1Global(name, w, collector)) || ((IsHyV4(c) || IsHyV4Flash(c)) && TryMapHyV4Global(name, w, collector)))
            {
                continue;
            }

            if (IsHyV4Flash(c) && IsHyV4FlashSkipped(name))
            {
                continue;   // the draft layers and the MTP block are not imported
            }

            if (IsGlm5Next(c) && name.StartsWith("model.visual.", StringComparison.Ordinal))
            {
                continue;   // the vision tower is not imported
            }

            var m = LayerName().Match(name);
            if (!m.Success)
            {
                collector.AddUnmapped(name);
                continue;
            }

            int layer = int.Parse(m.Groups[1].Value);
            if (IsGigaChat4(c) && layer >= layers && !GigaChat4ImportsNextn(c))
            {
                continue;   // a Gated DeltaNet multi-token-prediction layer is not imported
            }

            string suffix = IsRaon1(c) ? NormalizeRaon1Suffix(m.Groups[2].Value)
                : IsDeltaHybrid(c) ? NormalizeDeltaHybridSuffix(c, m.Groups[2].Value) : m.Groups[2].Value;
            // Multi-token-prediction (NextN) layers follow the trunk: an ordinary layer plus the NextN tensors, below mtp.layers.{j}.
            string prefix = layer < layers ? $"layers.{layer}." : $"mtp.layers.{layer - layers}.";
            if (layer >= layers && HfNextnTensors.Suffixes.TryGetValue(suffix, out var nextn))
            {
                if (nextn is not null)
                {
                    collector.Add(WeightTransforms.Plain(w, prefix + nextn));
                }
            }
            else if (IsRaon1(c) && TryMapRaon1Layer(c, prefix, suffix, w, collector, raonMhc))
            {
                continue;
            }
            else if (layer < layers && IsDeltaHybrid(c) && IsDeltaLayer(c, layer) && TryMapDeltaLayer(c, prefix, suffix, w, collector, convolutions))
            {
                continue;
            }
            else if (IsGigaChat4(c) && TryMapGigaChat4Layer(c, layer, prefix, suffix, w, collector))
            {
                continue;
            }
            else if (IsHyV4Flash(c) && layer < layers && TryMapHyV4FlashLayer(c, layer, prefix, suffix, w, collector, engram))
            {
                continue;
            }
            else if (IsMistralLarge4(c) && layer < layers && TryMapMistralLarge4Layer(c, layer, prefix, suffix, w, collector))
            {
                continue;
            }
            else if ((HasIndexer(c) || IsHyV4(c)) && TryMapIndexer(prefix, suffix, w, collector))
            {
                continue;
            }
            else if ((IsGlm5Next(c) && TryMapGlm5NextLayer(prefix, suffix, w, collector)) || (IsXing40(c) && TryMapXing40Layer(prefix, suffix, w, collector)))
            {
                continue;
            }
            else if (IsKimiK3(c) && TryMapLatentMoe(prefix, suffix, w, collector))
            {
                continue;
            }
            else if (!TryMapLayer(c, prefix, suffix, w, collector, experts) && !((IsHyV4(c) || IsHyV4Flash(c)) && TryMapHyV4Layer(prefix, suffix, w, collector)))
            {
                collector.AddUnmapped(name);
            }
        }

        foreach (var ((prefix, kind), byIndex) in experts)
        {
            if (byIndex.Keys.Max() != byIndex.Count - 1)
            {
                throw new InvalidDataException($"{prefix}: expert indices of {kind} are not contiguous.");
            }

            collector.Add(WeightInfo.Stack($"{prefix}mlp.experts.{kind}.weight", [.. byIndex.Values]));
        }

        AddHyV4FlashEngram(c, engram, collector);
        AddJoinedConvolutions(convolutions, collector);
        AddResidualScores(residualScores, collector);
        AddRaonMhcModules(raonMhc, collector);
        if (IsMistralLarge4(c))
        {
            AddMistralLarge4RopeFactors(c, lerope, collector);
            AddMistralLarge4RowSeparator(c, collector);
        }
        else
        {
            AddRopeFactors(c, collector);
        }

        collector.ThrowIfUnmapped(c.ModelType);
        return collector.Weights;
    }

    private static bool TryMapGlobal(HfConfig c, string name, WeightInfo w, HfWeightCollector collector)
    {
        switch (name)
        {
            case "model.embed_tokens.weight" or "model.word_embeddings.weight" or "model.language_model.embed_tokens.weight":
                collector.Add(WeightTransforms.Plain(w, "token_embedding.weight"));
                return true;
            case "model.norm.weight" or "model.language_model.norm.weight":
                collector.Add(WeightTransforms.Plain(w, "output_norm.weight"));
                return true;
            case "lm_head.weight":
                if (!(c.GetBool("tie_word_embeddings") ?? false))
                {
                    collector.Add(WeightTransforms.Plain(w, "lm_head.weight"));
                }

                return true;
            default:
                return false;
        }
    }

    private static bool TryMapLayer(
        HfConfig c, string prefix, string suffix, WeightInfo w, HfWeightCollector collector,
        SortedDictionary<(string Prefix, string Kind), SortedDictionary<int, WeightInfo>> experts)
    {
        if (ExpertName().Match(suffix) is { Success: true } expert)
        {
            var key = (prefix, expert.Groups[2].Value);
            if (!experts.TryGetValue(key, out var byIndex))
            {
                experts[key] = byIndex = [];
            }

            byIndex[int.Parse(expert.Groups[1].Value)] = w;
            return true;
        }

        if (s_layer.TryGetValue(suffix, out var renamed))
        {
            collector.Add(WeightTransforms.Plain(w, prefix + renamed));
            return true;
        }

        switch (suffix)
        {
            case "self_attn.g_proj.weight":
                collector.Add(WeightTransforms.Plain(w, prefix + "attention.gate.weight"));
                return true;
            case "mlp.gate.e_score_correction_bias":
                collector.Add(WeightValues.ToF32(w, prefix + "mlp.router_bias"));
                return true;
            case "self_attn.kv_b_proj.weight":
                var (keyUp, valueUp) = LatentAttentionWeights.SplitKeyValueUp(
                    w, c.Int("num_attention_heads"), NopeDims(c), c.Int("v_head_dim"),
                    prefix + "attention.k_up.weight", prefix + "attention.v_up.weight", static t => WeightValues.ReadFloats(t));
                collector.Add(keyUp);
                collector.Add(valueUp);
                return true;
            default:
                return false;
        }
    }

    /// <summary>Rope frequency factors, which HF derives from the config but the canonical form stores as weights.</summary>
    private static void AddRopeFactors(HfConfig c, HfWeightCollector collector)
    {
        if (Yarn(c) is { } yarn)
        {
            collector.Add(HfMappingHelpers.F32Weight("rope.freq_factors", yarn.Factors));
        }
        else if (LongRope(c) is { } longRope)
        {
            collector.Add(HfMappingHelpers.F32Weight("rope.freq_factors", longRope.Short));
            collector.Add(HfMappingHelpers.F32Weight("rope.freq_factors_long", longRope.Long));
        }
    }
}
