using System.Text.Json;
using System.Text.Json.Nodes;

namespace Sharplight.Import.HuggingFace;

internal sealed partial class HfConfig
{
    /// <summary>
    /// Whether Mistral's native <c>params.json</c> describes a Mistral Large 4 target: latent attention (<c>kv_lora_rank</c>) with the DSA indexer
    /// (<c>dsa</c>) and experts (<c>moe</c>).
    /// </summary>
    public bool IsMistralLarge4Params
        => IsMistralFormat && Root.ValueKind == JsonValueKind.Object && Root.TryGetProperty("kv_lora_rank", out var rank) && rank.ValueKind == JsonValueKind.Number
           && Root.TryGetProperty("dsa", out var dsa) && dsa.ValueKind == JsonValueKind.Object
           && Root.TryGetProperty("moe", out var moe) && moe.ValueKind == JsonValueKind.Object;

    /// <summary>
    /// Mistral Large 4's native <c>params.json</c> (<see cref="IsMistralLarge4Params"/>) as the transformers config (<c>mistral_large4</c> with a
    /// <c>mistral_large4_text</c> text config) its release's config.json holds, so <c>LatentDecoderHfMapping</c> reads a folder without config.json
    /// like one with it. The key mapping is llama.cpp's (<c>MistralMoeModel.__init__</c> + <c>conversion/mistral4.py</c> <c>MistralLarge4Model</c>):
    /// <c>dim</c>, <c>n_layers</c>, <c>n_heads</c>, <c>hidden_dim</c>, <c>norm_eps</c>, the <c>nope</c> pattern (→ <c>no_rope_layers</c>),
    /// <c>kv_sharing.source_layers_str</c> (→ <c>kv_source_layers</c>), <c>dsa.*</c> (indexer), <c>softmax_tanh_gating</c> (final soft cap),
    /// <c>yarn.*</c> (rope parameters), <c>llama_4_scaling.beta</c>, <c>moe.*</c> and <c>quantization</c> (block FP8). <c>vision_encoder</c> becomes
    /// the pixtral <c>vision_config</c> (#927; the keys llama.cpp's <c>PixtralModel</c> reads, as transformers' <c>MistralLarge4Config</c> names them) when its
    /// projector is the one transformers builds (<c>add_pre_mm_projector_layer_norm</c>, <c>mm_projector_id</c> <c>patch_merge</c>); otherwise the
    /// tower is left out and the model imports as text.
    /// </summary>
    /// <exception cref="NotSupportedException">The parameters use a form llama.cpp's converter rejects (query compression, YaRN with magnitude scaling, an indexer that does not follow the NoPE pattern).</exception>
    public HfConfig ToMistralLarge4Transformers()
    {
        var p = JsonNode.Parse(Root.GetRawText())!.AsObject();
        int layers = Required(p, "n_layers").GetValue<int>();
        var dsa = p["dsa"]!.AsObject();
        var moe = p["moe"]!.AsObject();
        if (p["q_lora_rank"] is JsonValue q && q.GetValueKind() != JsonValueKind.Null)
        {
            throw new NotSupportedException($"{Directory}: params.json with q_lora_rank (query compression) is not Mistral Large 4.");
        }

        if (dsa["match_nope"] is JsonValue matchNope && !matchNope.GetValue<bool>())
        {
            throw new NotSupportedException($"{Directory}: params.json's indexer must follow the NoPE pattern of the attention (dsa.match_nope).");
        }

        int ropeDims = Required(p, "qk_rope_head_dim").GetValue<int>();
        int nopeDims = Required(p, "qk_nope_head_dim").GetValue<int>();
        if (dsa["rope_head_dim"] is JsonValue indexerRope && indexerRope.GetValue<int>() is var ird && ird != -1 && ird != ropeDims)
        {
            throw new NotSupportedException($"{Directory}: params.json's indexer rotates {ird} dimensions, the attention {ropeDims}.");
        }

        string[] Expand(string? pattern, string fallback)
        {
            var values = (string.IsNullOrEmpty(pattern) ? fallback : pattern).Split(',').Select(v => v.Trim()).ToArray();
            return [.. Enumerable.Range(0, layers).Select(i => values[i % values.Length])];
        }

        int[] sources = p["kv_sharing"] is JsonObject sharing && sharing["source_layers_str"] is JsonValue str
            ? [.. str.GetValue<string>().Split(',').Select(v => int.Parse(v.Trim(), System.Globalization.CultureInfo.InvariantCulture))]
            : [.. Enumerable.Range(0, layers)];
        int firstDense = moe["first_k_dense_replace"]?.GetValue<int>() ?? 0;
        int every = moe["route_every_n"]?.GetValue<int>() ?? 1;

        var text = new JsonObject
        {
            ["model_type"] = "mistral_large4_text",
            ["hidden_size"] = Copy(Required(p, "dim")),
            ["num_hidden_layers"] = layers,
            ["num_attention_heads"] = Copy(Required(p, "n_heads")),
            ["num_key_value_heads"] = Copy(p["n_kv_heads"] ?? p["n_heads"]),
            ["intermediate_size"] = Copy(Required(p, "hidden_dim")),
            ["rms_norm_eps"] = Copy(Required(p, "norm_eps")),
            ["vocab_size"] = Copy(Required(p, "vocab_size")),
            ["hidden_act"] = Copy(p["activation"]) ?? "silu",
            ["tie_word_embeddings"] = Copy(p["tied_embeddings"]) ?? false,
            ["max_position_embeddings"] = Copy(p["max_position_embeddings"]) ?? 128_000,
            ["head_dim"] = ropeDims,
            ["qk_head_dim"] = nopeDims + ropeDims,
            ["qk_nope_head_dim"] = nopeDims,
            ["qk_rope_head_dim"] = ropeDims,
            ["kv_lora_rank"] = Copy(Required(p, "kv_lora_rank")),
            ["q_lora_rank"] = null,
            ["v_head_dim"] = Copy(Required(p, "v_head_dim")),
            ["no_rope_layers"] = new JsonArray([.. Expand(p["nope"]?.GetValue<string>(), "rope").Select(v => (JsonNode)(v == "rope" ? 1 : 0))]),
            ["kv_source_layers"] = new JsonArray([.. sources.Select(v => (JsonNode)v)]),
            ["index_topk"] = Copy(Required(dsa, "topk")),
            ["index_n_heads"] = Copy(Required(dsa, "n_heads")),
            ["index_head_dim"] = Copy(Required(dsa, "head_dim")),
            ["indexer_types"] = new JsonArray([.. Expand(dsa["sharing"]?.GetValue<string>(), "full").Select(v => (JsonNode)v)]),
            ["layer_types"] = new JsonArray([.. Enumerable.Range(0, layers).Select(_ => (JsonNode)"indexed_attention")]),
            ["first_k_dense_replace"] = firstDense,
            ["moe_layer_freq"] = every,
            ["mlp_layer_types"] = new JsonArray([.. Enumerable.Range(0, layers).Select(i => (JsonNode)(i >= firstDense && i % every == 0 ? "sparse" : "dense"))]),
            ["n_routed_experts"] = Copy(Required(moe, "num_experts")),
            ["num_experts_per_tok"] = Copy(Required(moe, "num_experts_per_tok")),
            ["moe_intermediate_size"] = Copy(Required(moe, "expert_hidden_dim")),
            ["n_shared_experts"] = Copy(moe["num_shared_experts"]) ?? 0,
            ["routed_scaling_factor"] = Copy(moe["routed_scale"]) ?? 1.0,
            ["n_group"] = Copy(moe["num_expert_groups"]) ?? 1,
            ["topk_group"] = Copy(moe["num_expert_groups_per_tok"]) ?? 1,
        };
        if (p["softmax_tanh_gating"] is JsonValue softCap && softCap.GetValueKind() == JsonValueKind.Number)
        {
            text["final_logit_softcapping"] = Copy(softCap);
        }

        var rope = new JsonObject { ["rope_theta"] = Copy(p["rope_theta"]) ?? 10000.0 };
        if (p["yarn"] is JsonObject yarn)
        {
            if (yarn["apply_scale"] is JsonValue applyScale && applyScale.GetValue<bool>())
            {
                throw new NotSupportedException($"{Directory}: params.json's YaRN scales magnitudes (yarn.apply_scale); only YaRN without magnitude scaling is supported.");
            }

            rope["rope_type"] = "yarn";
            rope["factor"] = Copy(Required(yarn, "factor"));
            rope["beta_fast"] = Copy(Required(yarn, "beta"));
            rope["beta_slow"] = Copy(Required(yarn, "alpha"));
            rope["original_max_position_embeddings"] = Copy(Required(yarn, "original_max_position_embeddings"));
            rope["attention_factor"] = 1.0;
        }
        else
        {
            rope["rope_type"] = "default";
        }

        if (p["llama_4_scaling"] is JsonObject llama4 && llama4["beta"] is JsonValue beta)
        {
            rope["llama_4_scaling_beta"] = Copy(beta);
            rope["original_max_position_embeddings"] ??= Copy(llama4["original_max_position_embeddings"]);
        }

        text["rope_parameters"] = rope;
        var config = new JsonObject
        {
            ["model_type"] = "mistral_large4",
            ["tie_word_embeddings"] = Copy(text["tie_word_embeddings"]),
            ["text_config"] = text,
        };
        if (p["vision_encoder"] is JsonObject ve && MistralLarge4Vision(ve) is { } vision)
        {
            config["vision_config"] = vision;
            config["spatial_merge_size"] = Copy(ve["spatial_merge_size"]) ?? 1;
            config["image_token_index"] = Copy(ve["image_token_id"]) ?? 10;
            config["multimodal_projector_bias"] = Copy(ve["adapter_bias"]) ?? false;
            config["projector_hidden_act"] = "gelu";
            config["vision_feature_layer"] = -1;
        }

        if (p["quantization"] is JsonObject quantization)
        {
            if (quantization["qformat_weight"]?.GetValue<string>() != "fp8_e4m3" || quantization["qscheme_weight"]?.GetValue<string>() != "BLOCK")
            {
                throw new NotSupportedException($"{Directory}: params.json quantization {quantization.ToJsonString()} is not block FP8 (fp8_e4m3, BLOCK).");
            }

            config["quantization_config"] = new JsonObject
            {
                ["quant_method"] = "fp8",
                ["activation_scheme"] = "dynamic",
                ["weight_block_size"] = new JsonArray(Copy(quantization["block_size_out"]) ?? 128, Copy(quantization["block_size_in"]) ?? 128),
            };
        }

        return Parse(config.ToJsonString(), Directory);
    }

    /// <summary>params.json's <c>vision_encoder</c> as transformers' pixtral <c>vision_config</c>, or null for a projector transformers does not build.</summary>
    private JsonObject? MistralLarge4Vision(JsonObject ve)
    {
        if (ve["add_pre_mm_projector_layer_norm"] is not JsonValue norm || !norm.GetValue<bool>()
            || ve["mm_projector_id"]?.GetValue<string>() is not ("patch_merge" or null) || ve["spatial_merge_size"] is null)
        {
            return null;
        }

        int hidden = Required(ve, "hidden_size").GetValue<int>();
        int heads = Required(ve, "num_attention_heads").GetValue<int>();
        return new JsonObject
        {
            ["model_type"] = "pixtral",
            ["hidden_size"] = hidden,
            ["intermediate_size"] = Copy(Required(ve, "intermediate_size")),
            ["num_hidden_layers"] = Copy(Required(ve, "num_hidden_layers")),
            ["num_attention_heads"] = heads,
            ["head_dim"] = hidden / heads,
            ["num_channels"] = Copy(ve["num_channels"]) ?? 3,
            ["patch_size"] = Copy(Required(ve, "patch_size")),
            ["image_size"] = Copy(ve["image_size"] ?? Required(ve, "max_image_size")),
            ["rope_theta"] = Copy(ve["rope_theta"]) ?? 10000.0,
            // Mistral's Pixtral towers run the SiLU-gated MLP (mistral_common / vLLM; llama.cpp's PixtralModel sets use_silu).
            ["hidden_act"] = "silu",
        };
    }

    private JsonNode Required(JsonObject o, string key)
        => o[key] is { } v && v.GetValueKind() != JsonValueKind.Null ? v : throw new InvalidDataException($"{Directory}: params.json has no '{key}'.");

    private static JsonNode? Copy(JsonNode? node) => node?.DeepClone() is { } c && c.GetValueKind() != JsonValueKind.Null ? c : null;
}
