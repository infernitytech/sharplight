using System.Text.Json;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Mistral Large 4 (<c>mistral_large4</c>, <c>MistralLarge4ForConditionalGeneration</c>; text config <c>mistral_large4_text</c>) onto the canonical
/// description of llama.cpp's <c>mistral-large4</c> GGUFs (<c>LatentDecoderGgufMapping.MistralLarge4</c>, llama.cpp <c>conversion/mistral4.py</c>
/// <c>MistralLarge4Model</c>): latent attention without query compression, NoPE layers (<c>no_rope_layers</c> → <c>rope.layers</c>; their
/// <c>kv_b_proj</c> splits into nope + rope key rows per head), layers attending an earlier layer's latent cache (<c>kv_source_layers</c>, no
/// <c>kv_a_proj_with_mqa</c> of their own), SSMax on the attention and indexer queries (<c>softmax_scaling.{scale,bias}</c>), the DSA indexer with a
/// LayerNorm'ed query input (<c>indexer.q_input_norm</c>) and shared indexer layers (<c>indexer_types</c> "shared": no indexer tensors), LeRoPE
/// (<c>rotary_emb.alpha</c>: θ scaled by exp(alpha), i.e. frequency divisors exp(−alpha), times YaRN's) under YaRN without magnitude
/// (<c>attention_factor</c>), softmax experts with normalized weights and a shared expert after dense first layers, and the final logit soft cap.
/// </summary>
/// <remarks>
/// The release (mistralai/Mistral-Large-4-1T-A52B) ships only Mistral's native shards (<c>consolidated-*.safetensors</c>, which its config.json
/// names in <c>transformers_weights</c>): their names (<c>layers.N.attention.wq</c>, <c>experts.E.w1</c>, <c>lerope.alpha</c>, ...) are read like
/// transformers' own (<c>model.language_model.layers.N.self_attn.q_proj</c>, ...), the inverse of transformers' <c>mistral_large4</c> conversion
/// mapping; block-FP8 weights carry their multiplier as <c>X.qscale_weight</c> (<see cref="HfFp8Weights"/>). The Pixtral tower and its projector
/// (#927: <c>vision_encoder.*</c>, <c>pre_mm_projector_norm</c>, <c>patch_merger</c>, <c>vision_language_adapter</c> / transformers'
/// <c>model.vision_tower.*</c>, <c>model.multi_modal_projector.*</c>) map through <see cref="Mistral3VisionHfMapping"/> (the projector is Mistral 3's:
/// RMS norm, 2×2 patch merger, linear → GELU → linear; native q / k rows are already interleaved, transformers' are permuted back) onto the
/// same canonical tower as llama.cpp's <c>--mistral-format --mmproj</c> (<c>PixtralModel</c>); the DSpark drafter (<c>mtp_dspark.*</c>,
/// <see cref="MistralDsparkHfMapping"/>) is not part of the target and is skipped. Fused experts (<c>mlp.experts.gate_up_proj</c>) are split into gate and up as the GGUF stores them.
/// </remarks>
internal sealed partial class LatentDecoderHfMapping
{
    private static bool IsMistralLarge4(HfConfig c) => c.ModelType is "mistral_large4" or "mistral_large4_text";

    // MistralLarge4TextConfig defaults for keys a saved config may leave out.
    private const double MistralLarge4SoftCap = 30.0;
    private const int MistralLarge4TopK = 2048;

    // transformers' MistralLarge4TextIndexer: nn.LayerNorm(eps=1e-6) on the query input, and the key norm of DeepseekV32Indexer.
    private const float MistralLarge4IndexerNormEps = 1e-6f;

    private static void AddMistralLarge4HyperParameters(Dictionary<string, object> md, string a, HfConfig c)
    {
        int layers = c.Int("num_hidden_layers");
        md[a + "rope.layers"] = IntArray(c, "no_rope_layers") is { } ropeLayers ? CheckLength(ropeLayers, layers, "no_rope_layers") : Enumerable.Repeat(1, layers).ToArray();
        md[a + "attention.kv_source_layers"] = IntArray(c, "kv_source_layers") is { } sources
            ? CheckLength(sources, layers, "kv_source_layers")
            : Enumerable.Range(0, layers).ToArray();
        md[a + "final_logit_softcap"] = (float)(c.GetDouble("final_logit_softcapping") ?? MistralLarge4SoftCap);
        md[a + "attention.indexer.token_budget"] = c.GetInt("index_topk") ?? MistralLarge4TopK;
        // transformers rotates the indexer's rope dimensions in interleaved pairs, like the attention.
        md[a + "attention.indexer.rope_style"] = "gptj";
        md[a + "attention.indexer.norm_eps"] = MistralLarge4IndexerNormEps;
        if (YarnJson(c) is { } yarn)
        {
            // The rotated parts keep YaRN's attention factor (1: no magnitude scaling), the softmax scale stays 1/sqrt(head size).
            md[a + "rope.attention_scale"] = (float)HfMappingHelpers.NumberOr(yarn, "attention_factor", 1.0);
        }
    }

    /// <summary>
    /// The Pixtral tower's keys when config.json has a pixtral <c>vision_config</c>. Without a processor config the longest edge is the tower's
    /// <c>image_size</c> (mistral_common's <c>max_image_size</c>, which vLLM and llama.cpp's mmproj take), not transformers' 1024.
    /// </summary>
    private static void AddMistralLarge4Vision(HfConfig c, Dictionary<string, object> md, string architecture, int hidden)
    {
        if (!Mistral3VisionHfMapping.HasTower(c))
        {
            return;
        }

        var vc = QwenVisionHfMapping.VisionConfig(c)!.Value;
        int longestEdge = vc.TryGetProperty("image_size", out var size) && size.ValueKind == JsonValueKind.Number ? size.GetInt32() : 1024;
        Mistral3VisionHfMapping.AddVisionHyperParameters(c, md, architecture, hidden, longestEdge);
    }

    /// <summary>
    /// The <c>[IMG_BREAK]</c> row of the tower (<see cref="Mistral3VisionHfMapping.RowSeparator"/>): the token id from config.json
    /// (<c>image_break_token_index</c>), params.json's <c>vision_encoder.image_break_token_id</c> beside it, else the tokenizer.
    /// </summary>
    private static void AddMistralLarge4RowSeparator(HfConfig c, HfWeightCollector collector)
    {
        if (!Mistral3VisionHfMapping.HasTower(c) || !collector.Weights.TryGetValue("token_embedding.weight", out var embedding))
        {
            return;
        }

        long? id = c.GetInt("image_break_token_index");
        string paramsPath = Path.Combine(c.Directory, HfConfig.MistralParamsFile);
        if (id is null && File.Exists(paramsPath))
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(paramsPath));
            if (doc.RootElement.TryGetProperty("vision_encoder", out var ve) && ve.ValueKind == JsonValueKind.Object
                && ve.TryGetProperty("image_break_token_id", out var b) && b.ValueKind == JsonValueKind.Number && b.GetInt64() >= 0)
            {
                id = b.GetInt64();
            }
        }

        collector.Add(Mistral3VisionHfMapping.RowSeparator(c, embedding, id));
    }

    private static int[] CheckLength(int[] values, int layers, string key)
        => values.Length == layers ? values : throw new InvalidDataException($"mistral_large4: {key} has {values.Length} entries for {layers} layers.");

    private static int[]? IntArray(HfConfig c, string key)
        => c.Get(key) is { ValueKind: JsonValueKind.Array } e ? [.. e.EnumerateArray().Select(v => v.GetInt32())] : null;

    // Native (consolidated) per-layer names → transformers' suffixes, the inverse of transformers' mistral_large4_text conversion mapping (most
    // specific first).
    private static readonly (string Native, string Transformers)[] s_mistralLarge4Layer =
    [
        ("attention.indexer.ssmax_scaling.s", "self_attn.indexer.softmax_scaling.scale"),
        ("attention.indexer.ssmax_scaling.b", "self_attn.indexer.softmax_scaling.bias"),
        ("attention.indexer.", "self_attn.indexer."),
        ("attention.ssmax_scaling.s", "self_attn.softmax_scaling.scale"),
        ("attention.ssmax_scaling.b", "self_attn.softmax_scaling.bias"),
        ("attention.wq.", "self_attn.q_proj."),
        ("attention.wkv_a_with_mqa.", "self_attn.kv_a_proj_with_mqa."),
        ("attention.kv_a_norm.", "self_attn.kv_a_layernorm."),
        ("attention.wkv_b.", "self_attn.kv_b_proj."),
        ("attention.wo.", "self_attn.o_proj."),
        ("attention_norm.", "input_layernorm."),
        ("ffn_norm.", "post_attention_layernorm."),
        ("feed_forward.w1.", "mlp.gate_proj."),
        ("feed_forward.w2.", "mlp.down_proj."),
        ("feed_forward.w3.", "mlp.up_proj."),
        ("shared_experts.w1.", "mlp.shared_experts.gate_proj."),
        ("shared_experts.w2.", "mlp.shared_experts.down_proj."),
        ("shared_experts.w3.", "mlp.shared_experts.up_proj."),
        ("gate.", "mlp.gate."),
    ];

    // Tensors of the checkpoint that are not the text model: the Pixtral tower and projector (both namings) and the DSpark drafter.
    private static readonly string[] s_mistralLarge4Skipped =
    [
        "model.vision_tower.", "model.multi_modal_projector.", "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.",
        "mtp_dspark.",
    ];

    private const string MistralLarge4Alpha = "model.language_model.rotary_emb.alpha";

    /// <summary>
    /// The transformers name of a Mistral Large 4 tensor (native consolidated names translated), or null for tensors outside the text model.
    /// </summary>
    private static string? MistralLarge4TextName(string name)
    {
        if (s_mistralLarge4Skipped.Any(p => name.StartsWith(p, StringComparison.Ordinal)))
        {
            return null;
        }

        switch (name)
        {
            case "tok_embeddings.weight":
                return "model.embed_tokens.weight";
            case "norm.weight":
                return "model.norm.weight";
            case "output.weight":
                return "lm_head.weight";
            case "lerope.alpha":
                return MistralLarge4Alpha;
        }

        const string Layers = "layers.";
        if (!name.StartsWith(Layers, StringComparison.Ordinal))
        {
            return name;
        }

        int dot = name.IndexOf('.', Layers.Length);
        if (dot < 0)
        {
            return name;
        }

        string layer = name[Layers.Length..dot];
        string suffix = name[(dot + 1)..];
        if (suffix.StartsWith("experts.", StringComparison.Ordinal))
        {
            // experts.E.w1 / w2 / w3 → mlp.experts.E.gate_proj / down_proj / up_proj (stacked by the expert collector).
            var parts = suffix.Split('.');
            if (parts.Length == 4 && parts[2] is "w1" or "w2" or "w3")
            {
                string kind = parts[2] switch { "w1" => "gate_proj", "w2" => "down_proj", _ => "up_proj" };
                return $"model.layers.{layer}.mlp.experts.{parts[1]}.{kind}.{parts[3]}";
            }

            return name;
        }

        foreach (var (native, transformers) in s_mistralLarge4Layer)
        {
            if (suffix.StartsWith(native, StringComparison.Ordinal))
            {
                return $"model.layers.{layer}.{transformers}{suffix[native.Length..]}";
            }
        }

        return name;
    }

    /// <summary>The per-layer tensors only Mistral Large 4 has (or splits differently); false for the others.</summary>
    private static bool TryMapMistralLarge4Layer(HfConfig c, int layer, string prefix, string suffix, WeightInfo w, HfWeightCollector collector)
    {
        switch (suffix)
        {
            case "self_attn.softmax_scaling.scale":
                collector.Add(WeightValues.ToF32(w, prefix + "attention.ssmax.weight"));
                return true;
            case "self_attn.softmax_scaling.bias":
                collector.Add(WeightValues.ToF32(w, prefix + "attention.ssmax.bias"));
                return true;
            case "self_attn.kv_b_proj.weight":
                // NoPE layers: the whole query/key head (nope + rope) is non-rotary, so their key rows per head are nope + rope. The key part keeps
                // its type, as llama.cpp's conversion writes attn_k_b.
                bool rope = IntArray(c, "no_rope_layers") is not { } flags || layer >= flags.Length || flags[layer] != 0;
                var (keyUp, valueUp) = LatentAttentionWeights.SplitKeyValueUp(
                    w, c.Int("num_attention_heads"), NopeDims(c) + (rope ? 0 : RopeDims(c)), c.Int("v_head_dim"),
                    prefix + "attention.k_up.weight", prefix + "attention.v_up.weight", static t => WeightValues.ReadFloats(t), keepKeyType: true);
                collector.Add(keyUp);
                collector.Add(valueUp);
                return true;
            case "mlp.experts.gate_up_proj":
                // [E, 2I, H], gate rows first: stored as separate gate and up experts, as llama.cpp's conversion writes them.
                var fused = WeightTransforms.Elementwise(w);
                var (gate, up) = HfFusedProjections.SplitSecondAxis(
                    fused, prefix + "mlp.experts.gate.weight", prefix + "mlp.experts.up.weight", fused.Shape[1].Fixed / 2);
                collector.Add(gate);
                collector.Add(up);
                return true;
            default:
                return false;
        }
    }

    /// <summary>
    /// LeRoPE's learned frequencies under YaRN: transformers multiplies YaRN's inverse frequencies by exp(alpha), so the canonical divisors are
    /// exp(−alpha) (llama.cpp's <c>rope_freqs</c>, computed in f32) times YaRN's.
    /// </summary>
    private static void AddMistralLarge4RopeFactors(HfConfig c, WeightInfo? alpha, HfWeightCollector collector)
    {
        if (alpha is null)
        {
            AddRopeFactors(c, collector);
            return;
        }

        int pairs = RopeDims(c) / 2;
        if (alpha.Shape.Elements() != pairs)
        {
            throw new InvalidDataException($"mistral_large4: rotary_emb.alpha has {alpha.Shape.Elements()} values for {pairs} rotary pairs.");
        }

        var yarn = Yarn(c)?.Factors;
        collector.Add(WeightInfo.Derived("rope.freq_factors", DataType.F32, new Shape(pairs), () =>
        {
            var a = WeightValues.ReadFloats(alpha);
            var factors = new float[pairs];
            for (int i = 0; i < pairs; i++)
            {
                float learned = (float)Math.Exp(-(double)a[i]);
                factors[i] = yarn is null ? learned : learned * yarn[i];
            }

            return WeightValues.ToBytes(factors);
        }));
    }
}
