using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Mistral Large 4's DSpark drafter in Mistral's native form (#814): <c>params.json</c> with an <c>mtp</c> block (<c>n_layers</c>, <c>depth</c>,
/// <c>ragged_attention</c>, <c>target_activation_layers</c>, <c>dspark: {head_type: rnn, draft_input: position_specific}</c>) and the
/// <c>mtp_dspark.*</c> tensors of the <c>consolidated*.safetensors</c> shards (mistralai/Mistral-Large-4-1T-A52B keeps them in its last shard alone)
/// → canonical <c>dflash</c>, the description <c>DflashGgufMapping</c> gives the GGUF that llama.cpp's <c>conversion/mistral4.py</c>
/// (<c>MistralLarge4DSparkModel</c>, <c>--dspark</c>) writes from the same folder: dense stages with multi-head latent attention (<c>mla.*</c>; the
/// combined <c>wkv_b</c> split per head into the key / value up-projections as <c>MistralLarge4Model.modify_tensors</c> does), interleaved rope with
/// YaRN (<c>yarn</c>: factor, <c>beta</c> / <c>alpha</c> as beta fast / slow, <c>apply_scale</c> false = no magnitude, as llama.cpp's
/// <c>yarn_log_multiplier</c> 1), the one sliding window of <c>ragged_attention</c> widened by one for the block's anchor, target layers
/// <c>target_activation_layers</c> + 1 (layer-input ids), block size <c>depth</c>, anchor sampling, mask token 0 (the block reads
/// <c>mask_embedding</c>), the logit soft-cap <c>softmax_tanh_gating</c> and the gated (rnn) Markov head. The drafter has no tokenizer, token
/// embedding or LM head: it uses its target's.
/// </summary>
/// <remarks>
/// <see cref="HuggingFaceImporter"/> reads a folder in this form when it has a <c>params.json</c> with <c>mtp.dspark</c> and consolidated shards but
/// no <c>config.json</c>, or when it is given the <c>params.json</c> file itself (a full Mistral release folder, whose <c>config.json</c> is the target's).
/// </remarks>
internal sealed class MistralDsparkHfMapping : IHfArchitectureMapping
{
    /// <summary>The model type <see cref="HfConfig.ModelType"/> reports for Mistral-format DSpark drafters.</summary>
    public const string ModelType = "mistral_dspark";

    /// <summary>The tensor name prefix of the drafter in the consolidated shards.</summary>
    public const string TensorPrefix = "mtp_dspark.";

    /// <inheritdoc/>
    public string Architecture => "dflash";

    /// <inheritdoc/>
    public bool IsDraftModel => true;

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = [ModelType];

    /// <summary>Whether <paramref name="c"/> is a <c>params.json</c> with a DSpark drafter (<c>mtp.dspark</c>).</summary>
    internal static bool IsDrafter(HfConfig c) => c.IsMistralFormat && Dspark(c) is not null;

    private static JsonElement? Mtp(HfConfig c) => c.Get("mtp") is { ValueKind: JsonValueKind.Object } mtp ? mtp : null;

    private static JsonElement? Dspark(HfConfig c)
        => Mtp(c) is { } mtp && mtp.TryGetProperty("dspark", out var d) && d.ValueKind == JsonValueKind.Object ? d : null;

    private static JsonElement? Yarn(HfConfig c) => c.Get("yarn") is { ValueKind: JsonValueKind.Object } y ? y : null;

    private static string? MtpString(HfConfig c, string key)
        => Mtp(c) is { } mtp && mtp.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    // "2048,2048,2048": one window per stage.
    private static int[] Windows(HfConfig c)
        => [.. (MtpString(c, "ragged_attention") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(int.Parse).Distinct()];

    private static int[] TargetActivationLayers(HfConfig c)
        => [.. (MtpString(c, "target_activation_layers") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse)];

    private static int MtpInt(HfConfig c, string key)
        => (int)(HfMappingHelpers.OptionalNumber(Mtp(c), key) ?? throw new InvalidDataException($"params.json: mtp.{key} is missing."));

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        // conversion/mistral4.py MistralLarge4DSparkModel.__init__ / MistralLarge4Model.__init__.
        if (Dspark(c) is not { } dspark)
        {
            yield return "params.json has no mtp.dspark drafter.";
            yield break;
        }

        string? Text(string key) => dspark.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
        if (Text("head_type") is { } head && head != "rnn")
        {
            yield return $"DSpark head type '{head}' is not supported (only 'rnn').";
        }

        if (Text("draft_input") is { } input && input != "position_specific")
        {
            yield return $"DSpark draft input '{input}' is not supported (only 'position_specific').";
        }

        if (Windows(c) is not [> 0])
        {
            yield return $"The DSpark stages must share one sliding window (mtp.ragged_attention '{MtpString(c, "ragged_attention")}').";
        }

        if (TargetActivationLayers(c).Length == 0)
        {
            yield return "params.json names no mtp.target_activation_layers.";
        }

        if (HfMappingHelpers.OptionalNumber(Mtp(c), "n_layers") is null || HfMappingHelpers.OptionalNumber(Mtp(c), "depth") is null)
        {
            yield return "params.json names no mtp.n_layers / mtp.depth.";
        }

        if (c.Has("q_lora_rank"))
        {
            yield return "DSpark stages with a low-rank query (q_lora_rank) are not supported.";
        }

        foreach (string key in (string[])["dim", "n_heads", "hidden_dim", "kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim"])
        {
            if (c.GetInt(key) is null)
            {
                yield return $"params.json: {key} is missing.";
            }
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        // conversion/mistral4.py MistralLarge4DSparkModel.set_gguf_parameters read back by DflashGgufMapping.MapHyperParameters.
        string a = Architecture + ".";
        int layers = MtpInt(c, "n_layers");
        int rope = c.Int("qk_rope_head_dim");
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "hidden_size"] = c.Int("dim"),
            [a + "layer_count"] = layers,
            [a + "head_count"] = c.Int("n_heads"),
            [a + "kv_head_count"] = 1,
            [a + "head_dim"] = c.Int("kv_lora_rank") + rope,
            [a + "ffn_hidden_size"] = c.Int("hidden_dim"),
            [a + "norm_eps"] = (float)(c.GetDouble("norm_eps") ?? 1e-5),
            [a + "rope.base"] = (float)(c.GetDouble("rope_theta") ?? 10000.0),
            [a + "rope.dims"] = rope,
            // The drafter reads layer outputs, the canonical ids name layer inputs.
            [a + "target_layers"] = TargetActivationLayers(c).Select(i => i + 1).ToArray(),
            [a + "block_size"] = MtpInt(c, "depth"),
            [a + "causal"] = false,
            [a + "mlp.activation"] = "silu",
            // The block reads mask_embedding; the mask token is not used (llama.cpp's converter writes 0).
            [a + "mask_token_id"] = 0,
            [a + "sample_from_anchor"] = true,
            [a + "mla.kv_rank"] = c.Int("kv_lora_rank"),
            [a + "mla.key_dim"] = c.Int("qk_nope_head_dim") + rope,
            [a + "mla.value_dim"] = c.Int("v_head_dim"),
            [a + "rope.style"] = "gptj",
            // llama.cpp load_hparams_mistral_large4: n_swa + 1, so the block's anchor sees window_size positions back.
            [a + "sliding_window"] = Windows(c)[0] + 1,
            [a + "sliding_layers"] = Enumerable.Repeat(1, layers).ToArray(),
            [a + "context_length"] = c.GetInt("max_position_embeddings") ?? 128_000,
        };
        if (c.GetDouble("softmax_tanh_gating") is { } softcap && softcap != 0)
        {
            md[a + "final_logit_softcap"] = (float)softcap;
        }

        if (YarnScaling(c) is { } yarn)
        {
            md[a + "rope.attention_scale"] = yarn.AttentionScale;
        }

        return md;
    }

    /// <summary>
    /// YaRN as llama.cpp reads the converted file (<c>MistralModel.set_mistral_config</c>, <c>DecoderGgufMapping.YarnOf</c>): factor, original
    /// context, <c>beta</c> / <c>alpha</c> as beta fast / slow; <c>apply_scale</c> false writes <c>yarn_log_multiplier</c> 1 (magnitude 1), true 0
    /// (the default magnitude 0.1 ln(factor) + 1).
    /// </summary>
    private static RopeScaling.Result? YarnScaling(HfConfig c)
    {
        if (Yarn(c) is not { } yarn)
        {
            return null;
        }

        float factor = (float)HfMappingHelpers.NumberOr(yarn, "factor", 1);
        bool applyScale = !yarn.TryGetProperty("apply_scale", out var s) || s.ValueKind != JsonValueKind.False;
        return RopeScaling.Yarn(
            c.Int("qk_rope_head_dim"),
            (float)(c.GetDouble("rope_theta") ?? 10000.0),
            factor,
            (int)(HfMappingHelpers.OptionalNumber(yarn, "original_max_position_embeddings")
                ?? throw new InvalidDataException("params.json: yarn.original_max_position_embeddings is missing.")),
            (float)HfMappingHelpers.NumberOr(yarn, "beta", 32),
            (float)HfMappingHelpers.NumberOr(yarn, "alpha", 1),
            applyScale ? null : 1f);
    }

    // conversion/mistral4.py MistralLarge4DSparkModel._DSPARK_ROOT, as DflashGgufMapping names the GGUF tensors.
    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["backbone.target_projection.weight"] = "fc.weight",
        ["backbone.target_norm.weight"] = "context_norm.weight",
        ["backbone.final_norm.weight"] = "output_norm.weight",
        ["backbone.mask_embedding"] = "mask_embedding.weight",
        ["autoregressive_head.embedding.weight"] = "markov.w1.weight",
        ["autoregressive_head.output.weight"] = "markov.w2.weight",
        ["autoregressive_head.joint_proj.weight"] = "markov.joint.weight",
        ["autoregressive_head.joint_proj.bias"] = "markov.joint.bias",
    };

    // Mistral's layer names (gguf-py's llama-pth / mistral-large entries).
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["attention_norm.weight"] = "input_norm.weight",
        ["attention.wq.weight"] = "attention.q.weight",
        ["attention.wkv_a_with_mqa.weight"] = "attention.kv_down.weight",
        ["attention.kv_a_norm.weight"] = "attention.kv_down_norm.weight",
        ["attention.wo.weight"] = "attention.o.weight",
        ["ffn_norm.weight"] = "post_attention_norm.weight",
        ["feed_forward.w1.weight"] = "mlp.gate.weight",
        ["feed_forward.w2.weight"] = "mlp.down.weight",
        ["feed_forward.w3.weight"] = "mlp.up.weight",
    };

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        const string Layers = "backbone.layers.";
        foreach (var (name, tensor) in tensors)
        {
            if (!name.StartsWith(TensorPrefix, StringComparison.Ordinal))
            {
                continue;   // the target's tensors in a shard shared with the drafter
            }

            string local = name[TensorPrefix.Length..];
            var info = tensor.ToWeightInfo();
            if (s_global.TryGetValue(local, out var global))
            {
                weights[global] = Store(info, global);
                continue;
            }

            int dot = local.StartsWith(Layers, StringComparison.Ordinal) ? local.IndexOf('.', Layers.Length) : -1;
            if (dot < 0)
            {
                throw new InvalidDataException($"mistral_dspark: unexpected tensor '{name}'.");
            }

            string prefix = "layers." + local[Layers.Length..dot] + ".";
            string suffix = local[(dot + 1)..];
            if (s_layer.TryGetValue(suffix, out var layer))
            {
                weights[prefix + layer] = Store(info, prefix + layer);
            }
            else if (suffix == "attention.wkv_b.weight")
            {
                var (keyUp, valueUp) = SplitKeyValueUp(info, c.Int("n_heads"), c.Int("qk_nope_head_dim"), c.Int("v_head_dim"),
                    prefix + "attention.k_up.weight", prefix + "attention.v_up.weight");
                weights[keyUp.Name] = keyUp;
                weights[valueUp.Name] = valueUp;
            }
            else
            {
                throw new InvalidDataException($"mistral_dspark: unexpected tensor '{name}'.");
            }
        }

        if (YarnScaling(c) is { } yarn)
        {
            weights["rope.freq_factors"] = HfMappingHelpers.F32Weight("rope.freq_factors", yarn.Factors);
        }

        return weights;
    }

    // Norms and biases are element-wise operands: f32, as llama.cpp's converter writes them.
    private static WeightInfo Store(WeightInfo info, string name) => info.Shape.Rank <= 1 ? WeightValues.ToF32(info, name) : info.As(name);

    /// <summary>
    /// <c>wkv_b</c> [H·(nope + v), latent] → <c>attention.k_up.weight</c> [H, latent, nope] (transposed per head) and <c>attention.v_up.weight</c>
    /// [H, v, latent], both in the stored type for f32 / f16 / bf16 checkpoints (as llama.cpp's converter keeps them), else through
    /// <see cref="LatentAttentionWeights.SplitKeyValueUp(WeightInfo, int, int, int, string, string, Func{WeightInfo, float[]}, bool)"/>.
    /// </summary>
    private static (WeightInfo KeyUp, WeightInfo ValueUp) SplitKeyValueUp(WeightInfo kvUp, int heads, int nope, int value, string keyName, string valueName)
    {
        var split = LatentAttentionWeights.SplitKeyValueUp(kvUp, heads, nope, value, keyName, valueName, static t => WeightValues.ReadFloats(t));
        if (kvUp.Type != DataType.F32 && kvUp.Type != DataType.F16 && kvUp.Type != DataType.BF16)
        {
            return split;
        }

        int latent = checked((int)kvUp.Shape[1].Fixed);
        int size = kvUp.Type == DataType.F32 ? 4 : 2;
        int headRows = nope + value;
        var keyUp = WeightInfo.Derived(keyName, kvUp.Type, new Shape(heads, latent, nope), () =>
        {
            using var pooled = kvUp.ReadPooled();
            ReadOnlySpan<byte> src = pooled.Span;
            var dst = new byte[(long)heads * latent * nope * size];
            for (int h = 0; h < heads; h++)
            {
                for (int n = 0; n < nope; n++)
                {
                    long row = ((long)h * headRows + n) * latent;
                    for (int l = 0; l < latent; l++)
                    {
                        src.Slice((int)((row + l) * size), size).CopyTo(dst.AsSpan((int)((((long)h * latent + l) * nope + n) * size), size));
                    }
                }
            }

            return dst;
        });
        return (keyUp, split.ValueUp);
    }
}
