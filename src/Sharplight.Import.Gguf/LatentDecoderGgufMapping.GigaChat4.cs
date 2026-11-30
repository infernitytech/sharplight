namespace Sharplight.Import.Gguf;

/// <summary>
/// GigaChat4 (<c>gigachat4</c>, ai-sage's own converter; llama.cpp has no such architecture): Gated DeltaNet layers in llama.cpp's qwen3next
/// names (<c>attn_qkv</c> [q | k | v], <c>attn_gate</c> = z, <c>ssm_{alpha,beta,a,dt,conv1d,norm,out}</c>, value heads grouped by key head) at the
/// layers <c>attention.recurrent_layers</c> marks, DeepSeek latent attention with an output gate (<c>attn_gate</c>) and a DSA indexer elsewhere,
/// every norm with its low-rank gate (<c>{norm}_gate_up</c> / <c>{norm}_gate_down</c>, rank <c>norm_gate_rank</c>), sandwich norms
/// (<c>post_attention_norm</c> after the mixer, <c>post_ffw_norm</c> after the feed-forward block), clamped SwiGLU limits per layer
/// (<c>swiglu_clamp_exp</c> for the routed experts, <c>swiglu_clamp_shexp</c> for the shared and dense MLPs) and soft-capped logits. The NextN
/// block (after the trunk's) maps below <c>mtp.layers.0.</c> as the draft head, its <c>nextn.{enorm,hnorm,shared_head_norm}</c> gated too; its
/// indexer and its embedding / LM head copies (equal to the trunk's) are not imported (see the HF mapping). A recurrent NextN block is not
/// imported at all.
/// </summary>
/// <remarks>
/// The files store neither the gating factors nor the latent scaling of the remote code's config, and the converter folds none of them into
/// the weights (checked against ai-sage/GigaChat4-37B-A4B: the norm, gate and projection tensors equal the safetensors ones). They are
/// GigaChat4's fixed values: <c>layernorm_gating_weight</c> 2, <c>linear_gating_type</c> <c>gated_rmsnorm_sigmoid</c> with
/// <c>linear_sigmoid_gate_scale</c> 2, <c>use_mla_scaling_factor</c> (sqrt(hidden / rank) on the compressed query and latent).
/// </remarks>
internal sealed partial class LatentDecoderGgufMapping
{
    private const float GigaChat4NormGateScale = 2f;
    private const float GigaChat4DeltaOutputScale = 2f;

    private static bool IsGigaChat4(GgufMetadataView g) => g.GgufArchitecture == "gigachat4";

    /// <summary>Whether layer <paramref name="layer"/> of a GigaChat4 file (a trunk or the NextN block) is a Gated DeltaNet layer.</summary>
    private static bool IsGigaChat4DeltaLayer(GgufMetadataView g, int layer)
        => g.Raw("attention.recurrent_layers") is Array values && layer < values.Length && Convert.ToBoolean(values.GetValue(layer));

    private static void AddGigaChat4HyperParameters(Dictionary<string, object> md, string a, GgufMetadataView g)
    {
        int layers = TrunkLayers(g);
        int hidden = g.Int("embedding_length");
        md[a + "norm.gate_scale"] = GigaChat4NormGateScale;
        if (g.Int("attention.q_lora_rank", 0) is var queryRank and > 0)
        {
            md[a + "attention.q_latent_scale"] = MathF.Sqrt((float)hidden / queryRank);
        }

        md[a + "attention.latent_scale"] = MathF.Sqrt((float)hidden / g.Int("attention.kv_lora_rank"));

        int valueHeads = g.Int("ssm.time_step_rank");
        md[a + "linear_attention.key_head_count"] = g.Int("ssm.group_count");
        md[a + "linear_attention.key_head_dim"] = g.Int("ssm.state_size");
        md[a + "linear_attention.value_head_count"] = valueHeads;
        md[a + "linear_attention.value_head_dim"] = g.Int("ssm.inner_size") / valueHeads;
        md[a + "linear_attention.conv_kernel"] = g.Int("ssm.conv_kernel");
        md[a + "linear_attention.grouped_value_heads"] = true;
        md[a + "linear_attention.l2_eps"] = 1e-6f;
        md[a + "linear_attention.gate_activation"] = "sigmoid";
        md[a + "linear_attention.output_scale"] = GigaChat4DeltaOutputScale;

        // The clamp arrays cover every block, the NextN one included.
        if (g.Raw("swiglu_clamp_exp") is Array experts)
        {
            md[a + "moe.swiglu_clamp"] = TrunkValues(experts, layers);
            md[a + "moe.swiglu_clamp_input"] = true;
        }

        if (g.Raw("swiglu_clamp_shexp") is Array shared)
        {
            md[a + "mlp.swiglu_clamp"] = TrunkValues(shared, layers);
            md[a + "mlp.swiglu_clamp_input"] = true;
            if (layers < shared.Length)
            {
                md[a + "mtp.mlp.swiglu_clamp"] = Convert.ToSingle(shared.GetValue(layers), System.Globalization.CultureInfo.InvariantCulture);
            }
        }

        if (g.Float("final_logit_softcapping", 0f) is var cap and > 0f)
        {
            md[a + "final_logit_softcap"] = cap;
        }
    }

    private static float[] TrunkValues(Array values, int layers)
        => [.. Enumerable.Range(0, layers).Select(il => il < values.Length ? Convert.ToSingle(values.GetValue(il), System.Globalization.CultureInfo.InvariantCulture) : 0f)];

    /// <summary>GigaChat4's Gated DeltaNet tensors (GGUF suffix to canonical suffix), for the importance matrix's name inversion (<see cref="GgufLayerNames"/>).</summary>
    internal static IReadOnlyDictionary<string, string> GigaChat4DeltaTensors => s_gigaChat4Delta;

    /// <summary>Gated DeltaNet tensors, GGUF suffix to canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_gigaChat4Delta = new(StringComparer.Ordinal)
    {
        ["attn_qkv.weight"] = "linear_attention.qkv.weight",
        ["attn_gate.weight"] = "linear_attention.z.weight",
        ["ssm_beta.weight"] = "linear_attention.beta.weight",
        ["ssm_alpha.weight"] = "linear_attention.alpha.weight",
        ["ssm_conv1d.weight"] = "linear_attention.conv1d.weight",
        ["ssm_a"] = "linear_attention.a",
        ["ssm_dt.bias"] = "linear_attention.dt_bias",
        ["ssm_norm.weight"] = "linear_attention.norm.weight",
        ["ssm_out.weight"] = "linear_attention.out.weight",
    };

    /// <summary>The gated norms: GGUF base name (before <c>.weight</c> / <c>_gate_up.weight</c> / <c>_gate_down.weight</c>) to canonical base.</summary>
    private static readonly Dictionary<string, string> s_gigaChat4Norms = new(StringComparer.Ordinal)
    {
        ["attn_norm"] = "input_norm",
        ["post_attention_norm"] = "attention.out_norm",
        ["ffn_norm"] = "post_attention_norm",
        ["post_ffw_norm"] = "mlp.out_norm",
        ["attn_q_a_norm"] = "attention.q_down_norm",
        ["attn_kv_a_norm"] = "attention.kv_down_norm",
    };

    /// <summary>A gated norm tensor's canonical suffix (<paramref name="norms"/> maps the base names), or null.</summary>
    private static string? GigaChat4NormSuffix(string suffix, IReadOnlyDictionary<string, string> norms)
    {
        foreach (var (tail, canonicalTail) in new[] { ("_gate_up.weight", ".gate_up.weight"), ("_gate_down.weight", ".gate_down.weight"), (".weight", ".weight") })
        {
            if (suffix.EndsWith(tail, StringComparison.Ordinal) && norms.TryGetValue(suffix[..^tail.Length], out var canonicalBase))
            {
                return canonicalBase + canonicalTail;
            }
        }

        return null;
    }

    /// <summary>The canonical name of a GigaChat4 tensor that differs from DeepSeek's, or null (the shared table maps the rest).</summary>
    private static string? MapGigaChat4Name(string name, GgufMetadataView g)
    {
        if (GigaChat4NormSuffix(name, s_globalGigaChat4Norm) is { } global)
        {
            return global;
        }

        var m = GgufTensorNames.Block().Match(name);
        if (!m.Success)
        {
            return null;
        }

        int layer = int.Parse(m.Groups[1].Value);
        string suffix = m.Groups[2].Value;
        bool nextn = layer >= TrunkLayers(g);
        string? canonical = GigaChat4NormSuffix(suffix, s_gigaChat4Norms) ?? (nextn ? GigaChat4NormSuffix(suffix, s_gigaChat4NextnNorms) : null)
            ?? (IsGigaChat4DeltaLayer(g, layer) ? s_gigaChat4Delta.GetValueOrDefault(suffix) : suffix == "attn_gate.weight" ? "attention.gate.weight" : null);
        return canonical is null ? null : nextn ? $"mtp.layers.{layer - TrunkLayers(g)}.{canonical}" : $"layers.{layer}.{canonical}";
    }

    /// <summary>The gated norms of the NextN block's head (the shared NextN table maps their weights the same way).</summary>
    private static readonly Dictionary<string, string> s_gigaChat4NextnNorms = new(StringComparer.Ordinal)
    {
        ["nextn.enorm"] = "embedding_norm",
        ["nextn.hnorm"] = "hidden_norm",
        ["nextn.shared_head_norm"] = "output_norm",
    };

    private static readonly Dictionary<string, string> s_globalGigaChat4Norm = new(StringComparer.Ordinal) { ["output_norm"] = "output_norm" };

    /// <summary>
    /// Whether a GigaChat4 tensor of the NextN block is left out: the indexer (the draft attends densely), the embedding and LM head copies (the
    /// head uses the trunk's, which they equal) and every tensor of a recurrent NextN block (not a draft head the engine runs).
    /// </summary>
    private static bool IsIgnoredGigaChat4NextnTensor(string name, GgufMetadataView g)
    {
        var m = GgufTensorNames.Block().Match(name);
        if (!m.Success)
        {
            return false;
        }

        int layer = int.Parse(m.Groups[1].Value);
        if (layer < TrunkLayers(g))
        {
            return false;
        }

        string suffix = m.Groups[2].Value;
        return IsGigaChat4DeltaLayer(g, layer) || suffix.StartsWith("indexer.", StringComparison.Ordinal)
            || suffix is "nextn.embed_tokens.weight" or "nextn.shared_head_head.weight";
    }

    /// <inheritdoc/>
    public bool IgnoresTensor(string ggufName, GgufMetadataView gguf) => IsGigaChat4(gguf) && IsIgnoredGigaChat4NextnTensor(ggufName, gguf);
}
