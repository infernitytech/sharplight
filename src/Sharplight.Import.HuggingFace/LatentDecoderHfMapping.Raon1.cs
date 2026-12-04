using System.Text.Json;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Raon-1 mini (HF <c>raon1_mini</c>, KRAFTON's remote code): Raon delta attention (RDA) layers, NoPE gated latent attention layers (the 64 "rope"
/// channels are never rotated: <c>rope.style none</c>), a dense SiTU-GLU first layer and sigmoid-routed SiTU MoE layers with a shared expert, all on
/// a 4-stream Raon_mHC residual (Helmert-chart stream mixing, streams averaged before the output norm). Layer kinds come from the 1-based
/// <c>rda_config.rda_layers</c>; the RDA write gate <c>rda_w_proj</c> becomes <c>linear_attention.write.weight</c>; the ten parameters of each mHC site
/// (<c>{self_attn,mlp}_raon_mhc.*</c>) are packed into <c>{attention,mlp}_hc.{fn.weight,base,scale}</c> as llama.cpp's converter packs them; the MoE
/// below <c>moe.</c> maps like DeepSeek's <c>mlp.</c>; the reasoning-effort steering vectors become <c>mlp.steering</c>, the efforts and their factors
/// (<c>reasoning_effort_steering</c>) <c>reasoning_effort.*</c>. MXFP8 routed experts are resolved before the mapping (<see cref="HfFp8Weights"/>).
/// <para>
/// Raon-1 nano (HF <c>raon1_nano</c>): the same RDA / MLA / Raon_mHC layers with a dense SiLU MLP in every layer, per-layer embeddings (PLE,
/// <c>per_layer_embedding_dim</c>: <c>model.per_layer_inputs.*</c> → <c>per_layer.*</c>, <c>per_layer_input_gate.*</c> → <c>layers.{i}.per_layer.*</c>,
/// the gate divided by the stream count since the canonical gate reads the stream sum), a tied head, and the MTP block of <c>mtp/model.safetensors</c>
/// (<c>model.layers.{num_hidden_layers}.</c>, an MLA layer with its own mHC sites) below <c>mtp.layers.0.</c>.
/// </para>
/// </summary>
internal sealed partial class LatentDecoderHfMapping
{
    private static bool IsRaon1(HfConfig c) => c.ModelType is "raon1_mini" or "raon1_nano";

    private static bool IsRaon1Nano(HfConfig c) => c.ModelType == "raon1_nano";

    /// <summary>The ten parameters of one Raon_mHC site, in llama.cpp's packing order (fn rows, base entries, scale entries).</summary>
    private static readonly string[] s_raonMhcParts =
        ["phi_pre", "phi_post", "res.phi_z", "b_pre", "b_post", "res.b_z", "alpha_pre", "alpha_post", "res.alpha_z", "res.eta"];

    private static void AddRaon1HyperParameters(Dictionary<string, object> md, string a, HfConfig c)
    {
        md[a + "attention.latent_norm_eps"] = (float)(c.GetDouble("mla_latent_norm_eps") ?? 1e-6);
        md[a + "rope.style"] = "none";
        if (IsRaon1Nano(c))
        {
            md[a + "mlp.activation"] = "silu";
            if (c.GetInt("per_layer_embedding_dim") is { } perLayer and > 0)
            {
                if ((c.GetInt("per_layer_embedding_layout_version") ?? 2) != 2)
                {
                    throw new InvalidDataException("raon1_nano: only per_layer_embedding_layout_version 2 is supported.");
                }

                md[a + "per_layer.size"] = perLayer;
            }
        }
        else
        {
            md[a + "mlp.activation"] = "situ";
            md[a + "mlp.situ_beta"] = (float)(c.GetDouble("activation_situ_beta") ?? 4.0);
            md[a + "mlp.situ_linear_beta"] = (float)(c.GetDouble("activation_situ_linear_beta") ?? 25.0);
        }


        // The decay gate: lower_bound·sigmoid(...) with the config's bound (−5 when absent); an explicit null selects −softplus.
        if (LinearConfig(c) is { } rda)
        {
            if (!rda.TryGetProperty("gate_lower_bound", out var bound))
            {
                md[a + "linear_attention.decay_bound"] = -5f;
            }
            else if (bound.ValueKind == JsonValueKind.Number)
            {
                md[a + "linear_attention.decay_bound"] = (float)bound.GetDouble();
            }
        }

        md[a + "hyper_connections.streams"] = c.GetInt("raon_mhc_streams") ?? 4;
        md[a + "hyper_connections.norm_eps"] = (float)(c.GetDouble("raon_mhc_selector_eps") ?? 1e-5);
        md[a + "hyper_connections.magnitude"] = (float)(c.GetDouble("raon_mhc_post_factor") ?? 2.0);
        md[a + "hyper_connections.eps"] = 0f;
        md[a + "hyper_connections.pre_eps"] = 0f;
        md[a + "hyper_connections.chart_mixing"] = true;
        md[a + "hyper_connections.mixing_transposed"] = true;

        if (RaonEfforts(c) is { } efforts)
        {
            md[a + "reasoning_effort.names"] = efforts.Names;
            md[a + "reasoning_effort.scales"] = efforts.Scales;
            md[a + "reasoning_effort.default"] = efforts.Default;
            md[a + "mlp.steering_scale"] = efforts.Scales[Array.IndexOf(efforts.Names, efforts.Default)];
        }
    }

    /// <summary>
    /// The reasoning efforts of <c>reasoning_effort_steering</c> and their factors (<c>alpha</c>), with <c>none</c> (thinking off) at the
    /// config's <c>none</c> factor when that is above 0, else <see cref="RaonNoThinkingScale"/> (the remote code's <c>NO_THINKING_ALPHA</c>, as
    /// vLLM, llama.cpp and MLX steer a request with thinking off); null without steering or without a valid default.
    /// </summary>
    private static (string[] Names, float[] Scales, string Default)? RaonEfforts(HfConfig c)
    {
        if (c.Get("reasoning_effort_steering") is not { ValueKind: JsonValueKind.Object } steering
            || !steering.TryGetProperty("alpha", out var alpha) || alpha.ValueKind != JsonValueKind.Object)
        {
            return null;
        }

        var names = new List<string> { "none" };
        var scales = new List<float> { RaonNoThinkingScale };
        foreach (var e in alpha.EnumerateObject())
        {
            if (e.Value.ValueKind != JsonValueKind.Number)
            {
                continue;
            }

            float value = (float)e.Value.GetDouble();
            if (e.Name == "none")
            {
                scales[0] = value > 0f ? value : RaonNoThinkingScale;
                continue;
            }

            names.Add(e.Name);
            scales.Add(value);
        }

        string? effort = steering.TryGetProperty("default", out var d) && d.ValueKind == JsonValueKind.String ? d.GetString() : null;
        return effort is null or "none" || !names.Contains(effort) ? null : ([.. names], [.. scales], effort);
    }

    /// <summary>The steering factor with thinking off when the config gives none above 0 (the remote code's <c>NO_THINKING_ALPHA</c>).</summary>
    private const float RaonNoThinkingScale = 0.1f;

    /// <summary>Renames the MoE block (<c>moe.</c>) to the DeepSeek-style <c>mlp.</c> suffixes <see cref="TryMapLayer"/> knows.</summary>
    private static string NormalizeRaon1Suffix(string suffix)
        => suffix.StartsWith("moe.", StringComparison.Ordinal) ? "mlp." + suffix["moe.".Length..] : suffix;

    /// <summary>The model-level per-layer-embedding tensors of Raon-1 nano, HF name to canonical name.</summary>
    private static readonly Dictionary<string, string> s_raonPerLayer = new(StringComparer.Ordinal)
    {
        ["model.per_layer_inputs.table"] = "per_layer.embedding.weight",
        ["model.per_layer_inputs.embedding_projection"] = "per_layer.model_projection.weight",
        ["model.per_layer_inputs.projection_norm.weight"] = "per_layer.projection_norm.weight",
    };

    /// <summary>Maps a model-level PLE tensor of Raon-1 nano; false for other tensors.</summary>
    private static bool TryMapRaon1Global(string name, WeightInfo w, HfWeightCollector collector)
    {
        if (!s_raonPerLayer.TryGetValue(name, out var canonical))
        {
            return false;
        }

        collector.Add(WeightTransforms.Plain(w, canonical));
        return true;
    }

    /// <summary>
    /// Collects a Raon_mHC parameter (<c>self_attn_raon_mhc.*</c> → <c>attention_hc</c>, <c>mlp_raon_mhc.*</c> → <c>mlp_hc</c>) or maps the steering
    /// vector; false for other tensors.
    /// </summary>
    private static bool TryMapRaon1Layer(HfConfig c, string prefix, string suffix, WeightInfo w, HfWeightCollector collector,
        Dictionary<string, Dictionary<string, WeightInfo>> mhc)
    {
        switch (suffix)
        {
            case "per_layer_input_gate.gate":
                // The reference gates the stream mean, the canonical gate the stream sum: 1/N folded in (exact, N is a power of two in practice).
                float streams = c.GetInt("raon_mhc_streams") ?? 4;
                collector.Add(WeightValues.ToF32(w, prefix + "per_layer.gate.weight", w.Shape, v => v / streams));
                return true;
            case "per_layer_input_gate.projection":
                collector.Add(WeightTransforms.Plain(w, prefix + "per_layer.projection.weight"));
                return true;
            case "per_layer_input_gate.output_norm.weight":
                collector.Add(WeightTransforms.Plain(w, prefix + "per_layer.norm.weight"));
                return true;
        }

        if (suffix == "mlp.reasoning_effort_steering")
        {
            collector.Add(WeightValues.ToF32(w, prefix + "mlp.steering", new Shape(w.Shape.Elements())));
            return true;
        }

        if (suffix == "self_attn.rda_w_proj.weight")
        {
            collector.Add(WeightTransforms.Plain(w, prefix + "linear_attention.write.weight"));
            return true;
        }

        foreach (var (site, module) in (ReadOnlySpan<(string, string)>)[("self_attn_raon_mhc.", "attention_hc."), ("mlp_raon_mhc.", "mlp_hc.")])
        {
            if (suffix.StartsWith(site, StringComparison.Ordinal) && s_raonMhcParts.Contains(suffix[site.Length..]))
            {
                string key = prefix + module;
                if (!mhc.TryGetValue(key, out var parts))
                {
                    mhc[key] = parts = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
                }

                parts[suffix[site.Length..]] = w;
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Every mHC site packed: <c>fn.weight</c> [2N + (N−1)², N·H] = [phi_pre; phi_post; phi_z] (stored dtype), <c>base</c> f32 [2N + (N−1)²] =
    /// [b_pre; b_post; b_z] and <c>scale</c> f32 [4] = [alpha_pre, alpha_post, alpha_z, eta].
    /// </summary>
    /// <exception cref="InvalidDataException">A site lacks one of its parameters.</exception>
    private static void AddRaonMhcModules(Dictionary<string, Dictionary<string, WeightInfo>> mhc, HfWeightCollector collector)
    {
        foreach (var (module, parts) in mhc.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            if (s_raonMhcParts.FirstOrDefault(part => !parts.ContainsKey(part)) is { } missing)
            {
                throw new InvalidDataException($"{module}: the Raon_mHC site lacks {missing}.");
            }

            var fn = new[] { parts["phi_pre"], parts["phi_post"], parts["res.phi_z"] };
            long width = fn[0].Shape[-1].Fixed;
            long rows = fn.Sum(p => p.Shape[0].Fixed);
            collector.Add(WeightInfo.Derived(module + "fn.weight", DataType.F32, new Shape(rows, width),
                () => WeightValues.ToBytes([.. fn.SelectMany(p => WeightValues.ReadFloats(p))])));
            var bases = new[] { parts["b_pre"], parts["b_post"], parts["res.b_z"] };
            collector.Add(WeightInfo.Derived(module + "base", DataType.F32, new Shape(bases.Sum(p => p.Shape.Elements())),
                () => WeightValues.ToBytes([.. bases.SelectMany(p => WeightValues.ReadFloats(p))])));
            var scales = new[] { parts["alpha_pre"], parts["alpha_post"], parts["res.alpha_z"], parts["res.eta"] };
            collector.Add(WeightInfo.Derived(module + "scale", DataType.F32, new Shape(scales.Length),
                () => WeightValues.ToBytes([.. scales.SelectMany(p => WeightValues.ReadFloats(p))])));
        }
    }
}
