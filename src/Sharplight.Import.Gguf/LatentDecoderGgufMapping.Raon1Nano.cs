using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// <c>raon1nano</c> (Raon-1 nano, written by the converter of KRAFTON's llama.cpp fork, branch <c>raon-1-nano</c>): the Raon-1 layers of the
/// <c>raon1</c> part in a folded layout, mapped back onto the canonical weights:
/// <list type="bullet">
/// <item>RDA: <c>attn_qkv</c> holds the q | k | v | output-gate rows (<c>linear_attention.qkvg.weight</c>), <c>ssm_conv1d</c> the joined q | k | v
/// convolution, <c>ssm_f_a</c> the rows [f_a | b | b + rda] (<c>linear_attention.decay_beta_write.weight</c>); exp(A_log) is folded into
/// <c>ssm_f_b</c> and <c>ssm_dt.bias</c>, so the canonical decay rate <c>linear_attention.a</c> is −1 per head (synthesized).</item>
/// <item>Raon_mHC: the alphas are folded into <c>hc_*_fn</c>, the post factor 2 into <c>attn_output</c> / <c>ffn_down</c>
/// (<c>hyper_connection.magnitude</c> 1), and η into <c>hc_*_chart</c> = [γ·(Q ⊗ Q) | −1/(γ·B) | (1 − γ)·I + γ·B] with γ = sigmoid(η): the
/// canonical <c>scale</c> [4] is [1, 1, 1, η] with η recovered from the middle block.</item>
/// <item>Dense SiLU MLP with the gate | up rows in <c>ffn_up</c> (<c>mlp.gate_up.weight</c>).</item>
/// <item>Per-layer embeddings: <c>per_layer_token_embd</c>, <c>per_layer_model_proj</c>, <c>per_layer_proj_norm</c> and per layer <c>inp_gate</c>
/// (already divided by the stream count: it reads the stream sum), <c>proj</c>, <c>post_norm</c>.</item>
/// <item>The tied head (no <c>output.weight</c>) and, in the <c>_MTP</c> files, one MLA block after the trunk (<c>nextn_predict_layers</c> 1) with its
/// own mHC sites and the NextN tensors.</item>
/// </list>
/// </summary>
internal sealed partial class LatentDecoderGgufMapping
{
    /// <summary>The model-level per-layer-embedding tensors, GGUF name to canonical name.</summary>
    private static readonly Dictionary<string, string> s_raon1NanoGlobal = new(StringComparer.Ordinal)
    {
        ["per_layer_token_embd.weight"] = "per_layer.embedding.weight",
        ["per_layer_model_proj.weight"] = "per_layer.model_projection.weight",
        ["per_layer_proj_norm.weight"] = "per_layer.projection_norm.weight",
    };

    /// <summary>The per-layer tensors of the folded layout outside the delta attention, GGUF suffix to canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_raon1Nano = new(StringComparer.Ordinal)
    {
        ["ffn_up.weight"] = "mlp.gate_up.weight",
        ["inp_gate.weight"] = "per_layer.gate.weight",
        ["proj.weight"] = "per_layer.projection.weight",
        ["post_norm.weight"] = "per_layer.norm.weight",
        ["hc_attn_chart.weight"] = "attention_hc.scale",   // the folded chart, turned into the canonical scale by Raon1NanoChartScale
        ["hc_ffn_chart.weight"] = "mlp_hc.scale",
    };

    /// <summary>The canonical suffix of a fused delta-attention tensor of the folded layout; null for the tensors shared with <c>raon1</c>.</summary>
    private static string? MapRaon1NanoDeltaSuffix(string suffix) => suffix switch
    {
        "attn_qkv.weight" => "linear_attention.qkvg.weight",
        "ssm_conv1d.weight" => "linear_attention.conv1d.weight",
        "ssm_f_a.weight" => "linear_attention.decay_beta_write.weight",
        _ => null,
    };

    /// <summary>The canonical suffix (below <c>mtp.layers.{j}.</c>) of a tensor of the MTP block; null for the plain latent-decoder ones.</summary>
    private static string? MapRaon1NanoMtpSuffix(string suffix)
        => GgufDecoderFamilyMapping.NextnTensors.TryGetValue(suffix, out var nextn) ? nextn
            : s_raon1Nano.TryGetValue(suffix, out var nano) ? nano
            : s_hyperConnections.TryGetValue(suffix, out var hc) ? hc
            : s_raon1.GetValueOrDefault(suffix);

    /// <summary>
    /// The canonical mHC <c>scale</c> [1, 1, 1, η] of a folded chart tensor ([K (k·N²) | r (N²) | c0 (N²)] with k = 2N + (N−1)²):
    /// r[0] = −1/(γ·B[0, 0]) with B[0, 0] = (1 + 1/N)/2 gives γ, η = logit(γ). Null for other tensors.
    /// </summary>
    /// <exception cref="InvalidDataException">The chart's size does not match the stream count.</exception>
    private static WeightInfo? Raon1NanoChartScale(WeightInfo w, GgufMetadataView g)
    {
        if (!w.Name.EndsWith("_hc.scale", StringComparison.Ordinal) || w.Shape.Elements() == 4)
        {
            return null;
        }

        int n = g.Int("hyper_connection.count");
        int entries = n * n;
        int mixes = 2 * n + (n - 1) * (n - 1);
        if (w.Shape.Elements() != (long)mixes * entries + 2L * entries)
        {
            throw new InvalidDataException($"{w.Name}: a Raon_mHC chart of {n} streams has {mixes * entries + 2 * entries} values, not {w.Shape.Elements()}.");
        }

        return WeightInfo.Derived(w.Name, DataType.F32, new Shape(4), () =>
        {
            using var pooled = w.ReadPooled();
            var chart = GgmlBlockDecoder.Decode(w.Type, pooled.Span);
            double center = 0.5 * (1.0 + 1.0 / n);
            double gamma = -1.0 / (chart[mixes * entries] * center);
            float eta = gamma >= 1.0 ? 40f : gamma <= 0.0 ? -40f : (float)Math.Log(gamma / (1.0 - gamma));
            float[] scale = [1f, 1f, 1f, eta];
            return MemoryMarshal.AsBytes(scale.AsSpan()).ToArray();
        });
    }

    /// <summary>The decay rate <c>linear_attention.a</c> = −1 per head of every delta layer of the folded layout (exp(A_log) is in the weights).</summary>
    private static IEnumerable<WeightInfo> Raon1NanoDecayRates(GgufMetadataView g, IReadOnlyDictionary<string, WeightInfo> weights)
    {
        if (!IsRaon1Nano(g))
        {
            yield break;
        }

        int heads = DeltaHeadCount(g);
        const string Fused = "linear_attention.qkvg.weight";
        foreach (var name in weights.Keys.Where(k => k.EndsWith(Fused, StringComparison.Ordinal)).Order(StringComparer.Ordinal))
        {
            string rate = name[..^Fused.Length] + "linear_attention.a";
            if (weights.ContainsKey(rate))
            {
                continue;
            }

            yield return WeightInfo.Derived(rate, DataType.F32, new Shape(heads), () =>
            {
                var values = Enumerable.Repeat(-1f, heads).ToArray();
                return MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
            });
        }
    }
}
