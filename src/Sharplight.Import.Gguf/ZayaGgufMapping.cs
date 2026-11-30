using System.Runtime.InteropServices;
using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// The pre-mainline llama.cpp fork's <c>zaya</c> (ZAYA1 GGUFs of May 2026, llama.cpp PR #23112: Abiray/ZAYA1-8B-GGUF,
/// JusteLeo/ZAYA1-8B-GGUF) → the canonical weights <see cref="Zaya1GgufMapping"/> produces. The fork kept Zyphra's original checkpoint
/// layout: <c>block_count</c> = 2 × layers, even blocks the CCA attention of layer i/2, odd blocks its MoE, and in front of every block j a
/// residual scaling <c>x = (hs + b_hs) · s_hs + (r + b_res) · s_res</c> (<c>blk.j.res_scale_hs</c> / <c>res_scale_res</c>, the last one after
/// all blocks as the global <c>res_scale_hs</c> / <c>res_scale_res</c>; block 0 has no residual and its scaling is the input scale). The
/// scaling in front of block 2i+1 is layer i's mixer residual, the one in front of block 2i+2 (or the final one) its feed-forward residual,
/// folded like mainline's converter into out_scale = s_hs, in_scale = s_res, bias = b_hs · s_hs + b_res · s_res. The two value
/// projections (<c>cca_val_proj1</c> current, <c>cca_val_proj2</c> delayed) are concatenated into <c>attention.v</c>; the grouped
/// convolution is stored in torch order [groups · out, in, taps].
/// </summary>
internal sealed class ZayaGgufMapping : IGgufArchitectureMapping, IGgufWeightTransformer
{
    // Intermediate names of the tensors Transform folds (a residual scaling in front of block j, a value half of layer i).
    private const string Pending = "zaya.pending.";

    private static readonly Zaya1GgufMapping s_mainline = new();

    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["zaya"];

    /// <inheritdoc/>
    public string Architecture => "hybrid";

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView gguf)
    {
        if (gguf.Int("block_count", 0) is var blocks && (blocks <= 0 || blocks % 2 != 0))
        {
            yield return $"zaya: block_count {blocks} is not an even number of attention and MoE blocks.";
        }

        foreach (var problem in s_mainline.Validate(gguf))
        {
            yield return problem.Replace("zaya1:", "zaya:", StringComparison.Ordinal);
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        var md = new Dictionary<string, object>(s_mainline.MapHyperParameters(g), StringComparer.Ordinal)
        {
            [Architecture + ".layer_count"] = g.Int("block_count") / 2,
        };
        return md;
    }

    /// <summary>
    /// Special tokens the fork's converter wrote as normal tokens (it marked only some of the tokenizer's added tokens as control); mainline
    /// marks every special added token as control. Left normal, <c>&lt;|im_start|&gt;</c> in a chat prompt is split into text pieces.
    /// </summary>
    private static readonly string[] s_controlTokens = ["<eos>", "<|im_start|>"];

    /// <summary>
    /// Marks <see cref="s_controlTokens"/> as control tokens (type 3) where the file has them as normal ones (type 1), and appends EOS to plain
    /// encodes as transformers' post-processor and mainline conversions do (the fork wrote <c>add_eos_token</c> false). Chat prompts are
    /// unaffected (the template starts with <c>&lt;bos&gt;</c>, nothing is added).
    /// </summary>
    public void RefineHyperParameters(Dictionary<string, object> metadata, GgufMetadataView g, IReadOnlyDictionary<string, WeightInfo> weights)
    {
        metadata[CanonicalKeys.TokenizerAddEos] = true;
        if (metadata.GetValueOrDefault(CanonicalKeys.TokenizerTokens) is not string[] tokens || metadata.GetValueOrDefault(CanonicalKeys.TokenizerTokenTypes) is not int[] types)
        {
            return;
        }

        foreach (var token in s_controlTokens)
        {
            int id = Array.IndexOf(tokens, token);
            if (id >= 0 && id < types.Length && types[id] == 1)
            {
                types[id] = 3;
            }
        }
    }

    /// <summary>Attention-block tensors (even blocks), GGUF suffix to canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_attention = new(StringComparer.Ordinal)
    {
        ["attn_norm.weight"] = "input_norm.weight",
        ["attn_q.weight"] = "attention.q.weight",
        ["attn_k.weight"] = "attention.k.weight",
        ["attn_output.weight"] = "attention.o.weight",
        ["ssm_conv1d.weight"] = "attention.cca.conv.weight",
        ["ssm_conv1d.bias"] = "attention.cca.conv.bias",
        ["cca_conv_grp.weight"] = "attention.cca.group_conv.weight",
        ["cca_conv_grp.bias"] = "attention.cca.group_conv.bias",
        ["cca_k_scale.weight"] = "attention.cca.key_temperature",
        ["cca_val_proj1.weight"] = Pending + "v_current",
        ["cca_val_proj2.weight"] = Pending + "v_delayed",
    };

    /// <summary>MoE-block tensors (odd blocks), GGUF suffix to canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_moe = new(StringComparer.Ordinal)
    {
        ["attn_norm.weight"] = "post_attention_norm.weight",
        ["ffn_gate_inp.weight"] = "mlp.router.down.weight",
        ["ffn_gate_inp.bias"] = "mlp.router.down.bias",
        ["zaya_router_eda.weight"] = "mlp.router.state_scale",
        ["ffn_norm.weight"] = "mlp.router.norm.weight",
        ["ffn_gate.weight"] = "mlp.router.fc1.weight",
        ["ffn_gate.bias"] = "mlp.router.fc1.bias",
        ["zaya_router_mlp2.weight"] = "mlp.router.fc2.weight",
        ["zaya_router_mlp2.bias"] = "mlp.router.fc2.bias",
        ["zaya_router_mlp4.weight"] = "mlp.router.out.weight",
        ["zaya_router_biases.weight"] = "mlp.router.class_bias",
        ["ffn_gate_up_exps.weight"] = "mlp.experts.gate_up.weight",
        ["ffn_down_exps.weight"] = "mlp.experts.down.weight",
    };

    /// <summary>The attention-block table (even blocks; the value halves map to intermediate names), for tests.</summary>
    internal static IReadOnlyDictionary<string, string> AttentionTensors => s_attention;

    /// <summary>The MoE-block table (odd blocks), for tests.</summary>
    internal static IReadOnlyDictionary<string, string> MoeTensors => s_moe;

    /// <summary>
    /// The fork's llama.cpp names of canonical layer weight <paramref name="canonicalSuffix"/> of layer <paramref name="layer"/> (llama-imatrix
    /// files, <see cref="GgufLayerNames.BlockGgufNames"/>): attention weights are in block 2i, MoE weights in block 2i+1. <c>attention.v</c>
    /// is the concatenation of <c>cca_val_proj1</c> and <c>cca_val_proj2</c>, which read the same input, so both names carry its entry. Empty
    /// when the fork has no such tensor.
    /// </summary>
    internal static IReadOnlyList<string> ImatrixGgufNames(int layer, string canonicalSuffix)
    {
        if (canonicalSuffix == "attention.v.weight")
        {
            return [$"blk.{2 * layer}.cca_val_proj1.weight", $"blk.{2 * layer}.cca_val_proj2.weight"];
        }

        foreach (var (table, block) in new[] { (s_attention, 2 * layer), (s_moe, 2 * layer + 1) })
        {
            foreach (var (gguf, canonical) in table)
            {
                if (canonical == canonicalSuffix)
                {
                    return [$"blk.{block}.{gguf}"];
                }
            }
        }

        return [];
    }

    /// <summary>
    /// The canonical name of the fork's tensor <c>blk.{block}.{ggufSuffix}</c> (the inverse of <see cref="ImatrixGgufNames"/>; both value
    /// projections give <c>attention.v</c>), or null when the block kind has no such tensor.
    /// </summary>
    internal static string? ImatrixCanonicalName(int block, string ggufSuffix)
    {
        if (!(block % 2 == 0 ? s_attention : s_moe).TryGetValue(ggufSuffix, out var canonical))
        {
            return null;
        }

        return $"layers.{block / 2}.{(canonical.StartsWith(Pending, StringComparison.Ordinal) ? "attention.v.weight" : canonical)}";
    }

    /// <summary>The four residual-scaling tensors of a block (and the global ones after the last block).</summary>
    private static readonly string[] s_residualParts = ["res_scale_hs.weight", "res_scale_hs.bias", "res_scale_res.weight", "res_scale_res.bias"];

    /// <inheritdoc/>
    public string? MapWeightName(string name, GgufMetadataView g)
    {
        if (Array.IndexOf(s_residualParts, name) >= 0)
        {
            // After the last block.
            return $"{Pending}res.{g.Int("block_count")}.{name}";
        }

        if (GgufTensorNames.MapGlobal(name) is { } globalName)
        {
            return globalName;
        }

        var m = GgufTensorNames.Block().Match(name);
        if (!m.Success)
        {
            return null;
        }

        int block = int.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
        string suffix = m.Groups[2].Value;
        if (Array.IndexOf(s_residualParts, suffix) >= 0)
        {
            return $"{Pending}res.{block}.{suffix}";
        }

        return (block % 2 == 0 ? s_attention : s_moe).TryGetValue(suffix, out var c) ? $"layers.{block / 2}.{c}" : null;
    }

    /// <summary>The grouped convolution [groups · out, in, taps] becomes the canonical [groups, out, taps · in] (the previous-row tap first).</summary>
    public WeightInfo MapWeight(WeightInfo w, GgufMetadataView g)
    {
        if (!w.Name.EndsWith(".attention.cca.group_conv.weight", StringComparison.Ordinal) || w.Shape.Rank != 3)
        {
            return w;
        }

        if (w.Type.IsQuantized)
        {
            throw new InvalidDataException($"zaya: {w.Name} must be stored as a float tensor, not {w.Type}.");
        }

        long rows = w.Shape[0].Fixed, inputs = w.Shape[1].Fixed, taps = w.Shape[2].Fixed;
        long groups = g.Int("attention.head_count") + g.Int("attention.head_count_kv");
        if (rows % groups != 0)
        {
            throw new InvalidDataException($"zaya: {w.Name} {w.Shape} does not split into {groups} groups.");
        }

        return w.TransposeRowBlocks(w.Name, inputs, taps).As(w.Name, new Shape(groups, rows / groups, taps * inputs));
    }

    /// <inheritdoc/>
    public void Transform(Dictionary<string, WeightInfo> weights, GgufMetadataView gguf)
    {
        int blocks = gguf.Int("block_count");
        int layers = blocks / 2;
        for (int i = 0; i < layers; i++)
        {
            string p = $"layers.{i}.";
            if (Take(weights, p + Pending + "v_current") is { } current && Take(weights, p + Pending + "v_delayed") is { } delayed)
            {
                weights[p + "attention.v.weight"] = WeightInfo.ConcatRows(p + "attention.v.weight", [current, delayed]);
            }
        }

        // Block 0: the input rows, (x + b) · s.
        var (inScale, inBias, _, _) = TakeResidual(weights, 0);
        if (inScale is not null)
        {
            weights["input_scale.weight"] = inScale.As("input_scale.weight");
        }

        if (inBias is not null)
        {
            weights["input_scale.bias"] = inBias.As("input_scale.bias");
        }

        for (int j = 1; j <= blocks; j++)
        {
            var (sHs, bHs, sRes, bRes) = TakeResidual(weights, j);
            if (sHs is null && bHs is null && sRes is null && bRes is null)
            {
                continue;
            }

            // In front of block 2i+1: layer i's mixer residual; in front of block 2i+2 (the last one after all blocks): its feed-forward residual.
            string prefix = j % 2 == 1 ? $"layers.{(j - 1) / 2}.residual.mixer_" : $"layers.{j / 2 - 1}.residual.ffn_";
            var reference = sHs ?? bHs ?? sRes ?? bRes!;
            long hidden = reference.Shape.Elements();
            weights[prefix + "out_scale"] = sHs?.As(prefix + "out_scale") ?? Constant(prefix + "out_scale", hidden, 1f);
            weights[prefix + "in_scale"] = sRes?.As(prefix + "in_scale") ?? Constant(prefix + "in_scale", hidden, 1f);
            if (bHs is not null || bRes is not null)
            {
                weights[prefix + "bias"] = FoldedBias(prefix + "bias", hidden, sHs, bHs, sRes, bRes);
            }
        }

        if (weights.Keys.FirstOrDefault(k => k.Contains(Pending, StringComparison.Ordinal)) is { } left)
        {
            throw new InvalidDataException($"zaya: {left} has no counterpart (a value projection or residual scaling is missing).");
        }
    }

    private static WeightInfo? Take(Dictionary<string, WeightInfo> weights, string name)
        => weights.Remove(name, out var w) ? w : null;

    private static (WeightInfo? ScaleHs, WeightInfo? BiasHs, WeightInfo? ScaleRes, WeightInfo? BiasRes) TakeResidual(Dictionary<string, WeightInfo> weights, int block)
    {
        string p = $"{Pending}res.{block}.";
        return (Take(weights, p + s_residualParts[0]), Take(weights, p + s_residualParts[1]), Take(weights, p + s_residualParts[2]), Take(weights, p + s_residualParts[3]));
    }

    private static WeightInfo Constant(string name, long elements, float value)
        => WeightInfo.Derived(name, DataType.F32, new Shape(elements), () =>
        {
            var values = new float[elements];
            Array.Fill(values, value);
            return MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
        });

    /// <summary>b_hs · s_hs + b_res · s_res in float32 (absent scales are 1, absent biases 0).</summary>
    private static WeightInfo FoldedBias(string name, long elements, WeightInfo? sHs, WeightInfo? bHs, WeightInfo? sRes, WeightInfo? bRes)
        => WeightInfo.Derived(name, DataType.F32, new Shape(elements), () =>
        {
            float[] One(WeightInfo? w, float fallback)
            {
                if (w is null)
                {
                    var values = new float[elements];
                    Array.Fill(values, fallback);
                    return values;
                }

                if (w.Shape.Elements() != elements)
                {
                    throw new InvalidDataException($"zaya: {w.Name} has {w.Shape.Elements()} elements, expected {elements}.");
                }

                return WeightConversions.ReadFloats(w);
            }

            float[] shs = One(sHs, 1f), bhs = One(bHs, 0f), sres = One(sRes, 1f), bres = One(bRes, 0f);
            var result = new float[elements];
            for (long k = 0; k < elements; k++)
            {
                result[k] = bhs[k] * shs[k] + bres[k] * sres[k];
            }

            return MemoryMarshal.AsBytes(result.AsSpan()).ToArray();
        });
}
