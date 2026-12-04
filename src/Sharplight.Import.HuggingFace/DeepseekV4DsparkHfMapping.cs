using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// DSpark drafters of DeepSeek-V4 / V4.1 (#890): deepseek-ai bundles them into the target's own checkpoint (DeepSeek-V4-Flash-DSpark,
/// DeepSeek-V4-Pro-DSpark, DeepSeek-V4.1-Flash-1017) as the multi-token-prediction stages <c>mtp.0</c> … <c>mtp.N</c> with the
/// <c>dspark_*</c> keys in config.json → canonical <c>dflash</c> on the hyper-connected backbone, the description of llama.cpp's
/// <c>DeepseekV4DSparkModel</c> (conversion/deepseek.py) / <c>DeepseekV41DSparkModel</c> (conversion/deepseek41.py) GGUF, which
/// <c>DflashGgufMapping</c> reads.
/// </summary>
/// <remarks>
/// <para>
/// Opened as <c>&lt;target folder&gt;/mtp.safetensors</c> (the path of <see cref="Inkling2DsparkHfMapping.DrafterFile"/>; no such file exists, the
/// tensors are read from the target's shards). Stages keep the target's native names (<c>mtp.N.attn.wq_a</c>, <c>mtp.N.ffn.experts.E.w1</c>,
/// <c>mtp.N.hc_attn_fn</c>, …, FP8 with E8M0 block scales and FP4 experts, resolved by <see cref="HfQuantizedWeights"/>); the drafter's own
/// tensors sit in the first stage (<c>main_proj</c> / <c>main_norm</c>: the tap fusion and its norm) and the last (<c>norm</c>, the Markov head,
/// the confidence head and, V4 only, <c>hc_head_*</c>: the learned final stream collapse). Token embedding and LM head are the target's.
/// </para>
/// <para>
/// V4 (<c>deepseek_v4</c>): as many stages as the checkpoint holds (its <c>num_nextn_predict_layers</c> counts the plain MTP layer only),
/// <c>dspark_target_layer_ids</c> name layer outputs (+ 1, as llama.cpp's converter writes them), per-head query norm, per-row windows of
/// <c>sliding_window</c> rows. V4.1 (<c>deepseek_v41</c>, keys in <c>text_config</c>): <c>num_nextn_predict_layers</c> stages, the ids as they
/// are, its own expert counts (<c>dspark_n_routed_experts</c>, <c>dspark_num_experts_per_tok</c>), single-pass hyper-connections without a head
/// or query norm, the window widened by one (llama.cpp <c>load_hparams_dsv4</c>), Markov head <c>markov_head.embed</c> / <c>head</c>, and the
/// image routing bias <c>ffn.gate.bias_vl</c> dropped. Stages rotate at the plain <c>rope_theta</c> (compression ratio 0: no YaRN).
/// </para>
/// </remarks>
internal static partial class DeepseekV4DsparkHfMapping
{
    /// <summary>The <c>source_architecture</c> of imported drafters.</summary>
    public const string SourceArchitecture = "deepseek_v4_dspark";

    private const string Arch = "dflash.";

    /// <summary>Whether <paramref name="c"/> is a DeepSeek-V4 / V4.1 checkpoint with a bundled DSpark drafter (its <c>dspark_*</c> keys).</summary>
    public static bool HasDrafter(HfConfig c)
        => c.ModelType is "deepseek_v4" or "deepseek_v41" or "deepseek_v41_text" && c.GetInt("dspark_block_size") is > 0;

    private static bool IsV41(HfConfig c) => c.ModelType is "deepseek_v41" or "deepseek_v41_text";

    /// <summary>Whether a checkpoint tensor belongs to the drafter (<c>mtp.N.*</c>).</summary>
    public static bool IsDrafterTensor(string name) => StageName().IsMatch(name);

    /// <summary>The drafter's stage count: V4.1's <c>num_nextn_predict_layers</c>, V4's from the <c>mtp.N</c> tensors (as llama.cpp).</summary>
    public static int Stages(HfConfig c, IEnumerable<string> tensorNames)
        => IsV41(c) ? c.Int("num_nextn_predict_layers")
            : 1 + tensorNames.Select(n => StageName().Match(n)).Where(m => m.Success).Select(m => int.Parse(m.Groups[1].Value)).DefaultIfEmpty(-1).Max();

    /// <summary>Reasons the drafter cannot be read (llama.cpp's checks: sqrt-softplus routing, four streams).</summary>
    public static IEnumerable<string> Validate(HfConfig c)
    {
        if (!HasDrafter(c))
        {
            yield return "The DeepSeek-V4 checkpoint has no DSpark drafter (no dspark_block_size).";
            yield break;
        }

        if ((c.GetString("scoring_func") ?? "sqrtsoftplus") != "sqrtsoftplus")
        {
            yield return $"The DeepSeek-V4 DSpark drafter's experts are routed by '{c.GetString("scoring_func")}', not sqrt-softplus.";
        }

        if (c.GetInt("hc_mult") != 4)
        {
            yield return "DeepSeek-V4 DSpark stages need four hyper-connection streams (llama.cpp asserts hc_mult 4).";
        }

        if (c.GetInt("dspark_noise_token_id") is null || c.Get("dspark_target_layer_ids") is null)
        {
            yield return "The DeepSeek-V4 DSpark drafter names no dspark_noise_token_id / dspark_target_layer_ids.";
        }

        if (c.GetInt("sliding_window") is not > 0 || c.GetInt("o_groups") is not > 0)
        {
            yield return "The DeepSeek-V4 DSpark drafter names no sliding_window / o_groups.";
        }
    }

    /// <summary>The canonical <c>dflash.*</c> keys (those <c>DflashGgufMapping</c> gives llama.cpp's conversion of the same drafter).</summary>
    public static Dictionary<string, object> MapHyperParameters(HfConfig c, int stages)
    {
        bool v41 = IsV41(c);
        int hidden = c.Int("hidden_size");
        int heads = c.Int("num_attention_heads");
        int headDim = c.GetInt("head_dim") ?? hidden / heads;
        int experts = c.GetInt("dspark_n_routed_experts") ?? c.Int("n_routed_experts");
        int used = c.GetInt("dspark_num_experts_per_tok") ?? c.Int("num_experts_per_tok");
        int[] ids = c.Get("dspark_target_layer_ids") is { ValueKind: JsonValueKind.Array } array ? [.. array.EnumerateArray().Select(e => e.GetInt32())]
            : throw new InvalidDataException("deepseek_v4 drafter: dspark_target_layer_ids is missing.");
        float limit = (float)(c.GetDouble("swiglu_limit") ?? 0);
        int window = c.Int("sliding_window") + (v41 ? 1 : 0);
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [Arch + "hidden_size"] = hidden,
            [Arch + "layer_count"] = stages,
            [Arch + "head_count"] = heads,
            [Arch + "kv_head_count"] = 1,
            [Arch + "head_dim"] = headDim,
            [Arch + "ffn_hidden_size"] = c.Int("moe_intermediate_size"),
            [Arch + "norm_eps"] = (float)(c.GetDouble("rms_norm_eps") ?? 1e-6),
            [Arch + "rope.base"] = (float)(c.GetDouble("rope_theta") ?? 10000.0),
            [Arch + "rope.dims"] = c.GetInt("qk_rope_head_dim") ?? headDim,
            [Arch + "rope.style"] = "gptj",
            // V4's ids name layer outputs (llama.cpp's converter adds 1); V4.1's are the attention inputs already.
            [Arch + "target_layers"] = v41 ? ids : [.. ids.Select(i => i + 1)],
            [Arch + "block_size"] = c.Int("dspark_block_size"),
            [Arch + "causal"] = false,
            [Arch + "mlp.activation"] = "silu",
            [Arch + "mask_token_id"] = c.Int("dspark_noise_token_id"),
            [Arch + "sample_from_anchor"] = true,
            [Arch + "attention.output_groups"] = c.Int("o_groups"),
            [Arch + "attention.query_norm"] = !v41,
            [Arch + "hyper_connections.streams"] = c.Int("hc_mult"),
            [Arch + "hyper_connections.eps"] = (float)(c.GetDouble("hc_eps") ?? 1e-6),
            [Arch + "hyper_connections.magnitude"] = 2f,
            [Arch + "hyper_connections.post_offset"] = 0f,
            [Arch + "hyper_connections.sinkhorn_iterations"] = c.GetInt("hc_sinkhorn_iters") ?? 20,
            [Arch + "hyper_connections.lagged_collapse"] = v41,
            [Arch + "moe.expert_count"] = experts,
            [Arch + "moe.expert_used_count"] = used,
            [Arch + "moe.router_activation"] = "sqrt_softplus",
            [Arch + "moe.normalize_weights"] = (c.GetBool("norm_topk_prob") ?? true) && used > 1,
            [Arch + "moe.weights_scale"] = (float)(c.GetDouble("routed_scaling_factor") ?? 1.0),
            [Arch + "sliding_window"] = window,
            [Arch + "sliding_layers"] = Enumerable.Repeat(1, stages).ToArray(),
        };
        if (limit > 0)
        {
            md[Arch + "moe.swiglu_clamp"] = Enumerable.Repeat(limit, stages).ToArray();
            md[Arch + "mlp.swiglu_clamp"] = Enumerable.Repeat(limit, stages).ToArray();
            md[Arch + "moe.swiglu_clamp_input"] = true;
        }

        HfMappingHelpers.AddContextLength(md, Arch, c);
        return md;
    }

    [GeneratedRegex(@"^(?:model\.)?mtp\.(\d+)\.(.+)$")]
    private static partial Regex StageName();

    [GeneratedRegex(@"^ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")]
    private static partial Regex ExpertName();

    /// <summary>The drafter's own tensors, in whichever stage they sit (llama.cpp keys them by name alone).</summary>
    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["main_proj.weight"] = "fc.weight",
        ["markov_head.markov_w1.weight"] = "markov.w1.weight",
        ["markov_head.markov_w2.weight"] = "markov.w2.weight",
        ["markov_head.embed.weight"] = "markov.w1.weight",
        ["markov_head.head.weight"] = "markov.w2.weight",
        ["confidence_head.proj.weight"] = "confidence.weight",
    };

    /// <summary>The drafter's own element-wise tensors (f32).</summary>
    private static readonly Dictionary<string, string> s_globalF32 = new(StringComparer.Ordinal)
    {
        ["main_norm.weight"] = "context_norm.weight",
        ["norm.weight"] = "output_norm.weight",
        ["confidence_head.proj.bias"] = "confidence.bias",
        ["hc_head_fn"] = "output_hc.fn.weight",
        ["hc_head_base"] = "output_hc.base",
        ["hc_head_scale"] = "output_hc.scale",
    };

    /// <summary>Stage tensors that are only renamed (the target's names, <see cref="DeepseekV4HfMapping"/>).</summary>
    private static readonly Dictionary<string, string> s_stage = new(StringComparer.Ordinal)
    {
        ["attn.wq_a.weight"] = "attention.q_down.weight",
        ["attn.wq_b.weight"] = "attention.q_up.weight",
        ["attn.wkv.weight"] = "attention.kv.weight",
        ["attn.wo_b.weight"] = "attention.o.weight",
        ["ffn.gate.weight"] = "mlp.router.weight",
        ["ffn.shared_experts.w1.weight"] = "mlp.shared.gate.weight",
        ["ffn.shared_experts.w2.weight"] = "mlp.shared.down.weight",
        ["ffn.shared_experts.w3.weight"] = "mlp.shared.up.weight",
    };

    /// <summary>Stage tensors converted to f32: norms, sinks, the selection bias and the hyper-connection mixes.</summary>
    private static readonly Dictionary<string, string> s_stageF32 = new(StringComparer.Ordinal)
    {
        ["attn_norm.weight"] = "input_norm.weight",
        ["ffn_norm.weight"] = "post_attention_norm.weight",
        ["attn.q_norm.weight"] = "attention.q_down_norm.weight",
        ["attn.kv_norm.weight"] = "attention.kv_norm.weight",
        ["attn.attn_sink"] = "attention.sinks",
        ["ffn.gate.bias"] = "mlp.router_bias",
        ["hc_attn_fn"] = "attention_hc.fn.weight",
        ["hc_attn_base"] = "attention_hc.base",
        ["hc_attn_scale"] = "attention_hc.scale",
        ["hc_ffn_fn"] = "mlp_hc.fn.weight",
        ["hc_ffn_base"] = "mlp_hc.base",
        ["hc_ffn_scale"] = "mlp_hc.scale",
    };

    private static readonly Dictionary<string, string> s_expertKinds = new(StringComparer.Ordinal) { ["w1"] = "gate", ["w2"] = "down", ["w3"] = "up" };

    /// <summary>The drafter's canonical weights from the <c>mtp.N.*</c> tensors of <paramref name="tensors"/> (other tensors are the target's).</summary>
    /// <exception cref="InvalidDataException">A drafter tensor has no mapping, or the expert indices of a stage are not contiguous.</exception>
    public static Dictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, int stages)
    {
        var collector = new HfWeightCollector();
        var experts = new SortedDictionary<(string Prefix, string Kind), SortedDictionary<int, WeightInfo>>();
        int groups = c.Int("o_groups");
        foreach (var (name, tensor) in tensors.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            var m = StageName().Match(name);
            if (!m.Success)
            {
                continue;   // the target's tensors
            }

            int stage = int.Parse(m.Groups[1].Value);
            string suffix = m.Groups[2].Value;
            string prefix = $"layers.{stage}.";
            if (stage >= stages)
            {
                throw new InvalidDataException($"deepseek_v4 drafter: {name} is beyond its {stages} stages.");
            }

            var w = tensor.ToWeightInfo();
            if (s_global.TryGetValue(suffix, out var global))
            {
                collector.Add(WeightTransforms.Plain(w, global));
            }
            else if (s_globalF32.TryGetValue(suffix, out var globalF32))
            {
                collector.Add(WeightValues.ToF32(w, globalF32));
            }
            else if (ExpertName().Match(suffix) is { Success: true } expert)
            {
                var key = (prefix, s_expertKinds[expert.Groups[2].Value]);
                if (!experts.TryGetValue(key, out var byIndex))
                {
                    experts[key] = byIndex = [];
                }

                byIndex[int.Parse(expert.Groups[1].Value)] = w;
            }
            else if (s_stage.TryGetValue(suffix, out var renamed))
            {
                collector.Add(WeightTransforms.Plain(w, prefix + renamed));
            }
            else if (s_stageF32.TryGetValue(suffix, out var widened))
            {
                collector.Add(WeightValues.ToF32(w, prefix + widened));
            }
            else if (suffix == "attn.wo_a.weight")
            {
                // [G·R, H·D/G] → [G, R, H·D/G]: one "expert" per output group (as DflashGgufMapping.MapWeight).
                collector.Add(w.As(prefix + "attention.o_group.weight", new Shape(groups, w.Shape[0].Fixed / groups, w.Shape[1].Fixed)));
            }
            else if (suffix == "ffn.gate.bias_vl")
            {
                continue;   // V4.1's routing bias of image rows: not part of the drafter (llama.cpp drops it too)
            }
            else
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

        collector.ThrowIfUnmapped(SourceArchitecture);
        return collector.Weights.ToDictionary(StringComparer.Ordinal);
    }
}
