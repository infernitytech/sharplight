using System.Runtime.InteropServices;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>
/// llama.cpp's per-architecture quantization rules in <see cref="PackageQuantizer"/> (#320): the architecture comes from
/// <see cref="CanonicalKeys.SourceArchitecture"/> (or <see cref="PackageQuantizeOptions.SourceArchitecture"/>); GLM-5-Next's q8_0 floor,
/// Raon-1 mini's kept MLA projections and floors, Muse Spark's q8_0 latent / gate weights and <c>tensor_allows_quantization</c>'s exclusions.
/// </summary>
public class PackageQuantizeArchitectureTests
{
    private const int Hidden = 256;

    /// <summary>A model whose every weight (rows of <see cref="Hidden"/>) is read as a MatMul product weight.</summary>
    private static ModelDefinition Model(string? sourceArchitecture, params string[] names)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var rng = new Random(7);
        foreach (var name in names)
        {
            var shape = new Shape(Hidden, Hidden);
            float[] data = [.. Enumerable.Range(0, (int)shape.Elements()).Select(_ => (float)(rng.NextDouble() * 2 - 1))];
            weights[name] = new WeightInfo { Name = name, Type = DataType.F32, Shape = shape, Source = new BytesSource(MemoryMarshal.AsBytes(data.AsSpan()).ToArray()) };
        }

        var b = new GraphBuilder("decode", n => weights.GetValueOrDefault(n));
        var x = b.Input("x", InputRole.Other, DataType.F32, new Shape(Dim.Sym("T"), Hidden));
        int i = 0;
        foreach (var name in names)
        {
            b.Output($"y{i++}", b.MatMul(x, b.Weight(name)));
        }

        var metadata = new Dictionary<string, object>(StringComparer.Ordinal) { [CanonicalKeys.Architecture] = "latent_decoder" };
        if (sourceArchitecture is not null)
        {
            metadata[CanonicalKeys.SourceArchitecture] = sourceArchitecture;
        }

        return new ModelDefinition
        {
            Architecture = "latent_decoder",
            Name = "tiny",
            Weights = weights,
            Graphs = new Dictionary<string, ComputeGraph> { ["decode"] = b.Build() },
            Properties = new Dictionary<string, object>(),
            SourceMetadata = metadata,
        };
    }

    private static Dictionary<string, DataType> Plan(ModelDefinition definition, string type, bool mix = true, string? sourceArchitecture = null)
    {
        var m = mix ? QuantizationMix.TryGet(type)! : null;
        var options = new PackageQuantizeOptions
        {
            Type = m?.Type ?? DataType.TryGet(type)!,
            Mix = m,
            Requantizer = CpuWeightRequantizer.Instance,
            SourceArchitecture = sourceArchitecture,
        };
        return PackageQuantizer.Plan(definition, options).ToDictionary(d => d.Name, d => d.To);
    }

    private static readonly string[] s_glm5Next =
    [
        "layers.0.attention.q_down.weight", "layers.0.attention.q_up.weight", "layers.0.attention.kv_down.weight", "layers.0.attention.k_up.weight",
        "layers.0.attention.v_up.weight", "layers.0.attention.o.weight", "layers.0.attention_hc.fn.weight", "layers.0.mlp_hc.fn.weight",
        "layers.0.attention.indexer.q_up.weight", "layers.0.attention.indexer.k.weight", "layers.0.attention.indexer.head_weights.weight",
        "layers.0.attention.indexer.pool_gate.weight", "layers.1.linear_attention.decay_down.weight", "layers.1.linear_attention.gate_down.weight",
        "layers.1.linear_attention.beta.weight", "layers.1.linear_attention.q.weight", "layers.1.mlp.up.weight", "mtp.layers.0.fc.weight",
    ];

    [Fact]
    public void Glm5_next_keeps_llama_cpp_exclusions_and_raises_query_projections_to_q8_0()
    {
        var plan = Plan(Model("glm5-next", s_glm5Next), "Q4_K_M");
        Assert.Equal(DataType.Q8_0, plan["layers.0.attention.q_down.weight"]);
        Assert.Equal(DataType.Q8_0, plan["layers.0.attention.q_up.weight"]);
        Assert.Equal(DataType.Q8_0, plan["mtp.layers.0.fc.weight"]);
        foreach (var kept in s_glm5Next.Where(n => n.Contains("_hc.") || n.Contains("indexer") || n.Contains("decay") || n.Contains("gate_down")
                     || n.Contains("beta") || n.Contains("kv_down") || n.Contains("k_up") || n.Contains("v_up")))
        {
            Assert.True(plan[kept] == DataType.F32, kept);
        }

        Assert.Equal(DataType.Q4_K, plan["layers.1.mlp.up.weight"]);
        Assert.Equal(DataType.Q4_K, plan["layers.1.linear_attention.q.weight"]);

        // The exclusions hold for a plain type too (llama-quantize --pure); the q8_0 floor is a mix rule.
        var pure = Plan(Model("glm5_next", s_glm5Next), "q4_k", mix: false);
        Assert.Equal(DataType.F32, pure["layers.0.attention_hc.fn.weight"]);
        Assert.Equal(DataType.Q4_K, pure["layers.0.attention.q_down.weight"]);
    }

    [Fact]
    public void Packages_without_a_source_architecture_get_no_architecture_rules_unless_named()
    {
        var plan = Plan(Model(null, s_glm5Next), "Q4_K_M");
        Assert.Equal(DataType.Q4_K, plan["layers.0.attention_hc.fn.weight"]);
        Assert.Equal(DataType.Q4_K, plan["layers.0.attention.q_down.weight"]);

        var named = Plan(Model(null, s_glm5Next), "Q4_K_M", sourceArchitecture: "glm5-next");
        Assert.Equal(DataType.F32, named["layers.0.attention_hc.fn.weight"]);
        Assert.Equal(DataType.Q8_0, named["layers.0.attention.q_down.weight"]);
    }

    private static readonly string[] s_raon =
    [
        "layers.0.linear_attention.q.weight", "layers.0.linear_attention.k.weight", "layers.0.linear_attention.v.weight",
        "layers.0.linear_attention.out.weight", "layers.0.linear_attention.gate.weight", "layers.0.linear_attention.write.weight",
        "layers.0.linear_attention.beta.weight", "layers.0.linear_attention.decay_down.weight", "layers.0.attention_hc.fn.weight",
        "layers.1.attention.q_down.weight", "layers.1.attention.q_up.weight", "layers.1.attention.kv_down.weight", "layers.1.attention.k_up.weight",
        "layers.1.attention.v_up.weight", "layers.1.attention.o.weight", "layers.1.attention.gate.weight", "layers.1.mlp.shared.up.weight",
        "layers.1.mlp.gate.weight",
    ];

    [Fact]
    public void Raon1_mini_keeps_mla_latents_at_q8_0_and_q6_k_and_raises_floors_below()
    {
        var model = Model("raon1", s_raon);
        foreach (var mix in new[] { "Q8_0", "Q6_K" })
        {
            var plan = Plan(model, mix);
            Assert.Equal(DataType.F32, plan["layers.1.attention.kv_down.weight"]);
            Assert.Equal(DataType.F32, plan["layers.1.attention.k_up.weight"]);
            Assert.Equal(DataType.F32, plan["layers.1.attention.v_up.weight"]);
            Assert.NotEqual(DataType.F32, plan["layers.1.attention.q_down.weight"]);
        }

        var k = Plan(model, "Q4_K_M");
        Assert.Equal(DataType.Q8_0, k["layers.1.attention.o.weight"]);
        Assert.Equal(DataType.Q8_0, k["layers.1.attention.gate.weight"]);
        Assert.Equal(DataType.Q8_0, k["layers.0.linear_attention.out.weight"]);   // a delta layer's attn_output
        Assert.Equal(DataType.Q6_K, k["layers.1.attention.q_down.weight"]);
        Assert.Equal(DataType.Q6_K, k["layers.1.attention.kv_down.weight"]);
        Assert.Equal(DataType.Q6_K, k["layers.1.mlp.shared.up.weight"]);
        Assert.Equal(DataType.Q6_K, k["layers.0.linear_attention.q.weight"]);
        Assert.Equal(DataType.Q6_K, k["layers.0.linear_attention.gate.weight"]);   // ssm_g
        Assert.Equal(DataType.Q4_K, k["layers.1.mlp.gate.weight"]);
        Assert.Equal(DataType.F32, k["layers.0.linear_attention.write.weight"]);
        Assert.Equal(DataType.F32, k["layers.0.linear_attention.beta.weight"]);
        Assert.Equal(DataType.F32, k["layers.0.linear_attention.decay_down.weight"]);
        Assert.Equal(DataType.F32, k["layers.0.attention_hc.fn.weight"]);

        var low = Plan(model, "IQ4_XS");
        Assert.Equal(DataType.Q6_K, low["layers.1.attention.o.weight"]);
        Assert.Equal(DataType.Q6_K, low["layers.1.attention.q_up.weight"]);
        Assert.Equal(DataType.IQ4_XS, low["layers.0.linear_attention.q.weight"]);

        // Q4_0 is neither a Q4 / Q5 K mix nor a low one: no floor.
        Assert.Equal(DataType.Q4_0, Plan(model, "Q4_0")["layers.1.attention.o.weight"]);
    }

    [Fact]
    public void Delta_attention_output_is_attention_output_only_beside_separate_q_k_v()
    {
        // Q3_K_M raises attn_output to q4_k; a Gated DeltaNet ssm_out (no linear_attention.q) is "other" in llama.cpp.
        var delta = Plan(Model(null, "layers.0.linear_attention.q.weight", "layers.0.linear_attention.out.weight"), "Q3_K_M");
        Assert.Equal(DataType.Q4_K, delta["layers.0.linear_attention.out.weight"]);
        var gated = Plan(Model(null, "layers.0.linear_attention.qkv.weight", "layers.0.linear_attention.out.weight"), "Q3_K_M");
        Assert.Equal(DataType.Q3_K, gated["layers.0.linear_attention.out.weight"]);
    }

    [Fact]
    public void Muse_spark_raises_latent_projections_and_attention_gates_to_q8_0()
    {
        string[] names = ["layers.0.attention.gate.weight", "layers.0.mlp.latent_down.weight", "layers.0.mlp.latent_up.weight", "layers.0.attention.q.weight"];
        var plan = Plan(Model("muse-spark", names), "Q4_K_M");
        Assert.Equal(DataType.Q8_0, plan["layers.0.attention.gate.weight"]);
        Assert.Equal(DataType.Q8_0, plan["layers.0.mlp.latent_down.weight"]);
        Assert.Equal(DataType.Q8_0, plan["layers.0.mlp.latent_up.weight"]);
        Assert.Equal(DataType.Q4_K, plan["layers.0.attention.q.weight"]);
        Assert.Equal(DataType.Q4_K, Plan(Model("decoder", names), "Q4_K_M")["layers.0.attention.gate.weight"]);
    }

    [Fact]
    public void Generic_exclusions_follow_tensor_allows_quantization()
    {
        string[] kept = ["position_embedding.weight", "token_type_embedding.weight", "layers.0.altup.prediction_coefs.weight", "layers.0.laurel.left.weight",
            "layers.0.time_mix.decay_down.weight", "layers.0.time_mix.mix_up.2.weight", "encoder.layers.1.attention.relative_bias.weight",
            "layers.0.attention.block_indexer.q.weight", "layers.0.per_layer.model_projection.weight"];
        string[] quantized = ["layers.0.time_mix.key.weight", "layers.0.mlp.up.weight", "layers.0.attention_hc.fn.weight"];
        var plan = Plan(Model(null, [.. kept, .. quantized]), "q4_k", mix: false);
        foreach (var name in kept)
        {
            Assert.True(plan[name] == DataType.F32, name);
        }

        foreach (var name in quantized)
        {
            Assert.True(plan[name] == DataType.Q4_K, name);
        }
    }

    [Fact]
    public void Indexer_k_is_kept_for_projection_indexers_and_quantized_for_dsa_indexers()
    {
        // Qwen3.5-style indexer.q_proj / k_proj: both kept. A DSA indexer (indexer.attn_q_b / attn_k) outside Kimi K3.1 / GLM-5-Next: quantized.
        var projection = Plan(Model(null, "layers.0.attention.indexer.q.weight", "layers.0.attention.indexer.k.weight"), "q4_k", mix: false);
        Assert.Equal(DataType.F32, projection["layers.0.attention.indexer.k.weight"]);
        var dsa = Plan(Model("deepseek32", "layers.0.attention.indexer.q_up.weight", "layers.0.attention.indexer.k.weight"), "q4_k", mix: false);
        Assert.Equal(DataType.Q4_K, dsa["layers.0.attention.indexer.k.weight"]);
        Assert.Equal(DataType.Q4_K, dsa["layers.0.attention.indexer.q_up.weight"]);
        var kimi = Plan(Model("kimi_k31", "layers.0.attention.indexer.q_up.weight", "layers.0.attention.indexer.k.weight"), "q4_k", mix: false);
        Assert.Equal(DataType.F32, kimi["layers.0.attention.indexer.k.weight"]);
    }

    [Fact]
    public void Dsa_indexer_k_takes_the_attention_k_rules()
    {
        // llama.cpp's tensor_get_category finds "attn_k.weight" in blk.N.indexer.attn_k.weight (#346): attention k, so IQ3_XS lowers it to
        // iq3_xxs (and 8 experts would raise it to q8_0, as on the tiny glm-dsa model) while indexer.attn_q_b keeps the mix type.
        var names = new[] { "layers.0.attention.indexer.q_up.weight", "layers.0.attention.indexer.k.weight", "layers.0.attention.k.weight" };
        foreach (var arch in new[] { "deepseek32", "glm-dsa" })
        {
            var plan = Plan(Model(arch, names), "IQ3_XS");
            Assert.Equal(DataType.IQ3_XXS, plan["layers.0.attention.indexer.k.weight"]);
            Assert.Equal(DataType.IQ3_XXS, plan["layers.0.attention.k.weight"]);
            Assert.Equal(DataType.IQ3_S, plan["layers.0.attention.indexer.q_up.weight"]);
        }

        Assert.Equal(WeightCategory.AttentionK, QuantizationMixModel.CategoryOf("layers.3.attention.indexer.k.weight"));
        Assert.Equal(WeightCategory.Other, QuantizationMixModel.CategoryOf("layers.3.attention.indexer.q_up.weight"));
    }

    [Fact]
    public void Low_bit_iq_ffn_down_rule_counts_tensors_not_layers()
    {
        // 16 layers: n_ffn_down / 8 = 2. With a shared expert per layer the third ffn_down tensor (layer 1's mlp.down) is past it.
        var names = Enumerable.Range(0, 16).SelectMany(l => new[] { $"layers.{l}.mlp.down.weight", $"layers.{l}.mlp.shared.down.weight" }).ToArray();
        var plan = Plan(Model(null, names), "IQ2_M");
        Assert.Equal(DataType.IQ3_S, plan["layers.0.mlp.down.weight"]);
        Assert.Equal(DataType.IQ3_S, plan["layers.0.mlp.shared.down.weight"]);
        Assert.Equal(DataType.IQ2_S, plan["layers.1.mlp.down.weight"]);
    }
}
