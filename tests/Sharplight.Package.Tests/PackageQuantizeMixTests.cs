using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>
/// llama.cpp mixes (<see cref="QuantizationMix"/>) and importance matrices in <see cref="PackageQuantizer"/>: the per-weight types of
/// llama_tensor_get_type on canonical names, and importance vectors reaching the encoder per weight and per expert.
/// </summary>
public class PackageQuantizeMixTests
{
    private const int Hidden = 256;
    private const int Ffn = 512;
    private const int Vocab = 32;

    private static float[] Random(int n, int seed)
    {
        var rng = new Random(seed);
        return [.. Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1))];
    }

    private static WeightInfo F32(string name, Shape shape, int seed)
        => new() { Name = name, Type = DataType.F32, Shape = shape, Source = new BytesSource(MemoryMarshal.AsBytes(Random((int)shape.Elements(), seed).AsSpan()).ToArray()) };

    /// <summary>
    /// A decoder-shaped graph of <paramref name="layers"/> layers (q / k / v / o, gate / up / down, a MoE router and <paramref name="experts"/>
    /// stacked experts when non-zero) with a tied or separate output head; only the weight names, shapes and uses matter.
    /// </summary>
    private static ModelDefinition Decoder(int layers, bool tied, int experts = 0, int kvRows = Hidden / 2)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        int seed = 1;
        void Add(string name, Shape shape) => weights[name] = F32(name, shape, seed++);
        Add("token_embedding.weight", new Shape(Vocab, Hidden));
        if (!tied)
        {
            Add("lm_head.weight", new Shape(Vocab, Hidden));
        }

        for (int l = 0; l < layers; l++)
        {
            string p = $"layers.{l}.";
            Add(p + "attention.q.weight", new Shape(Hidden, Hidden));
            Add(p + "attention.k.weight", new Shape(kvRows, Hidden));
            Add(p + "attention.v.weight", new Shape(kvRows, Hidden));
            Add(p + "attention.o.weight", new Shape(Hidden, Hidden));
            if (experts > 0)
            {
                Add(p + "mlp.router.weight", new Shape(experts, Hidden));
                Add(p + "mlp.experts.down.weight", new Shape(experts, Hidden, Ffn));
            }
            else
            {
                Add(p + "mlp.gate.weight", new Shape(Ffn, Hidden));
                Add(p + "mlp.up.weight", new Shape(Ffn, Hidden));
                Add(p + "mlp.down.weight", new Shape(Hidden, Ffn));
            }
        }

        var b = new GraphBuilder("decode", n => weights.GetValueOrDefault(n));
        var ids = b.Input("ids", InputRole.TokenIds, DataType.I32, new Shape(Dim.Sym("T")));
        var picks = experts > 0 ? b.Input("experts", InputRole.Other, DataType.I32, new Shape(Dim.Sym("T"), 2)) : null;
        var x = b.Gather(b.Weight("token_embedding.weight"), ids);
        int outputs = 0;
        for (int l = 0; l < layers; l++)
        {
            string p = $"layers.{l}.";
            b.Output($"kv{outputs++}", b.Add(b.MatMul(x, b.Weight(p + "attention.k.weight")), b.MatMul(x, b.Weight(p + "attention.v.weight"))));
            x = b.Add(x, b.MatMul(b.MatMul(x, b.Weight(p + "attention.q.weight")), b.Weight(p + "attention.o.weight")));
            if (experts > 0)
            {
                b.Output($"router{outputs++}", b.MatMul(x, b.Weight(p + "mlp.router.weight")));
                var h = b.Concat(-1, x, x);
                b.Output($"experts{outputs++}", b.Emit1("MatMulId", [h, b.Weight(p + "mlp.experts.down.weight"), picks!], null, $"moe{l}"));
            }
            else
            {
                var h = b.Mul(b.MatMul(x, b.Weight(p + "mlp.gate.weight")), b.MatMul(x, b.Weight(p + "mlp.up.weight")));
                x = b.Add(x, b.MatMul(h, b.Weight(p + "mlp.down.weight")));
            }
        }

        b.Output("logits", b.MatMul(x, b.Weight(tied ? "token_embedding.weight" : "lm_head.weight")));
        return new ModelDefinition
        {
            Architecture = "test_arch",
            Name = "tiny-decoder",
            Weights = weights,
            Graphs = new Dictionary<string, ComputeGraph> { ["decode"] = b.Build() },
            Properties = new Dictionary<string, object>(),
        };
    }

    private static Dictionary<string, WeightQuantizeDecision> Plan(ModelDefinition definition, string mix, Action<PackageQuantizeOptions>? configure = null)
    {
        var m = QuantizationMix.TryGet(mix)!;
        var options = new PackageQuantizeOptions { Type = m.Type, Mix = m, Requantizer = CpuWeightRequantizer.Instance };
        configure?.Invoke(options);
        return PackageQuantizer.Plan(definition, options).ToDictionary(d => d.Name);
    }

    [Fact]
    public void FindsMixesByLlamaCppName()
    {
        Assert.Equal(DataType.Q4_K, QuantizationMix.TryGet("q4_k_m")!.Type);
        Assert.Equal(DataType.Q3_K, QuantizationMix.TryGet("Q3_K_L")!.Type);
        Assert.Equal(DataType.IQ4_XS, QuantizationMix.TryGet("IQ4_XS")!.Type);
        Assert.Null(QuantizationMix.TryGet("Q4_K"));
        Assert.True(QuantizationMix.TryGet("Q2_K_S")!.RequiresImportance);
    }

    [Fact]
    public void Q4_K_M_raises_attention_v_and_ffn_down_in_llama_cpp_layers()
    {
        // n = 8 layers: use_more_bits is true for layers 0 (first eighth), 7 (last eighth), 3 and 6 (every third in between).
        var plan = Plan(Decoder(8, tied: true), "Q4_K_M");
        int[] more = [0, 3, 6, 7];
        for (int l = 0; l < 8; l++)
        {
            var expected = more.Contains(l) ? DataType.Q6_K : DataType.Q4_K;
            Assert.Equal(expected, plan[$"layers.{l}.attention.v.weight"].To);
            Assert.Equal(expected, plan[$"layers.{l}.mlp.down.weight"].To);
            Assert.Equal(DataType.Q4_K, plan[$"layers.{l}.attention.q.weight"].To);
            Assert.Equal(DataType.Q4_K, plan[$"layers.{l}.attention.k.weight"].To);
            Assert.Equal(DataType.Q4_K, plan[$"layers.{l}.attention.o.weight"].To);
            Assert.Equal(DataType.Q4_K, plan[$"layers.{l}.mlp.up.weight"].To);
            Assert.Equal(DataType.Q4_K, plan[$"layers.{l}.mlp.gate.weight"].To);
        }

        // The tied embedding table is the output head: q6_k.
        Assert.Equal(DataType.Q6_K, plan["token_embedding.weight"].To);
        Assert.Contains("Q4_K_M", plan["layers.0.attention.v.weight"].Reason);
    }

    [Fact]
    public void Untied_models_keep_the_embedding_table_at_the_base_type()
    {
        var plan = Plan(Decoder(4, tied: false), "Q5_K_M");
        Assert.Equal(DataType.Q6_K, plan["lm_head.weight"].To);
        Assert.Equal(DataType.Q5_K, plan["token_embedding.weight"].To);
        var explicitTypes = Plan(Decoder(4, tied: false), "Q5_K_M", o =>
        {
            o.OutputType = DataType.Q8_0;
            o.TokenEmbeddingType = DataType.Q4_0;
        });
        Assert.Equal(DataType.Q8_0, explicitTypes["lm_head.weight"].To);
        Assert.Equal(DataType.Q4_0, explicitTypes["token_embedding.weight"].To);
    }

    [Fact]
    public void Q3_K_M_and_Q2_K_follow_llama_cpp()
    {
        var q3 = Plan(Decoder(32, tied: false), "Q3_K_M");
        Assert.Equal(DataType.Q5_K, q3["layers.0.attention.v.weight"].To);
        Assert.Equal(DataType.Q5_K, q3["layers.1.attention.v.weight"].To);
        Assert.Equal(DataType.Q4_K, q3["layers.2.attention.v.weight"].To);
        // ffn_down: q5_k below n/16 = 2 layers, then q4_k (not Falcon).
        Assert.Equal(DataType.Q5_K, q3["layers.1.mlp.down.weight"].To);
        Assert.Equal(DataType.Q4_K, q3["layers.2.mlp.down.weight"].To);
        Assert.Equal(DataType.Q4_K, q3["layers.5.attention.o.weight"].To);
        Assert.Equal(DataType.Q3_K, q3["layers.5.attention.q.weight"].To);
        Assert.Equal(DataType.Q3_K, q3["token_embedding.weight"].To);

        // Q2_K: attn_v at q3_k with fewer than 4 query heads per kv head (here 2), at q4_k with 4.
        var q2 = Plan(Decoder(8, tied: false), "Q2_K");
        Assert.Equal(DataType.Q3_K, q2["layers.0.attention.v.weight"].To);
        Assert.Equal(DataType.Q3_K, q2["layers.0.mlp.down.weight"].To);
        Assert.Equal(DataType.Q3_K, q2["layers.0.attention.o.weight"].To);
        Assert.Equal(DataType.Q2_K, q2["layers.0.mlp.up.weight"].To);
        var gqa4 = Plan(Decoder(8, tied: false, kvRows: Hidden / 4), "Q2_K");
        Assert.Equal(DataType.Q4_K, gqa4["layers.0.attention.v.weight"].To);
    }

    [Fact]
    public void Eight_expert_models_keep_attention_k_v_at_q8_0_and_routers_as_they_are()
    {
        var plan = Plan(Decoder(4, tied: false, experts: 8), "Q4_K_M");
        Assert.Equal(DataType.Q8_0, plan["layers.1.attention.v.weight"].To);
        Assert.Equal(DataType.Q8_0, plan["layers.1.attention.k.weight"].To);
        Assert.Equal(DataType.Q5_K, plan["layers.1.attention.o.weight"].To);
        Assert.False(plan["layers.1.mlp.router.weight"].Converted);
        // Routers are kept without a mix too (as llama-quantize --pure), unless an override names them.
        var pure = PackageQuantizer.Plan(Decoder(4, tied: false, experts: 8), new PackageQuantizeOptions { Type = DataType.Q8_0, Requantizer = CpuWeightRequantizer.Instance })
            .ToDictionary(d => d.Name);
        Assert.False(pure["layers.1.mlp.router.weight"].Converted);
        var named = new PackageQuantizeOptions { Type = DataType.Q8_0, Requantizer = CpuWeightRequantizer.Instance };
        named.Overrides.Add((new Regex(@"router"), DataType.Q8_0));
        Assert.Equal(DataType.Q8_0, PackageQuantizer.Plan(Decoder(4, tied: false, experts: 8), named).Single(d => d.Name == "layers.1.mlp.router.weight").To);
    }

    [Fact]
    public void Overrides_win_over_mix_rules()
    {
        var plan = Plan(Decoder(8, tied: true), "Q4_K_M", o => o.Overrides.Add((new Regex(@"attention\.v"), DataType.Q8_0)));
        Assert.Equal(DataType.Q8_0, plan["layers.1.attention.v.weight"].To);
        Assert.Equal(DataType.Q8_0, plan["layers.0.attention.v.weight"].To);
    }

    [Fact]
    public void Q2_K_S_needs_an_importance_matrix()
    {
        using var tmp = new TempDir();
        var p = tmp.File("tiny.slm");
        ModelPackage.Save(p, Decoder(2, tied: true), []);
        var mix = QuantizationMix.TryGet("Q2_K_S")!;
        Assert.Throws<InvalidOperationException>(() => PackageQuantizer.Quantize(p, tmp.File("out.slm"),
            new PackageQuantizeOptions { Type = mix.Type, Mix = mix, Requantizer = CpuWeightRequantizer.Instance }));
    }

    [Fact]
    public void Importance_vectors_reach_the_encoder_per_weight_and_per_expert()
    {
        var definition = Decoder(2, tied: false, experts: 4);
        var importance = new Dictionary<string, float[]>(StringComparer.Ordinal)
        {
            ["layers.0.attention.q.weight"] = [.. Random(Hidden, 100).Select(v => v * v + 1e-3f)],
            ["layers.0.mlp.experts.down.weight"] = [.. Random(4 * Ffn, 101).Select(v => v * v * 10)],
        };
        using var tmp = new TempDir();
        var p = tmp.File("tiny.slm");
        var q = tmp.File("tiny-q4k.slm");
        ModelPackage.Save(p, definition, []);
        var options = new PackageQuantizeOptions { Type = DataType.Q4_K, Requantizer = CpuWeightRequantizer.Instance, Importance = importance };
        var result = PackageQuantizer.Quantize(p, q, options);
        Assert.Contains("imatrix", result.Weights.Single(w => w.Name == "layers.0.attention.q.weight").Reason);
        Assert.DoesNotContain("imatrix", result.Weights.Single(w => w.Name == "layers.1.attention.q.weight").Reason);

        using var file = new PackageFile(q);
        var requantizer = CpuWeightRequantizer.Instance;
        byte[] Stored(string name)
        {
            var w = file.Definition.Weights[name];
            var bytes = new byte[w.ByteSize];
            w.Source.Read(0, bytes);
            return bytes;
        }

        byte[] Expected(string name, long rows, long k, ReadOnlySpan<float> vector)
        {
            var w = definition.Weights[name];
            var src = new byte[w.ByteSize];
            w.Source.Read(0, src);
            var dst = new byte[rows * DataType.Q4_K.ByteSize(k)];
            requantizer.Convert(DataType.F32, src, DataType.Q4_K, dst, rows, k, vector);
            return dst;
        }

        Assert.Equal(Expected("layers.0.attention.q.weight", Hidden, Hidden, importance["layers.0.attention.q.weight"]), Stored("layers.0.attention.q.weight"));
        Assert.NotEqual(Expected("layers.0.attention.q.weight", Hidden, Hidden, default), Stored("layers.0.attention.q.weight"));
        Assert.Equal(Expected("layers.1.attention.q.weight", Hidden, Hidden, default), Stored("layers.1.attention.q.weight"));

        // Each expert's rows are encoded with its own vector.
        var experts = Stored("layers.0.mlp.experts.down.weight");
        var src = new byte[definition.Weights["layers.0.mlp.experts.down.weight"].ByteSize];
        definition.Weights["layers.0.mlp.experts.down.weight"].Source.Read(0, src);
        long expertIn = (long)Hidden * Ffn * 4;
        long expertOut = Hidden * DataType.Q4_K.ByteSize(Ffn);
        for (int e = 0; e < 4; e++)
        {
            var dst = new byte[expertOut];
            requantizer.Convert(DataType.F32, src.AsSpan((int)(e * expertIn), (int)expertIn), DataType.Q4_K, dst, Hidden, Ffn,
                importance["layers.0.mlp.experts.down.weight"].AsSpan(e * Ffn, Ffn));
            Assert.Equal(dst, experts.AsSpan((int)(e * expertOut), (int)expertOut).ToArray());
        }

        // A wrong-sized entry is an error, as in llama-quantize.
        options.Importance = new Dictionary<string, float[]>(StringComparer.Ordinal) { ["layers.0.attention.q.weight"] = new float[Hidden + 1] };
        Assert.Throws<InvalidDataException>(() => PackageQuantizer.Quantize(p, tmp.File("bad.slm"), options));
    }
}
