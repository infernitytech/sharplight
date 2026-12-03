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
    /// stacked experts when non-zero) with a tied or separate output head, the last <paramref name="mtpLayers"/> of them named as NextN
    /// blocks (<c>mtp.layers.N.</c>); only the weight names, shapes and uses matter.
    /// </summary>
    private static ModelDefinition Decoder(int layers, bool tied, int experts = 0, int kvRows = Hidden / 2, int mtpLayers = 0)
    {
        string Prefix(int l) => l < layers - mtpLayers ? $"layers.{l}." : $"mtp.layers.{l - (layers - mtpLayers)}.";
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
            string p = Prefix(l);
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
            string p = Prefix(l);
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
    public void NextN_blocks_are_the_last_llama_cpp_layers()
    {
        // 7 trunk layers and one NextN block are llama.cpp's blk.0-7 with n_layer_all = 8: use_more_bits for 0, 3, 6 and 7 (the NextN
        // block), not the 0 / 2 / 5 / 6 of a 7-layer count with the NextN block as the first layer.
        var plan = Plan(Decoder(8, tied: true, mtpLayers: 1), "Q4_K_M");
        int[] more = [0, 3, 6];
        for (int l = 0; l < 7; l++)
        {
            var expected = more.Contains(l) ? DataType.Q6_K : DataType.Q4_K;
            Assert.Equal(expected, plan[$"layers.{l}.attention.v.weight"].To);
            Assert.Equal(expected, plan[$"layers.{l}.mlp.down.weight"].To);
        }

        Assert.Equal(DataType.Q6_K, plan["mtp.layers.0.attention.v.weight"].To);
        Assert.Equal(DataType.Q6_K, plan["mtp.layers.0.mlp.down.weight"].To);
        Assert.Equal(DataType.Q4_K, plan["mtp.layers.0.mlp.up.weight"].To);

        // Q3_K_M raises the first two attention.v in llama order: the trunk's, not the NextN block's.
        var q3 = Plan(Decoder(8, tied: true, mtpLayers: 1), "Q3_K_M");
        Assert.Equal(DataType.Q5_K, q3["layers.0.attention.v.weight"].To);
        Assert.Equal(DataType.Q5_K, q3["layers.1.attention.v.weight"].To);
        Assert.Equal(DataType.Q4_K, q3["mtp.layers.0.attention.v.weight"].To);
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

    /// <summary>
    /// Product weights with rows of <paramref name="columns"/> (GLM-5-Next's tiny <c>attn_q_b</c> has 48): one f32, one bf16, one f16
    /// and an f32 one an override names.
    /// </summary>
    private static ModelDefinition UnusualRows(int columns)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        WeightInfo Typed(string name, DataType type, int seed)
        {
            var f = Random(64 * columns, seed);
            byte[] bytes = type == DataType.F32 ? MemoryMarshal.AsBytes(f.AsSpan()).ToArray() : new byte[type.ByteSize(64L * columns)];
            if (type != DataType.F32)
            {
                CpuWeightRequantizer.Instance.Convert(DataType.F32, MemoryMarshal.AsBytes(f.AsSpan()), type, bytes, 64, columns);
            }

            return new WeightInfo { Name = name, Type = type, Shape = new Shape(64, columns), Source = new BytesSource(bytes) };
        }

        weights["f32.weight"] = Typed("f32.weight", DataType.F32, 1);
        weights["bf16.weight"] = Typed("bf16.weight", DataType.BF16, 2);
        weights["f16.weight"] = Typed("f16.weight", DataType.F16, 3);
        weights["named.weight"] = Typed("named.weight", DataType.F32, 4);
        var b = new GraphBuilder("decode", n => weights.GetValueOrDefault(n));
        var x = b.Input("x", InputRole.Other, DataType.F32, new Shape(Dim.Sym("T"), columns));
        foreach (var name in weights.Keys)
        {
            b.Output(name.Replace(".weight", "", StringComparison.Ordinal), b.MatMul(x, b.Weight(name)));
        }

        return new ModelDefinition
        {
            Architecture = "test_arch",
            Name = "unusual-rows",
            Weights = weights,
            Graphs = new Dictionary<string, ComputeGraph> { ["decode"] = b.Build() },
            Properties = new Dictionary<string, object>(),
        };
    }

    [Theory]
    [InlineData("q8_0", 48)]
    [InlineData("Q4_K_M", 48)]
    [InlineData("q6_k", 48)]
    [InlineData("q4_0", 80)]
    public void Rows_that_fit_no_block_nor_fallback_become_f16_as_in_llama_cpp(string type, int columns)
    {
        var mix = QuantizationMix.TryGet(type);
        var options = new PackageQuantizeOptions
        {
            Type = mix?.Type ?? DataType.Get(type),
            Mix = mix,
            Requantizer = CpuWeightRequantizer.Instance,
        };
        options.Overrides.Add((new Regex(@"^named\."), DataType.Q8_0));
        var plan = PackageQuantizer.Plan(UnusualRows(columns), options).ToDictionary(d => d.Name);

        // llama.cpp's tensor_type_fallback: "must use F16 due to unusual shape".
        Assert.Equal(DataType.F16, plan["f32.weight"].To);
        Assert.Contains($"f16 for rows of {columns}", plan["f32.weight"].Reason);

        // bf16 stays bf16 (llama.cpp's f16 can overflow), f16 is already there, and an explicit override keeps the source.
        Assert.Equal(DataType.BF16, plan["bf16.weight"].To);
        Assert.Equal(DataType.F16, plan["f16.weight"].To);
        Assert.Equal(DataType.F32, plan["named.weight"].To);
        Assert.Contains("do not hold whole", plan["named.weight"].Reason);
    }

    [Fact]
    public void Rows_that_fit_the_fallback_still_take_it()
    {
        // 96 columns: no Q4_K super-block, but whole Q5_0 blocks (llama.cpp's fallback_type_for).
        var plan = PackageQuantizer.Plan(UnusualRows(96), new PackageQuantizeOptions { Type = DataType.Q4_K, Requantizer = CpuWeightRequantizer.Instance })
            .ToDictionary(d => d.Name);
        Assert.Equal(DataType.Q5_0, plan["f32.weight"].To);
        Assert.Equal(DataType.Q5_0, plan["bf16.weight"].To);
    }

    [Fact]
    public void Q2_K_S_needs_an_importance_matrix()
    {
        using var tmp = new TempDir();
        var p = tmp.File("tiny.slm");
        ModelPackage.Save(p, Decoder(2, tied: true), [], cancellationToken: TestContext.Current.CancellationToken);
        var mix = QuantizationMix.TryGet("Q2_K_S")!;
        Assert.Throws<InvalidOperationException>(() => TestHost.Packages.Quantize(p, tmp.File("out.slm"), new PackageQuantizeOptions { Type = mix.Type, Mix = mix, Requantizer = CpuWeightRequantizer.Instance }, cancellationToken: TestContext.Current.CancellationToken));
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
        ModelPackage.Save(p, definition, [], cancellationToken: TestContext.Current.CancellationToken);
        var options = new PackageQuantizeOptions { Type = DataType.Q4_K, Requantizer = CpuWeightRequantizer.Instance, Importance = importance };
        var result = TestHost.Packages.Quantize(p, q, options, cancellationToken: TestContext.Current.CancellationToken);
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
        Assert.Throws<InvalidDataException>(() => TestHost.Packages.Quantize(p, tmp.File("bad.slm"), options, cancellationToken: TestContext.Current.CancellationToken));
    }

    /// <summary>Importance vectors (squared values plus a floor, like mean squared activations) for every product weight of <paramref name="definition"/>.</summary>
    private static Dictionary<string, float[]> FullImportance(ModelDefinition definition)
    {
        var importance = new Dictionary<string, float[]>(StringComparer.Ordinal);
        int seed = 500;
        foreach (var w in definition.Weights.Values)
        {
            if (w.Name.StartsWith("layers.", StringComparison.Ordinal) && !w.Name.EndsWith(".router.weight", StringComparison.Ordinal))
            {
                long k = w.Shape[-1].Fixed;
                long slices = w.Shape.Rank >= 3 ? w.Shape[0].Fixed : 1;
                importance[w.Name] = [.. Random((int)(k * slices), seed++).Select(v => v * v + 1e-3f)];
            }
        }

        return importance;
    }

    [Fact]
    public void Low_bit_iq_mixes_follow_llama_cpp()
    {
        // IQ2_M (base iq2_s): its own branch: attn_v / attn_output / the first eighth of ffn_down at iq3_s (gqa 2, no experts), the tied
        // head at q5_k. IQ2_S has base iq2_xs.
        var m2 = Plan(Decoder(16, tied: true), "IQ2_M", o => o.Importance = FullImportance(Decoder(16, tied: true)));
        Assert.Equal(DataType.IQ3_S, m2["layers.5.attention.v.weight"].To);
        Assert.Equal(DataType.IQ3_S, m2["layers.5.attention.o.weight"].To);
        Assert.Equal(DataType.IQ3_S, m2["layers.1.mlp.down.weight"].To);
        Assert.Equal(DataType.IQ2_S, m2["layers.2.mlp.down.weight"].To);
        Assert.Equal(DataType.IQ2_S, m2["layers.2.attention.q.weight"].To);
        Assert.Equal(DataType.Q5_K, m2["token_embedding.weight"].To);
        Assert.Equal(DataType.IQ2_XS, QuantizationMix.TryGet("IQ2_S")!.Type);

        // IQ1_S: attn_output at iq2_xxs, attn_v / ffn_down (first eighth) at q2_k, an untied embedding table at q2_k; gqa 4 → attn_v q4_k.
        var m1 = Plan(Decoder(8, tied: false, kvRows: Hidden / 4), "IQ1_S");
        Assert.Equal(DataType.IQ2_XXS, m1["layers.3.attention.o.weight"].To);
        Assert.Equal(DataType.Q4_K, m1["layers.3.attention.v.weight"].To);
        Assert.Equal(DataType.Q2_K, m1["layers.0.mlp.down.weight"].To);
        Assert.Equal(DataType.IQ1_S, m1["layers.1.mlp.down.weight"].To);
        Assert.Equal(DataType.Q2_K, m1["token_embedding.weight"].To);
        Assert.Equal(DataType.Q5_K, m1["lm_head.weight"].To);
    }

    [Fact]
    public void Iq3_mixes_follow_llama_cpp()
    {
        // IQ3_XS (base iq3_s): q / k at iq3_xxs, gate / up at iq3_xxs between the first and last eighth.
        var xs = Plan(Decoder(16, tied: true), "IQ3_XS");
        Assert.Equal(DataType.IQ3_XXS, xs["layers.0.attention.q.weight"].To);
        Assert.Equal(DataType.IQ3_XXS, xs["layers.0.attention.k.weight"].To);
        Assert.Equal(DataType.IQ3_S, xs["layers.1.mlp.up.weight"].To);
        Assert.Equal(DataType.IQ3_XXS, xs["layers.2.mlp.up.weight"].To);
        Assert.Equal(DataType.IQ3_XXS, xs["layers.13.mlp.gate.weight"].To);
        Assert.Equal(DataType.IQ3_S, xs["layers.14.mlp.gate.weight"].To);

        // IQ3_XXS: q / k at iq2_s, attn_output at iq3_s; without an importance matrix attn_v at iq3_s and ffn_down at q4_k / q3_k.
        var xxs = Plan(Decoder(16, tied: true), "IQ3_XXS");
        Assert.Equal(DataType.IQ2_S, xxs["layers.4.attention.q.weight"].To);
        Assert.Equal(DataType.IQ3_S, xxs["layers.4.attention.o.weight"].To);
        Assert.Equal(DataType.IQ3_S, xxs["layers.4.attention.v.weight"].To);
        Assert.Equal(DataType.Q4_K, xxs["layers.1.mlp.down.weight"].To);
        Assert.Equal(DataType.Q3_K, xxs["layers.2.mlp.down.weight"].To);
        var withMatrix = Plan(Decoder(16, tied: true), "IQ3_XXS", o => o.Importance = FullImportance(Decoder(16, tied: true)));
        Assert.Equal(DataType.IQ3_XXS, withMatrix["layers.4.attention.v.weight"].To);
        Assert.Equal(DataType.IQ3_XXS, withMatrix["layers.2.mlp.down.weight"].To);

        // IQ3_M: attn_v / attn_output at q4_k, ffn_down at q4_k in the first eighth.
        var m = Plan(Decoder(16, tied: true), "IQ3_M");
        Assert.Equal(DataType.Q4_K, m["layers.9.attention.v.weight"].To);
        Assert.Equal(DataType.Q4_K, m["layers.9.attention.o.weight"].To);
        Assert.Equal(DataType.Q4_K, m["layers.1.mlp.down.weight"].To);
        Assert.Equal(DataType.IQ3_S, m["layers.2.mlp.down.weight"].To);
    }

    [Fact]
    public void Seventy_b_rule_needs_80_layers_and_grouped_heads()
    {
        // Q3_K_S keeps attn_v at q3_k, except in llama.cpp's LLM_TYPE_70B (80 layers, n_head != n_head_kv), where it is q5_k.
        var gqa = Plan(Decoder(80, tied: false), "Q3_K_S");
        Assert.Equal(DataType.Q5_K, gqa["layers.40.attention.v.weight"].To);
        Assert.Equal(DataType.Q3_K, Plan(Decoder(79, tied: false), "Q3_K_S")["layers.40.attention.v.weight"].To);
        Assert.Equal(DataType.Q3_K, Plan(Decoder(80, tied: false, kvRows: Hidden), "Q3_K_S")["layers.40.attention.v.weight"].To);
    }

    [Fact]
    public void Very_low_bit_weights_need_importance_data()
    {
        using var tmp = new TempDir();
        var definition = Decoder(2, tied: true);
        var p = tmp.File("tiny.slm");
        ModelPackage.Save(p, definition, [], cancellationToken: TestContext.Current.CancellationToken);
        var mix = QuantizationMix.TryGet("IQ2_XXS")!;
        Assert.True(mix.RequiresImportance);
        Assert.False(QuantizationMix.TryGet("IQ3_S")!.RequiresImportance);
        var options = new PackageQuantizeOptions { Type = mix.Type, Mix = mix, Requantizer = CpuWeightRequantizer.Instance };
        Assert.Throws<InvalidOperationException>(() => TestHost.Packages.Quantize(p, tmp.File("out.slm"), options, cancellationToken: TestContext.Current.CancellationToken));

        // A dry run lists the plan (as llama-quantize --dry-run) and logs the weights that would need data.
        var log = new List<string>();
        options.DryRun = true;
        var dry = TestHost.Packages.Quantize(p, tmp.File("out.slm"), options, new SyncProgress<PackageProgress>(update => log.Add(update.Message)), TestContext.Current.CancellationToken);
        Assert.Equal(DataType.IQ2_XXS, dry.Weights.Single(w => w.Name == "layers.0.attention.q.weight").To);
        Assert.Contains(log, l => l.Contains("need importance matrix data", StringComparison.Ordinal));

        // A matrix without an entry for one of them is refused too; the tied head (q5_k) needs none.
        options.DryRun = false;
        var importance = FullImportance(definition);
        importance.Remove("layers.1.mlp.up.weight");
        options.Importance = importance;
        var error = Assert.Throws<InvalidOperationException>(() => TestHost.Packages.Quantize(p, tmp.File("out.slm"), options, cancellationToken: TestContext.Current.CancellationToken));
        Assert.Contains("layers.1.mlp.up.weight", error.Message, StringComparison.Ordinal);

        // A plain (--pure) iq2_xs target needs the data as well; with it the package is written and decodes.
        options.Importance = FullImportance(definition);
        var result = TestHost.Packages.Quantize(p, tmp.File("iq2m.slm"), options, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(DataType.IQ2_XXS, result.Weights.Single(w => w.Name == "layers.1.mlp.up.weight").To);
        var pure = new PackageQuantizeOptions { Type = DataType.IQ2_XS, Requantizer = CpuWeightRequantizer.Instance };
        Assert.Throws<InvalidOperationException>(() => TestHost.Packages.Quantize(p, tmp.File("pure.slm"), pure, cancellationToken: TestContext.Current.CancellationToken));
    }
}
