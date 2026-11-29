using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>
/// <see cref="QuantizationMix"/> (llama.cpp's file-type rules on canonical weight names) and importance matrices in
/// <see cref="PackageQuantizer"/>. The rules themselves are checked byte for byte against llama-quantize on real models (#245); these
/// cases pin the per-layer choices on a small synthetic decoder.
/// </summary>
public class QuantizationMixTests
{
    private const int Width = 256;
    private const int Layers = 8;
    private const int Vocab = 32;

    private static WeightInfo F32(string name, Shape shape, int seed)
    {
        var rng = new Random(seed);
        var values = Enumerable.Range(0, (int)shape.Elements()).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        return new() { Name = name, Type = DataType.F32, Shape = shape, Source = new BytesSource(MemoryMarshal.AsBytes(values.AsSpan()).ToArray()) };
    }

    /// <summary>A decoder-shaped chain of products over canonical weight names (q, k, v, o, gate, up, down per layer, a router).</summary>
    private static ModelDefinition Decoder(bool tied, int kvHeads = 8, int experts = 0)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        int seed = 1;
        weights["token_embedding.weight"] = F32("token_embedding.weight", new Shape(Vocab, Width), seed++);
        string[] products = ["attention.q", "attention.k", "attention.v", "attention.o", "mlp.gate", "mlp.up", "mlp.down", "mlp.router"];
        for (int l = 0; l < Layers; l++)
        {
            foreach (var p in products)
            {
                var name = $"layers.{l}.{p}.weight";
                weights[name] = F32(name, new Shape(Width, Width), seed++);
            }
        }

        if (!tied)
        {
            weights["lm_head.weight"] = F32("lm_head.weight", new Shape(Vocab, Width), seed++);
        }

        var b = new GraphBuilder("decode", n => weights.GetValueOrDefault(n));
        var ids = b.Input("ids", InputRole.TokenIds, DataType.I32, new Shape(Dim.Sym("T")));
        var h = b.Gather(b.Weight("token_embedding.weight"), ids);
        for (int l = 0; l < Layers; l++)
        {
            foreach (var p in products)
            {
                h = b.MatMul(h, b.Weight($"layers.{l}.{p}.weight"));
            }
        }

        b.Output("logits", b.MatMul(h, b.Weight(tied ? "token_embedding.weight" : "lm_head.weight")));
        var metadata = new Dictionary<string, object>
        {
            ["decoder.attention.head_count"] = 16,
            ["decoder.attention.kv_head_count"] = kvHeads,
        };
        if (experts > 0)
        {
            metadata["decoder.moe.expert_count"] = experts;
        }

        return new ModelDefinition
        {
            Architecture = "decoder",
            Weights = weights,
            Graphs = new Dictionary<string, ComputeGraph> { ["decode"] = b.Build() },
            Properties = new Dictionary<string, object> { ["n_layer"] = Layers },
            SourceMetadata = metadata,
        };
    }

    private static Dictionary<string, DataType> Plan(ModelDefinition definition, string mix, IReadOnlyDictionary<string, float[]>? importance = null)
    {
        var m = QuantizationMix.TryGet(mix)!;
        var options = new PackageQuantizeOptions { Type = m.DefaultType, Mix = m, Requantizer = CpuWeightRequantizer.Instance, Importance = importance };
        return PackageQuantizer.Plan(definition, options).ToDictionary(d => d.Name, d => d.To);
    }

    private static DataType At(Dictionary<string, DataType> plan, int layer, string weight) => plan[$"layers.{layer}.{weight}.weight"];

    [Fact]
    public void Q4KMRaisesHeadAndHalfTheValueAndDownLayers()
    {
        var plan = Plan(Decoder(tied: false), "q4_k_m");

        Assert.Equal(DataType.Q6_K, plan["lm_head.weight"]);
        Assert.Equal(DataType.Q4_K, plan["token_embedding.weight"]);
        // use_more_bits(i, 8): i < 1, i >= 7, (i - 1) % 3 == 2.
        int[] more = [0, 3, 6, 7];
        for (int l = 0; l < Layers; l++)
        {
            var expected = more.Contains(l) ? DataType.Q6_K : DataType.Q4_K;
            Assert.Equal(expected, At(plan, l, "attention.v"));
            Assert.Equal(expected, At(plan, l, "mlp.down"));
            Assert.Equal(DataType.Q4_K, At(plan, l, "attention.q"));
            Assert.Equal(DataType.Q4_K, At(plan, l, "attention.k"));
            Assert.Equal(DataType.Q4_K, At(plan, l, "attention.o"));
            Assert.Equal(DataType.Q4_K, At(plan, l, "mlp.up"));
            Assert.Equal(DataType.Q4_K, At(plan, l, "mlp.gate"));
            Assert.Equal(DataType.F32, At(plan, l, "mlp.router"));   // llama.cpp never quantizes ffn_gate_inp
        }
    }

    [Fact]
    public void TiedEmbeddingTableFollowsTheHeadRule()
    {
        Assert.Equal(DataType.Q6_K, Plan(Decoder(tied: true), "q4_k_m")["token_embedding.weight"]);
        Assert.Equal(DataType.Q8_0, Plan(Decoder(tied: true), "q8_0")["token_embedding.weight"]);
    }

    [Fact]
    public void LowBitMixesFollowLlamaCpp()
    {
        var q3 = Plan(Decoder(tied: false), "q3_k_m");
        Assert.Equal(DataType.Q5_K, At(q3, 0, "attention.v"));
        Assert.Equal(DataType.Q5_K, At(q3, 1, "attention.v"));
        Assert.Equal(DataType.Q4_K, At(q3, 2, "attention.v"));
        Assert.Equal(DataType.Q4_K, At(q3, 5, "attention.o"));
        Assert.Equal(DataType.Q4_K, At(q3, 0, "mlp.down"));   // 0 < 8 / 16 is false
        Assert.Equal(DataType.Q3_K, At(q3, 3, "mlp.up"));

        var q2 = Plan(Decoder(tied: false), "q2_k");
        Assert.Equal(DataType.Q3_K, At(q2, 4, "attention.v"));   // GQA 2
        Assert.Equal(DataType.Q3_K, At(q2, 4, "mlp.down"));
        Assert.Equal(DataType.Q3_K, At(q2, 4, "attention.o"));
        Assert.Equal(DataType.Q2_K, At(q2, 4, "attention.q"));
        Assert.Equal(DataType.Q4_K, At(Plan(Decoder(tied: false, kvHeads: 4), "q2_k"), 4, "attention.v"));   // GQA 4

        var xs = Plan(Decoder(tied: false, kvHeads: 2), "iq4_xs");
        Assert.Equal(DataType.Q5_K, At(xs, 3, "attention.v"));
        Assert.Equal(DataType.Q5_K, At(xs, 0, "mlp.down"));
        Assert.Equal(DataType.IQ4_XS, At(xs, 1, "mlp.down"));
    }

    [Fact]
    public void EightExpertModelsKeepAttentionAtQ8()
    {
        var plan = Plan(Decoder(tied: false, experts: 8), "q4_k_m");
        Assert.Equal(DataType.Q8_0, At(plan, 2, "attention.v"));
        Assert.Equal(DataType.Q8_0, At(plan, 2, "attention.k"));
        Assert.Equal(DataType.Q5_K, At(plan, 2, "attention.o"));
    }

    [Fact]
    public void ImportanceChangesTheDownRulesAndOverridesStillWin()
    {
        var definition = Decoder(tied: false);
        var importance = new Dictionary<string, float[]> { ["layers.0.mlp.down.weight"] = [.. Enumerable.Repeat(1f, Width)] };
        Assert.Equal(DataType.Q4_0, At(Plan(definition, "q4_0"), 0, "mlp.down"));
        Assert.Equal(DataType.Q4_1, At(Plan(definition, "q4_0", importance), 0, "mlp.down"));
        Assert.Equal(DataType.IQ4_NL, At(Plan(definition, "iq4_nl", importance), 0, "mlp.down"));

        var mix = QuantizationMix.TryGet("Q4_K_M")!;
        var options = new PackageQuantizeOptions { Type = mix.DefaultType, Mix = mix, Requantizer = CpuWeightRequantizer.Instance };
        options.Overrides.Add((new Regex(@"attention\.v"), DataType.Q8_0));
        var plan = PackageQuantizer.Plan(definition, options).ToDictionary(d => d.Name, d => d.To);
        Assert.Equal(DataType.Q8_0, At(plan, 1, "attention.v"));
        Assert.Equal(DataType.Q6_K, At(plan, 0, "mlp.down"));
    }

    [Fact]
    public void Q2KSNeedsAnImportanceMatrix()
    {
        Assert.Throws<InvalidOperationException>(() => Plan(Decoder(tied: false), "q2_k_s"));
    }

    [Fact]
    public void ImportanceReachesTheEncoderPerExpert()
    {
        // A stacked [2, 256, 256] weight read by MatMulId: each expert's rows take their own importance vector.
        const int experts = 2;
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal)
        {
            ["layers.0.mlp.experts.down.weight"] = F32("layers.0.mlp.experts.down.weight", new Shape(experts, Width, Width), 11),
        };
        var rng = new Random(5);
        var importance = Enumerable.Range(0, experts * Width).Select(i => (float)(rng.NextDouble() * (i < Width ? 1 : 50))).ToArray();
        var w = weights["layers.0.mlp.experts.down.weight"];
        var source = new RequantizedWeightSource(w, DataType.Q4_K, CpuWeightRequantizer.Instance, importance);
        var actual = new byte[source.ByteLength];
        source.Read(0, actual);

        var f32 = w.ReadAll();
        long rowBytes = DataType.Q4_K.ByteSize(Width);
        var expected = new byte[actual.Length];
        for (int e = 0; e < experts; e++)
        {
            long bytes = Width * rowBytes;
            CpuWeightRequantizer.Instance.Convert(DataType.F32, f32.AsSpan(e * Width * Width * 4, Width * Width * 4), DataType.Q4_K,
                expected.AsSpan((int)(e * bytes), (int)bytes), Width, Width, importance.AsSpan(e * Width, Width));
        }

        Assert.Equal(expected, actual);
        var plain = new byte[actual.Length];
        CpuWeightRequantizer.Instance.Convert(DataType.F32, f32, DataType.Q4_K, plain, experts * Width, Width);
        Assert.NotEqual(plain, actual);
        Assert.Throws<ArgumentException>(() => new RequantizedWeightSource(w, DataType.Q4_K, CpuWeightRequantizer.Instance, new float[Width]));
    }
}
