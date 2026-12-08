using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Package.Tests;

public class PackageQuantizerTests
{
    private const int Vocab = 16;
    private const int Hidden = 512;
    private const int Ffn = 96;

    private static float[] Random(int n, int seed)
    {
        var rng = new Random(seed);
        return [.. Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1))];
    }

    private static WeightInfo F32(string name, Shape shape, float[] values)
        => new() { Name = name, Type = DataType.F32, Shape = shape, Source = new BytesSource(MemoryMarshal.AsBytes(values.AsSpan()).ToArray()) };

    /// <summary>
    /// ids → Gather(emb) → RmsNorm(norm) → MatMul(up) → MatMul(down) → logits; plus a weight read by an elementwise op (scale), a
    /// tied table read by Gather and a product (tied), and a weight no graph reads (unused).
    /// </summary>
    private static ModelDefinition Definition()
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal)
        {
            ["emb"] = F32("emb", new Shape(Vocab, Hidden), Random(Vocab * Hidden, 1)),
            ["norm"] = F32("norm", new Shape(Hidden), Random(Hidden, 2)),
            ["up"] = F32("up", new Shape(Ffn, Hidden), Random(Ffn * Hidden, 3)),
            ["down"] = F32("down", new Shape(Hidden, Ffn), Random(Hidden * Ffn, 4)),
            ["scale"] = F32("scale", new Shape(1, Hidden), Random(Hidden, 5)),
            ["tied"] = F32("tied", new Shape(Vocab, Hidden), Random(Vocab * Hidden, 6)),
            ["unused"] = F32("unused", new Shape(Vocab, Hidden), Random(Vocab * Hidden, 7)),
        };
        var b = new GraphBuilder("decode", n => weights.GetValueOrDefault(n));
        var ids = b.Input("ids", InputRole.TokenIds, DataType.I32, new Shape(Dim.Sym("T")));
        var x = b.Add(b.Gather(b.Weight("emb"), ids), b.Gather(b.Weight("tied"), ids));
        var h = b.RmsNorm(x, b.Weight("norm"), 1e-6f);
        var y = b.MatMul(b.MatMul(h, b.Weight("up")), b.Weight("down"));
        b.Output("logits", b.MatMul(b.Mul(y, b.Weight("scale")), b.Weight("tied")));
        return new ModelDefinition
        {
            Architecture = "test_arch",
            Name = "tiny",
            Weights = weights,
            Graphs = new Dictionary<string, ComputeGraph> { ["decode"] = b.Build() },
            Properties = new Dictionary<string, object>(),
        };
    }

    private static PackageQuantizeOptions Options(DataType type) => new() { Type = type, Requantizer = CpuWeightRequantizer.Instance };

    [Fact]
    public void PlansProductWeightsAndTablesOnly()
    {
        var plan = PackageQuantizer.Plan(Definition(), Options(DataType.Q4_K)).ToDictionary(d => d.Name);

        Assert.Equal(DataType.Q4_K, plan["emb"].To);
        Assert.Equal(DataType.Q4_K, plan["up"].To);
        Assert.Equal(DataType.Q4_K, plan["tied"].To);
        // Rows of 96 are no whole Q4_K super-blocks: llama.cpp's fallback.
        Assert.Equal(DataType.Q5_0, plan["down"].To);
        Assert.False(plan["norm"].Converted);
        Assert.False(plan["scale"].Converted);
        Assert.False(plan["unused"].Converted);

        var options = Options(DataType.Q8_0);
        options.IncludeEmbeddings = false;
        options.Overrides.Add((new Regex("^up$"), null));
        options.Overrides.Add((new Regex("^tied$"), DataType.Q6_K));
        var custom = PackageQuantizer.Plan(Definition(), options).ToDictionary(d => d.Name);
        Assert.False(custom["emb"].Converted);
        Assert.False(custom["up"].Converted);
        Assert.Equal(DataType.Q6_K, custom["tied"].To);
        Assert.Equal(DataType.Q8_0, custom["down"].To);
    }

    [Fact]
    public void DoesNotUpcastUnlessAsked()
    {
        using var tmp = new TempDir();
        var p = tmp.File("tiny.slm");
        var q4 = tmp.File("tiny-q4.slm");
        ModelPackage.Save(p, Definition(), [], cancellationToken: TestContext.Current.CancellationToken);
        TestHost.Packages.Quantize(p, q4, Options(DataType.Q4_0), cancellationToken: TestContext.Current.CancellationToken);

        using var file = new PackageFile(q4);
        var plan = PackageQuantizer.Plan(file.Definition, Options(DataType.Q8_0)).ToDictionary(d => d.Name);
        Assert.All(plan.Values, d => Assert.False(d.Converted));
        var options = Options(DataType.Q8_0);
        options.AllowUpcast = true;
        Assert.Equal(DataType.Q8_0, PackageQuantizer.Plan(file.Definition, options).Single(d => d.Name == "up").To);
    }

    [Theory]
    [InlineData("q8_0", 0.02)]
    [InlineData("q6_k", 0.05)]
    [InlineData("q4_k", 0.15)]
    [InlineData("q4_0", 0.2)]
    [InlineData("f16", 0.001)]
    public unsafe void ConvertsBytesExactlyAndKeepsOutputsClose(string typeName, double tolerance)
    {
        var type = DataType.Get(typeName);
        using var tmp = new TempDir();
        var p = tmp.File("tiny.slm");
        var dst = tmp.File("tiny-q.slm");
        var set = new ArtifactSet(FakeArtifactDevice.Code());
        set.Put("kernel/1", new byte[] { 1, 2, 3 });
        var original = Definition();
        ModelPackage.Save(p, original, [set], cancellationToken: TestContext.Current.CancellationToken);

        var result = TestHost.Packages.Quantize(p, dst, Options(type), cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(dst, result.PackagePath);
        Assert.Equal(0, result.ArtifactSets);
        Assert.True(result.BytesAfter < result.BytesBefore);
        using var source = new PackageFile(p);
        using var file = new PackageFile(dst);
        Assert.Empty(file.ArtifactSets);
        foreach (var d in result.Weights)
        {
            var w = file.Definition.Weights[d.Name];
            Assert.Equal(d.To, w.Type);
            if (!d.Converted)
            {
                Assert.Equal(source.Definition.Weights[d.Name].ReadArray(), w.ReadArray());
                continue;
            }

            // Every row is the f32 row encoded on its own.
            var f32 = MemoryMarshal.Cast<byte, float>(source.Definition.Weights[d.Name].ReadArray()).ToArray();
            long k = w.Shape[-1].Fixed;
            var expected = new byte[w.ByteSize];
            CpuWeightRequantizer.Instance.Convert(DataType.F32, MemoryMarshal.AsBytes(f32.AsSpan()), w.Type, expected, f32.Length / k, k);
            Assert.Equal(expected, w.ReadArray());
        }

        // The stored graph was rebuilt against the new weight types.
        var graph = file.Definition.Graphs["decode"];
        Assert.Contains(graph.Weights, v => v.Name == "up" && v.Type == type);

        var a = Run(source.Definition.Graphs["decode"]);
        var b = Run(graph);
        double num = 0;
        double den = 0;
        for (int i = 0; i < a.Length; i++)
        {
            num += (a[i] - b[i]) * (double)(a[i] - b[i]);
            den += a[i] * (double)a[i];
        }

        double rel = Math.Sqrt(num / den);
        Assert.True(rel < tolerance, $"{typeName}: relative RMS error {rel:G3} of the logits");
        Assert.True(rel > 0 || type == DataType.F32);
    }

    [Fact]
    public void QuantizesInPlace()
    {
        using var tmp = new TempDir();
        var p = tmp.File("tiny.slm");
        ModelPackage.Save(p, Definition(), [], cancellationToken: TestContext.Current.CancellationToken);
        long before = new FileInfo(p).Length;

        var dry = TestHost.Packages.Quantize(p, null, new PackageQuantizeOptions { Type = DataType.Q8_0, Requantizer = CpuWeightRequantizer.Instance, DryRun = true }, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(before, new FileInfo(p).Length);
        Assert.Equal(4, dry.Converted.Count());

        var result = TestHost.Packages.Quantize(p, null, Options(DataType.Q8_0), cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(p, result.PackagePath);
        Assert.False(File.Exists(p + ".quantized"));
        using var file = new PackageFile(p);
        Assert.Equal(DataType.Q8_0, file.Definition.Weights["up"].Type);
        Assert.Equal(DataType.F32, file.Definition.Weights["norm"].Type);
    }

    [Fact]
    public void RejectsTargetsWithoutEncoder()
    {
        using var tmp = new TempDir();
        var p = tmp.File("tiny.slm");
        ModelPackage.Save(p, Definition(), [], cancellationToken: TestContext.Current.CancellationToken);
        Assert.Throws<NotSupportedException>(() => TestHost.Packages.Quantize(p, null, Options(DataType.TQ1_0), cancellationToken: TestContext.Current.CancellationToken));
    }

    private static float[] Run(ComputeGraph g)
    {
        var provider = new CpuProvider();
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        using var cm = CompiledModel.Compile(g, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 4 },
        });
        var run = new RunParameters();
        run.Symbols["T"] = 4;
        cm.SetInput<int>(g.Inputs[0], [3, 0, 15, 7]);
        cm.Run(run);
        var output = g.Outputs["logits"];
        var buf = new byte[output.Type.ByteSize(output.Shape.Elements(run.Symbols))];
        cm.GetOutput("logits", buf);
        return MemoryMarshal.Cast<byte, float>(buf).ToArray();
    }
}
