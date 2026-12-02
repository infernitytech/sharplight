using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>
/// Weight splitting on Metal (#758, #766): a device opened with a small <see cref="DeviceMemoryLimits.MaxAllocation"/> reports it as
/// <see cref="MetalDevice.LargestWeightBuffer"/>, and weights above it are split into row ranges at placement. Products and lookups must give what
/// the unconstrained device gives. Ported from the Vulkan suite's <c>WeightSplittingTests</c> (Metal has no sparse-binding switch).
/// </summary>
public sealed class WeightSplittingTests
{
    private const long Limit = 1L << 20;
    private const int K = 512;
    private const int Rows = 5;

    private static (MetalProvider Provider, DeviceInfo Info) RequireMetal()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        return (provider, provider.GetDevices()[0]);
    }

    private static MetalDevice Open(bool limited)
    {
        var (provider, info) = RequireMetal();
        var options = new DeviceOptions { UseCompilationCache = false };
        if (limited)
        {
            options.MemoryLimits.MaxAllocation = Limit;
        }

        return (MetalDevice)provider.OpenDevice(info, options);
    }

    private static CompiledModel Compile(ComputeGraph graph, IComputeDevice device) => CompiledModel.Compile(graph, new PlacementOptions
    {
        Devices = [new DeviceSlot { Device = device }],
        Compile = new CompileOptions { MaxTokens = 16, ContextLength = 16 },
        DeviceReserveBytes = 0,
    });

    private static byte[] RunBytes(ComputeGraph graph, IComputeDevice device, IReadOnlyDictionary<Value, byte[]> inputs, int rows, out CompiledModel model)
    {
        model = Compile(graph, device);
        foreach (var (v, data) in inputs)
        {
            model.SetInput(v, data);
        }

        var parameters = new RunParameters();
        parameters.Symbols["T"] = rows;
        model.Run(parameters);
        var y = graph.Outputs["y"];
        var bytes = new byte[y.Type.ByteSize(y.Shape.Elements(parameters.Symbols))];
        model.GetOutput("y", bytes);
        return bytes;
    }

    /// <summary>Runs the graph on an unlimited and on a limited device; returns both outputs and checks the limited model with <paramref name="check"/>.</summary>
    private static (byte[] Expected, byte[] Actual) RunBoth(ComputeGraph graph, IReadOnlyDictionary<Value, byte[]> inputs, int rows, Action<CompiledModel> check)
    {
        byte[] expected;
        using (var whole = Open(limited: false))
        {
            Assert.True(whole.LargestWeightBuffer > Limit);
            expected = RunBytes(graph, whole, inputs, rows, out var model);
            model.Dispose();
        }

        using var device = Open(limited: true);
        Assert.Equal(Limit, device.LargestWeightBuffer);
        var actual = RunBytes(graph, device, inputs, rows, out var split);
        using (split)
        {
            check(split);
        }

        return (expected, actual);
    }

    private static void AssertClose(byte[] expectedBytes, byte[] actualBytes)
    {
        var expected = MemoryMarshal.Cast<byte, float>(expectedBytes).ToArray();
        var actual = MemoryMarshal.Cast<byte, float>(actualBytes).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        double scale = expected.Max(Math.Abs);
        Assert.True(scale > 0);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-3 * scale, $"y[{i}] = {actual[i]}, unsplit {expected[i]}");
        }
    }

    private static void AssertPiecesFit(CompiledModel split, Value weight, int pieces)
    {
        var weights = split.Plan.Segments.SelectMany(s => s.Weights).Distinct().ToList();
        Assert.Equal(pieces, weights.Count);
        Assert.All(weights, v => Assert.True(v.Weight!.ByteSize <= Limit, $"{v} exceeds one allocation"));
        Assert.Equal(weight.Weight!.ByteSize, weights.Sum(v => v.Weight!.ByteSize));
    }

    [Theory]
    [InlineData("F32", 2304)]    // 4.5 MiB: 5 pieces of 512 rows (the last 256)
    [InlineData("F16", 3000)]    // 2.9 MiB: 3 pieces of 1024 / 1024 / 952 rows
    [InlineData("Q8_0", 6000)]   // 3.2 MiB: 4 pieces of 1536 rows (the last 1392)
    public void ProductsOfSplitWeightsMatchTheWholeWeight(string type, int n)
    {
        RequireMetal();
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var w = tg.RandW("w", DataType.Get(type), 0.05f, n, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        var graph = tg.B.Build();
        var inputs = new Dictionary<Value, byte[]> { [x] = MemoryMarshal.AsBytes(Rnd.F(Rows * K, 5, 1f).AsSpan()).ToArray() };

        var (expected, actual) = RunBoth(graph, inputs, Rows, split => AssertPiecesFit(split, w, WeightSplitting.Ranges(w, Limit)!.Count));
        AssertClose(expected, actual);
    }

    [Theory]
    [InlineData("F32")]
    [InlineData("F16")]
    [InlineData("Q8_0")]
    public void LookupsInSplitTablesMatchTheWholeTable(string type)
    {
        RequireMetal();
        const int v = 4000;
        var tg = new TG();
        var ids = tg.B.Input("ids", InputRole.TokenIds, DataType.I32, new Shape(TG.T));
        var table = tg.RandW("table", DataType.Get(type), 1f, v, K);
        tg.B.Output("y", tg.B.Gather(table, ids));
        var graph = tg.B.Build();
        int[] picked = [0, v - 1, 1, 1535, 1536, 2047, 2048, 3071, 3072, 3999, 17, 2500, 0, 1024];
        var inputs = new Dictionary<Value, byte[]> { [ids] = MemoryMarshal.AsBytes(picked.AsSpan()).ToArray() };

        var (expected, actual) = RunBoth(graph, inputs, picked.Length, split =>
        {
            Assert.True(split.Graph.Nodes.Count(n => n.Op.Name == "Gather") > 1, "the table was not split");
            Assert.Equal(v, TokenEmbeddingRows.Of(split.Graph));
            Assert.All(split.Plan.Segments.SelectMany(s => s.Weights), w => Assert.True(w.Weight!.ByteSize <= Limit));
        });
        Assert.Equal(expected, actual);
    }

    /// <summary>
    /// Expert banks above the limit: by output rows of every expert where such pieces fit (#768), else by expert ranges, each slot taking the
    /// piece its expert is in (#758).
    /// </summary>
    [Theory]
    [InlineData("F32", 12, 128, K)]       // 3 MiB: rows of all experts, 4 pieces of 32
    [InlineData("Q8_0", 24, 128, K)]      // 1.6 MiB: 2 pieces of 64 rows
    [InlineData("F32", 4, 1024, K)]       // 8 MiB, each expert 2 MiB: 8 pieces of 128 rows of every expert
    [InlineData("F32", 24, 8, 16384)]     // a row of all experts is 1.5 MiB: by expert ranges, 12 pieces of 2 experts
    public void ExpertProductsOfSplitBanksMatchTheWholeBank(string type, int experts, int n, int k)
    {
        RequireMetal();
        const int slots = 2, rows = 6;
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var ids = tg.B.Input("ids", InputRole.Other, DataType.I32, new Shape(TG.T, slots));
        var bank = tg.RandW("bank", DataType.Get(type), 0.05f, experts, n, k);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [x, bank, ids]));
        var graph = tg.B.Build();
        int[] picked = [.. Enumerable.Range(0, rows * slots).Select(i => i * 7 % experts)];
        picked[0] = experts - 1;
        var inputs = new Dictionary<Value, byte[]>
        {
            [x] = MemoryMarshal.AsBytes(Rnd.F(rows * k, 6, 1f).AsSpan()).ToArray(),
            [ids] = MemoryMarshal.AsBytes(picked.AsSpan()).ToArray(),
        };

        var (expected, actual) = RunBoth(graph, inputs, rows, split =>
        {
            var byRows = WeightSplitting.ExpertRowRanges(bank.Weight!, Limit, wholeBank: true);
            AssertPiecesFit(split, bank, (byRows ?? WeightSplitting.Ranges(bank, Limit))!.Count);
            Assert.Equal(byRows is null, split.Graph.Nodes.Any(m => m.Op.Name == "Where"));
        });
        AssertClose(expected, actual);
    }

    /// <summary>Convolution weights above the limit (#758): pieces by output channels, concatenated.</summary>
    [Fact]
    public void ConvolutionsWithSplitWeightsMatchTheWholeWeight()
    {
        RequireMetal();
        const int o = 1024, c = 64;   // 2.25 MiB: 4 pieces of 256 channels
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, 4, 4);   // small activations: the arena is one allocation too
        var w = tg.RandW("w", DataType.F32, 0.05f, o, c, 3, 3);
        var b = tg.RandW("b", DataType.F32, 0.1f, o);
        tg.B.Output("y", tg.B.Emit1("Conv", [x, w, b], Attributes.From(("pads", new long[] { 1, 1, 1, 1 }))));
        var graph = tg.B.Build();
        var inputs = new Dictionary<Value, byte[]> { [x] = MemoryMarshal.AsBytes(Rnd.F(2 * c * 16, 7, 1f).AsSpan()).ToArray() };

        var (expected, actual) = RunBoth(graph, inputs, 2, split =>
        {
            Assert.Equal(4, split.Graph.Nodes.Count(m => m.Op.Name == "Conv"));
            Assert.All(split.Plan.Segments.SelectMany(s => s.Weights), v => Assert.True(v.Weight!.ByteSize <= Limit));
        });
        AssertClose(expected, actual);
    }

    /// <summary>Grouped and transposed convolutions above the limit (#768): pieces of whole groups / input channels.</summary>
    [Theory]
    [InlineData("Conv", 4)]            // [1024, 64, 3, 3] in 4 groups: 576 KiB per group, 4 pieces of one group
    [InlineData("ConvTranspose", 1)]   // [256, 256, 3, 3]: by input channels, 3 partial outputs summed
    [InlineData("ConvTranspose", 4)]   // [256, 256, 3, 3] in 4 groups: 4 pieces of one group
    public void GroupedAndTransposedConvolutionsWithSplitWeightsMatchTheWholeWeight(string op, int groups)
    {
        RequireMetal();
        bool transposed = op == "ConvTranspose";
        const int c = 256;
        int rows = transposed ? c : 1024;
        int perRow = transposed ? 256 : c / groups;
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, 4, 4);
        var w = tg.RandW("w", DataType.F32, 0.05f, rows, perRow, 3, 3);
        int outputs = transposed ? perRow * groups : rows;
        var b = tg.RandW("b", DataType.F32, 0.1f, outputs);
        tg.B.Output("y", tg.B.Emit1(op, [x, w, b], Attributes.From(("pads", new long[] { 1, 1, 1, 1 }), ("groups", (long)groups))));
        var graph = tg.B.Build();
        var inputs = new Dictionary<Value, byte[]> { [x] = MemoryMarshal.AsBytes(Rnd.F(2 * c * 16, 8, 1f).AsSpan()).ToArray() };

        var (expected, actual) = RunBoth(graph, inputs, 2, split =>
        {
            Assert.Equal(groups == 1 ? 3 : 4, split.Graph.Nodes.Count(m => m.Op.Name == op));
            Assert.All(split.Plan.Segments.SelectMany(s => s.Weights), v => Assert.True(v.Weight!.ByteSize <= Limit));
        });
        AssertClose(expected, actual);
    }
}
