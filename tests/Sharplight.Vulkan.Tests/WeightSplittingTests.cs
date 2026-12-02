using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// A phone-like device (#747): sparse binding disabled (<see cref="DeviceFeatures.SparseBinding"/>) and a small largest allocation
/// (<see cref="DeviceMemoryLimits.MaxAllocation"/>). Weights above it are split into row ranges at placement; products and lookups must
/// give what the unconstrained device gives. Runs on any Vulkan device (llvmpipe / RADV included).
/// </summary>
public sealed class WeightSplittingTests
{
    private const long Limit = 1L << 20;
    private const int K = 512;
    private const int Rows = 5;

    private static VulkanDevice OpenPhoneLike()
    {
        var provider = new VulkanProvider();
        var devices = provider.GetDevices();
        var info = TestSwitches.DeviceIndex is { } index && index >= 0 && index < devices.Count ? devices[index]
            : devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices[0];
        var options = new DeviceOptions { UseCompilationCache = false };
        options.MemoryLimits.MaxAllocation = Limit;
        options.DisabledFeatures.Add(DeviceFeatures.SparseBinding);
        return (VulkanDevice)provider.OpenDevice(info, options);
    }

    private static CompiledModel Compile(ComputeGraph graph, IComputeDevice device) => CompiledModel.Compile(graph, new PlacementOptions
    {
        Devices = [new DeviceSlot { Device = device }],
        Compile = new CompileOptions { MaxTokens = 16, ContextLength = 16 },
        ReservePerDevice = 0,
    });

    private static byte[] Run(ComputeGraph graph, IComputeDevice device, Value input, byte[] data, int rows, out CompiledModel model)
    {
        model = Compile(graph, device);
        model.SetInput(input, data);
        var parameters = new RunParameters();
        parameters.Symbols["T"] = rows;
        model.Run(parameters);
        var y = graph.Outputs["y"];
        var bytes = new byte[y.Type.ByteSize(y.Shape.Elements(parameters.Symbols))];
        model.GetOutput("y", bytes);
        return bytes;
    }

    [Theory]
    [InlineData("F32", 2304)]    // 4.5 MiB: 5 pieces of 512 rows (the last 256)
    [InlineData("F16", 3000)]    // 2.9 MiB: 3 pieces of 1024 / 1024 / 952 rows
    [InlineData("Q8_0", 6000)]   // 3.2 MiB: 4 pieces of 1536 rows (the last 1392)
    public void ProductsOfSplitWeightsMatchTheWholeWeight(string type, int n)
    {
        Gpu.RequireVulkan();
        var t = DataType.Get(type);
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var w = tg.RandW("w", t, 0.05f, n, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        var graph = tg.B.Build();
        var input = MemoryMarshal.AsBytes(Rnd.F(Rows * K, 5, 1f).AsSpan()).ToArray();

        var expected = MemoryMarshal.Cast<byte, float>(Run(graph, Gpu.Device!, x, input, Rows, out var whole)).ToArray();
        whole.Dispose();
        using var device = OpenPhoneLike();
        Assert.False(device.SparseBinding);
        Assert.Equal(Limit, device.LargestWeightBuffer);
        var actual = MemoryMarshal.Cast<byte, float>(Run(graph, device, x, input, Rows, out var split)).ToArray();
        using (split)
        {
            // The planner places the pieces, each within one allocation.
            var weights = split.Plan.Segments.SelectMany(s => s.Weights).Distinct().ToList();
            Assert.Equal(WeightSplitting.Ranges(w, Limit)!.Count, weights.Count);
            Assert.All(weights, v => Assert.True(v.Weight!.ByteSize <= Limit, $"{v} exceeds one allocation"));
            Assert.Equal(w.Weight!.ByteSize, weights.Sum(v => v.Weight!.ByteSize));
        }

        // Each output column reads the same weight row and activations; a narrower product may pick another GEMM kernel.
        double scale = expected.Max(Math.Abs);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-3 * scale, $"y[{i}] = {actual[i]}, unsplit {expected[i]}");
        }
    }

    [Theory]
    [InlineData("F32")]
    [InlineData("F16")]
    [InlineData("Q8_0")]
    public void LookupsInSplitTablesMatchTheWholeTable(string type)
    {
        Gpu.RequireVulkan();
        const int v = 4000;
        var t = DataType.Get(type);
        var tg = new TG();
        var ids = tg.B.Input("ids", InputRole.TokenIds, DataType.I32, new Shape(TG.T));
        var table = tg.RandW("table", t, 1f, v, K);
        tg.B.Output("y", tg.B.Gather(table, ids));
        var graph = tg.B.Build();
        int[] picked = [0, v - 1, 1, 1535, 1536, 2047, 2048, 3071, 3072, 3999, 17, 2500, 0, 1024];
        var input = MemoryMarshal.AsBytes(picked.AsSpan()).ToArray();

        var expected = Run(graph, Gpu.Device!, ids, input, picked.Length, out var whole);
        whole.Dispose();
        using var device = OpenPhoneLike();
        var actual = Run(graph, device, ids, input, picked.Length, out var split);
        using (split)
        {
            Assert.True(split.Graph.Nodes.Count(n => n.Op.Name == "Gather") > 1, "the table was not split");
            Assert.Equal(v, TokenEmbeddingRows.Of(split.Graph));
        }

        Assert.Equal(expected, actual);
    }
}
