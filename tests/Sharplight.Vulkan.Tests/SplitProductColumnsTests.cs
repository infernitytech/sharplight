using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The products of a split <c>MatMul</c> weight (#747) store their columns in place into the concatenation joining them (#759): no
/// concatenation copy, every product writing the output buffer with the concatenation's row stride. <see cref="LoweringHasNoConcatCopy"/>
/// lowers without a device; <see cref="InPlaceProductsMatchTheCopyForm"/> runs a phone-like device (sparse binding disabled, 1 MiB
/// largest allocation) and compares with the copy form (the same split graph without the <c>split_products</c> mark) bit for bit.
/// </summary>
public sealed class SplitProductColumnsTests
{
    private const long Limit = 1L << 20;
    private const int K = 512;

    /// <summary>
    /// Device profiles: llvmpipe-like (f16, subgroups, int dot) and a tensor-core device (gemm_cm2 and its split-K), whose products store
    /// their columns themselves; 8x8 subgroup matrices (Apple GPUs), whose gemm_sg computes f16 / quantized products densely and copies
    /// them into their columns (the copy the concatenation made before).
    /// </summary>
    public static TheoryData<string, int, string> Cases()
    {
        var cases = new TheoryData<string, int, string>();
        foreach (var (type, n) in new[] { ("F32", 2304), ("F16", 3000), ("Q8_0", 6000) })
        {
            foreach (string profile in new[] { "plain", "matrix", "small" })
            {
                cases.Add(type, n, profile);
            }
        }

        return cases;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void LoweringHasNoConcatCopy(string type, int n, string profile)
    {
        Assert.SkipWhen(!Sharplight.Shaders.DiagnosticSwitches.SplitProductsInPlace, "SHARPLIGHT_NO_SPLIT_PRODUCTS_IN_PLACE=1");
        var (graph, x) = SplitGraph(type, n);
        var y = graph.Outputs["y"];
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps };
        features.UnionWith(profile switch
        {
            "matrix" => [DeviceFeatures.MatrixF16],
            "small" => [DeviceFeatures.MatrixF16Small],
            _ => new[] { DeviceFeatures.IntDot },
        });
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = features,
            MaxSharedMemory = 32768,
            ComputeUnits = 8,
            Compile = new CompileOptions { MaxTokens = 512 },
        });

        var names = program.Launches.Select(l => l.Name).ToList();
        Assert.DoesNotContain(names, l => l.StartsWith("concat ", StringComparison.Ordinal));
        var output = program.Launches.SelectMany(l => l.Writes).Where(r => r.Buffer.Kind == BufferKind.Output).Select(r => r.Buffer).Distinct().ToList();
        Assert.Single(output);
        int pieces = graph.Nodes.Count(m => m.Op.Name == "MatMul");
        // Every product writes the output (its last launch: the GEMM / matvec, the split-K reduction, or a copy of a dense product).
        var writers = program.Launches.Where(l => l.Writes.Any(r => r.Buffer == output[0])).Select(l => l.Name).ToList();
        Assert.True(writers.Count >= pieces, string.Join(", ", names));
        if (profile is "plain" or "matrix" || type == "F32")
        {
            Assert.DoesNotContain(names, l => l.EndsWith("→columns", StringComparison.Ordinal));
        }
        else
        {
            Assert.Equal(pieces, names.Count(l => l.EndsWith("→columns", StringComparison.Ordinal)));
        }

        // The split-K partials stay dense rows of a piece's width in scratch.
        Assert.All(program.Launches.Where(l => l.Name.EndsWith("split-k", StringComparison.Ordinal)), l => Assert.DoesNotContain(l.Writes, r => r.Buffer == output[0]));
    }

    [Theory]
    [InlineData("F32", 2304)]
    [InlineData("F16", 3000)]
    [InlineData("Q8_0", 6000)]
    public void InPlaceProductsMatchTheCopyForm(string type, int n)
    {
        Gpu.RequireVulkan();
        var (graph, x) = SplitGraph(type, n);
        var copyForm = WithoutProductsMark(graph);
        using var device = OpenPhoneLike();
        using var inPlace = Compile(graph, device);
        using var copied = Compile(copyForm, device);
        foreach (int rows in new[] { 1, 3, 5, 16 })
        {
            var input = MemoryMarshal.AsBytes(Rnd.F(rows * K, 7 + rows, 1f).AsSpan()).ToArray();
            var expected = Run(copied, copyForm, copyForm.Inputs.Single(), input, rows);
            var actual = Run(inPlace, graph, x, input, rows);
            Assert.True(expected.AsSpan().SequenceEqual(actual), $"{rows} rows: the in-place products differ from the copy form");
        }
    }

    /// <summary>x [T, K] · W [N, K]ᵀ with W split for a 1 MiB largest allocation.</summary>
    private static (ComputeGraph Graph, Value X) SplitGraph(string type, int n)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var w = tg.RandW("w", DataType.Get(type), 0.05f, n, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        var split = WeightSplitting.Split(tg.B.Build(), Limit);
        var concat = Assert.Single(split.Nodes, m => m.Op.Name == "Concat");
        Assert.True(concat.Attributes.Has(WeightSplitting.ProductsAttribute));
        Assert.True(concat.Inputs.Length > 1);
        return (split, split.Inputs.Single());
    }

    /// <summary>The same graph with its concatenations of split products unmarked: the concatenation copies them.</summary>
    private static ComputeGraph WithoutProductsMark(ComputeGraph graph)
    {
        var rewriter = new GraphRewriter(graph);
        foreach (var n in graph.Nodes.Where(m => m.Op.Name == "Concat" && m.Attributes.Has(WeightSplitting.ProductsAttribute)))
        {
            Assert.True(rewriter.TryRewrite(n, StandardOps.Concat, Attributes.From(("axis", n.Attributes.Get<int>("axis"))), n.Inputs));
        }

        var unmarked = rewriter.Build();
        Assert.DoesNotContain(unmarked.Nodes, m => m.Attributes.Has(WeightSplitting.ProductsAttribute));
        return unmarked;
    }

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
        DeviceReserveBytes = 0,
    });

    private static byte[] Run(CompiledModel model, ComputeGraph graph, Value input, byte[] data, int rows)
    {
        model.SetInput(input, data);
        var parameters = new RunParameters();
        parameters.Symbols["T"] = rows;
        model.Run(parameters);
        var y = graph.Outputs["y"];
        var bytes = new byte[y.Type.ByteSize(y.Shape.Elements(parameters.Symbols))];
        model.GetOutput("y", bytes);
        return bytes;
    }
}
