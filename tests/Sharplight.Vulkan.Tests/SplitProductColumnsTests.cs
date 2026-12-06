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

    /// <summary>
    /// Pieces narrower than <c>NarrowProductMerging.MaxRows</c> (#1889: f32 [1024, 4096] split at 1 MiB gives 64-row pieces) are not merged back
    /// into one product by the optimizer pass compilation runs before splitting, so they keep their in-place column stores: no Slice copies and
    /// no concatenation copy.
    /// </summary>
    [Fact]
    public void NarrowPiecesAreNotMergedBack()
    {
        Assert.SkipWhen(!Sharplight.Shaders.DiagnosticSwitches.SplitProductsInPlace, "SHARPLIGHT_NO_SPLIT_PRODUCTS_IN_PLACE=1");
        var (split, x) = SplitGraph("F32", 1024, 4096);
        Assert.All(split.Nodes.Where(m => m.Op.Name == "MatMul"), m => Assert.True(m.Inputs[1].Shape[0].Fixed < NarrowProductMerging.MaxRows));
        var graph = NarrowProductMerging.Merge(split);
        Assert.Same(split, graph);
        Assert.DoesNotContain(graph.Nodes, m => m.Op.Name == "Slice");
        var y = graph.Outputs["y"];
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot },
            MaxSharedMemory = 32768,
            ComputeUnits = 8,
            Compile = new CompileOptions { MaxTokens = 512 },
        });

        var names = program.Launches.Select(l => l.Name).ToList();
        Assert.DoesNotContain(names, l => l.StartsWith("concat ", StringComparison.Ordinal) || l.StartsWith("slice", StringComparison.OrdinalIgnoreCase));
        var output = Assert.Single(program.Launches.SelectMany(l => l.Writes).Where(r => r.Buffer.Kind == BufferKind.Output).Select(r => r.Buffer).Distinct());
        Assert.True(program.Launches.Count(l => l.Writes.Any(r => r.Buffer == output)) >= graph.Nodes.Count(m => m.Op.Name == "MatMul"), string.Join(", ", names));
    }

    /// <summary>
    /// One row (an LM head's last-row logits, #1001): the products' column slices are contiguous, so the concatenation is planned like any
    /// other and the pieces stay in multi-output groups (one launch for up to three pieces), with no column copy and no concatenation copy.
    /// </summary>
    [Theory]
    [InlineData("F32", 2304)]
    [InlineData("F16", 3000)]
    [InlineData("Q8_0", 6000)]
    public void SingleRowProductsShareMultiOutputLaunches(string type, int n)
    {
        // K 1024: the multi-output matvec's least K.
        var (graph, x) = SplitGraph(type, n, 1024);
        var y = graph.Outputs["y"];
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot },
            MaxSharedMemory = 32768,
            ComputeUnits = 8,
            Compile = new CompileOptions { MaxTokens = 1 },
        });

        var names = program.Launches.Select(l => l.Name).ToList();
        Assert.DoesNotContain(names, l => l.StartsWith("concat ", StringComparison.Ordinal) || l.EndsWith("→columns", StringComparison.Ordinal));
        var multi = names.Where(l => l.StartsWith("matmul", StringComparison.Ordinal) && l.Contains('+', StringComparison.Ordinal)).ToList();
        Assert.True(multi.Count > 0, string.Join(", ", names));
    }

    /// <summary>
    /// Several rows (#1885: an LM head compiled for several logits rows, as in the multi-sequence decoder): the products store strided
    /// into their columns and stay out of the dense multi-output GEMMs, but their single-row steps still share one multi-output matvec
    /// (<c>matvec_sk_multi</c> / <c>mmvq_multi</c>), which stores each piece with the concatenation's row stride; the members' own launches
    /// store into their columns too (no column copy, no concatenation copy).
    /// </summary>
    [Theory]
    [InlineData("F32", 2304)]
    [InlineData("F16", 3000)]
    [InlineData("Q8_0", 6000)]
    public void StridedProductsShareTheMultiOutputMatvec(string type, int n)
    {
        Assert.SkipWhen(!Sharplight.Shaders.DiagnosticSwitches.SplitProductsInPlace, "SHARPLIGHT_NO_SPLIT_PRODUCTS_IN_PLACE=1");
        Assert.SkipWhen(!Sharplight.Shaders.DiagnosticSwitches.SplitProductsMultiMatvec, "SHARPLIGHT_SPLIT_PRODUCTS_MULTI_MATVEC=0");
        // K 1024: the multi-output matvec's least K.
        var (graph, x) = SplitGraph(type, n, 1024);
        var y = graph.Outputs["y"];
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot },
            MaxSharedMemory = 32768,
            ComputeUnits = 8,
            Compile = new CompileOptions { MaxTokens = 16 },
        });

        var names = program.Launches.Select(l => l.Name).ToList();
        Assert.DoesNotContain(names, l => l.StartsWith("concat ", StringComparison.Ordinal) || l.EndsWith("→columns", StringComparison.Ordinal));
        var output = Assert.Single(program.Launches.SelectMany(l => l.Writes).Where(r => r.Buffer.Kind == BufferKind.Output).Select(r => r.Buffer).Distinct());
        var multi = program.Launches.Where(l => l.Name.StartsWith("matmul multi ", StringComparison.Ordinal)).ToList();
        Assert.True(multi.Count > 0, string.Join(", ", names));
        Assert.All(multi, l => Assert.Contains(l.Writes, r => r.Buffer == output));
        // Every piece's own launches (the multi-row steps) still write the output: in its columns, not densely.
        int pieces = graph.Nodes.Count(m => m.Op.Name == "MatMul");
        Assert.True(program.Launches.Count(l => !l.Name.StartsWith("matmul multi ", StringComparison.Ordinal) && l.Writes.Any(r => r.Buffer == output)) >= pieces,
            string.Join(", ", names));
    }

    /// <summary>
    /// Compares with the copy form on a phone-like device. K 1024 (#1885): the single-row and 2-row steps of the strided pieces run the
    /// multi-output matvec, as the copy form's dense pieces do.
    /// </summary>
    [Theory]
    [InlineData("F32", 2304, K)]
    [InlineData("F16", 3000, K)]
    [InlineData("Q8_0", 6000, K)]
    [InlineData("F32", 1152, 1024)]
    [InlineData("F16", 1500, 1024)]
    [InlineData("Q8_0", 3000, 1024)]
    public void InPlaceProductsMatchTheCopyForm(string type, int n, int k)
    {
        Gpu.RequireVulkan();
        var (graph, x) = SplitGraph(type, n, k);
        var copyForm = WithoutProductsMark(graph);
        using var device = OpenPhoneLike();
        using var inPlace = Compile(graph, device);
        using var copied = Compile(copyForm, device);
        foreach (int rows in new[] { 1, 2, 3, 5, 16 })
        {
            var input = MemoryMarshal.AsBytes(Rnd.F(rows * k, 7 + rows, 1f).AsSpan()).ToArray();
            var expected = Run(copied, copyForm, copyForm.Inputs.Single(), input, rows);
            var actual = Run(inPlace, graph, x, input, rows);
            Assert.True(expected.AsSpan().SequenceEqual(actual), $"{rows} rows: the in-place products differ from the copy form");
        }
    }

    /// <summary>
    /// Long K and prompt-sized batches (#1001): narrow pieces (128 rows of f32 [·, 2048] / f16 [·, 4096], 228 / 237 rows of q8_0) over
    /// 16-256 rows give few output tiles, so the GEMMs split K. (Pieces narrower than 128 rows are no longer merged back by
    /// <c>NarrowProductMerging</c>, #1889: <see cref="NarrowPiecesAreNotMergedBack"/>.) On a tensor-core device that is gemm_cm2 / gemm_nv2 with split-K, whose partials stay dense rows of a piece's width
    /// (<c>Y_STRIDE</c> N) while the reduction stores into the columns. Records the kernels that ran.
    /// </summary>
    [Theory]
    [InlineData("F32", 1024, 2048)]
    [InlineData("F16", 2048, 4096)]
    [InlineData("Q8_0", 3072, 4096)]
    public void InPlaceProductsMatchTheCopyFormAtLongK(string type, int n, int longK)
    {
        Gpu.RequireVulkan();
        var (graph, x) = SplitGraph(type, n, longK);
        var copyForm = WithoutProductsMark(graph);
        // The weights are split for 1 MiB; the device allows 8 MiB (below every whole weight) so that the activation arena of 256 rows fits one allocation.
        using var device = OpenPhoneLike(8 * Limit);
        using var inPlace = Compile(graph, device, 256);
        using var copied = Compile(copyForm, device, 256);
        var segment = Assert.Single(inPlace.Segments);
        ConvChannelsLastTests.SetProfile(segment);
        foreach (int rows in new[] { 1, 16, 64, 256 })
        {
            var input = MemoryMarshal.AsBytes(Rnd.F(rows * longK, 11 + rows, 1f).AsSpan()).ToArray();
            var expected = Run(copied, copyForm, copyForm.Inputs.Single(), input, rows);
            var actual = Run(inPlace, graph, x, input, rows);
            Assert.True(expected.AsSpan().SequenceEqual(actual), $"{rows} rows: the in-place products differ from the copy form");
        }

        var launched = ConvChannelsLastTests.LaunchNames(segment) ?? [];
        TestContext.Current.SendDiagnosticMessage($"{type} {device.Info.Name}: {string.Join("; ", launched)}");
        if (type == "F16" && device.Info.Features.Contains(DeviceFeatures.MatrixF16) && device.Info.Features.Contains(DeviceFeatures.Float16))
        {
            // The tensor-core GEMMs split K here and store their reduction into the columns (no dense product copied).
            Assert.Contains(launched, l => l.Contains("split-k", StringComparison.Ordinal));
            Assert.DoesNotContain(launched, l => l.Contains("→columns", StringComparison.Ordinal));
        }
    }

    /// <summary>x [T, K] · W [N, K]ᵀ with W split for a 1 MiB largest allocation.</summary>
    private static (ComputeGraph Graph, Value X) SplitGraph(string type, int n, int k = K)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var w = tg.RandW("w", DataType.Get(type), 0.05f, n, k);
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

    private static VulkanDevice OpenPhoneLike(long limit = Limit)
    {
        var provider = new VulkanProvider();
        var devices = provider.GetDevices();
        var info = TestSwitches.DeviceIndex is { } index && index >= 0 && index < devices.Count ? devices[index]
            : devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices[0];
        var options = new DeviceOptions { UseCompilationCache = false };
        options.MemoryLimits.MaxAllocation = limit;
        options.DisabledFeatures.Add(DeviceFeatures.SparseBinding);
        return (VulkanDevice)provider.OpenDevice(info, options);
    }

    private static CompiledModel Compile(ComputeGraph graph, IComputeDevice device, int maxTokens = 16) => CompiledModel.Compile(graph, new PlacementOptions
    {
        Devices = [new DeviceSlot { Device = device }],
        Compile = new CompileOptions { MaxTokens = maxTokens, ContextLength = maxTokens },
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
