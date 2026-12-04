using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>
/// <see cref="WeightInfo.Codebook"/> in packages (the WCBK section, #521): a weight decoded from its codebook form is stored as that form only
/// and rebuilt on load, so graphs built from the loaded weights still get codebook products.
/// </summary>
public class WeightCodebookTests(ITestOutputHelper output)
{
    private const int OutGroups = 24;
    private const int InGroups = 8;
    private const int InGroup = 8;
    private const int Codebooks = 2;

    private static readonly string Synthetic = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/quant/aqlm-synth");

    public static TheoryData<string> Checkpoints() => ["aqlm-1x8-g8", "aqlm-2x8-g8", "aqlm-4x6-og2", "aqlm-8x8-g8", "aqlm-1x10-bf16"];

    private static WeightInfo Weight(string name, DataType type, Shape shape, byte[] bytes) => new() { Name = name, Type = type, Shape = shape, Source = new BytesSource(bytes) };

    /// <summary>A random form of a [24 * outGroup, 64] matrix over two 16-entry codebooks; the u8 codes exceed the size (used modulo 16).</summary>
    private static CodebookWeight Form(string name, int outGroup = 1)
    {
        var random = new Random(521);
        var codes = new byte[OutGroups * InGroups * Codebooks];
        random.NextBytes(codes);
        return new CodebookWeight
        {
            Codes = Weight(name + ".codes", DataType.U8, new Shape(OutGroups, InGroups, Codebooks), codes),
            Codebooks = Weight(name + ".codebooks", DataType.F16, new Shape(Codebooks, 16, outGroup, InGroup), Halves(Codebooks * 16 * outGroup * InGroup)),
            Scales = Weight(name + ".scales", DataType.F16, new Shape(OutGroups, 1, 1, 1), Halves(OutGroups)),
        };

        byte[] Halves(int n) => [.. Enumerable.Range(0, n).SelectMany(_ => BitConverter.GetBytes((Half)(random.NextDouble() * 2 - 1)))];
    }

    private static ModelDefinition Definition(params WeightInfo[] weights)
    {
        var byName = weights.ToDictionary(w => w.Name, StringComparer.Ordinal);
        return new ModelDefinition
        {
            Architecture = "test_arch", Name = "codebook", Weights = byName,
            Graphs = new Dictionary<string, ComputeGraph> { ["decode"] = Product(byName, weights[0].Name) },
        };
    }

    private static ComputeGraph Product(IReadOnlyDictionary<string, WeightInfo> weights, string name)
    {
        var b = new GraphBuilder("decode", n => weights.GetValueOrDefault(n));
        var x = b.Input("x", InputRole.Other, DataType.F32, new Shape(Dim.Sym("T"), weights[name].Shape[1]));
        b.Output("y", b.MatMul(x, b.Weight(name)));
        return b.Build();
    }

    /// <summary>The decode, element by element: f16(f16(sum) * scale) with codes modulo the codebook size.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void DecodesTheForm(int outGroup)
    {
        var form = Form("w", outGroup);
        var dense = form.ToDense("w");
        Assert.Equal(new Shape(OutGroups * outGroup, InGroups * InGroup), dense.Shape);
        Assert.Equal(DataType.F16, dense.Type);
        Assert.Same(form, dense.Codebook);
        var codes = form.Codes.ReadArray();
        var books = Halves(form.Codebooks);
        var scales = Halves(form.Scales);
        var expected = new List<Half>();
        for (int row = 0; row < OutGroups * outGroup; row++)
        {
            for (int k = 0; k < InGroups * InGroup; k++)
            {
                float sum = 0;
                for (int c = 0; c < Codebooks; c++)
                {
                    int code = codes[(row / outGroup * InGroups + k / InGroup) * Codebooks + c] % 16;
                    sum += (float)books[((c * 16 + code) * outGroup + row % outGroup) * InGroup + k % InGroup];
                }

                expected.Add((Half)((float)(Half)sum * (float)scales[row / outGroup]));
            }
        }

        Assert.Equal(expected, Halves(dense));

        // Reads at any offset, across rows.
        var all = dense.ReadArray();
        var part = new byte[211];
        dense.Source.Read(37, part);
        Assert.Equal(all[37..248], part);

        static Half[] Halves(WeightInfo w) => System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(w.ReadArray()).ToArray();
    }

    [Fact]
    public void RejectsUnknownLayouts()
    {
        var form = Form("w");
        Assert.Throws<NotSupportedException>(() => new CodebookWeight { Codes = form.Codes, Codebooks = form.Codebooks.As("b", new Shape(Codebooks, 8, 2, 8, 1)), Scales = form.Scales }.ToDense("w"));
        Assert.Throws<NotSupportedException>(() => new CodebookWeight { Codes = form.Codes, Codebooks = form.Codebooks.As("b", new Shape(Codebooks, 1, 16, 8)), Scales = form.Scales }.ToDense("w"));
        Assert.Throws<NotSupportedException>(() => new CodebookWeight { Codes = form.Scales, Codebooks = form.Codebooks, Scales = form.Scales }.ToDense("w"));
    }

    /// <summary>The package holds only the codebook form; loading rebuilds the dense weight, its facts and its form, and saving again gives the same bytes.</summary>
    [Fact]
    public void FormRoundTrips()
    {
        using var tmp = new TempDir();
        var dense = Form("w").ToDense("w").WithFacts(0, ActivationScheme.Unquantized);
        var original = Definition(dense);
        var p = tmp.File("codebook.slm");
        ModelPackage.Save(p, original, [], cancellationToken: TestContext.Current.CancellationToken);
        var bytes = dense.ReadArray();

        var info = ModelPackage.Inspect(p);
        Assert.Equal(["w.codebooks", "w.codes", "w.scales"], info.Weights.Select(w => w.Name));
        Assert.Contains(info.Sections, s => s.Kind == "WCBK");
        var entry = Assert.Single(info.CodebookWeights);
        Assert.Equal(new PackageCodebookWeightInfo("w", DataType.F16, dense.Shape, "w.codes", "w.codebooks", "w.scales"), entry);
        Assert.Equal(OutGroups * InGroups * InGroup, info.ParameterCount);
        Assert.Equal(dense.Codebook!.ByteSize, info.WeightBytes);
        Assert.Contains(KeyValuePair.Create("CodebookMatMul", 1), info.Definition.Graphs.Single().OpHistogram);

        var again = tmp.File("again.slm");
        using (var f = new PackageFile(p))
        {
            var w = f.Weights["w"];
            Assert.Equal(dense.Type, w.Type);
            Assert.Equal(dense.Shape, w.Shape);
            Assert.Equal(ActivationScheme.Unquantized, w.Activations);
            Assert.Equal(bytes, w.ReadArray());
            Assert.Same(f.Weights["w.codes"], w.Codebook!.Codes);
            Assert.Equal(dense.Codebook.ByteSize, f.Definition.WeightBytes);
            Assert.Equal(original.WeightBytes, f.Definition.WeightBytes);
            Assert.Contains(Product(f.Weights, "w").Nodes, n => n.Op.Name == "CodebookMatMul");
            ModelPackage.Save(again, f.Definition, [], cancellationToken: TestContext.Current.CancellationToken);
        }

        Assert.Equal(File.ReadAllBytes(p), File.ReadAllBytes(again));
    }

    /// <summary>A package without a graph on the weight still stores the form's tensors, and one form may serve several names.</summary>
    [Fact]
    public void StoresFormsNoGraphReads()
    {
        using var tmp = new TempDir();
        var dense = Form("w").ToDense("w");
        var def = new ModelDefinition
        {
            Architecture = "test_arch", Name = "codebook", Graphs = new Dictionary<string, ComputeGraph>(),
            Weights = new Dictionary<string, WeightInfo> { ["w"] = dense, ["renamed"] = dense.As("renamed") },
        };
        var p = tmp.File("codebook.slm");
        ModelPackage.Save(p, def, [], cancellationToken: TestContext.Current.CancellationToken);
        using var f = new PackageFile(p);
        Assert.Equal(5, f.Weights.Count);
        Assert.Equal(dense.ReadArray(), f.Weights["renamed"].ReadArray());
        Assert.Equal(3, ModelPackage.Inspect(p).Weights.Count);
        Assert.Equal(dense.Codebook!.ByteSize, f.Definition.WeightBytes);
    }

    /// <summary>A weight with its own dense bytes keeps them next to the form; views without the form store dense bytes.</summary>
    [Fact]
    public void StoredDenseBytesAreKept()
    {
        using var tmp = new TempDir();
        var form = Form("w");
        var dense = form.ToDense("w");
        var bytes = new byte[dense.ByteSize];
        new Random(1).NextBytes(bytes);
        var own = new WeightInfo { Name = "w", Type = dense.Type, Shape = dense.Shape, Source = new BytesSource(bytes), Codebook = form };
        var slice = dense.RowSlice("slice", 4, 8);
        var def = Definition(own, slice);
        var p = tmp.File("codebook.slm");
        ModelPackage.Save(p, def, [], cancellationToken: TestContext.Current.CancellationToken);
        using var f = new PackageFile(p);
        Assert.Equal(bytes, f.Weights["w"].ReadArray());
        Assert.NotNull(f.Weights["w"].Codebook);
        Assert.Null(f.Weights["slice"].Codebook);
        Assert.Equal(slice.ReadArray(), f.Weights["slice"].ReadArray());
        Assert.Empty(ModelPackage.Inspect(p).CodebookWeights);
        Assert.Equal(form.ByteSize + own.ByteSize + slice.ByteSize, f.Definition.WeightBytes);
    }

    /// <summary>A graph that reads the dense bytes (a product built without the form) loads and re-quantizes from the rebuilt weight.</summary>
    [Fact]
    public void QuantizerReadsTheRebuiltDenseWeight()
    {
        using var tmp = new TempDir();
        var dense = Form("w").ToDense("w");
        var weights = new Dictionary<string, WeightInfo> { ["w"] = dense };
        var b = new GraphBuilder("decode", n => weights.GetValueOrDefault(n));
        var x = b.Input("x", InputRole.Other, DataType.F32, new Shape(Dim.Sym("T"), dense.Shape[1]));
        b.Output("y", b.Emit1("MatMul", [x, b.Weight("w")]));
        var def = new ModelDefinition
        {
            Architecture = "test_arch", Name = "codebook", Weights = weights, Graphs = new Dictionary<string, ComputeGraph> { ["decode"] = b.Build() },
        };
        var p = tmp.File("codebook.slm");
        var quantized = tmp.File("quantized.slm");
        ModelPackage.Save(p, def, [], cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal("w", ModelPackage.Inspect(p).CodebookWeights.Single().Name);
        var result = TestHost.Packages.Quantize(p, quantized, new PackageQuantizeOptions { Type = DataType.Q8_0, Requantizer = CpuWeightRequantizer.Instance }, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(dense.Codebook!.ByteSize, result.BytesBefore);
        using var f = new PackageFile(quantized);
        Assert.Equal(DataType.Q8_0, f.Weights["w"].Type);
        Assert.Null(f.Weights["w"].Codebook);
        var expected = new byte[DataType.Q8_0.ByteSize(dense.Shape.Elements())];
        new RequantizedWeightSource(dense, DataType.Q8_0, CpuWeightRequantizer.Instance).Read(0, expected);
        Assert.Equal(expected, f.Weights["w"].ReadArray());
    }

    /// <summary>
    /// The load picks the dense form of codebook products per placement (#630): only on integrated GPUs and only where the dense weights fit,
    /// for graphs over a checkpoint's weights, over a package's rebuilt ones and read from the package alike; <c>SHARPLIGHT_AQLM_DENSE</c> overrides it both ways.
    /// The dense graph runs and gives the codebook products (up to the codebook kernels' rounding).
    /// </summary>
    [Fact]
    public void PlacementPicksTheDenseFormOnIntegratedGpus()
    {
        using var tmp = new TempDir();
        var dense = Form("w").ToDense("w");
        var original = Definition(dense);
        var p = tmp.File("codebook.slm");
        ModelPackage.Save(p, original, [], cancellationToken: TestContext.Current.CancellationToken);
        using var f = new PackageFile(p);
        // Built over the checkpoint's weights, over the package's rebuilt ones, and the package's own (deserialized) graph.
        foreach (var (weights, graph) in new[] { (original.Weights, Product(original.Weights, "w")), (f.Weights, Product(f.Weights, "w")), (f.Weights, f.Definition.Graphs["decode"]) })
        {
            var log = new List<string>();
            using var igpu = new SizedDevice(DeviceKind.IntegratedGpu, 1L << 30);
            using var dgpu = new SizedDevice(DeviceKind.DiscreteGpu, 1L << 30);
            using var cpu = new SizedDevice(DeviceKind.Cpu, 1L << 30);
            using var small = new SizedDevice(DeviceKind.IntegratedGpu, dense.ByteSize);
            PlacementOptions On(params IComputeDevice[] devices) => new()
            {
                Devices = [.. devices.Select(d => new DeviceSlot { Device = d })],
                Compile = new CompileOptions { MaxTokens = 4, ContextLength = 4, TimingLog = log.Add },
                DeviceReserveBytes = 0,
            };

            string Op(ComputeGraph g) => g.Nodes.Single(n => n.Op.Category == OpCategory.MatMul).Op.Name;

            var chosen = CodebookDensification.Apply(graph, On(igpu), null);
            Assert.Equal("MatMul", Op(chosen));
            Assert.Same(weights["w"], chosen.Nodes.Single(n => n.Op.Name == "MatMul").Inputs[1].Weight);
            Assert.Contains(log, l => l.Contains("dense weights on the integrated GPU", StringComparison.Ordinal));
            Assert.Equal("MatMul", Op(CodebookDensification.Apply(graph, On(igpu, cpu), null)));
            Assert.Same(graph, CodebookDensification.Apply(graph, On(dgpu), null));
            Assert.Same(graph, CodebookDensification.Apply(graph, On(igpu, dgpu), null));
            Assert.Same(graph, CodebookDensification.Apply(graph, On(cpu), null));
            Assert.Same(graph, CodebookDensification.Apply(graph, On(small), null));
            Assert.Contains(log, l => l.Contains("codebook products kept", StringComparison.Ordinal));
            Assert.Same(graph, CodebookDensification.Apply(graph, On(igpu), false));
            Assert.Equal("MatMul", Op(CodebookDensification.Apply(graph, On(dgpu), true)));
            Assert.Equal("MatMul", Op(CodebookDensification.Apply(graph, On(cpu), true)));

            var codebook = Run(graph);
            var densified = Run(chosen);
            float largest = codebook.Max(Math.Abs);
            for (int i = 0; i < codebook.Length; i++)
            {
                Assert.True(Math.Abs(codebook[i] - densified[i]) <= 1e-2f * largest, $"{i}: {codebook[i]} vs {densified[i]}");
            }
        }
    }

    [Fact]
    public void RejectsAMissingTensor()
    {
        var stream = new MemoryStream();
        WeightCodebookCodec.Write(new BinaryWriter(stream), [Form("w").ToDense("w")]);
        stream.Position = 0;
        Assert.Throws<InvalidDataException>(() => WeightCodebookCodec.Apply(new BinaryReader(stream), []));
    }

    /// <summary>
    /// The synthetic AQLM checkpoints (tools/mk-tiny-aqlm.py; artifact models/aqlm-synth-issue-186.tar.gz) through the converter: the package
    /// stores no dense AQLM weight, rebuilds every one bit for bit, and gives a product of the checkpoint's graph on the rebuilt weights.
    /// </summary>
    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void ConvertedCheckpointKeepsOnlyTheForm(string checkpoint)
    {
        string source = Path.Combine(Synthetic, checkpoint);
        if (!Directory.Exists(source))
        {
            Assert.Skip($"{source} is missing.");
        }

        using var tmp = new TempDir();
        string dir = tmp.File("hf");
        Directory.CreateDirectory(dir);
        foreach (string file in Directory.GetFiles(source))
        {
            File.CreateSymbolicLink(Path.Combine(dir, Path.GetFileName(file)), file);
        }

        // The synthetic checkpoints have no tokenizer; the graphs do not use this one.
        if (!File.Exists(Path.Combine(dir, "tokenizer.json")))
        {
            File.WriteAllText(Path.Combine(dir, "tokenizer.json"),
                """{"version":"1.0","added_tokens":[],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]}}""");
        }

        var p = tmp.File("model.slm");
        TestHost.Packages.Convert(dir, p, cancellationToken: TestContext.Current.CancellationToken);
        var (original, hf) = TestHost.Loader.Load(dir, [], new AdapterOptions(), null, null, TestContext.Current.CancellationToken);
        var (packed, slm) = TestHost.Loader.Load(p, [], new AdapterOptions(), null, null, TestContext.Current.CancellationToken);
        try
        {
            var info = ModelPackage.Inspect(p);
            var modules = original.Weights.Values.Where(w => w.Codebook is not null).ToList();
            Assert.NotEmpty(modules);
            Assert.Equal(modules.Select(w => w.Name).Order(StringComparer.Ordinal), info.CodebookWeights.Select(w => w.Name));
            var stored = info.Weights.Select(w => w.Name).ToHashSet();
            Assert.DoesNotContain(modules, w => stored.Contains(w.Name));
            foreach (var w in original.Weights.Values)
            {
                Assert.Equal(w.ReadArray(), packed.Weights[w.Name].ReadArray());
                Assert.Equal(w.Codebook is null, packed.Weights[w.Name].Codebook is null);
            }

            Assert.Equal(original.WeightBytes, packed.WeightBytes);
            Assert.Equal(info.WeightBytes, packed.WeightBytes);
            Assert.Equal(original.Weights.Values.Sum(w => w.Shape.Elements()), info.ParameterCount);
            Assert.Equal(modules.Count, packed.Graph(WellKnown.DecodeGraph).Nodes.Count(n => n.Op.Name == "CodebookMatMul"));
            output.WriteLine($"{checkpoint}: {modules.Count} codebook weights, {new FileInfo(p).Length} bytes, weights {info.WeightBytes} "
                + $"(dense {original.Weights.Values.Sum(w => w.ByteSize)})");

            var name = modules[0].Name;
            Assert.Equal(Run(Product(original.Weights, name)), Run(Product(packed.Weights, name)));
        }
        finally
        {
            foreach (var resource in original.OwnedResources.Concat(hf.OwnedResources).Concat(packed.OwnedResources).Concat(slm.OwnedResources).Distinct())
            {
                resource.Dispose();
            }
        }
    }

    private static float[] Run(ComputeGraph graph)
    {
        var provider = new CpuProvider();
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 4, ContextLength = 4 },
            DeviceReserveBytes = 0,
        });
        var input = graph.Inputs.Single();
        var random = new Random(521);
        float[] values = [.. Enumerable.Range(0, 3 * (int)input.Shape[1].Fixed).Select(_ => (float)random.NextDouble() - 0.5f)];
        model.SetInput(input, values.AsSpan());
        var parameters = new RunParameters();
        parameters.Symbols["T"] = 3;
        model.Run(parameters);
        var result = new float[3 * graph.Outputs.Single().Value.Shape[1].Fixed];
        model.GetOutput<float>("y", result);
        Assert.Contains(result, v => v != 0);
        return result;
    }
}
