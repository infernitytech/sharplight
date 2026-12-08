using Microsoft.Extensions.DependencyInjection;
using Sharplight.Graph;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Vision;
using Xunit;

namespace Sharplight.Import.Onnx.Tests;

/// <summary>
/// ImageDecoder of runtime bytes (the IR ImageDecode op on the CPU): a fixed <c>[H, W, C]</c> output when the size is known
/// (<see cref="OnnxImportOptions.ImageSizes"/> or the declared output shape), else the flattened <c>[H·W, C]</c> whose ONNX shape comes
/// from the published height and width (<see cref="OnnxOutputLayout.OuterSymbols"/>).
/// </summary>
public sealed class ImageDecoderRuntimeTests
{
    private const int Float = 1, UInt8 = 2;

    /// <summary>The pixels of <see cref="s_square"/>.</summary>
    private static readonly byte[] s_squarePixels = [255, 0, 10, 1, 2, 3, 40, 50, 60, 7, 8, 9];

    /// <summary>A 2x2 RGB PNG.</summary>
    private static readonly byte[] s_square = PngCodec.Encode(new RgbImage(2, 2, s_squarePixels)).ToArray();

    /// <summary>A 1x3 (height x width) gray PNG (stored as RGB with equal channels).</summary>
    private static readonly byte[] s_row = PngCodec.Encode(new RgbImage(3, 1, new byte[] { 10, 10, 10, 20, 20, 20, 30, 30, 30 })).ToArray();

    [Fact]
    public void UnknownSize_GivesTheFlattenedImageWithPublishedSides()
    {
        var model = new TestModel().Opset(20).Input(TestModel.ValueInfo("bytes", UInt8, "n")).Output(TestModel.ValueInfo("y", UInt8, "h", "w", 3))
            .Node("ImageDecoder", ["bytes"], ["y"]);
        var definition = model.Build(new OnnxImportOptions());
        var layout = Layouts(definition)["y"];
        Assert.NotNull(layout.OuterSymbols);
        using var run = Compile(definition, s_square.Length + s_row.Length);

        // Two runs of different sizes through the same compiled model (reused output buffers).
        var (shape, values) = Decode(run, layout, s_square);
        Assert.Equal([2L, 2, 3], shape);
        Assert.Equal([255, 0, 10, 1, 2, 3, 40, 50, 60, 7, 8, 9], values);

        (shape, values) = Decode(run, layout, s_row);
        Assert.Equal([1L, 3, 3], shape);
        Assert.Equal([10, 10, 10, 20, 20, 20, 30, 30, 30], values);
    }

    [Fact]
    public void UnknownSize_Grayscale_HasOneChannel()
    {
        var model = new TestModel().Opset(20).Input(TestModel.ValueInfo("bytes", UInt8, "n")).Output(TestModel.ValueInfo("y", UInt8, "h", "w", 1))
            .Node("ImageDecoder", ["bytes"], ["y"], TestModel.AttrS("pixel_format", "Grayscale"));
        var definition = model.Build(new OnnxImportOptions());
        using var run = Compile(definition, s_square.Length);

        var (shape, values) = Decode(run, Layouts(definition)["y"], s_square);
        Assert.Equal([2L, 2, 1], shape);
        int[] expected = [.. Enumerable.Range(0, 4).Select(p =>
            ((s_squarePixels[3 * p] * 19595) + (s_squarePixels[(3 * p) + 1] * 38470) + (s_squarePixels[(3 * p) + 2] * 7471) + 0x8000) >> 16)];
        Assert.Equal(expected, values);
    }

    [Fact]
    public void UnknownSize_LayoutFreeConsumersKeepTheLayout()
    {
        // Cast to float and a per-channel normalization broadcast the same over [H·W, C] as over [H, W, C].
        var model = new TestModel().Opset(20).Input(TestModel.ValueInfo("bytes", UInt8, "n")).Output(TestModel.ValueInfo("z", Float, "h", "w", 3))
            .InitF32("mean", [3], [1, 2, 3])
            .Node("ImageDecoder", ["bytes"], ["y"], TestModel.AttrS("pixel_format", "BGR"))
            .Node("Cast", ["y"], ["f"], TestModel.Attr("to", Float))
            .Node("Sub", ["f", "mean"], ["z"]);
        var definition = model.Build(new OnnxImportOptions());
        var layout = Layouts(definition)["z"];
        using var run = Compile(definition, s_square.Length);
        SetBytes(run, s_square);
        run.Model.Run(run.Parameters);

        var irShape = run.Model.OutputShape("z", run.Parameters);
        Assert.Equal([2L, 2, 3], layout.OnnxShape(irShape, run.Parameters.Symbols));
        var values = new float[12];
        run.Model.GetOutput<float>("z", values);
        Assert.Equal([9f, -2, 252, 2, 0, -2, 59, 48, 37, 8, 6, 4], values);
    }

    [Fact]
    public void UnknownSize_LayoutDependentConsumerAsksForTheSize()
    {
        var model = new TestModel().Opset(20).Input(TestModel.ValueInfo("bytes", UInt8, "n")).Output(TestModel.ValueInfo("z", UInt8, 3, "h", "w"))
            .Node("ImageDecoder", ["bytes"], ["y"])
            .Node("Transpose", ["y"], ["z"], TestModel.AttrInts("perm", 2, 0, 1));
        var e = Assert.Throws<NotSupportedException>(() => model.Build(new OnnxImportOptions()));
        Assert.Contains("ImageSizes", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void KnownSize_IsAFixedTensorEveryOpAccepts()
    {
        var model = new TestModel().Opset(20).Input(TestModel.ValueInfo("bytes", UInt8, "n")).Output(TestModel.ValueInfo("z", UInt8, 3, 2, 2))
            .Node("ImageDecoder", ["bytes"], ["y"])
            .Node("Transpose", ["y"], ["z"], TestModel.AttrInts("perm", 2, 0, 1));
        var options = new OnnxImportOptions();
        options.ImageSizes["y"] = [2, 2];
        var definition = model.Build(options);
        Assert.False(Layouts(definition).ContainsKey("z"));
        using var run = Compile(definition, s_square.Length + s_row.Length);
        SetBytes(run, s_square);
        run.Model.Run(run.Parameters);

        Assert.Equal([3L, 2, 2], run.Model.OutputShape("z", run.Parameters));
        var values = new float[12];   // Transpose carries its operand as f32
        run.Model.GetOutput<float>("z", values);
        Assert.Equal([255f, 1, 40, 7, 0, 2, 50, 8, 10, 3, 60, 9], values);

        // Another size fails instead of reading a wrong layout.
        SetBytes(run, s_row);
        var e = Assert.ThrowsAny<Exception>(() => run.Model.Run(run.Parameters));
        Assert.Contains("1x3", e.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public void DeclaredSize_IsUsedWithoutOptions()
    {
        var model = new TestModel().Opset(20).Input(TestModel.ValueInfo("bytes", UInt8, "n")).Output(TestModel.ValueInfo("y", UInt8, 2, 2, 3))
            .Node("ImageDecoder", ["bytes"], ["y"]);
        var definition = model.Build(new OnnxImportOptions());
        Assert.False(Layouts(definition).ContainsKey("y"));
        using var run = Compile(definition, s_square.Length);
        SetBytes(run, s_square);
        run.Model.Run(run.Parameters);

        Assert.Equal([2L, 2, 3], run.Model.OutputShape("y", run.Parameters));
    }

    [Fact]
    public void AddOnnxImporter_GivesTheCpuProviderTheDecoder_TheCpuProviderDoesNotCarryTheCodecs()
    {
        // #933 / #1089: the CPU provider decodes through the IImageDecoder it was created with; AddOnnxImporter registers the codecs'
        // decoder and AddCpuProvider passes it on. The provider project itself does not reference Sharplight.ImageCodecs.
        var model = new TestModel().Opset(20).Input(TestModel.ValueInfo("bytes", UInt8, "n")).Output(TestModel.ValueInfo("y", UInt8, "h", "w", 3))
            .Node("ImageDecoder", ["bytes"], ["y"]);
        var definition = model.Build(new OnnxImportOptions());
        var decode = definition.Graph(OnnxGraphAdapter.MainGraph).Nodes.Single(n => n.Op.Name == "ImageDecode");
        using var services = new ServiceCollection().AddOnnxImporter().AddCpuProvider().BuildServiceProvider();
        Assert.IsType<OnnxImageDecoder>(services.GetRequiredService<IImageDecoder>());
        var provider = services.GetServices<IExecutionProvider>().OfType<Cpu.CpuProvider>().Single();
        using (var device = provider.OpenDevice(provider.GetDevices()[0]))
        {
            Assert.True(device.Supports(decode).IsSupported);
        }

        var bare = new Cpu.CpuProvider();
        using (var device = bare.OpenDevice(bare.GetDevices()[0]))
        {
            var support = device.Supports(decode);
            Assert.False(support.IsSupported);
            Assert.Contains("IImageDecoder", support.Reason!, StringComparison.Ordinal);
        }

        Assert.DoesNotContain(typeof(Cpu.CpuProvider).Assembly.GetReferencedAssemblies(), a => a.Name == "Sharplight.ImageCodecs");
    }

    [Fact]
    public void UnknownSize_LargerThanTheBound_Fails()
    {
        var model = new TestModel().Opset(20).Input(TestModel.ValueInfo("bytes", UInt8, "n")).Output(TestModel.ValueInfo("y", UInt8, "h", "w", 3))
            .Node("ImageDecoder", ["bytes"], ["y"]);
        var definition = model.Build(new OnnxImportOptions { MaxImagePixels = 3 });
        using var run = Compile(definition, s_square.Length);
        SetBytes(run, s_square);

        var e = Assert.ThrowsAny<Exception>(() => run.Model.Run(run.Parameters));
        Assert.Contains("bound", e.ToString(), StringComparison.Ordinal);
    }

    private static (long[] Shape, int[] Values) Decode(CompiledRun run, OnnxOutputLayout layout, byte[] encoded)
    {
        SetBytes(run, encoded);
        run.Model.Run(run.Parameters);
        var irShape = run.Model.OutputShape("y", run.Parameters);
        var values = new int[irShape.Aggregate(1L, (a, b) => a * b)];
        run.Model.GetOutput<int>("y", values);
        return (layout.OnnxShape(irShape, run.Parameters.Symbols), layout.ToOnnx<int>(values, irShape));
    }

    private static void SetBytes(CompiledRun run, byte[] encoded)
    {
        run.Parameters.Symbols[OnnxGraphAdapter.BatchSymbol] = encoded.Length;
        run.Model.SetInput<int>(run.Graph.Inputs.First(i => i.Name == "bytes"), [.. encoded.Select(b => (int)b)]);
    }

    private static IReadOnlyDictionary<string, OnnxOutputLayout> Layouts(Models.ModelDefinition definition)
        => definition.Properties.TryGetValue(OnnxGraphAdapter.OutputLayoutsProperty, out var property)
            ? (IReadOnlyDictionary<string, OnnxOutputLayout>)property
            : new Dictionary<string, OnnxOutputLayout>();

    private static CompiledRun Compile(Models.ModelDefinition definition, long maxBytes)
    {
        var graph = definition.Graph(OnnxGraphAdapter.MainGraph);
        var compiled = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Providers.Cpu }],
            Compile = new CompileOptions { SymbolBounds = new Dictionary<string, long> { [OnnxGraphAdapter.BatchSymbol] = maxBytes } },
        });
        return new CompiledRun(graph, compiled);
    }

    /// <summary>A compiled test graph with its run parameters.</summary>
    private sealed class CompiledRun(ComputeGraph graph, CompiledModel model) : IDisposable
    {
        public ComputeGraph Graph { get; } = graph;

        public CompiledModel Model { get; } = model;

        public RunParameters Parameters { get; } = new();

        public void Dispose() => Model.Dispose();
    }
}
