using System.Text;
using Sharplight.Graph;
using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Import.Onnx.Tests;

/// <summary>
/// The ai.onnx.ml map ops (ZipMap, DictVectorizer, CastMap; maps travel as keys / values tensors, <see cref="OnnxGraphAdapter.MapKeysName"/>)
/// and ImageDecoder (folded at import from constant bytes). The onnxruntime-referenced cases are in the extra conformance suite
/// (tools/gen-onnx-ml-tests.py); these run without generated data.
/// </summary>
public sealed class MapAndImageDecoderTests
{
    private const int Float = 1, UInt8 = 2, Int64 = 7, String = 8;

    [Fact]
    public void ZipMap_GivesTheClassLabelsAndTheRows()
    {
        var model = new TestModel().Opset(21).Opset(1, "ai.onnx.ml").Input("x", 2, 3).Output(TestModel.MapValueInfo("z", Int64, Float, sequence: true))
            .DomainNode("ai.onnx.ml", "ZipMap", ["x"], ["z"], TestModel.AttrInts("classlabels_int64s", 10, 20, 30));
        using var run = Compile(model, new OnnxImportOptions());
        float[] x = [0.1f, 0.2f, 0.7f, 0.5f, 0.25f, 0.25f];
        run.Model.SetInput<float>(run.Input("x"), x);
        run.Model.Run(run.Parameters);

        Assert.Equal([3L], run.Model.OutputShape(OnnxGraphAdapter.MapKeysName("z"), run.Parameters));
        Assert.Equal([2L, 3], run.Model.OutputShape(OnnxGraphAdapter.MapValuesName("z"), run.Parameters));
        Assert.Equal([10, 20, 30], run.Ints(OnnxGraphAdapter.MapKeysName("z"), 3));
        Assert.Equal(x, run.Floats(OnnxGraphAdapter.MapValuesName("z"), 6));
    }

    [Fact]
    public void DictVectorizer_PlacesRuntimeStringKeysByVocabulary()
    {
        var model = new TestModel().Opset(21).Opset(1, "ai.onnx.ml").Input(TestModel.MapValueInfo("m", String, Float)).Output("y", 1, 3)
            .DomainNode("ai.onnx.ml", "DictVectorizer", ["m"], ["y"], TestModel.AttrStrings("string_vocabulary", "x", "y", "z"));
        var options = new OnnxImportOptions();
        options.InputShapes[OnnxGraphAdapter.MapKeysName("m")] = [2];
        using var run = Compile(model, options);
        run.Model.SetInput(run.Input(OnnxGraphAdapter.MapKeysName("m")), (ReadOnlySpan<string>)["z", "x"]);
        run.Model.SetInput<float>(run.Input(OnnxGraphAdapter.MapValuesName("m")), [0.5f, -1.25f]);
        run.Model.Run(run.Parameters);

        Assert.Equal([-1.25f, 0f, 0.5f], run.Floats("y", 3));
    }

    [Theory]
    [InlineData("DENSE", new float[] { -1.5f, 2.75f, 0.5f })]
    [InlineData("SPARSE", new float[] { 0f, -1.5f, 0f, 2.75f, 0f, 0.5f })]
    public void CastMap_OrdersRuntimeKeys(string form, float[] expected)
    {
        var model = new TestModel().Opset(21).Opset(1, "ai.onnx.ml").Input(TestModel.MapValueInfo("m", Int64, Float)).Output("y", 1, expected.Length)
            .DomainNode("ai.onnx.ml", "CastMap", ["m"], ["y"], TestModel.AttrS("map_form", form), TestModel.Attr("max_map", 6));
        var options = new OnnxImportOptions();
        options.InputShapes[OnnxGraphAdapter.MapKeysName("m")] = [3];
        using var run = Compile(model, options);
        run.Model.SetInput<int>(run.Input(OnnxGraphAdapter.MapKeysName("m")), [5, 1, 3]);
        run.Model.SetInput<float>(run.Input(OnnxGraphAdapter.MapValuesName("m")), [0.5f, -1.5f, 2.75f]);
        run.Model.Run(run.Parameters);

        Assert.Equal(expected, run.Floats("y", expected.Length));
    }

    [Theory]
    [InlineData("RGB", new[] { 255, 0, 10, 1, 2, 3, 40, 50, 60, 7, 8, 9 })]
    [InlineData("BGR", new[] { 10, 0, 255, 3, 2, 1, 60, 50, 40, 9, 8, 7 })]
    [InlineData("Grayscale", new[] { 77, 2, 48, 8 })]
    public void ImageDecoder_DecodesConstantBytes(string pixelFormat, int[] expected)
    {
        byte[] ppm = [.. Encoding.ASCII.GetBytes("P6\n2 2\n255\n"), 255, 0, 10, 1, 2, 3, 40, 50, 60, 7, 8, 9];
        int channels = pixelFormat == "Grayscale" ? 1 : 3;
        var model = new TestModel().Opset(20).InitRaw(TestModel.TensorProto("bytes", UInt8, [ppm.Length], ppm))
            .Output(TestModel.ValueInfo("y", UInt8, 2, 2, channels))
            .Node("ImageDecoder", ["bytes"], ["y"], TestModel.AttrS("pixel_format", pixelFormat));
        using var run = Compile(model, new OnnxImportOptions());
        run.Model.Run(run.Parameters);

        Assert.Equal([2L, 2, channels], run.Model.OutputShape("y", run.Parameters));
        Assert.Equal(expected, run.Ints("y", expected.Length));
    }

    [Fact]
    public void ImageDecoder_OfRuntimeBytesAsksForAConstant()
    {
        var model = new TestModel().Opset(20).Input(TestModel.ValueInfo("bytes", UInt8, 100)).Output(TestModel.ValueInfo("y", UInt8, "h", "w", 3))
            .Node("ImageDecoder", ["bytes"], ["y"]);
        var e = Assert.Throws<NotSupportedException>(() => model.Build());
        Assert.Contains("compile-time constant", e.Message, StringComparison.Ordinal);
    }

    private static CompiledRun Compile(TestModel model, OnnxImportOptions options)
    {
        var graph = model.Build(options).Graph(OnnxGraphAdapter.MainGraph);
        var compiled = CompiledModel.Compile(graph, new PlacementOptions { Devices = [new DeviceSlot { Device = Providers.Cpu }], Compile = new CompileOptions() });
        return new CompiledRun(graph, compiled);
    }

    /// <summary>A compiled test graph with its run parameters.</summary>
    private sealed class CompiledRun(ComputeGraph graph, CompiledModel model) : IDisposable
    {
        public CompiledModel Model { get; } = model;

        public RunParameters Parameters { get; } = new();

        public Value Input(string name) => graph.Inputs.First(i => i.Name == name);

        public float[] Floats(string name, int count)
        {
            var values = new float[count];
            Model.GetOutput<float>(name, values);
            return values;
        }

        public int[] Ints(string name, int count)
        {
            var values = new int[count];
            Model.GetOutput<int>(name, values);
            return values;
        }

        public void Dispose() => Model.Dispose();
    }
}
