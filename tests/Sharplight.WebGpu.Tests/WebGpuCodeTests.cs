using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.WebGpu.Tests;

/// <summary>
/// Models compile to WGSL without a GPU (<see cref="WebGpuProfileDevice"/>): the shared lowering with the WGSL target, the pointer
/// rewrite of <see cref="WgslSourceRewriter"/> and Slang's WGSL back end give WGSL source per kernel.
/// </summary>
public sealed class WebGpuCodeTests
{
    internal static DeviceProfile Profile(int subgroupSize = 32, int slots = 15, bool f16 = false) => new()
    {
        Provider = "webgpu",
        Name = "WebGPU test profile",
        CodeTarget = WebGpuCodeGenerator.CodeTargetOf(subgroupSize, slots),
        SubgroupSize = subgroupSize,
        MaxSharedMemory = 32768,
        Features = f16 ? [DeviceFeatures.SubgroupOps, DeviceFeatures.Float16] : [DeviceFeatures.SubgroupOps],
        Properties = new Dictionary<string, string> { ["max_workgroup_invocations"] = "1024" },
    };

    public static TheoryData<string> Graphs => ["block", "attention", "experts", "conv"];

    [Theory]
    [MemberData(nameof(Graphs))]
    public void ProfileDeviceCompilesEveryKernelOfAGraph(string graph)
    {
        using var device = new WebGpuProfileDevice(Profile(), new DeviceOptions());
        var artifacts = new CompilationArtifacts();
        var (g, reduced) = Build(graph);
        using var model = CompiledModel.Compile(g, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For, MatrixPrecision = reduced ? MatrixPrecision.Reduced : MatrixPrecision.Strict },
            DeviceReserveBytes = 0,
        });
        var portable = artifacts.PortableCodeFor(device);
        Assert.NotEmpty(portable.Entries);
        Assert.All(portable.Entries.Values, code => Assert.Contains("@compute", System.Text.Encoding.UTF8.GetString(code.Span), StringComparison.Ordinal));
    }

    internal static (ComputeGraph Graph, bool Reduced) Build(string name) => name switch
    {
        "block" => (BuildBlock(), false),
        "attention" => (BuildAttention(), true),
        "experts" => (BuildExperts(), false),
        "conv" => (BuildConvolution(), true),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static ComputeGraph BuildConvolution()
    {
        var tg = new TG("wgsl-conv");
        var x = tg.InF("x", Dim.Of(1), 64, 32, 32);
        var attributes = Attributes.From(("strides", new long[] { 1, 1 }), ("pads", new long[] { 1, 1, 1, 1 }), ("dilations", new long[] { 1, 1 }), ("groups", 1L));
        tg.B.Output("y", tg.B.Emit1("Conv", [x, tg.RandW("w", DataType.F16, 0.1f, 128, 64, 3, 3)], attributes));
        return tg.B.Build();
    }

    private static ComputeGraph BuildExperts()
    {
        var tg = new TG("wgsl-experts");
        var x = tg.InF("x", TG.T, 256);
        var ids = tg.In("ids", DataType.I32, TG.T, 2);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [x, tg.RandW("experts", DataType.Q4_K, 0.3f, 8, 128, 256), ids]));
        return tg.B.Build();
    }

    private static ComputeGraph BuildAttention()
    {
        const int Heads = 4;
        const int HeadSize = 64;
        var tg = new TG("wgsl-attention");
        var q = tg.InF("q", TG.T, Heads, HeadSize);
        var k = tg.InF("k", Dim.Of(64), Heads, HeadSize);
        var v = tg.InF("v", Dim.Of(64), Heads, HeadSize);
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v], Attributes.From(("scale", 0.125f))));
        return tg.B.Build();
    }

    private static ComputeGraph BuildBlock()
    {
        const int Hidden = 256;
        const int Ffn = 512;
        var tg = new TG("wgsl-block");
        var x = tg.InF("x", TG.T, Hidden);
        var norm = tg.B.Emit1("RmsNorm", [x, tg.RandW("norm", DataType.F32, 1f, Hidden)], Attributes.From(("eps", 1e-6f)));
        var gate = tg.B.MatMul(norm, tg.RandW("gate", DataType.Q4_K, 0.3f, Ffn, Hidden));
        var up = tg.B.MatMul(norm, tg.RandW("up", DataType.F16, 0.3f, Ffn, Hidden));
        var hidden = tg.B.Mul(tg.B.Silu(gate), up);
        var down = tg.B.MatMul(hidden, tg.RandW("down", DataType.Q6_K, 0.3f, Hidden, Ffn));
        var mixed = tg.B.MatMul(tg.B.Add(down, x), tg.RandW("out", DataType.Q8_0, 0.3f, Hidden, Hidden));
        tg.B.Output("y", tg.B.Emit1("Softmax", [mixed], Attributes.From(("scale", 1f))));
        tg.B.Output("g", tg.B.Unary("Gelu", mixed));
        return tg.B.Build();
    }
}
