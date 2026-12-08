using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Hip.Tests;

/// <summary>
/// Models compile for AMD GPU models without a GPU (<see cref="HipProvider.CompilePortableAsync"/>): the shared lowering with the HIP
/// target, Slang's CUDA C++ and hiprtc give one code object per kernel. Skipped without hiprtc.
/// </summary>
public sealed class HipCodeTests
{
    [Theory]
    [InlineData("rx-7900-xtx", "gfx1100")]
    [InlineData("rx-9070-xt", "gfx1201")]
    [InlineData("radeon-8060s", "gfx1151")]
    [InlineData("mi300x", "gfx942")]
    [InlineData("mi355x", "gfx950")]
    public async Task ProfileDeviceCompilesEveryKernelOfAWorkload(string model, string architecture)
    {
        HipTestEnvironment.RequireHiprtc();
        var provider = new HipProvider();
        var profile = provider.CreateKnownProfile(model);

        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(profile, Workload), TestContext.Current.CancellationToken);

        Assert.Equal("hip", portable.Provider);
        Assert.Equal("hsaco_" + architecture, portable.Format);
        Assert.NotEmpty(portable.Entries);
        Assert.All(portable.Entries.Keys, key => Assert.StartsWith(SlangCompiler.KernelKeyPrefix, key));
        Assert.All(portable.Entries.Values, code => HipTestEnvironment.AssertAmdGpuElf(HipTestEnvironment.CodeObject(code.Span)));
        // Every kernel compiled with its prelude selection (#2078), none needed the whole prelude.
        var (kernels, time, wholePrelude) = HiprtcTranslator.Statistics;
        var (started, inWorkers, disabled) = HiprtcWorkerPool.Shared.Statistics;
        TestContext.Current.SendDiagnosticMessage($"hiprtc so far in this process: {kernels} kernels in {time.TotalSeconds:F1} s ({time.TotalMilliseconds / Math.Max(kernels, 1):F0} ms each), " +
            $"{inWorkers} in {started} worker processes started{(disabled is null ? "" : " (workers off: " + disabled + ")")}");
        Assert.Equal(0, wholePrelude);
    }

    /// <summary>
    /// A pre-norm MLP block over f16, Q4_K, Q6_K and Q8_0 weights with softmax and GELU, attention, expert-indexed Q4_K matmuls and a
    /// convolution (the workload of the CUDA provider's code tests), and a wide LayerNorm (its workgroup form <c>layernorm_wg</c> reads
    /// the lane id: PTX asm on CUDA, <c>__lane_id()</c> on HIP), compiled on <paramref name="device"/>.
    /// </summary>
    internal static void Workload(IComputeDevice device, CompilationArtifacts artifacts, CancellationToken cancellationToken)
    {
        foreach (var (graph, reduced) in new[] { (BuildBlock(), false), (BuildAttention(), true), (BuildExperts(), false), (BuildConvolution(), true), (BuildLayerNorm(), false) })
        {
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For, MatrixPrecision = reduced ? MatrixPrecision.Reduced : MatrixPrecision.Strict },
                DeviceReserveBytes = 0,
            });
        }
    }

    private static ComputeGraph BuildLayerNorm()
    {
        const int Width = 768;
        var tg = new TG("hip-layernorm");
        var x = tg.InF("x", TG.T, Width);
        tg.B.Output("y", tg.B.Emit1("LayerNorm", [x, tg.RandW("lw", DataType.F32, 1f, Width), tg.RandW("lb", DataType.F32, 0.1f, Width)], Attributes.From(("eps", 1e-6f))));
        return tg.B.Build();
    }

    private static ComputeGraph BuildConvolution()
    {
        var tg = new TG("hip-conv");
        var x = tg.InF("x", Dim.Of(1), 64, 32, 32);
        var attributes = Attributes.From(("strides", new long[] { 1, 1 }), ("pads", new long[] { 1, 1, 1, 1 }), ("dilations", new long[] { 1, 1 }), ("groups", 1L));
        tg.B.Output("y", tg.B.Emit1("Conv", [x, tg.RandW("w", DataType.F16, 0.1f, 128, 64, 3, 3)], attributes));
        return tg.B.Build();
    }

    private static ComputeGraph BuildExperts()
    {
        var tg = new TG("hip-experts");
        var x = tg.InF("x", TG.T, 256);
        var ids = tg.In("ids", DataType.I32, TG.T, 2);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [x, tg.RandW("experts", DataType.Q4_K, 0.3f, 8, 128, 256), ids]));
        return tg.B.Build();
    }

    private static ComputeGraph BuildAttention()
    {
        const int Heads = 4;
        const int HeadSize = 64;
        var tg = new TG("hip-attention");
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
        var tg = new TG("hip-block");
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
