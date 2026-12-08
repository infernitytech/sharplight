using System.Globalization;
using Sharplight.Graph.Optimization;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;
using Switches = Sharplight.Shaders.DiagnosticSwitches;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// #2102: Gemma's logit soft cap (<c>cap · tanh(logits / cap)</c>) after a Q8_0 LM head goes into the store of the GEMM that serves the
/// decode rows: the skinny GEMM (2-16 rows, int-dot weights) and the Slang int8 GEMM on CUDA (the rows below the hand-written int8 GEMM's,
/// e.g. 33-127 rows on Blackwell) as well as the hand-written one, instead of a launch of its own over the [rows, vocab] logits.
/// </summary>
public sealed class LogitSoftCapStoreTests
{
    private const int K = 2048;
    private const int N = 32768;
    private const float Cap = 3f;

    private static TG SoftCappedHead(string name)
    {
        var tg = new TG(name);
        var b = tg.B;
        var logits = b.MatMul(tg.InF("x", TG.T, K), tg.RandW("w", DataType.Q8_0, 0.05f, N, K));
        b.Output("y", b.Scale(b.Unary("Tanh", b.Scale(logits, 1f / Cap)), Cap, 0f, "logits_capped"));
        return tg;
    }

    [Fact]
    public void TheBlackwellDecodeRowsStoreTheCapInTheGemm()
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Switches.MmqCudaEpilogue && Switches.SkinnyIntDotEpilogue && Switches.SkinnyEpilogue,
            "SHARPLIGHT_MMQ_CUDA_EPILOGUE / SHARPLIGHT_SKINNY_INTDOT_EPILOGUE / SHARPLIGHT_SKINNY_EPILOGUE=0");
        const int ComputeCapability = 120;
        var graph = GraphOptimizer.Default.Optimize(SoftCappedHead("softcap-code").B.Build()).Graph;
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [.. graph.Inputs], Outputs = [.. graph.Outputs.Values], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(ComputeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(ComputeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = 170,
            Compile = new CompileOptions { MaxTokens = 256 },
        });

        var names = program.Launches.Select(l => l.Name).ToList();
        string all = string.Join("; ", names);
        Assert.True(names.Any(n => n.Contains(" skinny", StringComparison.Ordinal) && n.Contains("fused[Scale,Tanh,Scale]", StringComparison.Ordinal)), all);
        Assert.True(names.Any(n => n.Contains(" mmq fused[Scale,Tanh,Scale]", StringComparison.Ordinal)), all);
    }

    [Fact]
    public void DecodeRowsMatchTheCpuWithoutTheirOwnCapLaunch()
    {
        const int MaxRows = 64;
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        Assert.SkipUnless(Switches.MmqCudaEpilogue && Switches.SkinnyIntDotEpilogue && Switches.SkinnyEpilogue,
            "SHARPLIGHT_MMQ_CUDA_EPILOGUE / SHARPLIGHT_SKINNY_INTDOT_EPILOGUE / SHARPLIGHT_SKINNY_EPILOGUE=0");
        var info = provider.GetDevices()[0];

        var random = new Random(2102);
        var x = new float[(long)MaxRows * K];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        var graph = SoftCappedHead("softcap-gpu").B.Build();
        var cpuProvider = new Cpu.CpuProvider();
        using var cpuDevice = cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]);
        using var device = provider.OpenDevice(info, new DeviceOptions());
        CompiledModel Compile(IComputeDevice d) => CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = d }],
            Compile = new CompileOptions { MaxTokens = MaxRows, ContextLength = MaxRows },
            DeviceReserveBytes = 0,
        });
        using var cpu = Compile(cpuDevice);
        using var gpu = Compile(device);

        var launches = new List<string>();
        float[] Run(CompiledModel model, int rows)
        {
            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan(0, rows * K)));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            var cuda = model.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            model.Run(parameters);
            launches.AddRange(cuda.SelectMany(c => c.ProfileData.Keys.Select(key => $"T={rows}: {key.Trim(' ', '|')}")));
            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }

            var y = new float[(long)rows * N];
            model.GetOutput<float>("y", y);
            return y;
        }

        foreach (int rows in new[] { 1, 4, 16, 24, 64 })
        {
            var expected = Run(cpu, rows);
            var actual = Run(gpu, rows);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-2 * Cap,
                    string.Create(CultureInfo.InvariantCulture, $"{rows} rows: y[{i}] {actual[i]} vs {expected[i]}"));
            }
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Distinct()));
        bool OwnLaunch(int rows) => launches.Any(l => l.StartsWith($"T={rows}: fused[Scale,Tanh,Scale]", StringComparison.Ordinal));
        Assert.False(OwnLaunch(16), "16 rows (skinny GEMM) ran the soft cap as its own launch");
        Assert.False(OwnLaunch(64), "64 rows (int8 GEMM) ran the soft cap as its own launch");
    }
}
