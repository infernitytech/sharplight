using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;
using Switches = Sharplight.Shaders.DiagnosticSwitches;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The stream mix of gated hyper-connections in the hand-written f16 GEMM's store (#2819, <c>H_MIX</c>): the graph of
/// <c>HyperConnections.Mix</c> (stream norm, down projection, sigmoid gate [T, 4·2048], Σ_s gate_s · xn_s / 4). From the GEMM's first rows
/// the gate product writes the [T, 2048] mix itself; below (decode rows) the product with its sigmoid and the mix group's launch run.
/// </summary>
public sealed class StreamMixGemmCodeTests
{
    private const int Streams = 4;
    private const int Hidden = 2048;
    private const int Rank = 256;

    private static (ComputeGraph Graph, Value X, Value Mixed) MixGraph(TG tg, Dim rows)
    {
        var b = tg.B;
        var x = tg.InF("x", rows, Streams * Hidden);
        var norm = b.Reshape(tg.Const("norm", Rnd.F(Streams * Hidden, 5, 1f), Streams * Hidden), Streams, Hidden);
        var xn = b.Mul(b.RmsNorm(b.Reshape(x, 0, Streams, Hidden), null, 1e-6f), norm);
        var flat = b.Reshape(xn, 0, (long)Streams * Hidden);
        var low = b.Silu(b.Scale(b.MatMul(flat, tg.RandW("down", DataType.F16, 0.02f, Rank, Streams * Hidden)), 1f / Streams));
        var gate = b.Sigmoid(b.MatMul(low, tg.RandW("up", DataType.F16, 0.1f, Streams * Hidden, Rank)));
        Value? sum = null;
        for (int s = 0; s < Streams; s++)
        {
            var product = b.Mul(b.Slice(gate, 1, (long)s * Hidden, Hidden), b.Slice(flat, 1, (long)s * Hidden, Hidden));
            sum = sum is null ? product : b.Add(sum, product);
        }

        var mixed = b.Scale(sum!, 1f / Streams);
        b.Output("mixed", mixed);
        return (b.Build(), x, mixed);
    }

    /// <summary>Lowered for sm_120 and sm_89 through NVRTC: which launches run at a decode, a short-prompt and a prompt-step row count.</summary>
    [Theory]
    [InlineData(120, 2048, true)]
    [InlineData(120, 300, true)]
    [InlineData(120, 32, false)]
    [InlineData(89, 1100, true)]
    public void TheGateGemmStoresTheMix(int computeCapability, int rows, bool fused)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Switches.NativeStreamMix && !Switches.NoMatMulEpilogue && Switches.NativeStreamMixMinRows is null
            && Switches.LibraryGemmMinRows is null, "a #2819 switch is set");
        var tg = new TG();
        var (graph, x, mixed) = MixGraph(tg, TG.T);
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [mixed], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(computeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(computeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = computeCapability == 89 ? 128 : 188,
            Compile = new CompileOptions { MaxTokens = 2048, MatrixPrecision = MatrixPrecision.Fast },
        });
        var bindings = new Bindings(new Dictionary<string, long> { ["T"] = rows });
        var running = program.Launches.Where(l => l.Variants.Any(v => v.When(bindings))).Select(l => l.Name).ToList();
        string all = string.Join("; ", running);
        bool mixLaunch = running.Any(n => n.Contains("[256→8192]", StringComparison.Ordinal) && n.Contains("+4 streams fused[Mul,Mul,Add,Mul,Add,Mul,Add,Scale]", StringComparison.Ordinal));
        // The product's own launches (any GEMM writing the [T, 8192] gate) and the mix group's.
        bool gateLaunch = running.Any(n => n.Contains("[256→8192]", StringComparison.Ordinal) && !n.Contains("streams", StringComparison.Ordinal));
        bool groupLaunch = running.Any(n => n.StartsWith("fused[Mul,Mul,Add", StringComparison.Ordinal));
        Assert.True(mixLaunch == fused, all);
        Assert.True(gateLaunch != fused, all);
        Assert.True(groupLaunch != fused, all);
        foreach (var variant in program.Launches.Where(l => l.Name.Contains("streams fused", StringComparison.Ordinal)).SelectMany(l => l.Variants))
        {
            Assert.NotEmpty(variant.Kernel.Code);
        }
    }

    /// <summary>
    /// On the device: the mix from the gate GEMM's store (tensor copies, and without them the asynchronous copies) against the forms without
    /// the hand-written GEMM (gemm_cm2 with the sigmoid, the mix group's launch) and against the CPU; batches inside a token tile, one past
    /// a tile boundary, a stream-K count and a decode count (which runs the product and the group's launch).
    /// </summary>
    [Theory]
    [InlineData(40)]
    [InlineData(129)]
    [InlineData(300)]
    [InlineData(1100)]
    [InlineData(2048)]
    public void MixMatchesTheFormsWithoutIt(int rows)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmF16), "The GPU has no hand-written f16 GEMM (compute capability below 8.0).");
        Assert.SkipUnless(Switches.NativeStreamMix && !Switches.NoMatMulEpilogue, "SHARPLIGHT_NATIVE_STREAM_MIX=0");
        var input = Rnd.F((long)rows * Streams * Hidden, 17, 2f);
        var actual = Run(provider.OpenDevice(info), rows, input, out var launches);
        Assert.Equal(rows >= 65, launches.Any(l => l.Contains("streams fused", StringComparison.Ordinal)));
        double scale = actual.Max(MathF.Abs);
        var references = new List<(string Name, float[] Values)>();
        foreach (string[] features in new string[][] { [DeviceFeatures.TensorCopies], [DeviceFeatures.NativeGemmF16, DeviceFeatures.LibraryGemm] })
        {
            var options = new DeviceOptions();
            options.DisabledFeatures.UnionWith(features);
            references.Add(("without " + string.Join(", ", features), Run(provider.OpenDevice(info, options), rows, input, out _)));
        }

        var cpu = new Cpu.CpuProvider();
        references.Add(("CPU", Run(cpu.OpenDevice(cpu.GetDevices()[0]), rows, input, out _)));
        foreach (var (name, reference) in references)
        {
            Assert.Equal(reference.Length, actual.Length);
            // The f16 activations of the gate product (the CPU sums f32 values) leave ~1e-3 of the gate in each stream's term.
            double tolerance = name == "CPU" ? 3e-3 * scale : 2e-4 * scale;
            for (int i = 0; i < reference.Length; i++)
            {
                Assert.True(Math.Abs(reference[i] - actual[i]) <= tolerance, $"T={rows}: mixed[{i}] {actual[i]} vs {reference[i]} ({name})");
            }
        }
    }

    private static float[] Run(IComputeDevice device, int rows, float[] input, out string[] launches)
    {
        using (device)
        {
            var tg = new TG("stream-mix");
            var (graph, _, _) = MixGraph(tg, TG.T);
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 2048, ContextLength = 2048, MatrixPrecision = MatrixPrecision.Fast },
                DeviceReserveBytes = 0,
            });
            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            var cuda = model.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            model.Run(parameters);
            launches = [.. cuda.SelectMany(c => c.ProfileData.Keys)];
            var output = new float[rows * Hidden];
            model.GetOutput<float>("mixed", output);
            return output;
        }
    }
}
