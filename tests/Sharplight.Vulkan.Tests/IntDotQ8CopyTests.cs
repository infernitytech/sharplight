using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The single-row dual gate / up int-dot matvec writes the q8_1 row of its product for the down projection's int-dot matvec (mmvq.slang
/// <c>MQ_Y8</c>, #1173): at one row the down projection runs without its own quantize_q8_1 launch, at more rows it quantizes. Where
/// workgroups cannot hand data to each other (WGSL), a layout whose workgroups own whole 32-value blocks writes it (<c>MQ_Y8L</c>, #2538),
/// except in the verification steps of compiles with row-invariant rows. Lowers without a device; the bytes equal quantize_q8_1's
/// (<see cref="RowInvarianceTests.GateUpDownMatMul"/>).
/// </summary>
public sealed class IntDotQ8CopyTests
{
    [Theory]
    [InlineData("q8_0", true)]
    [InlineData("q4_k", true)]
    [InlineData("q6_k", true)]
    [InlineData("q4_k", false)]
    [InlineData("q8_0", false)]
    [InlineData("q4_k", false, 4)]
    public void SingleRowsSkipTheDownProjectionsQuantize(string fmt, bool fences, int invariantRows = 0)
    {
        Assert.SkipWhen(!Sharplight.Shaders.DiagnosticSwitches.IntDotQ8Copy || !Sharplight.Shaders.DiagnosticSwitches.IntDotQ8LocalCopy,
            "SHARPLIGHT_MMVQ_Y8=0 / SHARPLIGHT_MMVQ_Y8_LOCAL=0");
        const int K = 1024, N = 4096;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var g = tg.B.MatMul(x, tg.RandW("wg", DataType.Get(fmt), 0.03f, N, K));
        var u = tg.B.MatMul(x, tg.RandW("wu", DataType.Get(fmt), 0.03f, N, K));
        var y = tg.B.MatMul(tg.B.Mul(tg.B.Silu(g), u), tg.RandW("wd", DataType.Get(fmt), 0.03f, K, N));
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Target = ShaderTarget.SpirV,
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot },
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            CrossWorkgroupFences = fences,
            Compile = new CompileOptions { MaxTokens = 8, ExactSingleRowActivations = false, RowInvariantRows = invariantRows },
        });

        for (int rows = 1; rows <= 2; rows++)
        {
            // With row-invariant rows, the verification steps' program (the plain steps' one may write the q8_1 row in the workgroup).
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows, [WellKnown.RowInvariantStepSymbol] = invariantRows > 0 ? 1 : 0 });
            var names = program.Launches.Where(l => l.Select(b) is not null).Select(l => l.Name).ToList();
            int quantizes = names.Count(n => n.EndsWith("x→q8", StringComparison.Ordinal));
            Assert.True(quantizes == (rows == 1 && (fences || invariantRows == 0) ? 1 : 2), $"{rows} rows: {string.Join(", ", names)}");
        }
    }

    /// <summary>
    /// The down projection of a single-row step reading the q8_1 row the dual gate / up int-dot matvec wrote (<c>MQ_Y8</c>, or <c>MQ_Y8L</c>
    /// where workgroups cannot hand data to each other: WebGPU, #2538) stays within the int8 quantization error of the exact CPU oracle:
    /// a misplaced code or block scale would not. Run it on WebGPU with <c>SHARPLIGHT_TEST_PROVIDER=webgpu SHARPLIGHT_WEBGPU_TEST_GPU=1</c>
    /// (the fallback adapter has no int-dot).
    /// </summary>
    [Theory]
    [InlineData("q8_0", 1024, 3072)]
    [InlineData("q4_k", 1024, 3072)]
    [InlineData("q4_0", 512, 1536)]
    public void SingleRowDownProjectionOfTheQ8RowMatchesTheOracle(string fmt, int k, int n)
    {
        Gpu.Require();
        Assert.SkipWhen(!Gpu.Device!.Info.Features.Contains(DeviceFeatures.IntDot), "no int-dot on this device");
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var g = tg.B.MatMul(x, tg.RandW("wg", DataType.Get(fmt), 0.05f, n, k));
        var u = tg.B.MatMul(x, tg.RandW("wu", DataType.Get(fmt), 0.05f, n, k));
        tg.B.Output("z", tg.B.MatMul(tg.B.Mul(tg.B.Silu(g), u), tg.RandW("wd", DataType.Get(fmt), 0.05f, k, n)));
        var graph = tg.B.Build();
        var data = Rnd.F(k, 9);
        using var m = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions { MaxTokens = 8, ExactSingleRowActivations = false },
            DeviceReserveBytes = 0,
        });
        m.SetInput(x, MemoryMarshal.AsBytes(data.AsSpan()));
        var p = new RunParameters();
        p.Symbols["T"] = 1;
        m.Run(p);
        var z = new float[k];
        m.GetOutput<float>("z", z);
        var oracle = Diff.RunCpu(graph, [new Step(1, 0, (x, data))], maxTokens: 8)[0];

        double err = 0, norm = 0;
        for (int i = 0; i < k; i++)
        {
            Assert.True(float.IsFinite(z[i]), $"element {i} is {z[i]}");
            err += (z[i] - oracle[i]) * (double)(z[i] - oracle[i]);
            norm += oracle[i] * (double)oracle[i];
        }

        double relative = Math.Sqrt(err / norm);
        Assert.True(relative < 0.02, $"relative error {relative:G3} against the exact oracle");
    }
}
