using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Vulkan;
using Xunit;

namespace Sharplight.Import.Onnx.Tests;

/// <summary>
/// RAFT's concatenations (#538): the correlation lookups (GridSample outputs [N, 1, 3, 3] reshaped to [1, 2, 3, 9] and concatenated
/// along the last axis, so each lookup owns 9 values of every 36-value row) and the update block's concatenation whose 2-channel
/// flow (an elementwise value another node reads too) starts 16- but not 256-byte aligned. The GPU lowering computes every input in
/// its slice, so no concat launch is left. Two runs with different inputs (the arena is reused) against the CPU.
/// </summary>
public sealed class LookupConcatSliceTests
{
    private const int Rows = 2;
    private const int Cols = 3;
    private const int N = Rows * Cols;
    private const int Features = 62;   // 62 · 6 · 4 = 1488 bytes before the flow: 16-byte aligned only

    private static TestModel Model()
    {
        var m = new TestModel().Opset(16)
            .Input("corr0", N, 1, 8, 8).Input("corr1", N, 1, 4, 4).Input("grid", N, 3, 3, 2)
            .Input("feat", 1, Features, Rows, Cols).Input("coords", 1, 2, Rows, Cols).Input("base", 1, 2, Rows, Cols)
            .InitI64("view", [4], 1, Rows, Cols, 9);
        string[] lookups = new string[4];
        for (int l = 0; l < 4; l++)
        {
            m.InitF32($"s{l}", [1], [1f / (l + 1)])
                .Node("Mul", ["grid", $"s{l}"], [$"g{l}"])
                .Node("GridSample", [l % 2 == 0 ? "corr0" : "corr1", $"g{l}"], [$"gs{l}"], TestModel.Attr("align_corners", 1))
                .Node("Reshape", [$"gs{l}", "view"], [$"r{l}"]);
            lookups[l] = $"r{l}";
        }

        return m.Node("Concat", lookups, ["corr"], TestModel.Attr("axis", 3))
            .Node("Exp", ["corr"], ["corr_out"]).Output("corr_out", 1, Rows, Cols, 36)
            .Node("Relu", ["feat"], ["f"]).Node("Sub", ["coords", "base"], ["flow"])
            .Node("Concat", ["f", "flow"], ["motion"], TestModel.Attr("axis", 1))
            .Node("Neg", ["motion"], ["motion_out"]).Output("motion_out", 1, Features + 2, Rows, Cols)
            .Node("Mul", ["flow", "flow"], ["flow2"]).Output("flow2", 1, 2, Rows, Cols);
    }

    [Fact]
    public void LookupsAndFlowWrittenIntoTheirSlices()
    {
        var gpu = Providers.GpuOrSkip();
        string path = Path.Combine(Path.GetTempPath(), $"sl-lookup-concat-{Guid.NewGuid():N}.onnx");
        File.WriteAllBytes(path, Model().ToBytes());
        try
        {
            var graph = OnnxExec.Import(path, null, out var def);
            try
            {
                Check(gpu, graph, path);
            }
            finally
            {
                foreach (var d in def.OwnedResources)
                {
                    d.Dispose();
                }
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static void Check(IComputeDevice gpu, ComputeGraph graph, string path)
    {
        using var compiled = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = gpu }],
            Compile = new CompileOptions { SymbolBounds = new Dictionary<string, long> { [OnnxGraphAdapter.BatchSymbol] = 1 } },
            DeviceReserveBytes = 128L << 20,
        });
        Assert.Single(compiled.Segments);
        switch (compiled.Segments[0])
        {
            case VulkanSegment vulkan:
                vulkan.Profile = true;
                break;
            case CudaSegment cuda:
                cuda.Profile = true;
                break;
        }

        int[] sizes = [N * 64, N * 16, N * 18, Features * N, 2 * N, 2 * N];
        for (int step = 0; step < 2; step++)
        {
            var rnd = new Random(100 * step + 538);
            var inputs = sizes.Select(n => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray()).ToList();
            var expected = OnnxExec.Run(path, null, Providers.Cpu, 1, inputs);
            var run = new RunParameters();
            run.Symbols[OnnxGraphAdapter.BatchSymbol] = 1;
            for (int i = 0; i < inputs.Count; i++)
            {
                compiled.SetInput<float>(graph.Inputs[i], inputs[i]);
            }

            compiled.Run(run);
            int o = 0;
            foreach (var (name, _) in graph.Outputs)
            {
                var actual = new float[expected.Outputs[o].Length];
                compiled.GetOutput<float>(name, actual);
                for (int i = 0; i < actual.Length; i++)
                {
                    float b = expected.Outputs[o][i];
                    Assert.True(Math.Abs(actual[i] - b) <= 1e-5 + 1e-5 * Math.Abs(b), $"run {step} {name}[{i}]: gpu {actual[i]} vs cpu {b}");
                }

                o++;
            }
        }

        IReadOnlyDictionary<string, (double Ms, int Count, double MinMs)>? profile = compiled.Segments[0] switch
        {
            VulkanSegment vulkan => vulkan.ProfileData,
            CudaSegment cuda => cuda.ProfileData,
            _ => null,
        };
        if (profile is not null)
        {
            int launches = profile.Where(p => p.Key.Contains("concat", StringComparison.Ordinal)).Sum(p => p.Value.Count);
            bool inPlace = Environment.GetEnvironmentVariable("SHARPLIGHT_NO_CONCAT_IN_PLACE") is null or "" or "0";
            Assert.True(inPlace ? launches == 0 : launches > 0,
                $"{launches} concat launches in 2 runs among [{string.Join("; ", profile.Select(p => $"{p.Key} x{p.Value.Count}"))}]");
        }
    }
}
