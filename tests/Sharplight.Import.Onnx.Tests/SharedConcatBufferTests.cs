using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Vulkan;
using Xunit;

namespace Sharplight.Import.Onnx.Tests;

/// <summary>
/// RAFT's update block (#565): every refinement step concatenates the same context <c>inp</c> with its own motion features and flow,
/// and a 1x1 conv reads the concatenation. The steps' concatenations share one buffer, so <c>inp</c> is written once and no step
/// copies it: no concat launch is left (with <c>SHARPLIGHT_NO_SHARED_CONCAT_BUFFERS=1</c>, one per step after the first). Each step's
/// motion and flow overwrite the previous step's slices after the previous conv read them. Two runs with different inputs against the CPU.
/// </summary>
public sealed class SharedConcatBufferTests
{
    private const int Rows = 2;
    private const int Cols = 3;
    private const int Channels = 8;   // 8 · 6 · 4 = 192 bytes per part: elementwise slices need 16-byte alignment only
    private const int Steps = 4;

    private static TestModel Model()
    {
        var weights = Enumerable.Range(0, Channels * 3 * Channels).Select(i => (float)Math.Sin(i * 0.37) * 0.3f).ToArray();
        var m = new TestModel().Opset(16)
            .Input("ctx", 1, Channels, Rows, Cols).Input("h0", 1, Channels, Rows, Cols).Input("coords", 1, Channels, Rows, Cols)
            .Input("base", 1, Channels, Rows, Cols)
            .InitF32("w", [Channels, 3 * Channels, 1, 1], weights)
            .Node("Relu", ["ctx"], ["inp"]);
        string h = "h0";
        string c = "coords";
        for (int k = 0; k < Steps; k++)
        {
            m.Node("Sigmoid", [h], [$"motion{k}"])
                .Node("Add", [c, h], [$"c{k}"])
                .Node("Sub", [$"c{k}", "base"], [$"flow{k}"])
                .Node("Concat", ["inp", $"motion{k}", $"flow{k}"], [$"x{k}"], TestModel.Attr("axis", 1))
                .Node("Conv", [$"x{k}", "w"], [$"conv{k}"])
                .Node("Tanh", [$"conv{k}"], [$"h{k + 1}"]);
            h = $"h{k + 1}";
            c = $"c{k}";
        }

        return m.Output(h, 1, Channels, Rows, Cols);
    }

    [Fact]
    public void StepsShareOneConcatenationBuffer()
    {
        var gpu = Providers.GpuOrSkip();
        string path = Path.Combine(Path.GetTempPath(), $"sl-shared-concat-{Guid.NewGuid():N}.onnx");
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

        int size = Channels * Rows * Cols;
        for (int step = 0; step < 2; step++)
        {
            var rnd = new Random(100 * step + 565);
            var inputs = Enumerable.Range(0, 4).Select(_ => Enumerable.Range(0, size).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray()).ToList();
            var expected = OnnxExec.Run(path, null, Providers.Cpu, 1, inputs);
            var run = new RunParameters();
            run.Symbols[OnnxGraphAdapter.BatchSymbol] = 1;
            for (int i = 0; i < inputs.Count; i++)
            {
                compiled.SetInput<float>(graph.Inputs[i], inputs[i]);
            }

            compiled.Run(run);
            var (name, _) = graph.Outputs.First();
            var actual = new float[expected.Outputs[0].Length];
            compiled.GetOutput<float>(name, actual);
            for (int i = 0; i < actual.Length; i++)
            {
                float b = expected.Outputs[0][i];
                // The conv may take f16 products on the GPU.
                Assert.True(Math.Abs(actual[i] - b) <= 2e-3 + 2e-3 * Math.Abs(b), $"run {step} {name}[{i}]: gpu {actual[i]} vs cpu {b}");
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
            bool shared = Environment.GetEnvironmentVariable("SHARPLIGHT_NO_SHARED_CONCAT_BUFFERS") is null or "" or "0"
                          && Environment.GetEnvironmentVariable("SHARPLIGHT_NO_CONCAT_IN_PLACE") is null or "" or "0";
            Assert.True(shared ? launches == 0 : launches > 0,
                $"{launches} concat launches in 2 runs among [{string.Join("; ", profile.Select(p => $"{p.Key} x{p.Value.Count}"))}]");
        }
    }
}
