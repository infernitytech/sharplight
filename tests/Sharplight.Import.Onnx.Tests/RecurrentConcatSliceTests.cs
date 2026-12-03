using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Vulkan;
using Xunit;

namespace Sharplight.Import.Onnx.Tests;

/// <summary>
/// Bidirectional RNN outputs (#527): the translator builds Y [seq, 2, B, H] as a concatenation over time of per-step direction
/// concatenations of the step states reshaped to [1, 1, B, H] (in chunks of 64 for long sequences). The GPU lowering computes each
/// step state in its slice of Y through the reshape and the nested concatenations, so no concat launch is left, while the states
/// still feed the next step's recurrent product. Two runs with different inputs (the arena is reused) against the CPU.
/// </summary>
public sealed class RecurrentConcatSliceTests
{
    private const int Batch = 2;
    private const int InputSize = 8;
    private const int Hidden = 32;   // B · H · 4 = 256 bytes per step slice: aligned for in-place slices

    private static TestModel Model(string op, int seq)
    {
        int gates = op == "LSTM" ? 4 : 3;
        var r = new Random(seq * 7 + gates);
        float[] Rnd(long n, float scale) => [.. Enumerable.Range(0, (int)n).Select(_ => (float)((r.NextDouble() * 2 - 1) * scale))];
        var m = new TestModel().Opset(14).Input("x", seq, Batch, InputSize)
            .InitF32("W", [2, gates * Hidden, InputSize], Rnd(2L * gates * Hidden * InputSize, 0.4f))
            .InitF32("R", [2, gates * Hidden, Hidden], Rnd(2L * gates * Hidden * Hidden, 0.2f))
            .InitF32("B", [2, 2 * gates * Hidden], Rnd(2L * 2 * gates * Hidden, 0.1f));
        string[] outputs = op == "LSTM" ? ["y", "y_h", "y_c"] : ["y", "y_h"];
        m.Node(op, ["x", "W", "R", "B"], outputs, TestModel.AttrS("direction", "bidirectional"), TestModel.Attr("hidden_size", Hidden))
            .Output("y", seq, 2, Batch, Hidden).Output("y_h", 2, Batch, Hidden);
        if (op == "LSTM")
        {
            m.Output("y_c", 2, Batch, Hidden);
        }

        return m;
    }

    [Theory]
    [InlineData("LSTM", 70)]
    [InlineData("GRU", 20)]
    public void StepStatesWrittenIntoOutput(string op, int seq)
    {
        var gpu = Providers.GpuOrSkip();
        string path = Path.Combine(Path.GetTempPath(), $"sl-rnn-concat-{Guid.NewGuid():N}.onnx");
        File.WriteAllBytes(path, Model(op, seq).ToBytes());
        try
        {
            var graph = OnnxExec.Import(path, null, out var def);
            try
            {
                Check(gpu, graph, path, op, seq);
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

    private static void Check(IComputeDevice gpu, ComputeGraph graph, string path, string op, int seq)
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

        for (int step = 0; step < 2; step++)
        {
            var rnd = new Random(100 * step + seq);
            float[] x = [.. Enumerable.Range(0, seq * Batch * InputSize).Select(_ => (float)(rnd.NextDouble() * 2 - 1))];
            var expected = OnnxExec.Run(path, null, Providers.Cpu, 1, [x]);
            var run = new RunParameters();
            run.Symbols[OnnxGraphAdapter.BatchSymbol] = 1;
            compiled.SetInput<float>(graph.Inputs[0], x);
            compiled.Run(run);
            int o = 0;
            foreach (var (name, _) in graph.Outputs)
            {
                var actual = new float[expected.Outputs[o].Length];
                compiled.GetOutput<float>(name, actual);
                for (int i = 0; i < actual.Length; i++)
                {
                    float b = expected.Outputs[o][i];
                    Assert.True(Math.Abs(actual[i] - b) <= 2e-5 + 2e-5 * Math.Abs(b), $"{op} run {step} {name}[{i}]: gpu {actual[i]} vs cpu {b}");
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
            // Per run: Y_h (and Y_c) stack the last states of both directions, at most one launch each; Y itself needs none (copies
            // batched with other kernels show as "batch[... concat ...]").
            int launches = profile.Where(p => p.Key.Contains("concat", StringComparison.Ordinal)).Sum(p => p.Value.Count);
            int stacks = 2 * (op == "LSTM" ? 2 : 1);
            bool inPlace = Environment.GetEnvironmentVariable("SHARPLIGHT_NO_CONCAT_IN_PLACE") is null or "" or "0";
            Assert.True(inPlace ? launches <= stacks : launches > stacks,
                $"{op}: {launches} concat launches in 2 runs among [{string.Join("; ", profile.Select(p => $"{p.Key} x{p.Value.Count}"))}]");
        }
    }
}
