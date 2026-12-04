using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Runtime.Experts;
using Sharplight.Tests;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The decode tier of routed experts on disk on the GPU under test (<see cref="DeviceExpertTier"/>, #1309; the CUDA original is
/// Sharplight.Cuda.Tests' DiskExpertDecodeTierTests): between prompt passes the streamed bank keeps the experts decode selects most, and decode
/// passes of the disk layers compute those on the GPU in place (the GPU's share sees id -1 for the CPU's slots) and the others on the CPU.
/// Decode outputs must equal resident experts' (within the GPU's and the CPU's rounding), also after a prompt pass overwrote the bank and the
/// next decode pass refilled it.
/// </summary>
public sealed class DiskExpertDecodeTierTests
{
    private const int Hidden = 128;
    private const int Inner = 256;
    private const int Experts = 64;
    private const int Slots = 2;
    private const int Layers = 3;
    private const int MinRows = 16;
    private const long LayerExperts = 3L * Experts * Inner * Hidden * sizeof(float);

    /// <summary>MoE layers (a dense projection, a router, gated experts, the weighted slot sum) over the weights of <paramref name="file"/>.</summary>
    private static ComputeGraph BuildGraph(FileWeights file, out Value x, out long denseBytes)
    {
        var tg = new TG();
        Value Weight(string name, int seed, float scale, params long[] dims)
        {
            tg.Weights[name] = file.AddF32(name, Rnd.F((int)dims.Aggregate(1L, (a, b) => a * b), seed, scale), dims);
            return tg.B.Weight(name);
        }

        x = tg.InF("x", TG.T, Hidden);
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            h = tg.B.MatMul(h, Weight($"dense{layer}", layer, 0.08f, Hidden, Hidden));
            var logits = tg.B.MatMul(h, Weight($"router{layer}", 100 + layer, 1f, Experts, Hidden));
            var top = tg.B.Emit("TopK", [logits], Attributes.From(("k", (long)Slots)));
            var slotWeightRows = tg.B.Reshape(tg.B.Emit1("Softmax", [top[0]]), 0, Slots, 1);
            var gate = tg.B.Emit1("MatMulId", [h, Weight($"gate{layer}", 200 + layer, 0.08f, Experts, Inner, Hidden), top[1]]);
            var up = tg.B.Emit1("MatMulId", [h, Weight($"up{layer}", 300 + layer, 0.08f, Experts, Inner, Hidden), top[1]]);
            var act = tg.B.Mul(tg.B.Emit1("Silu", [gate]), up);
            var down = tg.B.Emit1("MatMulId", [act, Weight($"down{layer}", 400 + layer, 0.06f, Experts, Hidden, Inner), top[1]]);
            var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, slotWeightRows), 0, 2, 1)]);
            h = tg.B.Add(h, tg.B.Reshape(summed, 0, Hidden));
        }

        tg.B.Output("y", h);
        denseBytes = Layers * (Hidden + Experts) * Hidden * (long)sizeof(float);
        return tg.B.Build();
    }

    /// <summary>The dense layers and one layer's streamed experts on the GPU, every layer's experts on the CPU.</summary>
    private static PlacementOptions Options(IComputeDevice gpu, long denseBytes, ExpertStore? store) => new()
    {
        Devices = [new DeviceSlot { Device = gpu, MemoryLimit = denseBytes + (8L << 20) + LayerExperts }],
        Fallback = new DeviceSlot { Device = Gpu.Cpu },
        Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64, DiskExperts = store },
        DeviceReserveBytes = 0,
        SegmentReserveBytes = 0,
        StreamExpertsMinRows = MinRows,
    };

    private static float[] Run(CompiledModel model, Value x, float[] input, int rows)
    {
        model.SetInput(x, MemoryMarshal.AsBytes(input.AsSpan()));
        var parameters = new RunParameters();
        parameters.Symbols["T"] = rows;
        model.Run(parameters);
        var y = new float[rows * Hidden];
        model.GetOutput<float>("y", y);
        return y;
    }

    [Fact]
    public void DecodePassesFromTheTierMatchResidentExperts()
    {
        Assert.SkipUnless(CompiledModel.SparseExpertRows >= 3, "SHARPLIGHT_SPARSE_EXPERT_ROWS turns decode splits off.");
        // The segments of Vulkan and CUDA hold the tier (IDiskExpertBankSegment); Metal's do not yet.
        Assert.SkipWhen(TestSwitches.Provider == "metal", "Metal segments do not hold a decode tier.");
        using var gpu = Gpu.Open(new DeviceOptions { UseCompilationCache = false });
        Assert.SkipUnless(gpu.StreamsFromExpertCache, "The device does not copy from the expert cache.");
        using var file = new FileWeights();
        var graph = BuildGraph(file, out var x, out long denseBytes);
        // Less than two layers' experts (24 MiB each): they stay on disk.
        using var store = new ExpertStore(40L << 20, ExpertReaders.CreateThreads(4));
        using var model = CompiledModel.Compile(graph, Options(gpu, denseBytes, store));
        using var reference = CompiledModel.Compile(graph, Options(gpu, denseBytes, null));
        Assert.Equal(Layers, model.Plan.DiskExpertGroups.Count);
        Assert.Equal(Layers, model.StreamedSegmentCount);

        int seed = 0;
        foreach (int prompt in new[] { 40, 24 })
        {
            // A prompt pass streams every layer through the bank: the tier holds nothing until the next decode pass refills it from the
            // counts (the prompt's routing first).
            var input = Rnd.F(prompt * Hidden, ++seed, 1f);
            Assert.Equal(Run(reference, x, input, prompt), Run(model, x, input, prompt));
            Assert.Equal(0, model.DecodeTierExperts);
            long passes = model.DecodeTierPasses;
            foreach (int rows in new[] { 1, 2, 3, 1, 1, 2 })
            {
                input = Rnd.F(rows * Hidden, ++seed, 1f);
                var expected = Run(reference, x, input, rows);
                var actual = Run(model, x, input, rows);
                Assert.InRange(model.DecodeTierExperts, 1, Experts);
                for (int i = 0; i < expected.Length; i++)
                {
                    Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-4f * (1 + Math.Abs(expected[i])), $"rows {rows} [{i}]: {actual[i]} instead of {expected[i]}");
                }
            }

            // Two of every three layers' experts are not in the bank: most decode passes split.
            Assert.True(model.DecodeTierPasses - passes >= 6, $"{model.DecodeTierPasses - passes} tier passes");
        }
    }
}
