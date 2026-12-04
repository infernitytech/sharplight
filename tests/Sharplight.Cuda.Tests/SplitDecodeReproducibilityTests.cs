using System.Runtime.InteropServices;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Split decode passes (#1411): with routed experts on the CPU fallback, passes of up to 4 rows compute part of each row's slots on the GPU
/// (sparse compilations) and the rest on the CPU. The share that follows the measured pass times changes from pass to pass, and the devices round
/// their products differently, so the same input gave different outputs; <see cref="PlacementOptions.ReproducibleSplitDecode"/> fixes the share.
/// </summary>
public sealed class SplitDecodeReproducibilityTests
{
    private const int Hidden = 128;
    // 16 experts per slot at least, so the layers get sparse compilations (CompiledModel.SparseMinExpertsPerSlot x SparseExpertRows).
    private const int Experts = 64;
    private const int Slots = 2;
    private const int Inner = 256;
    private const int Layers = 24;

    private static ComputeGraph BuildGraph(out Value x)
    {
        var tg = new TG();
        x = tg.InF("x", TG.T, Hidden);
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            h = tg.B.MatMul(h, tg.WF($"dense{layer}", Rnd.F(Hidden * Hidden, layer, 0.05f), Hidden, Hidden));
            var logits = tg.B.MatMul(h, tg.WF($"router{layer}", Rnd.F(Experts * Hidden, 300 + layer, 1f), Experts, Hidden));
            var top = tg.B.Emit("TopK", [logits], Attributes.From(("k", (long)Slots)));
            var slotWeightRows = tg.B.Reshape(tg.B.Emit1("Softmax", [top[0]]), 0, Slots, 1);
            var up = tg.B.Emit1("MatMulId", [h, tg.WF($"up{layer}", Rnd.F(Experts * Inner * Hidden, 1000 + layer, 0.05f), Experts, Inner, Hidden), top[1]]);
            var act = tg.B.Emit1("Silu", [up]);
            var down = tg.B.Emit1("MatMulId", [act, tg.WF($"down{layer}", Rnd.F(Experts * Hidden * Inner, 2000 + layer, 0.05f), Experts, Hidden, Inner), top[1]]);
            var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, slotWeightRows), 0, 2, 1)]);
            h = tg.B.Add(h, tg.B.Reshape(summed, 0, Hidden));
        }

        tg.B.Output("y", h);
        return tg.B.Build();
    }

    /// <summary>
    /// Under a device memory limit the experts of most layers go to the CPU; with <see cref="PlacementOptions.ReproducibleSplitDecode"/> every
    /// one-row pass of the same input (split between the devices) gives the same bits, between prompt-sized passes too.
    /// </summary>
    [Fact]
    public void SplitDecodePassesRepeatBitForBit()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var options = new DeviceOptions { UseCompilationCache = false };
        options.MemoryLimits.DeviceMemory = 300L << 20;
        using var device = (CudaDevice)provider.OpenDevice(provider.GetDevices()[0], options);
        // A driver that cannot page-lock the weights read-only (#1427) splits only with the selected experts copied through staging.
        device.StagedExpertCopies |= !device.ReadOnlyHostRegister;
        var cpuProvider = new CpuProvider();
        using var cpu = cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]);
        var graph = BuildGraph(out var x);
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Fallback = new DeviceSlot { Device = cpu },
            Compile = new CompileOptions { MaxTokens = 16, ContextLength = 16 },
            DeviceReserveBytes = 16L << 20,
            ReproducibleSplitDecode = true,
        });
        Assert.True(model.SparseSegmentCount > 0, "no layer splits its decode passes");
        var first = new Dictionary<int, float[]>();
        int compared = 0;
        foreach (int rows in new[] { 1, 1, 8, 1, 1, 1, 1, 1, 1, 1, 1, 8, 1, 1, 1, 1, 1, 1, 1, 1 })
        {
            var input = Rnd.F(rows * Hidden, 3 + rows, 1f);
            model.SetInput(x, MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            model.Run(parameters);
            var y = new float[rows * Hidden];
            model.GetOutput<float>("y", y);
            Assert.All(y, v => Assert.True(float.IsFinite(v)));
            if (first.TryAdd(rows, y))
            {
                continue;
            }

            Assert.Equal(first[rows], y);
            compared++;
        }

        Assert.Equal(18, compared);
    }
}
