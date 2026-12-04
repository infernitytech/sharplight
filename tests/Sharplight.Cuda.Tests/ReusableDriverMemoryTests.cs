using System.Runtime.InteropServices;
using Sharplight.Cuda.Interop;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The driver memory a CUDA device keeps after a compiled model is gone (#1422): the modules of the kernels it keeps loaded and the pool the
/// driver keeps destroyed streams' memory in. The next compilation takes that memory again instead of free memory, so it counts as available
/// (<see cref="CudaDevice.ReusableDriverBytes"/>); before, every compilation after a model's first saw up to ~60 MiB less available memory,
/// and a placement at the edge put one layer's experts on the CPU fallback instead of the GPU (Mistral Small 4 119B Q4_K_M on an RTX 5090: the
/// first decoder's logits differed from every later one's).
/// The graph has the layers of a mixture-of-experts model, so it loads the kernels of a real placement's device segments.
/// </summary>
[Collection(nameof(ReusableDriverMemoryTests))]
public sealed unsafe class ReusableDriverMemoryTests
{
    private const int Hidden = 128;
    private const int Experts = 16;
    private const int Slots = 2;
    private const int Inner = 512;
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
    /// A model compiled, run (one-row and prompt-sized passes) and disposed twice on one device without a device memory cap: the driver's
    /// free memory drops by the kernel modules the device keeps loaded, and the device reports the same available memory before the first
    /// compilation and after each one.
    /// </summary>
    [Fact]
    public void AvailableMemoryReturnsAfterTheFirstModelIsDisposed()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = (CudaDevice)provider.OpenDevice(provider.GetDevices()[0], new DeviceOptions { UseCompilationCache = false });
        var graph = BuildGraph(out var x);
        long before = device.AvailableMemory;
        long freeBefore = FreeMemory(device);
        var after = new long[2];
        var freeAfter = new long[2];
        for (int round = 0; round < 2; round++)
        {
            using (var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 16, ContextLength = 16 },
                DeviceReserveBytes = 0,
            }))
            {
                foreach (int rows in new[] { 1, 8 })
                {
                    model.SetInput(x, MemoryMarshal.AsBytes(Rnd.F(rows * Hidden, rows, 1f).AsSpan()));
                    var parameters = new RunParameters();
                    parameters.Symbols["T"] = rows;
                    model.Run(parameters);
                    var y = new float[rows * Hidden];
                    model.GetOutput<float>("y", y);
                    Assert.All(y, v => Assert.True(float.IsFinite(v)));
                }
            }

            after[round] = device.AvailableMemory;
            freeAfter[round] = FreeMemory(device);
        }

        TestContext.Current.SendDiagnosticMessage(
            $"available {before >> 20} MiB before, {after[0] >> 20} / {after[1] >> 20} MiB after; driver's free memory {freeBefore >> 20} MiB before, "
            + $"{freeAfter[0] >> 20} / {freeAfter[1] >> 20} MiB after; reusable driver memory {device.ReusableDriverBytes >> 20} MiB");
        // The driver keeps at least one 2 MiB page of modules; the device counts it as available again (before #1422 it reported that much less).
        Assert.True(freeBefore - freeAfter[0] >= 2L << 20, "the driver kept no memory: nothing to count");
        Assert.InRange(before - after[0], -Tolerance, Tolerance);
        Assert.InRange(after[0] - after[1], -Tolerance, Tolerance);
    }

    /// <summary>The driver's free memory (every process; the test runs alone).</summary>
    private static long FreeMemory(CudaDevice device)
    {
        device.Enter();
        device.Synchronize();
        nuint free;
        nuint total;
        CudaApi.Check(CudaApi.cuMemGetInfo(&free, &total), "cuMemGetInfo");
        return (long)free;
    }

    /// <summary>Less than one of the driver's 2 MiB pages.</summary>
    private const long Tolerance = 1L << 20;
}
