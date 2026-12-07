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
    /// memory grows by the kernel modules the device keeps loaded, and the device counts exactly that as reusable (so it reports the same
    /// available memory before the first compilation and after each one).
    /// </summary>
    [Fact]
    public void AvailableMemoryReturnsAfterTheFirstModelIsDisposed()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        var uuid = Guid.ParseExact(info.Uuid!, "N");
        using var device = (CudaDevice)provider.OpenDevice(info, new DeviceOptions { UseCompilationCache = false });
        var graph = BuildGraph(out var x);
        var before = Measure(device, uuid);
        var after = new Snapshot[2];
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

            after[round] = Measure(device, uuid);
        }

        // Quiet: the same other processes (a desktop compositor, an idle benchmark) at every measurement, holding the same memory.
        bool quiet = new[] { after[0], after[1] }.All(m => m.Others == before.Others && Math.Abs(m.Foreign - before.Foreign) <= Tolerance);
        TestContext.Current.SendDiagnosticMessage(
            $"{(before.PerProcess ? "this process's" : "the GPU's (NVML lists no figure for this process)")} driver memory {before.Held >> 20} MiB before, "
            + $"{after[0].Held >> 20} / {after[1].Held >> 20} MiB after; reusable driver memory {before.Reusable >> 20} MiB before, "
            + $"{after[0].Reusable >> 20} / {after[1].Reusable >> 20} MiB after; available {before.Available >> 20} MiB before, "
            + $"{after[0].Available >> 20} / {after[1].Available >> 20} MiB after; "
            + $"other processes {(quiet ? "unchanged" : "changed")}, their memory {before.Foreign >> 20} / {after[0].Foreign >> 20} / {after[1].Foreign >> 20} MiB");
        // The driver keeps at least one 2 MiB page of modules; the device counts it as reusable (before #1422 it counted nothing and reported
        // that much less available memory). Measured in this process's own memory where NVML reports it, so a benchmark sharing the GPU during
        // the nightly run does not count (#2157: BatchBench freed memory between the measurements of the whole GPU's free memory).
        Assert.True(after[0].Reusable - before.Reusable >= 2L << 20, "the device counted no reusable driver memory");
        if (before.PerProcess || quiet)
        {
            Assert.True(after[0].Held - before.Held >= 2L << 20, "the driver kept no memory: nothing to count");
        }

        if (!quiet)
        {
            // The device measures what the driver kept as drops of the whole GPU's free memory (CudaDevice.ReusableDriverBytes), which another
            // process's allocations during a module load move by a page or two: only the bounds above hold then.
            return;
        }

        // Nothing else changed on the GPU: the reusable memory is exactly what the driver kept, so the device reports the same available memory before the
        // first compilation and after each one.
        Assert.InRange((after[0].Held - before.Held) - (after[0].Reusable - before.Reusable), -Tolerance, Tolerance);
        Assert.InRange((after[1].Held - after[0].Held) - (after[1].Reusable - after[0].Reusable), -Tolerance, Tolerance);
        Assert.InRange(before.Available - after[0].Available, -Tolerance, Tolerance);
        Assert.InRange(after[0].Available - after[1].Available, -Tolerance, Tolerance);
    }

    /// <summary>
    /// The device memory the driver holds for this process (NVML's per-process figure: its context, modules and allocations), or where NVML does
    /// not list this process (no per-process figures, another PID namespace) the whole GPU's used memory (cuMemGetInfo, every process), with the
    /// device's reusable driver memory and available memory, the GPU's used memory beyond <see cref="Snapshot.Held"/> and the other compute
    /// processes NVML lists on the GPU.
    /// </summary>
    private static Snapshot Measure(CudaDevice device, Guid uuid)
    {
        device.Enter();
        device.Synchronize();
        long available = device.AvailableMemory;
        long reusable = device.ReusableDriverBytes;
        long? own = NvmlApi.ProcessMemoryOf(uuid, Environment.ProcessId);
        uint self = (uint)Environment.ProcessId;
        string others = string.Join(",", (NvmlApi.ComputeProcessIds(uuid) ?? []).Where(pid => pid != self).Order());
        nuint free;
        nuint total;
        CudaApi.Check(CudaApi.cuMemGetInfo(&free, &total), "cuMemGetInfo");
        long used = (long)total - (long)free;
        if (own > 0)
        {
            return new Snapshot(own.Value, reusable, available, true, used - own.Value, others);
        }

        return new Snapshot(used, reusable, available, false, 0, others);
    }

    /// <summary>Less than one of the driver's 2 MiB pages.</summary>
    private const long Tolerance = 1L << 20;

    /// <summary>One measurement of <see cref="Measure"/>.</summary>
    private readonly record struct Snapshot(long Held, long Reusable, long Available, bool PerProcess, long Foreign, string Others);
}
