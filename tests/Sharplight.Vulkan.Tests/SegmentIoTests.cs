using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Device segments with CPU segments between them (routed experts on the fallback) keep the values that cross them in one shared memory
/// (<see cref="SegmentIoPlan"/>): a value that a segment leaves to a later one is read where it was written, values that are not needed at the
/// same time share bytes, and the results stay those of the CPU.
/// </summary>
public sealed class SegmentIoTests
{
    private const int Hidden = 64;
    private const int Experts = 8;
    private const int Slots = 2;
    private const int Inner = 128;
    private const int Layers = 12;
    private const int MaxRows = 512;
    private const long DenseBytes = (long)Layers * Hidden * Hidden * sizeof(float);
    private const long RowBytes = (long)MaxRows * Hidden * sizeof(float);

    private static ComputeGraph BuildGraph(out Value x, out Value ids)
    {
        var tg = new TG();
        x = tg.InF("x", TG.T, Hidden);
        ids = tg.In("ids", Tensors.DataType.I32, TG.T, Slots);
        var h = x;
        Value? early = null;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            // The residual stays on the device past the CPU's experts; `early` crosses several device segments.
            var dense = tg.B.MatMul(h, tg.WF($"dense{layer}", Rnd.F(Hidden * Hidden, layer, 0.1f), Hidden, Hidden));
            var up = tg.B.Emit1("MatMulId", [dense, tg.WF($"up{layer}", Rnd.F(Experts * Inner * Hidden, 10 + layer, 0.1f), Experts, Inner, Hidden), ids]);
            var down = tg.B.Emit1("MatMulId", [tg.B.Mul(up, up), tg.WF($"down{layer}", Rnd.F(Experts * Hidden * Inner, 40 + layer, 0.1f), Experts, Hidden, Inner), ids]);
            var summed = tg.B.Reshape(tg.B.Emit1("ReduceSum", [tg.B.Permute(down, 0, 2, 1)]), 0, Hidden);
            h = tg.B.Add(tg.B.Add(dense, h), summed);
            if (layer == 1)
            {
                early = dense;
            }
            else if (layer is 5 or Layers - 1)
            {
                h = tg.B.Add(h, early!);
            }
        }

        tg.B.Output("y", h);
        return tg.B.Build();
    }

    [Theory]
    [InlineData(0)]
    [InlineData(16)]
    public void SharedValuesMatchTheCpu(int streamMinRows)
    {
        Gpu.Require();
        var graph = BuildGraph(out var x, out var ids);
        var compile = new CompileOptions
        {
            MaxTokens = MaxRows,
            ContextLength = MaxRows,
            DisabledFeatures = new HashSet<string> { DeviceFeatures.IntDot, DeviceFeatures.MatrixF16, DeviceFeatures.MatrixF16Small, DeviceFeatures.MatrixBF16, DeviceFeatures.LibraryGemm },
        };
        using var cpu = CompiledModel.Compile(graph, new PlacementOptions { Devices = [new DeviceSlot { Device = Gpu.Cpu }], Compile = compile });
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            // Room for the dense layers, the shared values and one layer's streamed experts, not for experts that stay.
            Devices = [new DeviceSlot { Device = Gpu.Device!, MemoryLimit = DenseBytes + 2 * Experts * Inner * Hidden * sizeof(float) + 24 * RowBytes }],
            Fallback = new DeviceSlot { Device = Gpu.Cpu },
            Compile = compile,
            ReservePerDevice = 0,
            ReservePerSegment = 0,
            StreamExpertsMinRows = streamMinRows,
        });
        int deviceSegments = model.Plan.Segments.Count(s => s.DeviceSlot == 0);
        Assert.True(deviceSegments >= Layers / 2, $"{deviceSegments} device segments");
        float[] Run(CompiledModel m, int rows, int seed)
        {
            var input = Rnd.F(rows * Hidden, seed);
            m.SetInput(x, MemoryMarshal.AsBytes(input.AsSpan()));
            m.SetInput(ids, Enumerable.Range(0, rows * Slots).Select(i => i % 2 == 0 ? (i / 2 + seed) % Experts : (i / 2 + seed + 3) % Experts).ToArray().AsSpan());
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            m.Run(p);
            var y = new float[rows * Hidden];
            m.GetOutput<float>("y", y);
            return y;
        }

        var first = Run(model, MaxRows, 3);
        foreach (int rows in new[] { 1, 40, 1, 7, MaxRows, 2, 1 })
        {
            var expected = Run(cpu, rows, rows);
            var actual = Run(model, rows, rows);
            float scale = expected.Max(Math.Abs);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-4f * scale, $"{rows} rows, value {i}: {actual[i]} instead of {expected[i]} (largest {scale})");
            }
        }

        // Nothing of other passes is left in the shared memory.
        Assert.Equal(first, Run(model, MaxRows, 3));

        // Devices without shared segment I/O memory (Metal until #487) give every segment buffers of its own: only the results apply there.
        if (Gpu.Device!.SharedSegmentIoCopies == 0)
        {
            return;
        }

        // 21 values' worth (the arena, the graph inputs of each segment, the shared values); 44 or more with buffers of their own per segment.
        long transient = model.Segments.Where(s => s.Segment.DeviceSlot == 0).Sum(s => s.DeviceMemoryBytes) - model.Plan.BytesPerSlot[0];
        Assert.True(transient < 24 * RowBytes, $"{deviceSegments} device segments hold {transient} bytes besides weights, {RowBytes} per value");
    }
}
