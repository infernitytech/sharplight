using System.Runtime.InteropServices;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// <see cref="DeviceOptions.MatMulInputStatistics"/> on the GPU providers (#338): the lowering sums each product's f32 input rows into
/// device buffers, which <see cref="MatMulInputStatistics.Flush"/> adds to the entries. Compared with the CPU's collection of the same graph.
/// </summary>
public sealed class InputStatisticsTests
{
    private const int K = 256, N = 512, E = 8, S = 2;

    /// <summary>
    /// q4_k: on Ada / Blackwell CUDA the gate / up pair runs the dual int8 GEMM, which would write only q8_1 rows for the down projection.
    /// nvfp4: on Blackwell CUDA the dual FP4 GEMM would store only the down projection's FP4 rows at the 128-row step (<c>F4_QOUT</c>, #1126).
    /// </summary>
    [Theory]
    [InlineData("q8_0")]
    [InlineData("q4_k")]
    [InlineData("nvfp4")]
    public void GpuSumsMatchTheCpu(string format)
    {
        Gpu.Require();
        var gpuStatistics = new MatMulInputStatistics { MinRows = 16 };
        var cpuStatistics = new MatMulInputStatistics { MinRows = 16 };
        using var gpu = Gpu.Open(new DeviceOptions { MatMulInputStatistics = gpuStatistics });
        var cpuProvider = new CpuProvider();
        using var cpu = cpuProvider.OpenDevice(cpuProvider.GetDevices()[0], new DeviceOptions { MatMulInputStatistics = cpuStatistics });
        var graph = Graph(format, out var x, out var h, out var ids);
        using var onGpu = Compile(graph, gpu);
        using var onCpu = Compile(graph, cpu);

        // 128 rows (prompt-sized: the int8 / f16 GEMMs and the dual gate / up forms), 20, then 7 (below MinRows for the plain products).
        foreach (var (t, seed) in new[] { (128, 1), (20, 2), (7, 3), (128, 4) })
        {
            var xs = Rnd.F((long)t * K, seed);
            var hs = Rnd.F((long)t * S * K, seed + 100);
            var rng = new Random(seed);
            var idv = Enumerable.Range(0, t * S).Select(i => i % 7 == 6 ? -1 : rng.Next(E)).ToArray();
            foreach (var m in new[] { onGpu, onCpu })
            {
                Set(m, x, xs);
                Set(m, h, hs);
                Set(m, ids, idv);
                m.Run(P(t));
            }
        }

        gpuStatistics.Flush();
        Assert.Equal(cpuStatistics.Entries.Keys.Order(), gpuStatistics.Entries.Keys.Order());
        Assert.Equal(["down", "experts.down", "experts.gate", "experts.up", "gate", "up"], gpuStatistics.Entries.Keys.Order());
        foreach (var (name, expected) in cpuStatistics.Entries)
        {
            var got = gpuStatistics.Entries[name];
            Assert.Equal(expected.Counts, got.Counts);
            // Graph inputs reach the products unchanged; "down" reads the gated product, which the providers compute differently.
            // Signed sums cancel, so theirs is relative to the largest sum.
            if (format == "nvfp4" && name == "down")
            {
                // The GPU's gate / up products read FP4-quantized x: each column's sums are some percent off (up to ~20 %), the whole
                // vectors under 10 % (relative L2). Unwritten f32 rows (the FP4 store without f32 rows, #1126) put them 86 % off.
                double squares = RelativeL2(expected.SumSquares, got.SumSquares), sums = RelativeL2(expected.Sums, got.Sums);
                TestContext.Current.SendDiagnosticMessage($"nvfp4 down: squares {squares:E2}, sums {sums:E2} (relative L2)");
                Assert.True(squares < 0.1, $"{name} squares: {squares:E2} (relative L2) from the CPU's");
                Assert.True(sums < 0.2, $"{name} sums: {sums:E2} (relative L2) from the CPU's");
                continue;
            }

            bool computed = name == "down";
            Close(name + " squares", expected.SumSquares, got.SumSquares, computed ? 2e-2 : 1e-5, 1e-6);
            Close(name + " sums", expected.Sums, got.Sums, computed ? 2e-2 : 1e-5, computed ? 2e-2 : 1e-6);
        }

        // A second flush adds nothing; device sums restart after each flush.
        var before = gpuStatistics.Entries["gate"].SumSquares.ToArray();
        gpuStatistics.Flush();
        Assert.Equal(before, gpuStatistics.Entries["gate"].SumSquares);
        Set(onGpu, x, Rnd.F(32L * K, 9));
        Set(onGpu, h, Rnd.F(32L * S * K, 10));
        Set(onGpu, ids, new int[32 * S]);
        onGpu.Run(P(32));
        long countBefore = gpuStatistics.Entries["gate"].Counts[0];
        gpuStatistics.Flush();
        Assert.Equal(countBefore + 32, gpuStatistics.Entries["gate"].Counts[0]);
    }

    /// <summary>A gated MLP (gate / up / down) over x, and an expert gate / up pair over x and a per-slot expert product over h.</summary>
    private static ComputeGraph Graph(string format, out Value x, out Value h, out Value ids)
    {
        var tg = new TG();
        x = tg.InF("x", TG.T, K);
        h = tg.InF("h", TG.T, S, K);
        ids = tg.In("ids", DataType.I32, TG.T, S);
        var gate = tg.B.Emit1("MatMul", [x, tg.RandW("gate", DataType.Get(format), 0.05f, N, K)]);
        var up = tg.B.Emit1("MatMul", [x, tg.RandW("up", DataType.Get(format), 0.05f, N, K)]);
        var gated = tg.B.Mul(tg.B.Emit1("Silu", [gate]), up);
        tg.B.Output("y", tg.B.Emit1("MatMul", [gated, tg.RandW("down", DataType.Get(format), 0.05f, K, N)]));
        tg.B.Output("eg", tg.B.Emit1("MatMulId", [x, tg.RandW("experts.gate", DataType.Get(format), 0.05f, E, N, K), ids]));
        tg.B.Output("eu", tg.B.Emit1("MatMulId", [x, tg.RandW("experts.up", DataType.Get(format), 0.05f, E, N, K), ids]));
        tg.B.Output("ed", tg.B.Emit1("MatMulId", [h, tg.RandW("experts.down", DataType.Get(format), 0.05f, E, N, K), ids]));
        return tg.B.Build();
    }

    private static CompiledModel Compile(ComputeGraph graph, IComputeDevice device) => CompiledModel.Compile(graph, new PlacementOptions
    {
        Devices = [new DeviceSlot { Device = device }],
        Compile = new CompileOptions { MaxTokens = 128, ContextLength = 128 },
        DeviceReserveBytes = 0,
    });

    private static void Set(CompiledModel m, Value v, float[] data) => m.SetInput(v, MemoryMarshal.AsBytes(data.AsSpan()));

    private static void Set(CompiledModel m, Value v, int[] data) => m.SetInput(v, MemoryMarshal.AsBytes(data.AsSpan()));

    private static RunParameters P(long t)
    {
        var p = new RunParameters();
        p.Symbols["T"] = t;
        p.Symbols["R"] = t;
        p.Scalars["n_past"] = 0;
        return p;
    }

    private static double RelativeL2(float[] expected, float[] got)
    {
        Assert.Equal(expected.Length, got.Length);
        double error = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            error += (expected[i] - (double)got[i]) * (expected[i] - got[i]);
            norm += (double)expected[i] * expected[i];
        }

        return Math.Sqrt(error / norm);
    }

    private static void Close(string what, float[] expected, float[] got, double rtol, double scaled)
    {
        Assert.Equal(expected.Length, got.Length);
        float scale = expected.Max(Math.Abs);
        for (int i = 0; i < expected.Length; i++)
        {
            double tolerance = rtol * Math.Abs(expected[i]) + scaled * scale;
            Assert.True(Math.Abs(expected[i] - got[i]) <= tolerance, $"{what}[{i}]: expected {expected[i]}, got {got[i]}");
        }
    }
}
