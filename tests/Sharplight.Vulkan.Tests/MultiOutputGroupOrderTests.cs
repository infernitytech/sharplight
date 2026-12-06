using System.Runtime.InteropServices;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Multi-output groups (q / k / v-like matmuls over one input, one launch for up to three of them) in a graph the lowering keeps in graph
/// order (#1273, <c>PrefersGraphOrder</c>): the members sit in different branches, each read by its branch before the next member comes.
/// The group's launch follows its last member and the members' own launches skip the steps it serves, so before #1935 the first branches
/// read products nobody had written yet (MusicGen stereo-medium's cross-attention keys and values on CUDA and Vulkan, from the first step).
/// </summary>
public sealed class MultiOutputGroupOrderTests
{
    private const int K = 1024;              // the multi-output matvec's least K
    private const int Branches = 12;
    private const int MaxRows = 8192;        // bound rows: each branch's product holds 32 MiB, so sorting by level would hold 384 MiB at once

    [Fact]
    public void GroupsSplitAcrossBranchesMatchTheCpu()
    {
        Gpu.Require();
        using var gpu = Gpu.Open(new DeviceOptions());
        var cpuProvider = new CpuProvider();
        using var cpu = cpuProvider.OpenDevice(cpuProvider.GetDevices()[0], new DeviceOptions());
        var graph = Graph(out var x);
        using var onGpu = Compile(graph, gpu);
        using var onCpu = Compile(graph, cpu);

        // Single rows (the multi-output matvec), then a few rows; every step with new values, so stale products from the step before differ too.
        foreach (var (t, seed) in new[] { (1, 1), (1, 2), (2, 3), (24, 4), (1, 5) })
        {
            var xs = Rnd.F((long)t * K, seed);
            foreach (var m in new[] { onGpu, onCpu })
            {
                m.SetInput(x, MemoryMarshal.AsBytes(xs.AsSpan()));
                var p = new RunParameters();
                p.Symbols["T"] = t;
                m.Run(p);
            }

            for (int b = 0; b < Branches; b++)
            {
                var expected = new float[t * K];
                var got = new float[t * K];
                onCpu.GetOutput<float>($"y{b}", expected);
                onGpu.GetOutput<float>($"y{b}", got);
                float scale = expected.Max(Math.Abs);
                for (int i = 0; i < expected.Length; i++)
                {
                    Assert.True(Math.Abs(expected[i] - got[i]) <= 1e-2 * scale, $"{t} rows, branch {b}, y[{i}]: expected {expected[i]}, got {got[i]}");
                }
            }
        }
    }

    /// <summary>Branches b = 0 .. 11: y_b = (x · A_b) · B_b, f16 weights; the A_b share x (groups of three), each product is read by its B_b only.</summary>
    private static ComputeGraph Graph(out Value x)
    {
        var tg = new TG();
        x = tg.InF("x", TG.T, K);
        for (int b = 0; b < Branches; b++)
        {
            var a = tg.B.MatMul(x, tg.RandW($"a{b}", DataType.F16, 0.03f, K, K));
            tg.B.Output($"y{b}", tg.B.MatMul(a, tg.RandW($"b{b}", DataType.F16, 0.03f, K, K)));
        }

        return tg.B.Build();
    }

    private static CompiledModel Compile(ComputeGraph graph, IComputeDevice device) => CompiledModel.Compile(graph, new PlacementOptions
    {
        Devices = [new DeviceSlot { Device = device }],
        Compile = new CompileOptions { MaxTokens = MaxRows, ContextLength = MaxRows },
        DeviceReserveBytes = 0,
    });
}
