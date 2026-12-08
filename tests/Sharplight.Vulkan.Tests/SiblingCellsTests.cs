using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Sibling output cells (#2460, <see cref="LoweringOptions.SiblingCellBytes"/>, set by WebGPU): the outputs of the units of a dependency
/// level that holds several go to buffers of their own, so the level's launches only read the activation arena and wgpu, which tracks
/// whole buffers, lets them run without barriers between them. The lowering facts need no device; the chain runs on the test provider
/// (on WebGPU with the cells, reordered launches, read-only slots and transition dispatches) against the CPU.
/// </summary>
public sealed class SiblingCellsTests
{
    private const int Width = 256;
    private const int Layers = 4;
    private const int Rows = 4;

    // Layers blocks of two sibling products of the block's input (weights of two formats, so no multi-output matvec merges them), each
    // normalized (not an epilogue of its product), and their sum.
    private static (ComputeGraph Graph, Value X) Chain()
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, Width);
        var h = x;
        for (int l = 0; l < Layers; l++)
        {
            var a = tg.B.MatMul(h, tg.RandW($"a{l}", DataType.F16, 0.06f, Width, Width));
            var b = tg.B.MatMul(h, tg.RandW($"b{l}", DataType.F32, 0.06f, Width, Width));
            h = tg.B.Add(tg.B.RmsNorm(a, null, 1e-6f), tg.B.RmsNorm(b, null, 1e-6f));
        }

        tg.B.Output("y", h);
        return (tg.B.Build(), x);
    }

    private static KernelProgram Lower(long cellBytes)
    {
        var (graph, x) = Chain();
        var output = graph.Outputs.Single().Value;
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [output], DeviceSlot = 0 };
        return GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
            MaxSharedMemory = 32768,
            ComputeUnits = 128,
            OrdersEveryDispatch = true,
            SiblingCellBytes = cellBytes,
            Compile = new CompileOptions { MaxTokens = Rows },
        });
    }

    private static bool IsCell(BufferDecl b) => b.Name.StartsWith("cell:", StringComparison.Ordinal);

    [Fact]
    public void WithoutCellsEveryValueIsInTheArena()
    {
        Assert.DoesNotContain(Lower(cellBytes: 0).Buffers, IsCell);
    }

    [Fact]
    public void ABudgetTooSmallForAValueKeepsItInTheArena()
    {
        Assert.DoesNotContain(Lower(cellBytes: 64).Buffers, IsCell);
    }

    [Fact]
    public void SiblingProductsGoToCellsAndTheirLaunchesOnlyReadTheArena()
    {
        var program = Lower(cellBytes: 1 << 20);
        var arena = Assert.Single(program.Buffers, b => b.Name == "activations");
        var writers = program.Launches.Where(l => l.Writes.Any(w => IsCell(w.Buffer))).ToList();
        Assert.NotEmpty(writers);
        foreach (var launch in writers)
        {
            Assert.DoesNotContain(launch.Writes, w => w.Buffer == arena);
            Assert.DoesNotContain(launch.Writes, w => IsCell(w.Buffer) && w.End > w.Buffer.Bytes);
        }

        // Per block, the two products are in two cells; the second sibling's cell (written after the first's launch) is a fresh one in
        // every block, the first sibling's may be reused.
        var seconds = new List<BufferDecl>();
        foreach (var block in Enumerable.Range(0, Layers))
        {
            var a = writers.First(l => l.Name.Contains("matmul", StringComparison.Ordinal) && l.Nodes.Any(n => n.Inputs.Any(i => i.Name == $"a{block}"))).Writes.Single(w => IsCell(w.Buffer)).Buffer;
            var b = writers.First(l => l.Name.Contains("matmul", StringComparison.Ordinal) && l.Nodes.Any(n => n.Inputs.Any(i => i.Name == $"b{block}"))).Writes.Single(w => IsCell(w.Buffer)).Buffer;
            Assert.NotSame(a, b);
            seconds.Add(b);
        }

        Assert.Equal(Layers, seconds.Distinct().Count());
    }

    [Fact]
    public void ChainMatchesTheCpu()
    {
        Gpu.Require();
        var (graph, x) = Chain();
        var input = Rnd.F(Rows * Width, 2460);
        var reference = Run(Gpu.Cpu, graph, x, input, out _);
        var result = Run(Gpu.Device!, graph, x, input, out var stats);
        float scale = reference.Max(MathF.Abs);
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(MathF.Abs(result[i] - reference[i]) <= 2e-2f * scale, $"y[{i}] = {result[i]}, CPU {reference[i]} (output scale {scale})");
        }

        if (TestSwitches.Provider == "webgpu")
        {
            // The siblings of each block share wgpu's barrier.
            Assert.True(stats.Barriers <= stats.Dispatches - Layers, $"{stats.Barriers} barriers for {stats.Dispatches} dispatches");
        }
    }

    private static float[] Run(IComputeDevice device, ComputeGraph graph, Value x, float[] input, out (int Dispatches, int Barriers) stats)
    {
        using var compiled = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows },
            DeviceReserveBytes = 0,
        });
        compiled.SetInput<float>(x, input);
        compiled.Run(new RunParameters { Symbols = { ["T"] = Rows } });
        var y = new float[Rows * Width];
        compiled.GetOutput<float>("y", y);
        stats = compiled.Segments.Count == 1 && compiled.Segments[0] is IProfiledSegment profiled ? profiled.Stats(Rows) : (0, 0);
        return y;
    }
}
