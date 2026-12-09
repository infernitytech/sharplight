using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// On a device that orders every launch (<see cref="LoweringOptions.OrdersEveryDispatch"/>, WebGPU) the split-K partial sums are a
/// scratch allocation of the activation arena, held for their unit (#2453); other devices keep their own buffers in rotation. Lowers
/// without a device.
/// </summary>
public sealed class SplitKArenaScratchTests
{
    private const int MaxRows = 512;

    private static KernelProgram Lower(bool ordered, out Value[] products)
    {
        // Three sibling products of one input and a product of their sum: four split matmuls in three dependency levels.
        var tg = new TG();
        var x = tg.InF("x", TG.T, 1024);
        var siblings = Enumerable.Range(0, 3).Select(i => tg.B.MatMul(x, tg.RandW("w" + i, DataType.F16, 0.03f, 1024, 1024))).ToArray();
        var sum = tg.B.Add(tg.B.Add(siblings[0], siblings[1]), siblings[2]);
        var y = tg.B.MatMul(sum, tg.RandW("w3", DataType.F16, 0.03f, 4096, 1024));
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        products = [.. siblings, y];
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        return GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
            MaxSharedMemory = 32768,
            ComputeUnits = 128,
            OrdersEveryDispatch = ordered,
            Compile = new CompileOptions { MaxTokens = MaxRows },
        });
    }

    private static List<KernelLaunch> SplitLaunches(KernelProgram program)
        => [.. program.Launches.Where(l => l.Name.Contains("split-k", StringComparison.Ordinal))];

    [Fact]
    public void RotatingDevicesKeepTheirOwnBuffers()
    {
        var program = Lower(ordered: false, out _);
        Assert.NotEmpty(SplitLaunches(program));
        Assert.Contains(program.Buffers, b => b.Name.StartsWith("splitk", StringComparison.Ordinal) && b.Bytes > 0);
    }

    [Fact]
    public void OrderedDevicesKeepThePartialsInTheArena()
    {
        var rotating = Lower(ordered: false, out _);
        var program = Lower(ordered: true, out _);
        var split = SplitLaunches(program);
        Assert.NotEmpty(split);
        Assert.DoesNotContain(program.Buffers, b => b.Name.StartsWith("splitk", StringComparison.Ordinal));
        var arena = Assert.Single(program.Buffers, b => b.Name == "activations");
        long scratchBytes = rotating.Buffers.Where(b => b.Name.StartsWith("splitk", StringComparison.Ordinal)).Max(b => b.Bytes);
        long rotatingArena = rotating.Buffers.Single(b => b.Name == "activations").Bytes;

        // The partials are the largest range a split launch writes; they lie in the arena and miss everything else the launch touches.
        foreach (var launch in split.Where(l => !l.Name.EndsWith("reduce", StringComparison.Ordinal)))
        {
            var partial = launch.Writes.Where(r => r.Buffer == arena).MaxBy(r => r.End - r.Start);
            Assert.True(partial.End <= arena.Bytes, $"{launch.Name}: partials end at {partial.End} of {arena.Bytes}");
            Assert.DoesNotContain(launch.Reads.Concat(launch.Writes), r => !r.Equals(partial) && r.Overlaps(partial));
        }

        // The arena holds the largest partials beside the values live with them, and no more than the two buffers together did (its
        // partials can be smaller than the rotating buffers': OrderedDevicesCapTheSplitAtTheLargestBatchsPartials).
        long orderedScratch = split.Where(l => !l.Name.EndsWith("reduce", StringComparison.Ordinal))
            .Max(l => l.Writes.Where(r => r.Buffer == arena).Max(r => r.End - r.Start));
        Assert.True(arena.Bytes >= orderedScratch, $"arena {arena.Bytes} < partials {orderedScratch}");
        Assert.True(arena.Bytes <= rotatingArena + scratchBytes, $"arena {arena.Bytes} > {rotatingArena} + {scratchBytes}");

        // The partials are read by their own matmul only: a later launch reading those bytes reads what a launch in between wrote there.
        for (int j = 0; j < program.Launches.Count; j++)
        {
            var writer = program.Launches[j];
            if (!split.Contains(writer) || writer.Name.EndsWith("reduce", StringComparison.Ordinal))
            {
                continue;
            }

            var partial = writer.Writes.Where(r => r.Buffer == arena).MaxBy(r => r.End - r.Start);
            for (int i = j + 1; i < program.Launches.Count; i++)
            {
                var reader = program.Launches[i];
                if (reader.Writes.Any(w => w.Start <= partial.Start && w.End >= partial.End) && !reader.Reads.Any(r => r.Overlaps(partial)))
                {
                    break;   // rewritten whole
                }

                foreach (var read in reader.Reads.Where(r => r.Overlaps(partial)))
                {
                    bool rewritten = Enumerable.Range(j + 1, i - j - 1).Any(m => program.Launches[m].Writes.Any(w => w.Overlaps(read)));
                    Assert.True(rewritten || (reader.Name.Contains("split-k", StringComparison.Ordinal) && reader.Nodes.SequenceEqual(writer.Nodes)),
                        $"{reader.Name} reads the partials of {writer.Name}");
                }
            }
        }
    }

    /// <summary>
    /// #2470: where the partials are in the arena, no batch's SIMT split asks for more partial bytes than the largest batch's split (the
    /// arena is laid out once for the largest batch): the [1024 → 4096] product splits 448 rows in 4 (1,792 rows of partials) on devices
    /// with their own buffers, against 2 x 512 at 512 rows; ordered devices split 448 rows in 2. Ordered devices store K slice 0 into
    /// the output (#2700), so their partials hold one slice fewer (at least one slice of the largest batch is the cap).
    /// </summary>
    [Fact]
    public void OrderedDevicesCapTheSplitAtTheLargestBatchsPartials()
    {
        static (long Worst, long AtMax) PartialRows(KernelLaunch launch, int inOutput)
        {
            long PartialRowsAt(long rows)
            {
                var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
                return launch.Select(b) is { } variant ? (variant.Grid(b).Z - inOutput) * rows : rows;
            }

            return (Enumerable.Range(1, MaxRows).Max(r => PartialRowsAt(r)), Math.Max(PartialRowsAt(MaxRows), MaxRows));
        }

        var rotating = SplitLaunches(Lower(ordered: false, out _)).Where(l => !l.Name.EndsWith("reduce", StringComparison.Ordinal)).Select(l => PartialRows(l, 0)).ToList();
        var ordered = SplitLaunches(Lower(ordered: true, out _)).Where(l => !l.Name.EndsWith("reduce", StringComparison.Ordinal)).Select(l => PartialRows(l, 1)).ToList();
        Assert.Equal(rotating.Count, ordered.Count);
        Assert.Contains(rotating, p => p.Worst > p.AtMax);
        Assert.All(ordered, p => Assert.True(p.Worst <= p.AtMax, $"{p.Worst} partial rows at a smaller batch, {p.AtMax} at {MaxRows} rows"));

        // The largest batch keeps its split.
        static long SplitAtMax(KernelLaunch launch)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = MaxRows });
            return launch.Select(b) is { } variant ? variant.Grid(b).Z : 1;
        }

        Assert.Equal(SplitLaunches(Lower(ordered: false, out _)).Where(l => !l.Name.EndsWith("reduce", StringComparison.Ordinal)).Select(SplitAtMax),
            SplitLaunches(Lower(ordered: true, out _)).Where(l => !l.Name.EndsWith("reduce", StringComparison.Ordinal)).Select(SplitAtMax));
    }

    /// <summary>
    /// #2700: where the partials are in the arena, K slice 0 of a split SIMT GEMM stores into the product's output and the reduction
    /// completes it in place (reads and writes the output): the partials hold one slice fewer than on devices with their own buffers.
    /// </summary>
    [Fact]
    public void OrderedDevicesStoreSliceZeroIntoTheOutput()
    {
        static List<(KernelLaunch Gemm, KernelLaunch Reduce)> Pairs(KernelProgram program)
        {
            var split = SplitLaunches(program);
            return [.. split.Where(l => !l.Name.EndsWith("reduce", StringComparison.Ordinal))
                .Select(g => (g, split.Single(r => r.Name.EndsWith("reduce", StringComparison.Ordinal) && r.Nodes.SequenceEqual(g.Nodes))))];
        }

        static long MaxPartialRows(KernelLaunch gemm, int slicesInOutput)
            => Enumerable.Range(1, MaxRows).Max(rows =>
            {
                var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
                return gemm.Select(b) is { } variant ? (variant.Grid(b).Z - slicesInOutput) * rows : 0;
            });

        var rotating = Pairs(Lower(ordered: false, out _));
        var ordered = Pairs(Lower(ordered: true, out _));
        Assert.Equal(rotating.Count, ordered.Count);
        foreach (var (gemm, reduce) in rotating)
        {
            var output = Assert.Single(reduce.Writes);
            Assert.DoesNotContain(gemm.Writes, w => w.Overlaps(output));
            Assert.DoesNotContain(reduce.Reads, r => r.Overlaps(output));
        }

        foreach (var (gemm, reduce) in ordered)
        {
            var output = Assert.Single(reduce.Writes);
            Assert.Contains(output, gemm.Writes);
            Assert.Contains(output, reduce.Reads);
            long rowBytes = (output.End - output.Start) / MaxRows;
            var partial = Assert.Single(gemm.Writes, w => !w.Equals(output));
            Assert.False(partial.Overlaps(output));
            Assert.True(partial.End - partial.Start <= Math.Max(16, MaxPartialRows(gemm, 1) * rowBytes),
                $"{gemm.Name}: {partial.End - partial.Start} bytes of partials for {MaxPartialRows(gemm, 1)} rows of {rowBytes} bytes");
            Assert.Contains(partial, reduce.Reads);
        }
    }
}
