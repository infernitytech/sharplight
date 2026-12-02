using Sharplight.Shaders.Lowering;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The barrier placement of <see cref="HazardTracker.Order(IReadOnlyList{KernelLaunch}, Bindings, bool)"/> against a reference of the
/// rule it implements (barrier batches filled in program order, launches deferred past a conflict within the lookahead), on random
/// launch lists with shared buffers, overlapping ranges and write groups. No GPU needed.
/// </summary>
public sealed class HazardOrderTests
{
    private const int Lookahead = 32;

    /// <summary>Random programs from chains to wide independent fans: the same order and barriers as the reference.</summary>
    [Theory]
    [InlineData(1, 40, 3)]
    [InlineData(2, 300, 6)]
    [InlineData(3, 600, 24)]
    [InlineData(4, 900, 64)]
    public void MatchesReference(int seed, int count, int bufferCount)
    {
        var launches = RandomProgram(seed, count, bufferCount);
        var bindings = new Bindings(new Dictionary<string, long>());
        var expected = Reference(launches);
        var actual = HazardTracker.Order(launches, bindings, reorder: true).Select(o => (o.Index, o.BarrierBefore)).ToList();
        Assert.Equal(expected, actual);
        var cached = HazardTracker.Order(launches, bindings, reorder: true, [], 0).Select(o => (o.Index, o.BarrierBefore)).ToList();
        Assert.Equal(expected, cached);
    }

    /// <summary>
    /// <see cref="HazardTracker.Dependencies"/> on random programs in their reordered order: every conflicting pair is ordered through the
    /// edges (the later launch reaches the earlier one), every edge is a conflict, and no edge is implied by the others (CUDA graph edges, #603).
    /// </summary>
    [Theory]
    [InlineData(5, 40, 3)]
    [InlineData(6, 300, 6)]
    [InlineData(7, 600, 24)]
    [InlineData(8, 900, 64)]
    public void DependenciesOrderEveryConflict(int seed, int count, int bufferCount)
    {
        var program = RandomProgram(seed, count, bufferCount);
        var launches = HazardTracker.Order(program, new Bindings(new Dictionary<string, long>()), reorder: true).Select(o => o.Launch).ToList();
        var dependencies = HazardTracker.Dependencies(launches);
        int n = launches.Count;
        var reach = new HashSet<int>[n];
        for (int j = 0; j < n; j++)
        {
            reach[j] = [];
            foreach (int d in dependencies[j])
            {
                Assert.True(d < j);
                Assert.True(Conflict(launches[d], launches[j]), $"edge {d} -> {j} is no conflict");
                reach[j].Add(d);
                reach[j].UnionWith(reach[d]);
            }

            foreach (int d in dependencies[j])
            {
                Assert.False(dependencies[j].Any(o => o != d && reach[o].Contains(d)), $"edge {d} -> {j} is implied by another edge");
            }

            for (int i = 0; i < j; i++)
            {
                if (Conflict(launches[i], launches[j]))
                {
                    Assert.True(reach[j].Contains(i), $"conflict {i} -> {j} is not ordered");
                }
            }
        }
    }

    /// <summary>
    /// A detached launch without buffer accesses (an L2 weight prefetch, #568) is ordered after the launches it starts after, whichever of
    /// them run, and nothing is ordered after it: reordering does not pull it ahead of them, its graph edges come from the marked launches
    /// only, and no later launch waits for it.
    /// </summary>
    [Fact]
    public void DetachedLaunchesFollowTheirMarksAndBlockNothing()
    {
        var buffers = Enumerable.Range(0, 5).Select(i => new BufferDecl { Id = i, Kind = BufferKind.Activations, Name = $"b{i}", Bytes = 4096 }).ToArray();
        var variant = new KernelVariant(_ => true, new Sharplight.Shaders.CompiledKernel("k", "main", Sharplight.Shaders.ShaderTarget.Ptx, [], "k"),
            _ => new Grid(1, 1, 1));
        BufferRange All(int b) => new(buffers[b], 0, 4096);
        KernelLaunch Launch(string name, int[] reads, int[] writes) => new()
        {
            Name = name, Variants = [variant], Args = [], Reads = [.. reads.Select(All)], Writes = [.. writes.Select(All)],
        };

        var unrelated = Launch("unrelated", [], [4]);
        var matvec = Launch("matvec", [0], [1]);
        var gemm = Launch("gemm", [0], [1]);   // the prompt-sized alternative of the matvec (another row condition)
        var batch = Launch("batch", [1], [2]);
        var attention = Launch("attention", [2], [3]);
        var prefetch = new KernelLaunch
        {
            Name = "prefetch", Variants = [variant], Args = [], Reads = [], Writes = [], StartsAfter = [matvec, gemm], Detached = true,
        };
        var projection = Launch("projection", [3], [0]);
        List<KernelLaunch> program = [unrelated, matvec, gemm, batch, attention, prefetch, projection];
        var bindings = new Bindings(new Dictionary<string, long>());
        foreach (bool reorder in new[] { false, true })
        {
            var order = HazardTracker.Order(program, bindings, reorder).Select(o => o.Launch).ToList();
            Assert.True(order.IndexOf(prefetch) > order.IndexOf(gemm), $"reorder {reorder}: the prefetch runs before its mark");
            var dependencies = HazardTracker.Dependencies(order);
            Assert.Equal([order.IndexOf(gemm)], dependencies[order.IndexOf(prefetch)]);
            Assert.DoesNotContain(dependencies, d => d.Contains(order.IndexOf(prefetch)));
        }

        // Only the matvec runs (decode rows): the prefetch follows it.
        List<KernelLaunch> decode = [unrelated, matvec, batch, attention, prefetch, projection];
        var decodeOrder = HazardTracker.Order(decode, bindings, reorder: true).Select(o => o.Launch).ToList();
        Assert.Equal([decodeOrder.IndexOf(matvec)], HazardTracker.Dependencies(decodeOrder)[decodeOrder.IndexOf(prefetch)]);
    }

    /// <summary>A random launch list with shared buffers, overlapping ranges and write groups.</summary>
    private static List<KernelLaunch> RandomProgram(int seed, int count, int bufferCount)
    {
        var random = new Random(seed);
        var buffers = Enumerable.Range(0, bufferCount)
            .Select(i => new BufferDecl { Id = i, Kind = BufferKind.Activations, Name = $"b{i}", Bytes = 4096 })
            .ToArray();
        var groups = new[] { new object(), new object() };
        var variant = new KernelVariant(_ => true, new Sharplight.Shaders.CompiledKernel("k", "main", Sharplight.Shaders.ShaderTarget.Ptx, [], "k"),
            _ => new Grid(1, 1, 1));
        BufferRange Range()
        {
            long start = random.Next(0, 64) * 64;
            return new BufferRange(buffers[random.Next(bufferCount)], start, start + random.Next(1, 16) * 64);
        }

        return Enumerable.Range(0, count).Select(i => new KernelLaunch
        {
            Name = $"l{i}",
            Variants = [variant],
            Args = [],
            Reads = [.. Enumerable.Range(0, random.Next(0, 6)).Select(_ => Range())],
            Writes = [.. Enumerable.Range(0, random.Next(1, 3)).Select(_ => Range())],
            WriteGroup = random.Next(4) == 0 ? groups[random.Next(2)] : null,
        }).ToList();
    }

    /// <summary>True when <paramref name="later"/> must run after <paramref name="earlier"/> (read after write, write after read or write).</summary>
    private static bool Conflict(KernelLaunch earlier, KernelLaunch later)
        => later.Reads.Any(r => earlier.Writes.Any(w => w.Overlaps(r)))
           || later.Writes.Any(w => earlier.Writes.Any(o => o.Overlaps(w) && (earlier.WriteGroup is null || !ReferenceEquals(earlier.WriteGroup, later.WriteGroup)))
                                    || earlier.Reads.Any(r => r.Overlaps(w)));

    /// <summary>The original placement: pending accesses as lists, every check against the union of a batch's or the deferred launches' accesses.</summary>
    private static List<(int Index, bool BarrierBefore)> Reference(List<KernelLaunch> launches)
    {
        bool Conflicts(KernelLaunch launch, List<KernelLaunch> set)
            => set.Any(m => launch.Reads.Any(r => m.Writes.Any(w => w.Overlaps(r)))
                            || launch.Writes.Any(w => m.Writes.Any(o => o.Overlaps(w) && (m.WriteGroup is null || !ReferenceEquals(m.WriteGroup, launch.WriteGroup)))
                                                      || m.Reads.Any(r => r.Overlaps(w))));

        var order = new List<(int, bool)>();
        var pending = Enumerable.Range(0, launches.Count).ToList();
        bool barrierBefore = false;
        while (pending.Count > 0)
        {
            var batch = new List<KernelLaunch>();
            var deferred = new List<KernelLaunch>();
            var next = new List<int>();
            for (int i = 0; i < pending.Count; i++)
            {
                if (deferred.Count >= Lookahead)
                {
                    next.AddRange(pending.Skip(i));
                    break;
                }

                var launch = launches[pending[i]];
                if (batch.Count == 0 || (!Conflicts(launch, batch) && !Conflicts(launch, deferred)))
                {
                    order.Add((pending[i], barrierBefore && batch.Count == 0));
                    batch.Add(launch);
                }
                else
                {
                    deferred.Add(launch);
                    next.Add(pending[i]);
                }
            }

            pending = next;
            barrierBefore = true;
        }

        return order;
    }
}
