using Sharplight.Models;
using Sharplight.Runtime.Experts;
using Sharplight.Tests;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>
/// The automatic read depth and prediction ranks (<see cref="ExpertReadTuning"/>, docs/benchmarks.md section 156): a drive that waits on a latency
/// per read gets a deeper queue and every rank read ahead, a bandwidth-bound one keeps the defaults; the thread reader widens on demand.
/// </summary>
public sealed unsafe class ExpertReadTuningTests
{
    private const int Experts = 200;
    private const int ExpertFloats = 3000;

    [Fact]
    public void TheDecisionsFollowTheMeasuredReadTimeAndBandwidth()
    {
        // The probe on fedora-ws's NVMe (section 156): 0.58 ms for a 1.8 MB read alone, 6.5 GB/s with 32 in flight.
        Assert.Equal(2.1, ExpertReadTuning.ReadsInFlight(0.58e-3, 1.8e6, 6.5e9), 1);
        Assert.False(ExpertReadTuning.ShouldReadAllRanks(0.58e-3, 1.8e6, 6.5e9));
        // 5 ms per read on a 4 GB/s drive (section 151): ~11 reads in flight.
        Assert.True(ExpertReadTuning.ShouldReadAllRanks(5.5e-3, 1.9e6, 4e9));

        // Throughput growing with the depth: widen; at half the linear rate or less (saturated), by less than the minimum gain, or at the
        // maximum depth: stop.
        double linear8 = 8 * 1.9e6 / 5e-3;
        Assert.True(ExpertReadTuning.ShouldWiden(8, linear8, 0, 5e-3, 1.9e6));
        Assert.True(ExpertReadTuning.ShouldWiden(16, 1.9 * linear8, linear8, 5e-3, 1.9e6));
        Assert.False(ExpertReadTuning.ShouldWiden(16, 1.1 * linear8, linear8, 5e-3, 1.9e6));
        Assert.False(ExpertReadTuning.ShouldWiden(8, 0.4 * linear8, 0, 5e-3, 1.9e6));
        Assert.False(ExpertReadTuning.ShouldWiden(ExpertReadTuning.MaxDepth, 1e12, 0, 5e-3, 1.9e6));
    }

    [Fact]
    public void TheThreadReaderWidensAndKeepsReading()
    {
        using var reader = new ThreadPoolExpertReader(2);
        Assert.Equal(2, reader.Depth);
        Assert.True(reader.TryWiden(6));
        Assert.True(reader.TryWiden(3));   // never narrower
        Assert.Equal(6, reader.Depth);
        Assert.StartsWith("threads x6", reader.Name, StringComparison.Ordinal);

        var (file, gate, data) = Weights();
        using var _ = file;
        using var store = new ExpertStore(cacheBytes: Experts * ExpertFloats * sizeof(float), reader, ownsReader: false, tunesReader: false, log: null);
        AssertReadsAll(store, gate, data);
    }

    [Fact]
    public void ADriveWithALatencyPerReadGetsADeeperQueueAndEveryRank()
    {
        // 20 ms per read: a loaded host's scheduling delays (a few ms) do not hide that the reads overlap. Through the page cache: a real drive
        // that serializes direct reads (~10 ms each on a container's disk, issue #2177) adds to the emulated latency and caps the overlap.
        Tune(() => new ThreadPoolExpertReader(2, latencySeconds: 0.02, direct: false), (reader, store, log) =>
        {
            Assert.True(reader.Depth >= 16, string.Join('\n', log));
            Assert.True(store.PredictsAllRanks, string.Join('\n', log));
            Assert.True(store.MeasuredReadSeconds >= 0.02);
            Assert.Contains(log, m => m.Contains("the prediction reads every rank ahead", StringComparison.Ordinal));
        });
    }

    /// <summary>The ring widens like the threads (its reads in flight are capped in software, docs/benchmarks.md section 157).</summary>
    [Fact]
    public void AnIoUringWithALatencyPerReadGetsADeeperQueueAndEveryRank()
    {
        IoUringExpertReader.TryCreate(2, out var probe, out string? reason, latencySeconds: 0.02, direct: false);
        using (probe)
        {
            if (probe is null)
            {
                Assert.Skip($"io_uring is unavailable here: {reason}");
            }
        }

        Tune(() => IoUringExpertReader.TryCreate(2, out var ring, out _, latencySeconds: 0.02, direct: false) ? ring! : throw new InvalidOperationException("io_uring"), (reader, store, log) =>
        {
            Assert.True(reader.Depth >= 16, string.Join('\n', log));
            Assert.True(store.PredictsAllRanks, string.Join('\n', log));
            Assert.Contains(log, m => m.Contains("read with io_uring", StringComparison.Ordinal));
        });
    }

    [Fact]
    public void ABandwidthBoundDriveKeepsTheDefaults()
    {
        // 12 kB per read at 20 MB/s: 0.6 ms per read, one at a time or many.
        Tune(() => new ThreadPoolExpertReader(2, bytesPerSecond: 20e6, direct: false), (reader, store, log) =>
        {
            Assert.True(reader.Depth <= 4, string.Join('\n', log));
            Assert.False(store.PredictsAllRanks, string.Join('\n', log));
        });
    }

    [Fact]
    public void AStoreGivenAReaderDoesNotTuneIt()
    {
        using var reader = new ThreadPoolExpertReader(2, latencySeconds: 0.005);
        var (file, gate, data) = Weights();
        using var _ = file;
        using var store = new ExpertStore(Experts * ExpertFloats * sizeof(float), reader);
        AssertReadsAll(store, gate, data);
        Assert.Equal(2, reader.Depth);
        Assert.False(store.PredictsAllRanks);
        Assert.Null(store.MeasuredReadSeconds);
    }

    /// <summary>
    /// Lets a store tune a fresh reader and checks the outcome, up to three times: the probe times the drive by the wall clock, and on a loaded
    /// host (load average 25-180, issue #283) the scheduler can stretch one probe's reads or a single read enough to change a decision. The last
    /// attempt's failure is reported.
    /// </summary>
    private static void Tune(Func<IExpertReader> createReader, Action<IExpertReader, ExpertStore, List<string>> check)
    {
        const int Attempts = 3;
        for (int attempt = 1; ; attempt++)
        {
            var log = new List<string>();
            using var reader = createReader();
            var (file, gate, data) = Weights();
            using var _ = file;
            using var store = new ExpertStore(cacheBytes: Experts * ExpertFloats * sizeof(float), reader, ownsReader: false, tunesReader: true, log.Add);
            AssertReadsAll(store, gate, data);
            try
            {
                check(reader, store, log);
                return;
            }
            catch (Exception e) when (attempt < Attempts && e is not Xunit.Sdk.SkipException)
            {
                TestContext.Current.SendDiagnosticMessage($"Attempt {attempt} of the tuning failed (a loaded host?), retrying: {e.Message}");
            }
        }
    }

    private static (FileWeights File, WeightInfo Gate, float[] Data) Weights()
    {
        var file = new FileWeights();
        var data = Enumerable.Range(0, Experts * ExpertFloats).Select(i => (float)i).ToArray();
        var gate = file.AddF32("blk.0.ffn_gate_exps.weight", data, Experts, 30, 100);
        return (file, gate, data);
    }

    /// <summary>Lays the cache out (the probe runs then) and checks every expert's bytes, a few at a time.</summary>
    private static void AssertReadsAll(ExpertStore store, WeightInfo gate, float[] data)
    {
        Assert.True(store.TryRegister(gate, "blk.0#experts", 2));
        var tensor = store.Find(gate)!;
        store.ChunkExperts(tensor);
        var pointers = new nint[Experts];
        fixed (nint* p = pointers)
        {
            for (int e = 0; e < Experts; e += 8)
            {
                int[] experts = [.. Enumerable.Range(e, Math.Min(8, Experts - e))];
                store.Acquire(tensor, null, experts, (byte**)p, null, false);
                foreach (int x in experts)
                {
                    Assert.True(new ReadOnlySpan<float>((void*)pointers[x], ExpertFloats).SequenceEqual(data.AsSpan(x * ExpertFloats, ExpertFloats)), $"expert {x}");
                }

                store.Release(tensor, null, experts);
            }
        }
    }
}
