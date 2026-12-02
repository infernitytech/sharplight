using System.Collections.Concurrent;
using Sharplight.Runtime;

namespace Sharplight.Metal.Tests;

/// <summary>
/// How the pipelines a Metal device compiles reach the artifact store (#655, #683), on a fake archive (no Mac needed): every entry (a
/// segment's pipelines or a single pipeline) is an archive of its own under its key, written once, and failures drop or keep entries;
/// the schedule batches saves.
/// </summary>
public sealed class PipelineArchiveRecorderTests
{
    [Fact]
    public void EachEntryIsWrittenOnceAsAnArchiveOfItsOwn()
    {
        var store = new Store();
        var log = new ArchiveLog();
        using var recorder = Recorder(store, log);
        Assert.False(recorder.HasPending);

        recorder.Record("a", 101, 1);
        recorder.Record("b", [(102, 2), (103, 3)]);
        Assert.True(recorder.HasPending);
        recorder.Save();
        Assert.Equal([1], Stored(store, "a"));
        Assert.Equal([2, 3], Stored(store, "b"));
        Assert.False(recorder.HasPending);
        Assert.Equal((1, 2), (recorder.Saves, recorder.Stored));

        recorder.Record("c", 104, 4);
        recorder.Save();
        recorder.Save();
        Assert.Equal([4], Stored(store, "c"));
        Assert.Equal((2, 3), (recorder.Saves, recorder.Stored));
        // One archive per entry, nothing read back or written twice.
        Assert.Equal(3, log.Created);
        Assert.Equal(4, log.Adds);
        Assert.Equal(0, store.Removed);
    }

    [Fact]
    public void AKeyRecordedAgainBeforeItsSaveKeepsTheFirstFunctions()
    {
        var released = new ConcurrentBag<nint>();
        var store = new Store();
        using var recorder = new PipelineArchiveRecorder(store, () => new FakeArchive(new ArchiveLog()), released.Add);
        recorder.Record("a", 101, 1);
        recorder.Record("a", 102, 2);
        Assert.Equal([2, 102], released.Order());
        recorder.Save();
        Assert.Equal([1], Stored(store, "a"));
    }

    [Fact]
    public void RecordedHandlesAreReleasedOnce()
    {
        var released = new ConcurrentBag<nint>();
        var store = new Store();
        var recorder = new PipelineArchiveRecorder(store, () => new FakeArchive(new ArchiveLog()), released.Add);
        recorder.Record("a", 101, 1);
        recorder.Save();
        Assert.Equal([1, 101], released.Order());
        recorder.Record("b", 102, 2);
        recorder.Dispose();
        recorder.Dispose();
        recorder.Record("c", 103, 3);
        Assert.Equal([1, 2, 3, 101, 102, 103], released.Order());
        Assert.False(store.TryGet("b", out _));
    }

    [Fact]
    public void AnEntryMetalDoesNotArchiveIsDropped()
    {
        var store = new Store();
        var log = new ArchiveLog { FailSerialize = true };
        using var recorder = Recorder(store, log);
        recorder.Record("a", 101, 1);
        recorder.Save();
        Assert.False(store.TryGet("a", out _));
        Assert.False(recorder.HasPending);
        Assert.Equal(0, recorder.Saves);
    }

    [Fact]
    public void APipelineMetalDoesNotAddLeavesTheOthersOfItsEntry()
    {
        var store = new Store();
        var log = new ArchiveLog { Refused = 2 };
        using var recorder = Recorder(store, log);
        recorder.Record("a", [(101, 1), (102, 2), (103, 3)]);
        recorder.Record("b", 102, 2);
        recorder.Save();
        Assert.Equal([1, 3], Stored(store, "a"));
        Assert.False(store.TryGet("b", out _));
        Assert.Equal(1, recorder.Stored);
    }

    [Fact]
    public void AnUnwritableStoreKeepsTheEntriesForTheNextSave()
    {
        var store = new Store { FailPut = true };
        using var recorder = Recorder(store, new ArchiveLog());
        recorder.Record("a", 101, 1);
        recorder.Record("b", 102, 2);
        recorder.Save();
        Assert.True(recorder.HasPending);
        Assert.Equal(0, recorder.Saves);

        store.FailPut = false;
        recorder.Save();
        Assert.Equal([1], Stored(store, "a"));
        Assert.Equal([2], Stored(store, "b"));
        Assert.False(recorder.HasPending);
    }

    [Fact]
    public void SegmentKeysIgnoreKernelOrderAndRepeats()
    {
        string key = MetalDevice.StoredSegmentKey(["k1", "k2", "k3"]);
        Assert.StartsWith(MetalDevice.StoredSegmentKeyPrefix, key, StringComparison.Ordinal);
        Assert.Equal(key, MetalDevice.StoredSegmentKey(["k3", "k1", "k2", "k1"]));
        Assert.NotEqual(key, MetalDevice.StoredSegmentKey(["k1", "k2"]));
        Assert.NotEqual(MetalDevice.StoredPipelineKey("k1"), MetalDevice.StoredPipelineKey("k2"));
    }

    [Fact]
    public async Task TheScheduleSavesAtOnceThenBatchesAndSavesTheRestOnDispose()
    {
        int pending = 0;
        int saves = 0;
        var saved = new SemaphoreSlim(0);
        var schedule = new ArchiveSaveSchedule(() => Volatile.Read(ref pending) > 0, () =>
        {
            Interlocked.Exchange(ref pending, 0);
            Interlocked.Increment(ref saves);
            saved.Release();
        }, TimeSpan.FromHours(1));

        schedule.Request();
        Assert.Equal(0, saves);

        Interlocked.Increment(ref pending);
        schedule.Request();
        Assert.True(await saved.WaitAsync(TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken));
        Assert.Equal(1, saves);

        // Within the interval: requested, not run.
        Interlocked.Increment(ref pending);
        schedule.Request();
        await Task.Delay(200, TestContext.Current.CancellationToken);
        Assert.Equal(1, saves);

        schedule.Dispose();
        Assert.Equal(2, saves);
        schedule.Request();
        schedule.Flush();
        Assert.Equal(2, saves);
    }

    private static PipelineArchiveRecorder Recorder(Store store, ArchiveLog log) => new(store, () => new FakeArchive(log), _ => { });

    private static long[] Stored(Store store, string key)
    {
        Assert.True(store.TryGet(key, out var data), $"no entry {key}");
        return FakeArchive.Parse(data.Span) ?? throw new InvalidOperationException("Not an archive.");
    }

    private sealed class ArchiveLog
    {
        public int Adds;
        public int Created;
        public bool FailSerialize;
        /// <summary>A function the archive refuses to add (0: none).</summary>
        public long Refused;
    }

    /// <summary>An archive of function handles; serialized as a magic number and the handles.</summary>
    private sealed class FakeArchive : IPipelineArchive
    {
        private const long Magic = 0x41524348;
        private readonly ArchiveLog _log;
        private readonly List<long> _functions;

        public FakeArchive(ArchiveLog log, IEnumerable<long>? functions = null)
        {
            _log = log;
            _functions = [.. functions ?? []];
            log.Created++;
        }

        public static long[]? Parse(ReadOnlySpan<byte> data)
        {
            if (data.Length < sizeof(long) || data.Length % sizeof(long) != 0 || BitConverter.ToInt64(data) != Magic)
            {
                return null;
            }

            var functions = new long[data.Length / sizeof(long) - 1];
            for (int i = 0; i < functions.Length; i++)
            {
                functions[i] = BitConverter.ToInt64(data[((i + 1) * sizeof(long))..]);
            }

            return functions;
        }

        public void Add(nint function)
        {
            if (function == _log.Refused)
            {
                throw new InvalidOperationException("Not archived.");
            }

            _log.Adds++;
            _functions.Add(function);
        }

        public byte[] Serialize()
        {
            if (_log.FailSerialize)
            {
                throw new InvalidOperationException("Serialization failed.");
            }

            return [.. new[] { Magic }.Concat(_functions).SelectMany(BitConverter.GetBytes)];
        }

        public void Dispose()
        {
        }
    }

    private sealed class Store : ICompilationCache
    {
        private readonly ConcurrentDictionary<string, byte[]> _entries = new(StringComparer.Ordinal);

        public int Removed { get; private set; }

        public bool FailPut { get; set; }

        public bool TryGet(string key, out ReadOnlyMemory<byte> data)
        {
            bool found = _entries.TryGetValue(key, out var bytes);
            data = bytes;
            return found;
        }

        public void Put(string key, ReadOnlyMemory<byte> data)
        {
            if (FailPut)
            {
                throw new IOException("No space left on device.");
            }

            _entries[key] = data.ToArray();
        }

        public void Remove(string key)
        {
            Removed++;
            _entries.TryRemove(key, out _);
        }
    }
}
