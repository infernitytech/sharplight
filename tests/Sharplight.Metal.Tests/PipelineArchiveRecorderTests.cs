using System.Collections.Concurrent;
using Sharplight.Runtime;

namespace Sharplight.Metal.Tests;

/// <summary>
/// How the pipelines a Metal device compiles reach the artifact store's binary archive (#655), on a fake archive (no Mac needed): saves
/// merge with what another process stored, refused archives are deleted, the size cap resets the entry, and the schedule batches saves.
/// </summary>
public sealed class PipelineArchiveRecorderTests
{
    private const string Key = MetalDevice.BinaryArchiveKey;

    [Fact]
    public void SavesAddOnlyThePipelinesRecordedSinceTheLastSave()
    {
        var store = new Store();
        var log = new ArchiveLog();
        using var recorder = Recorder(store, log);
        Assert.False(recorder.HasPending);

        recorder.Record(101, 1);
        recorder.Record(102, 2);
        Assert.True(recorder.HasPending);
        recorder.Save();
        Assert.Equal([1, 2], Stored(store));
        Assert.False(recorder.HasPending);

        recorder.Record(103, 3);
        recorder.Save();
        Assert.Equal([1, 2, 3], Stored(store));
        Assert.Equal(2, recorder.Saves);
        // The second save extended the same archive: three adds, one archive.
        Assert.Equal(3, log.Adds);
        Assert.Equal(1, log.Created);
    }

    [Fact]
    public void ASaveMergesWithTheArchiveAnotherProcessStored()
    {
        var store = new Store();
        using var first = Recorder(store, new ArchiveLog());
        using var second = Recorder(store, new ArchiveLog());
        first.Record(101, 1);
        first.Save();
        second.Record(102, 2);
        second.Save();
        Assert.Equal([1, 2], Stored(store));

        // The first process continues from the second's archive and adds all of its pipelines again.
        first.Record(103, 3);
        first.Save();
        Assert.Equal([1, 2, 3], Stored(store).Distinct().Order());
    }

    [Fact]
    public void ARefusedStoredArchiveIsDeletedAndReplaced()
    {
        var store = new Store();
        store.Put(Key, new byte[] { 0xde, 0xad });
        var log = new ArchiveLog();
        using var recorder = Recorder(store, log);
        recorder.Record(101, 7);
        recorder.Save();
        Assert.Equal(1, recorder.Rejected);
        Assert.Equal(1, store.Removed);
        Assert.Equal([7], Stored(store));
    }

    [Fact]
    public void AnArchivePastTheCapIsDeletedAndNotWrittenAgain()
    {
        var store = new Store();
        using var recorder = Recorder(store, new ArchiveLog(), maxBytes: 3 * sizeof(long));
        recorder.Record(101, 1);
        recorder.Record(102, 2);
        recorder.Save();
        Assert.Equal([1, 2], Stored(store));

        recorder.Record(103, 3);
        recorder.Save();
        Assert.False(store.TryGet(Key, out _));
        Assert.False(recorder.HasPending);
        recorder.Record(104, 4);
        recorder.Save();
        Assert.False(store.TryGet(Key, out _));
    }

    [Fact]
    public void RecordedHandlesAreReleasedOnce()
    {
        var released = new ConcurrentBag<nint>();
        var store = new Store();
        var recorder = new PipelineArchiveRecorder(store, Key, FakeArchive.Load(new ArchiveLog()), () => new FakeArchive(new ArchiveLog()),
            () => store.Remove(Key), released.Add, long.MaxValue);
        recorder.Record(101, 1);
        recorder.Save();
        recorder.Dispose();
        recorder.Dispose();
        recorder.Record(102, 2);
        Assert.Equal([1, 2, 101, 102], released.Order());
    }

    [Fact]
    public void FailedSavesLeaveTheStoreAndRetry()
    {
        var store = new Store();
        var log = new ArchiveLog { FailSerialize = true };
        using var recorder = Recorder(store, log);
        recorder.Record(101, 1);
        recorder.Save();
        Assert.False(store.TryGet(Key, out _));
        Assert.True(recorder.HasPending);

        log.FailSerialize = false;
        recorder.Save();
        Assert.Equal([1], Stored(store));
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

    private static PipelineArchiveRecorder Recorder(Store store, ArchiveLog log, long maxBytes = long.MaxValue)
        => new(store, Key, FakeArchive.Load(log), () => new FakeArchive(log), () => store.Remove(Key), _ => { }, maxBytes);

    private static long[] Stored(Store store)
    {
        Assert.True(store.TryGet(Key, out var data));
        return FakeArchive.Parse(data.Span) ?? throw new InvalidOperationException("Not an archive.");
    }

    private sealed class ArchiveLog
    {
        public int Adds;
        public int Created;
        public bool FailSerialize;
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

        public static Func<ReadOnlyMemory<byte>, IPipelineArchive?> Load(ArchiveLog log)
            => data => Parse(data.Span) is { } functions ? new FakeArchive(log, functions) : null;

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

        public bool TryGet(string key, out ReadOnlyMemory<byte> data)
        {
            bool found = _entries.TryGetValue(key, out var bytes);
            data = bytes;
            return found;
        }

        public void Put(string key, ReadOnlyMemory<byte> data) => _entries[key] = data.ToArray();

        public void Remove(string key)
        {
            Removed++;
            _entries.TryRemove(key, out _);
        }
    }
}
