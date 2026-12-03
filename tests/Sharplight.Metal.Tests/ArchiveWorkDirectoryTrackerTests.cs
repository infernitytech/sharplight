namespace Sharplight.Metal.Tests;

/// <summary>
/// The attribution rule of <see cref="ArchiveWorkDirectoryTracker"/> (#1072), on a faked folder listing (no Metal): a Metal work directory is
/// deleted only when the archive was serialized and exactly one new directory appeared in all its operations.
/// </summary>
public sealed class ArchiveWorkDirectoryTrackerTests
{
    private const string Folder = "/cache/com.apple.gpuarchiver";

    private readonly HashSet<string> _entries = new(StringComparer.Ordinal) { "gpuarchiver-old" };
    private readonly List<string> _deleted = [];

    private ArchiveWorkDirectoryTracker NewTracker() => new(Folder, () => new HashSet<string>(_entries, StringComparer.Ordinal), directory =>
    {
        _deleted.Add(directory);
        return true;
    });

    [Fact]
    public void TheOnlyDirectorySeenIsDeletedAfterASerialization()
    {
        var tracker = NewTracker();
        var log = new ArchiveWorkDirectoryLog();
        tracker.Add(() => _entries.Add("gpuarchiver-ours"));
        tracker.Add(() => { });
        tracker.Serialize(() => { });
        tracker.Finish(log);

        Assert.Equal([Path.Combine(Folder, "gpuarchiver-ours")], _deleted);
        Assert.Equal(_deleted, log.Deleted);
        Assert.Equal(0, log.Unattributed);
    }

    [Fact]
    public void ADirectoryCreatedInTheSerializationIsDeleted()
    {
        var tracker = NewTracker();
        var log = new ArchiveWorkDirectoryLog();
        tracker.Add(() => { });
        tracker.Serialize(() => _entries.Add("gpuarchiver-ours"));
        tracker.Finish(log);

        Assert.Equal([Path.Combine(Folder, "gpuarchiver-ours")], log.Deleted);
    }

    [Fact]
    public void AForeignDirectoryInACacheHitAddKeepsBothDirectories()
    {
        // Another process creates its directory while one of our adds runs (a cache hit, which creates none); ours appears at the
        // serialization. Neither may be deleted: the foreign one belongs to a live archive.
        var tracker = NewTracker();
        var log = new ArchiveWorkDirectoryLog();
        tracker.Add(() => _entries.Add("gpuarchiver-foreign"));
        tracker.Serialize(() => _entries.Add("gpuarchiver-ours"));
        tracker.Finish(log);

        Assert.Empty(_deleted);
        Assert.Empty(log.Deleted);
        Assert.Equal(1, log.Unattributed);
    }

    [Fact]
    public void TwoDirectoriesInOneOperationKeepBoth()
    {
        var tracker = NewTracker();
        var log = new ArchiveWorkDirectoryLog();
        tracker.Add(() =>
        {
            _entries.Add("gpuarchiver-a");
            _entries.Add("gpuarchiver-b");
        });
        tracker.Serialize(() => { });
        tracker.Finish(log);

        Assert.Empty(_deleted);
        Assert.Equal(1, log.Unattributed);
    }

    [Fact]
    public void DirectoriesOutsideTheArchivesOperationsAreIgnored()
    {
        var tracker = NewTracker();
        var log = new ArchiveWorkDirectoryLog();
        tracker.Add(() => _entries.Add("gpuarchiver-ours"));
        _entries.Add("gpuarchiver-between");
        tracker.Serialize(() => { });
        _entries.Add("gpuarchiver-after");
        tracker.Finish(log);

        Assert.Equal([Path.Combine(Folder, "gpuarchiver-ours")], log.Deleted);
    }

    [Fact]
    public void AnArchiveThatWasNotSerializedDeletesNothing()
    {
        var tracker = NewTracker();
        var log = new ArchiveWorkDirectoryLog();
        tracker.Add(() => _entries.Add("gpuarchiver-maybe-ours"));
        tracker.Finish(log);

        Assert.Empty(_deleted);
        Assert.Equal(1, log.Unattributed);
    }

    [Fact]
    public void AFailedSerializationDeletesNothing()
    {
        var tracker = NewTracker();
        var log = new ArchiveWorkDirectoryLog();
        Assert.Throws<InvalidOperationException>(() => tracker.Serialize(() =>
        {
            _entries.Add("gpuarchiver-ours");
            throw new InvalidOperationException("serialize failed");
        }));
        Assert.Single(tracker.Seen);
        tracker.Finish(log);

        Assert.Empty(_deleted);
        Assert.Equal(1, log.Unattributed);
    }

    [Fact]
    public void AnArchiveThatCreatedNothingLogsNothing()
    {
        var tracker = NewTracker();
        var log = new ArchiveWorkDirectoryLog();
        tracker.Add(() => { });
        tracker.Serialize(() => { });
        tracker.Finish(log);

        Assert.Empty(_deleted);
        Assert.Empty(log.Deleted);
        Assert.Equal(0, log.Unattributed);
    }

    [Fact]
    public void AnUnknownFolderTracksNothing()
    {
        var tracker = new ArchiveWorkDirectoryTracker(null, () => throw new InvalidOperationException("listed"), _ => throw new InvalidOperationException("deleted"));
        bool ran = false;
        tracker.Add(() => ran = true);
        tracker.Serialize(() => { });
        tracker.Finish(new ArchiveWorkDirectoryLog());

        Assert.True(ran);
        Assert.Null(tracker.Owned);
    }
}
