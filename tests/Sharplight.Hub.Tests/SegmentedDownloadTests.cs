using System.Net;

namespace Sharplight.Hub.Tests;

/// <summary>Downloads of files larger than one segment: concurrent range requests, per-segment resume, redirect reuse (#1430).</summary>
public sealed class SegmentedDownloadTests : IDisposable
{
    private const string RepositoryId = "owner/model";
    private const string FileName = "weights.bin";
    private const int FileSize = 300_000;
    private const int SegmentSize = 32_768;
    private const int Segments = (FileSize + SegmentSize - 1) / SegmentSize;

    private readonly FakeHub _hub = new();
    private readonly FakeRepository _repository;
    private readonly TempDirectory _directory = new();
    private readonly HttpClient _http;

    public SegmentedDownloadTests()
    {
        _repository = _hub.Add(RepositoryId).WithSize(FileName, FileSize).WithSize("small.bin", 20_000);
        _http = _hub.CreateClient();
    }

    private string Destination => _directory.Combine(FileName);

    private string PartialPath => Destination + DownloadRequest.PartialExtension;

    private string StatePath => SegmentedTransfer.StatePath(PartialPath);

    public void Dispose()
    {
        _http.Dispose();
        _hub.Dispose();
        _directory.Dispose();
    }

    [Fact]
    public async Task DownloadsEverySegmentWithItsOwnRangeRequest()
    {
        await DownloadAsync();

        Assert.Equal(_repository.Files[FileName], await File.ReadAllBytesAsync(Destination, TestContext.Current.CancellationToken));
        Assert.Equal(Segments, _hub.Requests.Count);
        var starts = _hub.Requests.Select(request => request.Headers.Range!.Ranges.Single()).OrderBy(range => range.From).ToList();
        for (int segment = 0; segment < Segments; segment++)
        {
            Assert.Equal((long)segment * SegmentSize, starts[segment].From);
            Assert.Equal(Math.Min(FileSize, (segment + 1L) * SegmentSize) - 1, starts[segment].To);
        }

        Assert.False(File.Exists(PartialPath));
        Assert.False(File.Exists(StatePath));
    }

    [Fact]
    public async Task SmallFilesStaySingleStream()
    {
        await DownloadAsync("small.bin");

        Assert.Null(Assert.Single(_hub.Requests).Headers.Range);
    }

    [Fact]
    public async Task OneConnectionDownloadsInOneStream()
    {
        var options = Options();
        options.DownloadConnections = 1;

        await DownloadAsync(options: options);

        Assert.Null(Assert.Single(_hub.Requests).Headers.Range);
    }

    [Fact]
    public async Task InterruptedSegmentResumesFromItsLastByte()
    {
        const long Start = 2L * SegmentSize;
        const int FailAfter = 10_000;
        int failed = 0;
        _hub.WrapBody = (request, body) => request.Headers.Range?.Ranges.Single().From == Start && Interlocked.Exchange(ref failed, 1) == 0
            ? new FailingStream(body, FailAfter)
            : body;

        await DownloadAsync();

        Assert.Equal(_repository.Files[FileName], await File.ReadAllBytesAsync(Destination, TestContext.Current.CancellationToken));
        Assert.Equal(Segments + 1, _hub.Requests.Count);
        Assert.Contains(_hub.Requests, request => request.Headers.Range!.Ranges.Single().From == Start + FailAfter);
    }

    [Fact]
    public async Task FailedDownloadResumesOnlyTheUnfinishedSegments()
    {
        const long Broken = 5L * SegmentSize;
        _hub.WrapBody = (request, body) => request.Headers.Range?.Ranges.Single().From == Broken ? new FailingStream(body, 0) : body;

        var error = await Assert.ThrowsAsync<HubException>(() => DownloadAsync());

        Assert.Contains("failed after 4 attempts", error.Message, StringComparison.Ordinal);
        Assert.True(File.Exists(PartialPath));
        var state = await File.ReadAllLinesAsync(StatePath, TestContext.Current.CancellationToken);
        var missing = Enumerable.Range(0, Segments).Where(segment => state[2][segment] == '0').ToList();
        Assert.Contains(5, missing);
        Assert.Equal(FileSize - SegmentedTransfer.BytesOnDisk(PartialPath, FileSize),
            missing.Sum(segment => Math.Min(FileSize, (segment + 1L) * SegmentSize) - (long)segment * SegmentSize));

        _hub.WrapBody = null;
        await DownloadAsync();

        Assert.Equal(_repository.Files[FileName], await File.ReadAllBytesAsync(Destination, TestContext.Current.CancellationToken));
        Assert.Equal(missing.Select(segment => (long)segment * SegmentSize).Order(), _hub.Requests.Select(request => request.Headers.Range!.Ranges.Single().From!.Value).Order());
        Assert.False(File.Exists(StatePath));
    }

    [Fact]
    public async Task AdoptsTheCompletePrefixOfASingleStreamPartialFile()
    {
        const int Prefix = 100_000;
        await File.WriteAllBytesAsync(PartialPath, _repository.Files[FileName][..Prefix], TestContext.Current.CancellationToken);

        await DownloadAsync();

        Assert.Equal(_repository.Files[FileName], await File.ReadAllBytesAsync(Destination, TestContext.Current.CancellationToken));
        Assert.Equal(Segments - (Prefix / SegmentSize), _hub.Requests.Count);
        Assert.All(_hub.Requests, request => Assert.True(request.Headers.Range!.Ranges.Single().From >= Prefix / SegmentSize * SegmentSize));
    }

    [Fact]
    public async Task DamagedStateFileRestartsTheDownload()
    {
        await File.WriteAllBytesAsync(PartialPath, new byte[FileSize], TestContext.Current.CancellationToken);
        await File.WriteAllTextAsync(StatePath, "garbage", TestContext.Current.CancellationToken);

        await DownloadAsync();

        Assert.Equal(_repository.Files[FileName], await File.ReadAllBytesAsync(Destination, TestContext.Current.CancellationToken));
        Assert.Equal(Segments, _hub.Requests.Count);
    }

    [Fact]
    public async Task CancellationKeepsTheFinishedSegmentsForALaterResume()
    {
        using var cancellation = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        int served = 0;
        _hub.WrapBody = (_, body) =>
        {
            if (Interlocked.Increment(ref served) == 4)
            {
                cancellation.Cancel();
            }

            return body;
        };

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => DownloadAsync(cancellationToken: cancellation.Token));

        Assert.True(File.Exists(PartialPath));
        Assert.True(File.Exists(StatePath));
        _hub.WrapBody = null;
        await DownloadAsync();
        Assert.Equal(_repository.Files[FileName], await File.ReadAllBytesAsync(Destination, TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task ChecksumMismatchDeletesPartialAndStateFiles()
    {
        _repository.ReportedSha256[FileName] = new string('0', 64);

        var error = await Assert.ThrowsAsync<HubException>(() => DownloadAsync());

        Assert.Contains("checksum mismatch", error.Message, StringComparison.Ordinal);
        Assert.False(File.Exists(Destination));
        Assert.False(File.Exists(PartialPath));
        Assert.False(File.Exists(StatePath));
    }

    [Fact]
    public async Task ReusesTheRedirectTargetAndResolvesAgainWhenItExpires()
    {
        _hub.RedirectHost = "cdn.test";
        int expired = 0;
        int cdnRequests = 0;
        _hub.Intercept = request => request.RequestUri!.Host == "cdn.test" && Interlocked.Increment(ref cdnRequests) == 3 && Interlocked.Exchange(ref expired, 1) == 0
            ? new HttpResponseMessage(HttpStatusCode.Forbidden)
            : null;

        await DownloadAsync(options: Options(token: "secret-token"));

        Assert.Equal(_repository.Files[FileName], await File.ReadAllBytesAsync(Destination, TestContext.Current.CancellationToken));
        var hubRequests = _hub.Requests.Where(request => request.RequestUri!.Host == FakeHub.Endpoint.Host).ToList();
        Assert.Equal(2, hubRequests.Count);
        Assert.All(hubRequests, request => Assert.Equal("secret-token", request.Headers.Authorization?.Parameter));
        Assert.All(_hub.Requests.Except(hubRequests), request => Assert.Null(request.Headers.Authorization));
        Assert.Equal(Segments + 1, _hub.Requests.Count);
    }

    [Fact]
    public async Task ServerWithoutRangesFallsBackToOneStream()
    {
        _hub.IgnoreRanges = true;

        await DownloadAsync();

        Assert.Equal(_repository.Files[FileName], await File.ReadAllBytesAsync(Destination, TestContext.Current.CancellationToken));
        Assert.Equal(2, _hub.Requests.Count);
        Assert.Null(_hub.Requests[1].Headers.Range);
        Assert.False(File.Exists(StatePath));
    }

    [Fact]
    public async Task NotFoundFailsWithoutRetries()
    {
        _hub.Intercept = request => request.RequestUri!.AbsolutePath.Contains("/resolve/", StringComparison.Ordinal) ? new HttpResponseMessage(HttpStatusCode.NotFound) : null;

        var error = await Assert.ThrowsAsync<HubException>(() => DownloadAsync());

        Assert.Equal(HttpStatusCode.NotFound, error.StatusCode);
        Assert.Single(_hub.Requests);
    }

    [Fact]
    public async Task ReportsTheSummedProgressOfAllSegments()
    {
        var reports = new List<DownloadProgress>();
        var progress = new SynchronousProgress(reports.Add);

        await DownloadAsync(progress: progress);

        Assert.Equal(FileSize, reports[^1].Received);
        Assert.Equal(FileSize, reports.Max(report => report.Received));
        Assert.All(reports, report => Assert.Equal(FileSize, report.Total));
    }

    private HubClientOptions Options(string? token = null)
    {
        var options = _hub.Options(token);
        options.DownloadConnections = 4;
        options.DownloadSegmentSize = SegmentSize;
        return options;
    }

    private async Task DownloadAsync(string path = FileName, HubClientOptions? options = null, IProgress<DownloadProgress>? progress = null,
        CancellationToken? cancellationToken = null)
    {
        options ??= Options();
        var client = new HubClient(_http, options);
        var resolved = await client.GetRepositoryAsync(RepositoryId, cancellationToken: TestContext.Current.CancellationToken);
        _hub.Requests.Clear();
        var file = resolved.Files.Single(file => file.Path == path);
        await new FileDownloader(_http, options).DownloadAsync(DownloadRequest.For(client, resolved, file, _directory.Combine(path)), progress,
            cancellationToken: cancellationToken ?? TestContext.Current.CancellationToken);
    }
}
