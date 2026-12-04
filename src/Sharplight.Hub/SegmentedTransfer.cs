using System.Buffers;
using System.Globalization;
using System.Net;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Text;
using Microsoft.Extensions.Logging;
using Microsoft.Win32.SafeHandles;

namespace Sharplight.Hub;

/// <summary>
/// One download of a large file over several connections: the file is split into segments of
/// <see cref="HubClientOptions.DownloadSegmentSize"/>, up to <see cref="HubClientOptions.DownloadConnections"/> range requests run at
/// once and write into the preallocated <c>.partial</c> file at their offsets. Finished segments are recorded in a
/// <c>.partial.segments</c> file next to it, so an interrupted download (also across process restarts) only fetches the missing
/// ones. Each segment retries on its own; a background task hashes the finished prefix in order, so the checksum is ready
/// shortly after the last byte. The redirect target of the first response (the CDN's signed address) is reused by all segments
/// and resolved again when it stops working (401 / 403 / 404 / 410). <see cref="FileDownloader"/> renames the file once
/// <see cref="RunAsync"/> returned.
/// </summary>
internal sealed class SegmentedTransfer : IAsyncDisposable
{
    /// <summary>Appended to the <c>.partial</c> path for the file that lists the finished segments.</summary>
    public const string StateExtension = ".segments";

    private const string StateHeader = "sharplight-segments 1";
    private const int BufferSize = 1 << 20;

    private readonly HttpClient _http;
    private readonly HubClientOptions _options;
    private readonly DownloadRequest _request;
    private readonly IProgress<DownloadProgress>? _progress;
    private readonly ILogger? _logger;
    private readonly string _name;
    private readonly string _statePath;
    private readonly long _segmentSize;
    private readonly bool[] _done;
    private readonly int[] _pending;
    private readonly SafeFileHandle _file;
    private readonly ContentHasher _hasher;
    private readonly SemaphoreSlim _segmentFinished = new(0);
    private readonly TaskCompletionSource _firstResponse = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly Lock _stateLock = new();
    private readonly Lock _progressLock = new();
    private readonly long _resumed;
    private long _received;
    private int _nextPending;
    private Uri? _resolved;

    public SegmentedTransfer(HttpClient http, HubClientOptions options, DownloadRequest request, IProgress<DownloadProgress>? progress, ILogger? logger)
    {
        _http = http;
        _options = options;
        _request = request;
        _progress = progress;
        _logger = logger;
        _name = Path.GetFileName(request.DestinationPath);
        _statePath = StatePath(request.PartialPath);
        _file = File.OpenHandle(request.PartialPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read, FileOptions.Asynchronous);
        _hasher = ContentHasher.For(request);

        long length = RandomAccess.GetLength(_file);
        if (ReadState(_statePath, request.Size) is { } state)
        {
            (_segmentSize, _done) = state;
        }
        else
        {
            _segmentSize = options.DownloadSegmentSize > 0 ? options.DownloadSegmentSize : HubClientOptions.DefaultDownloadSegmentSize;
            _done = new bool[(int)((request.Size + _segmentSize - 1) / _segmentSize)];
            if (File.Exists(_statePath) || length > request.Size)
            {
                // A state file that does not match (damaged, or for another size) leaves a partial file of unknown content.
                length = 0;
            }

            // Without a state file the partial file comes from a single-stream download: its prefix is complete.
            for (int segment = 0; segment < _done.Length && SegmentEnd(segment) <= length; segment++)
            {
                _done[segment] = true;
            }

            WriteState();
        }

        RandomAccess.SetLength(_file, request.Size);
        _pending = Enumerable.Range(0, _done.Length).Where(segment => !_done[segment]).ToArray();
        _received = Enumerable.Range(0, _done.Length).Where(segment => _done[segment]).Sum(segment => SegmentEnd(segment) - SegmentStart(segment));
        _resumed = _received;
    }

    /// <summary>The state file of the partial download at <paramref name="partialPath"/>.</summary>
    public static string StatePath(string partialPath) => partialPath + StateExtension;

    /// <summary>
    /// True when <paramref name="request"/> is downloaded in segments: it is larger than one segment and several connections are
    /// allowed, or an earlier segmented attempt left its state file (resumed in segments even with one connection).
    /// </summary>
    public static bool Applies(DownloadRequest request, HubClientOptions options)
    {
        return File.Exists(StatePath(request.PartialPath))
            || (options.EffectiveDownloadConnections() > 1 && request.Size > Math.Max(1, options.DownloadSegmentSize));
    }

    /// <summary>Bytes of a partial download that are complete: the finished segments, or the length of a single-stream partial file.</summary>
    public static long BytesOnDisk(string partialPath, long size)
    {
        if (!File.Exists(partialPath))
        {
            return 0;
        }

        var statePath = StatePath(partialPath);
        if (!File.Exists(statePath))
        {
            return new FileInfo(partialPath).Length;
        }

        if (ReadState(statePath, size) is not var (segmentSize, done))
        {
            return 0;
        }

        long bytes = 0;
        for (int segment = 0; segment < done.Length; segment++)
        {
            bytes += done[segment] ? Math.Min(size, (segment + 1) * segmentSize) - segment * segmentSize : 0;
        }

        return bytes;
    }

    /// <summary>Deletes a partial download and its state file.</summary>
    public static void Delete(string partialPath)
    {
        File.Delete(partialPath);
        File.Delete(StatePath(partialPath));
    }

    public async Task RunAsync(CancellationToken cancellationToken)
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var hashing = HashAsync(linked.Token);
        Report();
        var workers = new List<Task>();
        if (_pending.Length > 0)
        {
            // The first request resolves the redirect; the others start once it got a usable response (and reuse its target) or failed.
            workers.Add(WorkerAsync(linked));
            await Task.WhenAny(_firstResponse.Task, workers[0]).ConfigureAwait(false);
            int connections = Math.Min(_options.EffectiveDownloadConnections(), _pending.Length);
            for (int worker = 1; worker < connections && !workers[0].IsFaulted && !linked.IsCancellationRequested; worker++)
            {
                workers.Add(WorkerAsync(linked));
            }
        }

        try
        {
            await Task.WhenAll(workers).ConfigureAwait(false);
            await hashing.ConfigureAwait(false);
        }
        catch (Exception)
        {
            // Stop and wait for every worker and the hasher before the file handle goes away.
            await linked.CancelAsync().ConfigureAwait(false);
            var all = workers.Append(hashing).ToArray();
            await Task.WhenAll(all).ContinueWith(_ => { }, CancellationToken.None, TaskContinuationOptions.None, TaskScheduler.Default).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            var error = all.Where(task => task.IsFaulted).SelectMany(task => task.Exception!.InnerExceptions)
                .OrderBy(exception => exception is OperationCanceledException ? 1 : 0).First();
            ExceptionDispatchInfo.Throw(error);
        }

        _file.Dispose();
        Verify();
        File.Delete(_statePath);
    }

    public ValueTask DisposeAsync()
    {
        _file.Dispose();
        _hasher.Dispose();
        _segmentFinished.Dispose();
        return ValueTask.CompletedTask;
    }

    private long SegmentStart(int segment) => segment * _segmentSize;

    private long SegmentEnd(int segment) => Math.Min(_request.Size, (segment + 1) * _segmentSize);

    /// <summary>Takes pending segments until none is left; a failure cancels the other workers.</summary>
    private async Task WorkerAsync(CancellationTokenSource linked)
    {
        await Task.Yield();
        try
        {
            int index;
            while ((index = Interlocked.Increment(ref _nextPending) - 1) < _pending.Length)
            {
                int segment = _pending[index];
                await DownloadSegmentAsync(segment, linked.Token).ConfigureAwait(false);
                MarkDone(segment);
            }
        }
        catch (Exception error) when (error is not OperationCanceledException || !linked.IsCancellationRequested)
        {
            await linked.CancelAsync().ConfigureAwait(false);
            _firstResponse.TrySetResult();
            throw;
        }
    }

    /// <summary>Downloads one segment, retrying transient failures from the last byte received.</summary>
    private async Task DownloadSegmentAsync(int segment, CancellationToken cancellationToken)
    {
        long end = SegmentEnd(segment);
        var offset = new StrongBox<long>(SegmentStart(segment));
        int failures = 0;
        while (offset.Value < end)
        {
            long before = offset.Value;
            try
            {
                await RequestAsync(offset, end, cancellationToken).ConfigureAwait(false);
                if (offset.Value < end)
                {
                    throw new IOException($"the connection closed {end - offset.Value} bytes before the end of segment {segment}");
                }
            }
            catch (Exception error) when (RetryPolicy.IsTransient(error, cancellationToken))
            {
                failures = offset.Value > before ? 1 : failures + 1;
                if (failures >= _options.Retry.MaxAttempts)
                {
                    throw new HubException($"Download of {_name} failed after {failures} attempts without progress: {RetryPolicy.Describe(error)}. "
                        + "Run the command again to resume.", inner: error);
                }

                var delay = RetryPolicy.Delay(_options.Retry, failures, error);
                _logger?.LogWarning("{Name} (segment {Segment} of {Segments}): {Reason}; retrying in {Seconds:F0} s (attempt {Attempt} of {MaxAttempts})", _name, segment + 1,
                    _done.Length, RetryPolicy.Describe(error), delay.TotalSeconds, failures + 1, _options.Retry.MaxAttempts);
                await Task.Delay(delay, cancellationToken).ConfigureAwait(false);
            }
        }
    }

    /// <summary>One range request from <paramref name="offset"/> to <paramref name="end"/>; advances the offset as bytes are written.</summary>
    private async Task RequestAsync(StrongBox<long> offset, long end, CancellationToken cancellationToken)
    {
        using var stall = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        stall.CancelAfter(_options.StallTimeout);
        var resolved = Volatile.Read(ref _resolved);
        var uri = resolved ?? _request.Uri;
        using var request = HubRequests.Get(uri, _options);
        request.Headers.Range = new System.Net.Http.Headers.RangeHeaderValue(offset.Value, end - 1);
        using var response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, stall.Token).ConfigureAwait(false);
        Accept(response, offset.Value, resolved);
        if (resolved is null && response.RequestMessage?.RequestUri is { } final && final != _request.Uri)
        {
            Volatile.Write(ref _resolved, final);
        }

        _firstResponse.TrySetResult();
        var stream = await response.Content.ReadAsStreamAsync(stall.Token).ConfigureAwait(false);
        await using (stream.ConfigureAwait(false))
        {
            await CopyAsync(stream, offset, end, stall, cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>Checks the status and the returned range of a segment request.</summary>
    private void Accept(HttpResponseMessage response, long offset, Uri? resolved)
    {
        switch (response.StatusCode)
        {
            case HttpStatusCode.PartialContent:
                var range = response.Content.Headers.ContentRange;
                if (range?.Length is { } length && length != _request.Size)
                {
                    throw new HubException($"{_name}: the server reports {length} bytes instead of the expected {_request.Size}; the file changed on the Hub. Run the command again.");
                }

                if (range?.From != offset)
                {
                    throw new IOException("the server returned a different byte range than requested");
                }

                return;
            case HttpStatusCode.OK:
                throw new RangesNotSupportedException();
            case HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden or HttpStatusCode.NotFound or HttpStatusCode.Gone when resolved is not null:
                // The signed CDN address expired: resolve the Hub address again (right away).
                Interlocked.CompareExchange(ref _resolved, null, resolved);
                throw new TransientHttpException(response.StatusCode, TimeSpan.Zero, $"the download address answered HTTP {(int)response.StatusCode}; resolving it again");
            default:
                throw HubRequests.Failure(response, _name, HubRequests.RepositoryOf(_request.Uri), _options);
        }
    }

    private async Task CopyAsync(Stream stream, StrongBox<long> offset, long end, CancellationTokenSource stall, CancellationToken cancellationToken)
    {
        var buffer = ArrayPool<byte>.Shared.Rent(BufferSize);
        try
        {
            while (offset.Value < end)
            {
                stall.CancelAfter(_options.StallTimeout);
                int read = await stream.ReadAsync(buffer.AsMemory(0, (int)Math.Min(BufferSize, end - offset.Value)), stall.Token).ConfigureAwait(false);
                if (read == 0)
                {
                    break;
                }

                await RandomAccess.WriteAsync(_file, buffer.AsMemory(0, read), offset.Value, cancellationToken).ConfigureAwait(false);
                offset.Value += read;
                Interlocked.Add(ref _received, read);
                Report();
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private void MarkDone(int segment)
    {
        lock (_stateLock)
        {
            Volatile.Write(ref _done[segment], true);
            WriteState();
        }

        _segmentFinished.Release();
    }

    /// <summary>Hashes the segments in order as they finish (read back while they are still in the page cache).</summary>
    private async Task HashAsync(CancellationToken cancellationToken)
    {
        await Task.Yield();
        if (_hasher.Expected is null)
        {
            return;
        }

        var buffer = ArrayPool<byte>.Shared.Rent(BufferSize);
        try
        {
            for (int segment = 0; segment < _done.Length; segment++)
            {
                while (!Volatile.Read(ref _done[segment]))
                {
                    await _segmentFinished.WaitAsync(cancellationToken).ConfigureAwait(false);
                }

                for (long position = SegmentStart(segment), end = SegmentEnd(segment); position < end;)
                {
                    int read = await RandomAccess.ReadAsync(_file, buffer.AsMemory(0, (int)Math.Min(BufferSize, end - position)), position, cancellationToken)
                        .ConfigureAwait(false);
                    if (read == 0)
                    {
                        throw new IOException($"{_request.PartialPath} ended at {position} of {_request.Size} bytes");
                    }

                    _hasher.Append(buffer.AsSpan(0, read));
                    position += read;
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private void Report()
    {
        if (_progress is null)
        {
            return;
        }

        lock (_progressLock)
        {
            long received = Interlocked.Read(ref _received);
            _progress.Report(new DownloadProgress(_name, received, _request.Size, received, _request.Size, _resumed));
        }
    }

    private void Verify()
    {
        var actual = _hasher.Finish();
        if (actual is null || actual == _hasher.Expected)
        {
            return;
        }

        Delete(_request.PartialPath);
        throw new HubException($"{_name}: checksum mismatch (expected {_hasher.Expected}, got {actual}). The damaged download was deleted; run the command again.");
    }

    /// <summary>Writes the finished segments (replacing the file atomically, so a crash leaves the old or the new list).</summary>
    private void WriteState()
    {
        var text = new StringBuilder();
        text.Append(StateHeader).Append('\n');
        text.Append(CultureInfo.InvariantCulture, $"{_request.Size} {_segmentSize}\n");
        foreach (bool done in _done)
        {
            text.Append(done ? '1' : '0');
        }

        text.Append('\n');
        var temporary = _statePath + ".tmp";
        File.WriteAllText(temporary, text.ToString());
        File.Move(temporary, _statePath, overwrite: true);
    }

    /// <summary>The segment size and finished segments of a state file, or null when it is missing, damaged or for another size.</summary>
    private static (long SegmentSize, bool[] Done)? ReadState(string statePath, long size)
    {
        if (!File.Exists(statePath))
        {
            return null;
        }

        try
        {
            var lines = File.ReadAllLines(statePath);
            if (lines.Length < 3 || lines[0] != StateHeader)
            {
                return null;
            }

            var numbers = lines[1].Split(' ');
            if (numbers.Length != 2 || !long.TryParse(numbers[0], NumberStyles.None, CultureInfo.InvariantCulture, out long stateSize) || stateSize != size
                || !long.TryParse(numbers[1], NumberStyles.None, CultureInfo.InvariantCulture, out long segmentSize) || segmentSize <= 0)
            {
                return null;
            }

            long count = (size + segmentSize - 1) / segmentSize;
            var bits = lines[2];
            if (bits.Length != count || bits.Any(bit => bit is not ('0' or '1')))
            {
                return null;
            }

            return (segmentSize, bits.Select(bit => bit == '1').ToArray());
        }
        catch (IOException)
        {
            return null;
        }
    }
}
