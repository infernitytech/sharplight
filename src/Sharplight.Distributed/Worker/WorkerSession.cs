using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text;
using Sharplight.Distributed.Protocol;
using Sharplight.Distributed.Transport;
using Sharplight.Package;
using Sharplight.Runtime;

namespace Sharplight.Distributed.Worker;

/// <summary>
/// One coordinator's connection to a worker: the segments it compiled here and their executions. A reader thread answers heartbeats, memory
/// and support questions and aborts at once. Requests that name a compiled segment (executions, state operations, forwards, its release)
/// run in order on that segment's lane, a thread of its own, so the requests of different segments (two decoders' micro-batches) run
/// concurrently; compilations run in order on a lane of their own. When the connection closes or the coordinator goes silent, everything
/// compiled over it is released.
/// </summary>
internal sealed class WorkerSession : IDisposable
{
    private readonly SegmentWorker _worker;
    private readonly ISegmentConnection _connection;
    private readonly Dictionary<uint, HostedSegment> _segments = [];
    private readonly Dictionary<uint, Lane> _lanes = [];
    private readonly List<Thread> _laneThreads = [];
    private bool _lanesClosed;
    private readonly CancellationTokenSource _closed = new();
    private readonly Timer _watchdog;
    private CancellationTokenSource _abort = new();
    private long _enqueued;
    private long _abortedThrough;
    private long _lastReceived = Stopwatch.GetTimestamp();
    private uint _nextHandle;
    private int _disposed;

    /// <summary>The lane of compilations (handles start at 1), and of every request without <see cref="SegmentWorker.ConcurrentSegments"/>.</summary>
    private const uint CompileLane = 0;

    public WorkerSession(SegmentWorker worker, ISegmentConnection connection)
    {
        _worker = worker;
        _connection = connection;
        var period = TimeSpan.FromSeconds(Math.Max(0.25, worker.Options.HeartbeatTimeout.TotalSeconds / 4));
        _watchdog = new Timer(_ => Watch(), null, period, period);
    }

    /// <summary>Serves the connection until it closes (reads on the calling thread, executes on one thread per lane).</summary>
    public void Run()
    {
        try
        {
            while (true)
            {
                var frame = _connection.Receive();
                Volatile.Write(ref _lastReceived, Stopwatch.GetTimestamp());
                if (frame.Kind is FrameKind.Ping or FrameKind.Abort or FrameKind.MemoryRequest or FrameKind.SupportsRequest or FrameKind.FeatureToggles)
                {
                    // Answered here; the frame's buffer goes back to the pool at once (#1516).
                    using (frame)
                    {
                        switch (frame.Kind)
                        {
                            case FrameKind.Ping:
                                Send(FrameKind.Pong, frame.RequestId, []);
                                break;
                            case FrameKind.Abort:
                                Abort();
                                break;
                            case FrameKind.MemoryRequest:
                                Answer(frame, _ => Memory());
                                break;
                            case FrameKind.SupportsRequest:
                                Answer(frame, Supports);
                                break;
                            default:
                                Answer(frame, ApplyFeatureToggles);
                                break;
                        }
                    }
                }
                else
                {
                    // The lane owns the frame from here and disposes it once the request ran.
                    Enqueue(frame);
                }
            }
        }
        catch (Exception e) when (e is IOException or InvalidOperationException or ObjectDisposedException)
        {
            if (Volatile.Read(ref _disposed) == 0)
            {
                _worker.Log($"coordinator {_connection.RemoteName} disconnected: {e.Message}");
            }
        }
        finally
        {
            Dispose();
            JoinLanes();
            ReleaseAll();
        }
    }

    /// <summary>Fails the execution in progress and every request queued before the abort (the coordinator's pipeline failed).</summary>
    private void Abort()
    {
        Volatile.Write(ref _abortedThrough, Interlocked.Read(ref _enqueued));
        Interlocked.Exchange(ref _abort, new CancellationTokenSource()).Cancel();
    }

    private void Watch()
    {
        var silent = Stopwatch.GetElapsedTime(Volatile.Read(ref _lastReceived));
        if (silent > _worker.Options.HeartbeatTimeout)
        {
            _worker.Log($"coordinator {_connection.RemoteName} silent for {silent.TotalSeconds:F1} s; releasing its segments");
            Dispose();
        }
    }

    /// <summary>
    /// Queues a request on its lane: the segment it names, or the compilation lane. The request numbers stay global (in arrival order), so an
    /// abort fails every request received before it on every lane.
    /// </summary>
    private void Enqueue(Frame frame)
    {
        uint key = !_worker.ConcurrentSegments || frame.Kind == FrameKind.Compile || frame.Payload.Length < sizeof(uint)
            ? CompileLane
            : new PayloadReader(frame.Payload).UInt32();
        var request = new Request(frame, Interlocked.Increment(ref _enqueued), Stopwatch.GetTimestamp());
        lock (_lanes)
        {
            if (_lanesClosed)
            {
                frame.Dispose();
                return;
            }

            if (!_lanes.TryGetValue(key, out var lane))
            {
                lane = new Lane(_connection.Pool);
                _lanes[key] = lane;
                var thread = new Thread(() => Serve(lane)) { IsBackground = true, Name = $"sharplight-worker {_connection.RemoteName} #{key}" };
                _laneThreads.Add(thread);
                thread.Start();
            }

            lane.Requests.Add(request);
            if (frame.Kind == FrameKind.Release && key != CompileLane)
            {
                // The handle's last request: a later request naming it (a coordinator bug) gets a lane of its own and fails there.
                lane.Requests.CompleteAdding();
                _lanes.Remove(key);
            }
        }
    }

    /// <summary>Runs one lane's requests in order until the lane ends (its segment released or the connection closed).</summary>
    private void Serve(Lane lane)
    {
        foreach (var request in lane.Requests.GetConsumingEnumerable())
        {
            using var frame = request.Frame;
            lane.Received = request.Received;
            if (frame.Kind == FrameKind.Release)
            {
                Release(new PayloadReader(frame.Payload).UInt32());
                continue;
            }

            if (request.Index <= Volatile.Read(ref _abortedThrough))
            {
                Fail(frame.RequestId, new OperationCanceledException("The coordinator aborted the execution."));
                continue;
            }

            Answer(frame, frame.Kind switch
            {
                FrameKind.Compile => Compile,
                FrameKind.Execute => r => Run(lane, r),
                FrameKind.Prepare => Prepare,
                FrameKind.ResetState => ResetState,
                FrameKind.CopyStateRows => CopyStateRows,
                FrameKind.AddForward => AddForward,
                FrameKind.AddForwardedInput => AddForwardedInput,
                _ => static _ => throw new InvalidDataException("Unknown request."),
            });
        }

        lane.Dispose();
        lock (_lanes)
        {
            _laneThreads.Remove(Thread.CurrentThread);
        }
    }

    /// <summary>Ends every lane (after their queued requests) and waits for their threads.</summary>
    private void JoinLanes()
    {
        List<Thread> threads;
        lock (_lanes)
        {
            _lanesClosed = true;
            foreach (var lane in _lanes.Values)
            {
                lane.Requests.CompleteAdding();
            }

            _lanes.Clear();
            threads = [.. _laneThreads];
        }

        foreach (var thread in threads)
        {
            thread.Join();
        }
    }

    /// <summary>
    /// Runs a request handler and sends its reply, or the error. A reply writer the handler made for this reply is disposed after the send;
    /// a lane's reused writer (<see cref="PayloadWriter.Reused"/>) is kept.
    /// </summary>
    private void Answer(Frame frame, Func<PayloadReader, (FrameKind Kind, PayloadWriter? Payload)> handler)
    {
        try
        {
            var (kind, payload) = handler(new PayloadReader(frame.Payload));
            try
            {
                Send(kind, frame.RequestId, payload is null ? [] : payload.WrittenSpan);
            }
            finally
            {
                if (payload is { Reused: false })
                {
                    payload.Dispose();
                }
            }
        }
        catch (Exception e)
        {
            Fail(frame.RequestId, e);
        }
    }

    private void Fail(uint requestId, Exception e)
    {
        byte kind = e is OutOfMemoryException or InsufficientMemoryException ? SegmentProtocol.OutOfMemoryError
            : e is ModelMismatchException ? SegmentProtocol.ModelMismatchError
            : SegmentProtocol.GeneralError;
        string message = e is OperationCanceledException ? "aborted by the coordinator" : $"{e.GetType().Name}: {e.Message}";
        if (e is not OperationCanceledException)
        {
            _worker.Log($"request from {_connection.RemoteName} failed: {message}");
        }

        using var w = new PayloadWriter(pool: _connection.Pool).Byte(kind).String(message);
        Send(FrameKind.Error, requestId, w.WrittenSpan);
    }

    private (FrameKind, PayloadWriter?) Memory()
    {
        var devices = _worker.Describe();
        var w = new PayloadWriter(pool: _connection.Pool).Int32(devices.Count);
        foreach (var d in devices)
        {
            w.Int64(d.TotalMemory).Int64(d.AvailableMemory);
        }

        return (FrameKind.MemoryReply, w);
    }

    private (FrameKind, PayloadWriter?) Supports(PayloadReader r)
    {
        var graph = ReadGraph(r.Rest(), out _);
        var node = graph.Nodes[^1];
        var options = _worker.Options;
        var unsupported = options.Devices.Select(d => d.Device.Supports(node)).FirstOrDefault(s => !s.IsSupported);
        bool fallback = options.Fallback is { } f && f.Device.Supports(node).IsSupported;
        var w = new PayloadWriter(pool: _connection.Pool).Bool(unsupported.Reason is null || fallback);
        w.String(unsupported.Reason ?? "");
        return (FrameKind.SupportsReply, w);
    }

    private (FrameKind, PayloadWriter?) ApplyFeatureToggles(PayloadReader r)
    {
        var toggles = FeatureTogglesCodec.Read(r);
        string list = string.Join(", ", toggles.Select(t => $"{t.Key}={t.Value}"));
        if (!_worker.Options.AcceptFeatureToggles)
        {
            _worker.Log($"ignoring the feature toggles of {_connection.RemoteName}: {list}");
            return (FrameKind.Ack, null);
        }

        try
        {
            FeatureToggles.Apply(toggles);
        }
        catch (InvalidOperationException e)
        {
            throw new InvalidOperationException($"{e.Message} Start the worker with the coordinator's feature toggles ({list}).", e);
        }

        _worker.Log($"feature toggles of {_connection.RemoteName}: {list}");
        return (FrameKind.Ack, null);
    }

    private (FrameKind, PayloadWriter?) Compile(PayloadReader r)
    {
        var stopwatch = Stopwatch.StartNew();
        var options = CompileOptionsCodec.Read(r, _worker.SharedWeights, _worker.DiskExperts, _closed.Token);
        var verification = (WeightVerification)r.Byte();
        string fingerprint = r.String();
        var graph = ReadGraph(r.Bytes(), out var outputNames);
        var precision = (BoundaryPrecision)r.Byte();
        if (!Enum.IsDefined(precision))
        {
            throw new InvalidDataException($"Unknown boundary precision {(int)precision}.");
        }

        var narrowInputs = r.Indices(graph.Inputs.Count);
        var narrowOutputs = r.Indices(outputNames.Count);
        string local = SegmentFingerprint.Compute(graph.Weights.Select(v => v.Weight!), verification);
        if (local != fingerprint)
        {
            throw new ModelMismatchException($"The weights of segment {graph.Name} differ from the coordinator's ({verification} check): this worker's model copy is another model, quantization or revision.");
        }

        var worker = _worker.Options;
        var placement = new PlacementOptions
        {
            Devices = [.. worker.Devices],
            Fallback = worker.Fallback,
            DeviceReserveBytes = worker.DeviceReserveBytes ?? new PlacementOptions { Devices = [], Compile = options }.DeviceReserveBytes,
            SplitExperts = worker.Experts.SplitFromLayers,
            ReproducibleSplitDecode = worker.Experts.ReproducibleDecode,
            Compile = options,
        };
        var model = CompiledModel.Compile(graph, placement);
        uint handle = Interlocked.Increment(ref _nextHandle);
        lock (_segments)
        {
            _segments[handle] = new HostedSegment(model, graph, outputNames)
            {
                Precision = precision,
                NarrowInputs = narrowInputs,
                NarrowOutputs = narrowOutputs,
            };
        }

        _worker.Log($"compiled {graph.Name} ({graph.Nodes.Count} nodes, {model.ResidentMemoryBytes / (1024.0 * 1024 * 1024):F2} GiB) for {_connection.RemoteName} "
            + $"in {stopwatch.ElapsedMilliseconds} ms\n{model.Plan.Describe()}");
        return (FrameKind.CompileReply, new PayloadWriter(pool: _connection.Pool).UInt32(handle).Int64(model.ResidentMemoryBytes).Bool(model.CanCopyStateRows));
    }

    private (FrameKind, PayloadWriter?) Run(Lane lane, PayloadReader r)
    {
        var segment = Segment(r.UInt32());
        var timeout = TimeSpan.FromMilliseconds(r.Int64());
        var abort = Volatile.Read(ref _abort).Token;
        var p = segment.Parameters;
        p.Symbols.Clear();
        p.Scalars.Clear();
        p.SkipOutputs.Clear();
        r.Map(p.Symbols);
        r.Map(p.Scalars);
        int returnedCount = r.Count();
        var returned = new int[returnedCount];
        for (int i = 0; i < returnedCount; i++)
        {
            returned[i] = r.Int32();
        }

        long sequence = segment.Executions++;
        int inputs = r.Count();
        for (int i = 0; i < inputs; i++)
        {
            int index = r.Int32();
            SetInput(lane, segment, index, r.Bytes().Span);
        }

        try
        {
            foreach (var (input, tag) in segment.ForwardedInputs)
            {
                using var value = _worker.Mailbox.Take(tag, sequence, timeout, abort);
                SetInput(lane, segment, input, value.Data.Span);
            }

            var started = Stopwatch.GetTimestamp();
            double waitMs = Stopwatch.GetElapsedTime(lane.Received, started).TotalMilliseconds;
            var needed = returned.Concat(segment.Forwards.Select(f => f.Output)).ToHashSet();
            for (int i = 0; i < segment.OutputNames.Count; i++)
            {
                if (!needed.Contains(i))
                {
                    p.SkipOutputs.Add(segment.OutputNames[i]);
                }
            }

            segment.Model.Run(p);
            Forward(lane, segment, sequence);

            // The reply is built in place: the outputs are read straight into it.
            var w = lane.Reply;
            w.Clear();
            int workerMsAt = w.Length;
            w.Double(0).Double(waitMs).Map(ProducedSymbols(segment, p)).Int32(returned.Length);
            foreach (int output in returned)
            {
                w.Int32(output);
                ReadOutput(lane, segment, output, w.Block(WireBytes(segment, output)));
            }

            w.SetDouble(workerMsAt, Stopwatch.GetElapsedTime(started).TotalMilliseconds);
            return (FrameKind.ExecuteReply, w);
        }
        catch (Exception e)
        {
            // The neighbours that wait for this segment's outputs fail at once instead of at their timeout.
            foreach (var (_, endpoint, tag) in segment.Forwards)
            {
                try
                {
                    if (endpoint.Length == 0)
                    {
                        _worker.Mailbox.Post(tag, sequence, default, null, e.Message, source: null);
                    }
                    else
                    {
                        _worker.Links.Send(endpoint, tag, sequence, [], e.Message);
                    }
                }
                catch (IOException)
                {
                    // The neighbour is gone too; its coordinator learns it from its own connection.
                }
            }

            throw;
        }
    }

    private (FrameKind, PayloadWriter?) Prepare(PayloadReader r)
    {
        var segment = Segment(r.UInt32());
        var p = new RunParameters();
        r.Map(p.Symbols);
        int skipped = r.Count();
        for (int i = 0; i < skipped; i++)
        {
            p.SkipOutputs.Add(segment.OutputNames[r.Int32()]);
        }

        segment.Model.Prepare(p);
        return (FrameKind.Ack, null);
    }

    private (FrameKind, PayloadWriter?) ResetState(PayloadReader r)
    {
        Segment(r.UInt32()).Model.ResetState();
        return (FrameKind.Ack, null);
    }

    private (FrameKind, PayloadWriter?) CopyStateRows(PayloadReader r)
    {
        var segment = Segment(r.UInt32());
        var states = r.Strings();
        int from = r.Int32();
        int to = r.Int32();
        int count = r.Int32();
        if (!segment.Model.CopyStateRows(states, from, to, count))
        {
            throw new NotSupportedException("The segment cannot copy state rows.");
        }

        return (FrameKind.Ack, null);
    }

    private (FrameKind, PayloadWriter?) AddForward(PayloadReader r)
    {
        var segment = Segment(r.UInt32());
        int output = r.Int32();
        string endpoint = r.String();
        long tag = r.Int64();
        segment.Forwards.Add((output, endpoint, tag));
        return (FrameKind.Ack, null);
    }

    private (FrameKind, PayloadWriter?) AddForwardedInput(PayloadReader r)
    {
        var segment = Segment(r.UInt32());
        int input = r.Int32();
        long tag = _worker.Mailbox.Register();
        segment.ForwardedInputs.Add((input, tag));
        return (FrameKind.ForwardedInputReply, new PayloadWriter(pool: _connection.Pool).Int64(tag));
    }

    private HostedSegment Segment(uint handle)
    {
        lock (_segments)
        {
            return _segments.TryGetValue(handle, out var segment) ? segment : throw new InvalidOperationException($"No compiled segment {handle} on this connection.");
        }
    }

    private void Release(uint handle)
    {
        HostedSegment? segment;
        lock (_segments)
        {
            _segments.Remove(handle, out segment);
        }

        if (segment is not null)
        {
            Unregister(segment);
            segment.Dispose();
        }
    }

    private void ReleaseAll()
    {
        List<HostedSegment> segments;
        lock (_segments)
        {
            segments = [.. _segments.Values];
            _segments.Clear();
        }

        foreach (var segment in segments)
        {
            Unregister(segment);
            segment.Dispose();
        }

        if (segments.Count > 0)
        {
            _worker.Log($"released {segments.Count} segment(s) of {_connection.RemoteName}");
        }
    }

    private void Unregister(HostedSegment segment)
    {
        foreach (var (_, tag) in segment.ForwardedInputs)
        {
            _worker.Mailbox.Unregister(tag);
        }
    }

    /// <summary>
    /// Sends this execution's forwarded outputs to the neighbours: each output is read once into a pooled buffer (#1516). Links copy it into
    /// their frames; a consumer on this worker takes the buffer over through the mailbox (the last one of an output without a copy).
    /// </summary>
    private void Forward(Lane lane, HostedSegment segment, long sequence)
    {
        var forwards = segment.Forwards;
        var pool = _connection.Pool;
        PooledBuffer<byte>? forwarded = null;
        int forwardedOutput = -1;
        try
        {
            for (int f = 0; f < forwards.Count; f++)
            {
                var (output, endpoint, tag) = forwards[f];
                if (forwarded is null || output != forwardedOutput)
                {
                    forwarded?.Dispose();
                    forwarded = pool.Rent<byte>(WireBytes(segment, output));
                    ReadOutput(lane, segment, output, forwarded.Span);
                    forwardedOutput = output;
                }

                if (endpoint.Length == 0)
                {
                    bool lastUse = f + 1 == forwards.Count || forwards[f + 1].Output != output;
                    var value = lastUse ? forwarded : pool.RentCopy<byte>(forwarded.Span);
                    if (lastUse)
                    {
                        forwarded = null;
                    }

                    _worker.Mailbox.Post(tag, sequence, value.Memory, value, null, source: null);
                }
                else
                {
                    _worker.Links.Send(endpoint, tag, sequence, forwarded.Span, null);
                }
            }
        }
        finally
        {
            forwarded?.Dispose();
        }
    }

    private Sharplight.Graph.ComputeGraph ReadGraph(ReadOnlyMemory<byte> blob, out IReadOnlyList<string> outputNames)
    {
        // The blob is a view of the request's payload, read before the request's frame is released: no copy.
        using var stream = System.Runtime.InteropServices.MemoryMarshal.TryGetArray(blob, out var segment)
            ? new MemoryStream(segment.Array!, segment.Offset, segment.Count, writable: false)
            : new MemoryStream(blob.ToArray(), writable: false);
        using var reader = new BinaryReader(stream, Encoding.UTF8);
        try
        {
            return SegmentCodec.Read(reader, _worker.Weight, out outputNames);
        }
        catch (InvalidDataException e)
        {
            throw new ModelMismatchException(e.Message, e);
        }
    }

    /// <summary>Bytes of output <paramref name="output"/> on the wire in the current execution.</summary>
    private static int WireBytes(HostedSegment segment, int output) => BoundaryCodec.EncodedLength(segment.OutputBytes(output), segment.OutputPrecision(output));

    /// <summary>Reads output <paramref name="output"/> into <paramref name="destination"/> as it goes on the wire (<see cref="WireBytes"/>).</summary>
    private static void ReadOutput(Lane lane, HostedSegment segment, int output, Span<byte> destination)
    {
        var precision = segment.OutputPrecision(output);
        if (precision == BoundaryPrecision.Float32)
        {
            segment.Model.GetOutput(segment.OutputNames[output], destination);
            return;
        }

        var values = lane.Scratch(segment.OutputBytes(output));
        segment.Model.GetOutput(segment.OutputNames[output], values);
        BoundaryCodec.Encode(values, destination, precision);
    }

    /// <summary>Sets input <paramref name="index"/> from its bytes on the wire.</summary>
    private static void SetInput(Lane lane, HostedSegment segment, int index, ReadOnlySpan<byte> data)
    {
        var precision = segment.InputPrecision(index);
        if (precision == BoundaryPrecision.Float32)
        {
            segment.Model.SetInput(segment.Graph.Inputs[index], data);
            return;
        }

        var values = lane.Scratch(BoundaryCodec.DecodedLength(data.Length, precision));
        BoundaryCodec.Decode(data, values, precision);
        segment.Model.SetInput(segment.Graph.Inputs[index], values);
    }

    /// <summary>The data-dependent symbols the execution produced.</summary>
    private static Dictionary<string, long> ProducedSymbols(HostedSegment segment, RunParameters p)
    {
        var produced = new Dictionary<string, long>(StringComparer.Ordinal);
        foreach (var (symbol, _) in segment.Graph.DynamicSymbols)
        {
            if (p.Symbols.TryGetValue(symbol, out long value))
            {
                produced[symbol] = value;
            }
        }

        return produced;
    }

    private void Send(FrameKind kind, uint requestId, ReadOnlySpan<byte> payload)
    {
        try
        {
            _connection.Send(kind, requestId, payload);
        }
        catch (Exception e) when (e is IOException or ObjectDisposedException)
        {
            Dispose();
        }
    }

    /// <summary>Closes the connection (the reader then releases the segments).</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        _watchdog.Dispose();
        _closed.Cancel();
        _abort.Cancel();
        _connection.Dispose();
        _worker.Remove(this);
    }

    /// <summary>A request queued on a lane: the frame, its number in arrival order (for aborts) and when it arrived.</summary>
    private readonly record struct Request(Frame Frame, long Index, long Received);

    /// <summary>The ordered requests of one compiled segment (or of the compilations) and the pooled buffers its thread reuses.</summary>
    private sealed class Lane(BufferPool pool) : IDisposable
    {
        private PooledBuffer<byte>? _scratch;

        public BlockingCollection<Request> Requests { get; } = new();

        /// <summary>The execution reply, built in place and reused (kept by <see cref="Answer"/>).</summary>
        public PayloadWriter Reply { get; } = new(64 << 10, pool) { Reused = true };

        /// <summary>When the request the lane handles arrived (the time it queued behind earlier work counts as waiting).</summary>
        public long Received { get; set; }

        /// <summary>The lane's buffer for widened values (valid until the next call).</summary>
        public Span<byte> Scratch(int length)
        {
            if (_scratch is null || _scratch.Length < length)
            {
                int capacity = Math.Max(length, (_scratch?.Length ?? 0) * 2);
                _scratch?.Dispose();
                _scratch = null;
                _scratch = pool.Rent<byte>(capacity);
            }

            return _scratch.Span[..length];
        }

        /// <summary>Returns the lane's buffers to the pool (its thread ended).</summary>
        public void Dispose()
        {
            Reply.Dispose();
            _scratch?.Dispose();
            _scratch = null;
        }
    }
}
