using System.Diagnostics;

namespace Sharplight.Distributed.Transport;

/// <summary>
/// Frames over a connected queue pair (<see cref="RdmaSegmentTransport"/>). A frame is one or more messages: the first carries the 12-byte
/// header and the start of the payload, the others the rest; messages of two frames never mix. Sends copy into registered send slots and
/// return once posted; receives copy out of the receive slots and post them again. The bootstrap stream stays open and silent: its end
/// (the peer closed or exited) fails the receiver at once.
/// </summary>
internal sealed class RdmaSegmentConnection : ISegmentConnection
{
    private const int PollBatch = 16;

    private readonly IRdmaQueuePair _queuePair;
    private readonly Stream _bootstrap;
    private readonly int _messageBytes;
    private readonly int _maxFrameBytes;
    private readonly long _spinTicks;
    private readonly TimeSpan _closeTimeout;
    private readonly Lock _sendLock = new();
    private readonly Lock _receiveLock = new();
    private readonly Lock _stateLock = new();
    private readonly Stack<int> _freeSendSlots;
    private readonly RdmaCompletion[] _sendCompletions = new RdmaCompletion[PollBatch];
    private readonly RdmaCompletion[] _received = new RdmaCompletion[PollBatch];
    private int _receivedStart;
    private int _receivedCount;
    private volatile string? _broken;
    private volatile bool _peerClosed;
    private bool _queuePairDisposed;
    private int _disposed;

    /// <param name="queuePair">The connected queue pair with every receive slot posted; the connection owns it.</param>
    /// <param name="bootstrap">The bootstrap stream (liveness); the connection owns it.</param>
    /// <param name="remoteName">The other end, for messages.</param>
    /// <param name="messageBytes">Largest message: the smaller of this end's slots and the peer's receive slots.</param>
    /// <param name="options">Frame limit, spin time and close timeout.</param>
    public RdmaSegmentConnection(IRdmaQueuePair queuePair, Stream bootstrap, string remoteName, int messageBytes, RdmaSegmentTransportOptions options)
    {
        _queuePair = queuePair;
        _bootstrap = bootstrap;
        _messageBytes = messageBytes;
        _maxFrameBytes = options.Bootstrap.MaxFrameBytes;
        _spinTicks = (long)(options.SpinBeforeBlocking.TotalSeconds * Stopwatch.Frequency);
        _closeTimeout = options.CloseTimeout;
        RemoteName = remoteName;
        Pool = options.Bootstrap.BufferPool ?? BufferPool.Shared;
        _freeSendSlots = new Stack<int>(Enumerable.Range(0, queuePair.Shape.SendSlots).Reverse());
        _ = WatchAsync();
    }

    public string RemoteName { get; }

    public BufferPool Pool { get; }

    /// <summary>Messages the frames took so far (sent), for tests.</summary>
    internal long MessagesSent { get; private set; }

    public void Send(FrameKind kind, uint requestId, ReadOnlySpan<byte> payload)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        lock (_sendLock)
        {
            ThrowIfBroken();
            if (_peerClosed)
            {
                throw new IOException($"{RemoteName} closed the connection.");
            }

            int offset = 0;
            bool first = true;
            while (first || offset < payload.Length)
            {
                int slot = TakeSendSlot();
                var buffer = _queuePair.SendSlot(slot)[.._messageBytes];
                int length;
                if (first)
                {
                    FrameHeader.Write(buffer, kind, requestId, payload.Length);
                    int part = Math.Min(payload.Length, _messageBytes - FrameHeader.Size);
                    payload[..part].CopyTo(buffer[FrameHeader.Size..]);
                    offset = part;
                    length = FrameHeader.Size + part;
                    first = false;
                }
                else
                {
                    int part = Math.Min(payload.Length - offset, _messageBytes);
                    payload.Slice(offset, part).CopyTo(buffer);
                    offset += part;
                    length = part;
                }

                try
                {
                    _queuePair.PostSend(slot, length);
                }
                catch (IOException e)
                {
                    Fail($"posting a send failed: {e.Message}");
                    throw new IOException($"Sending to {RemoteName} failed: {e.Message}", e);
                }

                MessagesSent++;
            }
        }
    }

    public Frame Receive()
    {
        lock (_receiveLock)
        {
            var first = NextMessage();
            if (first.Length < FrameHeader.Size)
            {
                throw Malformed($"a {first.Length}-byte message where a frame header was expected");
            }

            FrameKind kind;
            uint requestId;
            int length;
            try
            {
                (kind, requestId, length) = FrameHeader.Read(_queuePair.ReceiveSlot(first.Slot), _maxFrameBytes);
            }
            catch (InvalidDataException e)
            {
                throw Malformed(e.Message);
            }

            int part = first.Length - FrameHeader.Size;
            if (part > length)
            {
                throw Malformed($"the first message carries {part} payload bytes of a {length}-byte frame");
            }

            // Rented, not zeroed: every byte is copied into it out of the (borrowed) receive slots. The frame owns it (#1516).
            var payload = Pool.Rent<byte>(length);
            try
            {
                var destination = payload.Span;
                _queuePair.ReceiveSlot(first.Slot).Slice(FrameHeader.Size, part).CopyTo(destination);
                Repost(first.Slot);
                int filled = part;
                while (filled < length)
                {
                    var next = NextMessage();
                    if (next.Length == 0 || next.Length > length - filled)
                    {
                        throw Malformed($"a {next.Length}-byte continuation with {length - filled} bytes of the frame left");
                    }

                    _queuePair.ReceiveSlot(next.Slot)[..next.Length].CopyTo(destination[filled..]);
                    Repost(next.Slot);
                    filled += next.Length;
                }
            }
            catch
            {
                payload.Dispose();
                throw;
            }

            return length == 0 ? new Frame(kind, requestId, ReadOnlyMemory<byte>.Empty) : new Frame(kind, requestId, payload.Memory, payload);
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        // Let the last messages reach the peer before the bootstrap connection tells it this end is gone.
        if (_sendLock.TryEnter(_closeTimeout))
        {
            try
            {
                DrainSends(Stopwatch.GetTimestamp() + (long)(_closeTimeout.TotalSeconds * Stopwatch.Frequency));
            }
            finally
            {
                _sendLock.Exit();
            }
        }

        Interrupt();
        _bootstrap.Dispose();
        lock (_receiveLock)
        {
            lock (_sendLock)
            {
                lock (_stateLock)
                {
                    _queuePairDisposed = true;
                }

                _queuePair.Dispose();
            }
        }
    }

    private RdmaCompletion NextMessage()
    {
        if (_receivedCount == 0)
        {
            FillReceived();
        }

        var completion = _received[_receivedStart++];
        _receivedCount--;
        if (!completion.Success)
        {
            Fail($"a receive failed (work completion status {completion.Status})");
            throw new IOException($"The connection to {RemoteName} broke: {_broken}.");
        }

        return completion;
    }

    private void FillReceived()
    {
        _receivedStart = 0;
        long spinUntil = Stopwatch.GetTimestamp() + _spinTicks;
        while (true)
        {
            ThrowIfUnusable();
            int count = _queuePair.PollReceive(_received);
            if (count == 0 && Stopwatch.GetTimestamp() >= spinUntil)
            {
                count = _queuePair.WaitReceive(_received, 100);
            }

            if (count > 0)
            {
                _receivedCount = count;
                return;
            }

            if (_peerClosed)
            {
                // Messages delivered before the peer closed are taken first.
                count = _queuePair.PollReceive(_received);
                if (count > 0)
                {
                    _receivedCount = count;
                    return;
                }

                throw new IOException($"{RemoteName} closed the connection.");
            }
        }
    }

    private int TakeSendSlot()
    {
        var spin = default(SpinWait);
        while (_freeSendSlots.Count == 0)
        {
            ReapSends();
            if (_freeSendSlots.Count > 0)
            {
                break;
            }

            ThrowIfUnusable();
            if (_peerClosed)
            {
                throw new IOException($"{RemoteName} closed the connection.");
            }

            spin.SpinOnce();
        }

        return _freeSendSlots.Pop();
    }

    private void ReapSends()
    {
        int count = _queuePair.PollSend(_sendCompletions);
        for (int i = 0; i < count; i++)
        {
            var completion = _sendCompletions[i];
            if (!completion.Success)
            {
                Fail($"a send failed (work completion status {completion.Status})");
                throw new IOException($"Sending to {RemoteName} failed: {_broken}.");
            }

            _freeSendSlots.Push(completion.Slot);
        }
    }

    private void DrainSends(long deadline)
    {
        try
        {
            while (_broken is null && _freeSendSlots.Count < _queuePair.Shape.SendSlots && Stopwatch.GetTimestamp() < deadline && !_peerClosed)
            {
                ReapSends();
                Thread.Yield();
            }
        }
        catch (IOException)
        {
            // The connection broke while closing: nothing left to deliver.
        }
    }

    private void Repost(int slot)
    {
        try
        {
            _queuePair.PostReceive(slot);
        }
        catch (IOException e)
        {
            Fail($"posting a receive failed: {e.Message}");
            throw new IOException($"The connection to {RemoteName} broke: {e.Message}", e);
        }
    }

    private IOException Malformed(string what)
    {
        Fail($"malformed frame: {what}");
        return new IOException($"The connection to {RemoteName} broke: malformed segment frame ({what}).");
    }

    private void Fail(string reason)
    {
        _broken ??= reason;
        Interrupt();
    }

    private void ThrowIfBroken()
    {
        if (_broken is { } reason)
        {
            throw new IOException($"The connection to {RemoteName} broke: {reason}.");
        }
    }

    private void ThrowIfUnusable()
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            throw new IOException($"The connection to {RemoteName} was closed.", new ObjectDisposedException(nameof(RdmaSegmentConnection)));
        }

        ThrowIfBroken();
    }

    private void Interrupt()
    {
        lock (_stateLock)
        {
            if (!_queuePairDisposed)
            {
                _queuePair.Interrupt();
            }
        }
    }

    /// <summary>Waits for the bootstrap stream to end (the peer closed or exited) and wakes the receiver.</summary>
    private async Task WatchAsync()
    {
        var buffer = new byte[1];
        try
        {
            int read = await _bootstrap.ReadAsync(buffer).ConfigureAwait(false);
            if (read != 0)
            {
                _broken ??= "unexpected data on the RDMA bootstrap connection";
            }
        }
        catch (Exception e) when (e is IOException or ObjectDisposedException or OperationCanceledException or System.Net.Sockets.SocketException)
        {
            // A reset or this end's own close: the peer is gone either way.
        }

        _peerClosed = true;
        Interrupt();
    }
}
