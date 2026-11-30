using Sharplight.Distributed.Transport;

namespace Sharplight.Distributed.Tests;

/// <summary>
/// An in-process queue pair of <see cref="FakeRdmaProvider"/> with the semantics the transport relies on: messages land in the peer's posted
/// receive slots in order, wait (receiver not ready) while none is posted, and complete the sender's slot once delivered; sends to a destroyed
/// peer fail with "retries exceeded".
/// </summary>
internal sealed class FakeRdmaQueuePair : IRdmaQueuePair
{
    private const int RetryExceeded = 12;
    private const int LocalLengthError = 1;

    private static readonly object Gate = new();
    private static readonly Dictionary<uint, FakeRdmaQueuePair> Registry = [];
    private static uint s_next = 1;

    private readonly byte[] _send;
    private readonly byte[] _receive;
    private readonly Queue<int> _posted = new();
    private readonly Queue<(byte[] Data, FakeRdmaQueuePair From, int Slot)> _incoming = new();
    private readonly Queue<RdmaCompletion> _sendDone = new();
    private readonly Queue<RdmaCompletion> _received = new();
    private FakeRdmaQueuePair? _peer;
    private bool _interrupted;
    private bool _disposed;

    public FakeRdmaQueuePair(RdmaQueueShape shape)
    {
        Shape = shape;
        _send = new byte[shape.SlotBytes * shape.SendSlots];
        _receive = new byte[shape.SlotBytes * shape.ReceiveSlots];
        lock (Gate)
        {
            uint number = s_next++;
            Registry[number] = this;
            Address = new RdmaQueuePairAddress(number, 0, 1, 5, false, new byte[16]);
        }
    }

    public RdmaQueuePairAddress Address { get; }

    public RdmaQueueShape Shape { get; }

    /// <summary>Messages delivered into this queue pair.</summary>
    public int MessagesReceived { get; private set; }

    public void Connect(RdmaQueuePairAddress remote)
    {
        lock (Gate)
        {
            _peer = Registry.TryGetValue(remote.QueuePairNumber, out var peer) ? peer : throw new IOException("no such fake queue pair");
        }
    }

    public Span<byte> SendSlot(int slot) => _send.AsSpan(slot * Shape.SlotBytes, Shape.SlotBytes);

    public ReadOnlySpan<byte> ReceiveSlot(int slot) => _receive.AsSpan(slot * Shape.SlotBytes, Shape.SlotBytes);

    public void PostSend(int slot, int length)
    {
        var data = SendSlot(slot)[..length].ToArray();
        lock (Gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_peer is null || _peer._disposed)
            {
                _sendDone.Enqueue(new RdmaCompletion(slot, 0, RetryExceeded));
                return;
            }

            _peer._incoming.Enqueue((data, this, slot));
            _peer.Pump();
        }
    }

    public void PostReceive(int slot)
    {
        lock (Gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _posted.Enqueue(slot);
            Pump();
        }
    }

    public int PollSend(Span<RdmaCompletion> completions)
    {
        lock (Gate)
        {
            return Take(_sendDone, completions);
        }
    }

    public int PollReceive(Span<RdmaCompletion> completions)
    {
        lock (Gate)
        {
            return Take(_received, completions);
        }
    }

    public int WaitReceive(Span<RdmaCompletion> completions, int timeoutMilliseconds)
    {
        var deadline = DateTime.UtcNow.AddMilliseconds(timeoutMilliseconds);
        lock (Gate)
        {
            while (_received.Count == 0 && !_interrupted)
            {
                var left = deadline - DateTime.UtcNow;
                if (left <= TimeSpan.Zero)
                {
                    break;
                }

                Monitor.Wait(Gate, left);
            }

            return Take(_received, completions);
        }
    }

    public void Interrupt()
    {
        lock (Gate)
        {
            _interrupted = true;
            Monitor.PulseAll(Gate);
        }
    }

    public void Dispose()
    {
        lock (Gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            Registry.Remove(Address.QueuePairNumber);
            while (_incoming.TryDequeue(out var message))
            {
                message.From._sendDone.Enqueue(new RdmaCompletion(message.Slot, 0, RetryExceeded));
            }

            Monitor.PulseAll(Gate);
        }
    }

    private void Pump()
    {
        while (_incoming.Count > 0 && _posted.Count > 0)
        {
            var (data, from, sendSlot) = _incoming.Dequeue();
            int slot = _posted.Dequeue();
            if (data.Length > Shape.SlotBytes)
            {
                _received.Enqueue(new RdmaCompletion(slot, 0, LocalLengthError));
                from._sendDone.Enqueue(new RdmaCompletion(sendSlot, 0, RetryExceeded));
                continue;
            }

            data.CopyTo(_receive.AsSpan(slot * Shape.SlotBytes));
            MessagesReceived++;
            _received.Enqueue(new RdmaCompletion(slot, data.Length, 0));
            from._sendDone.Enqueue(new RdmaCompletion(sendSlot, 0, 0));
        }

        Monitor.PulseAll(Gate);
    }

    private static int Take(Queue<RdmaCompletion> queue, Span<RdmaCompletion> completions)
    {
        int count = 0;
        while (count < completions.Length && queue.TryDequeue(out var completion))
        {
            completions[count++] = completion;
        }

        return count;
    }
}
