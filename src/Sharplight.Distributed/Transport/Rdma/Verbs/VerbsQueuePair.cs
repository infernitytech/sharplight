using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Sharplight.Distributed.Transport;

/// <summary>
/// A reliable-connected verbs queue pair with one registered buffer (send slots, then receive slots), a send completion queue that is
/// polled, and a receive completion queue with a completion channel to block on (and an eventfd that interrupts the wait).
/// </summary>
internal sealed unsafe class VerbsQueuePair : IRdmaQueuePair
{
    /// <summary>Inline data asked for at creation (small frames skip the DMA read of the slot); 0 when the device refuses it.</summary>
    private const int RequestedInline = 128;

    private readonly VerbsRdmaProvider _device;
    private readonly int _gidIndex;
    private readonly byte* _buffer;
    private readonly nuint _bufferBytes;
    private readonly nint _mr;
    private readonly uint _lkey;
    private readonly nint _channel;
    private readonly int _channelFd;
    private readonly nint _sendCq;
    private readonly nint _receiveCq;
    private readonly nint _qp;
    private readonly int _maxInline;
    private readonly int _interruptFd = -1;
    private volatile bool _interrupted;
    private bool _disposed;

    public VerbsQueuePair(VerbsRdmaProvider device, RdmaQueueShape shape, int gidIndex, byte[] gid, bool global)
    {
        _device = device;
        _gidIndex = gidIndex;
        Shape = shape;
        try
        {
            _bufferBytes = (nuint)((long)shape.SlotBytes * (shape.SendSlots + shape.ReceiveSlots));
            _buffer = (byte*)NativeMemory.AlignedAlloc(_bufferBytes, 4096);
            _mr = Check(VerbsNative.RegMr(device.ProtectionDomain, (nint)_buffer, _bufferBytes, VerbsNative.AccessLocalWrite), "ibv_reg_mr");
            _lkey = *(uint*)(_mr + VerbsNative.MrLkeyOffset);
            _channel = Check(VerbsNative.CreateCompChannel(device.Context), "ibv_create_comp_channel");
            _channelFd = *(int*)(_channel + VerbsNative.ChannelFdOffset);
            _sendCq = Check(VerbsNative.CreateCq(device.Context, shape.SendSlots, 0, 0, 0), "ibv_create_cq");
            _receiveCq = Check(VerbsNative.CreateCq(device.Context, shape.ReceiveSlots, 0, _channel, 0), "ibv_create_cq");
            (_qp, _maxInline) = CreateQp(shape);
            _interruptFd = VerbsNative.EventFd(0, 0x80000 | 0x800); // EFD_CLOEXEC | EFD_NONBLOCK
            if (_interruptFd < 0)
            {
                throw new IOException($"eventfd failed (errno {Marshal.GetLastPInvokeError()}).");
            }

            Modify(Init, "INIT");
            uint psn = (uint)RandomNumberGenerator.GetInt32(1 << 24);
            Address = new RdmaQueuePairAddress(*(uint*)(_qp + VerbsNative.QpNumOffset), psn, device.Lid, device.Mtu, global, gid);
        }
        catch
        {
            Release();
            throw;
        }
    }

    public RdmaQueuePairAddress Address { get; } = null!;

    public RdmaQueueShape Shape { get; }

    public void Connect(RdmaQueuePairAddress remote)
    {
        byte mtu = Math.Min(Address.Mtu, remote.Mtu);
        bool global = Address.Global || remote.Global;
        Modify(attributes =>
        {
            *(int*)attributes = VerbsNative.StateRtr;
            *(int*)(attributes + 8) = mtu;
            *(uint*)(attributes + 20) = remote.PacketSequence;
            *(uint*)(attributes + 28) = remote.QueuePairNumber;
            if (global)
            {
                remote.Gid.AsSpan(0, 16).CopyTo(new Span<byte>(attributes + 56, 16));
                attributes[76] = (byte)_gidIndex;
                attributes[77] = 64; // hop limit
                attributes[85] = 1; // is_global
            }

            *(ushort*)(attributes + 80) = remote.Lid;
            attributes[86] = (byte)_device.Port;
            attributes[127] = 1; // max_dest_rd_atomic
            attributes[128] = 12; // min_rnr_timer: 0.64 ms
            return VerbsNative.QpState | VerbsNative.QpAv | VerbsNative.QpPathMtu | VerbsNative.QpDestQpn | VerbsNative.QpRqPsn
                | VerbsNative.QpMaxDestRdAtomic | VerbsNative.QpMinRnrTimer;
        }, "RTR");
        Modify(attributes =>
        {
            *(int*)attributes = VerbsNative.StateRts;
            *(uint*)(attributes + 24) = Address.PacketSequence;
            attributes[126] = 1; // max_rd_atomic
            attributes[130] = 14; // timeout: 4.096 us * 2^14 = 67 ms per try
            attributes[131] = 7; // retry_cnt
            attributes[132] = 7; // rnr_retry: infinite (a full receiver applies back pressure)
            return VerbsNative.QpState | VerbsNative.QpTimeout | VerbsNative.QpRetryCount | VerbsNative.QpRnrRetry | VerbsNative.QpSqPsn
                | VerbsNative.QpMaxQpRdAtomic;
        }, "RTS");
    }

    public Span<byte> SendSlot(int slot) => new(_buffer + ((long)slot * Shape.SlotBytes), Shape.SlotBytes);

    public ReadOnlySpan<byte> ReceiveSlot(int slot) => new(_buffer + ((long)(Shape.SendSlots + slot) * Shape.SlotBytes), Shape.SlotBytes);

    public void PostSend(int slot, int length)
    {
        byte* sge = stackalloc byte[16];
        *(ulong*)sge = (ulong)(_buffer + ((long)slot * Shape.SlotBytes));
        *(uint*)(sge + 8) = (uint)length;
        *(uint*)(sge + 12) = _lkey;
        byte* request = stackalloc byte[VerbsNative.SendWrSize];
        new Span<byte>(request, VerbsNative.SendWrSize).Clear();
        *(ulong*)request = (ulong)slot;
        *(nint*)(request + 16) = (nint)sge;
        *(int*)(request + 24) = 1;
        *(int*)(request + 28) = VerbsNative.OpcodeSend;
        *(uint*)(request + 32) = VerbsNative.SendSignaled | (length <= _maxInline ? VerbsNative.SendInline : 0);
        int error = VerbsNative.PostSend(_qp, request);
        if (error != 0)
        {
            throw new IOException($"ibv_post_send failed (errno {error}).");
        }
    }

    public void PostReceive(int slot)
    {
        byte* sge = stackalloc byte[16];
        *(ulong*)sge = (ulong)(_buffer + ((long)(Shape.SendSlots + slot) * Shape.SlotBytes));
        *(uint*)(sge + 8) = (uint)Shape.SlotBytes;
        *(uint*)(sge + 12) = _lkey;
        byte* request = stackalloc byte[VerbsNative.RecvWrSize];
        new Span<byte>(request, VerbsNative.RecvWrSize).Clear();
        *(ulong*)request = (ulong)slot;
        *(nint*)(request + 16) = (nint)sge;
        *(int*)(request + 24) = 1;
        int error = VerbsNative.PostRecv(_qp, request);
        if (error != 0)
        {
            throw new IOException($"ibv_post_recv failed (errno {error}).");
        }
    }

    public int PollSend(Span<RdmaCompletion> completions) => Poll(_sendCq, completions);

    public int PollReceive(Span<RdmaCompletion> completions) => Poll(_receiveCq, completions);

    public int WaitReceive(Span<RdmaCompletion> completions, int timeoutMilliseconds)
    {
        int count = Poll(_receiveCq, completions);
        if (count > 0 || _interrupted)
        {
            return count;
        }

        int error = VerbsNative.ReqNotifyCq(_receiveCq, 0);
        if (error != 0)
        {
            throw new IOException($"ibv_req_notify_cq failed (errno {error}).");
        }

        // A completion that arrived before the notification was armed raises no event: poll once more.
        count = Poll(_receiveCq, completions);
        if (count > 0)
        {
            return count;
        }

        PollFd* fds = stackalloc PollFd[2];
        fds[0] = new PollFd { Fd = _channelFd, Events = PollFd.In };
        fds[1] = new PollFd { Fd = _interruptFd, Events = PollFd.In };
        int ready = VerbsNative.Poll(fds, 2, timeoutMilliseconds);
        if (ready > 0 && (fds[0].ReturnedEvents & PollFd.In) != 0 && VerbsNative.GetCqEvent(_channel, out nint cq, out _) == 0)
        {
            VerbsNative.AckCqEvents(cq, 1);
        }

        return Poll(_receiveCq, completions);
    }

    public void Interrupt()
    {
        _interrupted = true;
        ulong one = 1;
        VerbsNative.Write(_interruptFd, &one, 8);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        Release();
    }

    private static int Poll(nint cq, Span<RdmaCompletion> completions)
    {
        const int Batch = 16;
        byte* entries = stackalloc byte[Batch * VerbsNative.WcSize];
        int count = VerbsNative.PollCq(cq, Math.Min(Batch, completions.Length), entries);
        if (count < 0)
        {
            throw new IOException($"ibv_poll_cq failed ({count}).");
        }

        for (int i = 0; i < count; i++)
        {
            byte* entry = entries + (i * VerbsNative.WcSize);
            completions[i] = new RdmaCompletion((int)*(ulong*)entry, (int)*(uint*)(entry + 20), *(int*)(entry + 8));
        }

        return count;
    }

    private static int Init(byte* attributes)
    {
        *(int*)attributes = VerbsNative.StateInit;
        return VerbsNative.QpState | VerbsNative.QpPkeyIndex | VerbsNative.QpPort | VerbsNative.QpAccessFlags;
    }

    private (nint Qp, int MaxInline) CreateQp(RdmaQueueShape shape)
    {
        byte* attributes = stackalloc byte[VerbsNative.QpInitAttrSize];
        foreach (int inline in (int[])[RequestedInline, 0])
        {
            new Span<byte>(attributes, VerbsNative.QpInitAttrSize).Clear();
            *(nint*)(attributes + 8) = _sendCq;
            *(nint*)(attributes + 16) = _receiveCq;
            *(int*)(attributes + 32) = shape.SendSlots;
            *(int*)(attributes + 36) = shape.ReceiveSlots;
            *(int*)(attributes + 40) = 1;
            *(int*)(attributes + 44) = 1;
            *(int*)(attributes + 48) = inline;
            *(int*)(attributes + 52) = VerbsNative.QpTypeRc;
            *(int*)(attributes + 56) = 1; // sq_sig_all
            nint qp = VerbsNative.CreateQp(_device.ProtectionDomain, attributes);
            if (qp != 0)
            {
                return (qp, *(int*)(attributes + 48));
            }
        }

        throw new IOException($"ibv_create_qp failed (errno {Marshal.GetLastPInvokeError()}).");
    }

    private void Modify(Fill fill, string state)
    {
        byte* attributes = stackalloc byte[VerbsNative.QpAttrSize];
        new Span<byte>(attributes, VerbsNative.QpAttrSize).Clear();
        attributes[129] = (byte)_device.Port; // port_num (INIT)
        int mask = fill(attributes);
        int error = VerbsNative.ModifyQp(_qp, attributes, mask);
        if (error != 0)
        {
            throw new IOException($"Moving the RDMA queue pair to {state} failed (errno {error}; device {_device.DeviceName}, GID index {_gidIndex}).");
        }
    }

    private void Release()
    {
        if (_qp != 0)
        {
            VerbsNative.DestroyQp(_qp);
        }

        if (_receiveCq != 0)
        {
            VerbsNative.DestroyCq(_receiveCq);
        }

        if (_sendCq != 0)
        {
            VerbsNative.DestroyCq(_sendCq);
        }

        if (_channel != 0)
        {
            VerbsNative.DestroyCompChannel(_channel);
        }

        if (_mr != 0)
        {
            VerbsNative.DeregMr(_mr);
        }

        if (_buffer is not null)
        {
            NativeMemory.AlignedFree(_buffer);
        }

        if (_interruptFd >= 0)
        {
            VerbsNative.Close(_interruptFd);
        }
    }

    private static nint Check(nint handle, string call)
        => handle != 0 ? handle : throw new IOException($"{call} failed (errno {Marshal.GetLastPInvokeError()}).");

    private delegate int Fill(byte* attributes);
}
