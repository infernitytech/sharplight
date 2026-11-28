using System.Runtime.InteropServices;

namespace Sharplight.Distributed.Transport;

/// <summary>
/// The rdma-core verbs calls of <see cref="VerbsQueuePair"/> (<c>libibverbs.so.1</c>, no native library of Sharplight's own). The data-path
/// calls (<c>ibv_post_send</c>, <c>ibv_post_recv</c>, <c>ibv_poll_cq</c>, <c>ibv_req_notify_cq</c>) are inline functions in verbs.h that call
/// through <c>struct ibv_context_ops</c>; they are called here through the same function pointers. Offsets and sizes are those of the stable
/// verbs ABI on 64-bit Linux (checked against rdma-core 50 with <c>tools/rdma-layout-check.c</c>).
/// </summary>
internal static unsafe partial class VerbsNative
{
    private const string Verbs = "libibverbs.so.1";
    private const string Libc = "libc";

    /// <summary><c>offsetof(struct ibv_context, ops.poll_cq)</c>.</summary>
    private const int PollCqOffset = 96;

    /// <summary><c>offsetof(struct ibv_context, ops.req_notify_cq)</c>.</summary>
    private const int ReqNotifyCqOffset = 104;

    /// <summary><c>offsetof(struct ibv_context, ops.post_send)</c>.</summary>
    private const int PostSendOffset = 208;

    /// <summary><c>offsetof(struct ibv_context, ops.post_recv)</c>.</summary>
    private const int PostRecvOffset = 216;

    /// <summary><c>offsetof(struct ibv_qp, qp_num)</c>.</summary>
    public const int QpNumOffset = 52;

    /// <summary><c>offsetof(struct ibv_mr, lkey)</c>.</summary>
    public const int MrLkeyOffset = 36;

    /// <summary><c>offsetof(struct ibv_comp_channel, fd)</c>.</summary>
    public const int ChannelFdOffset = 8;

    /// <summary><c>sizeof(struct ibv_qp_attr)</c>.</summary>
    public const int QpAttrSize = 144;

    /// <summary><c>sizeof(struct ibv_qp_init_attr)</c>.</summary>
    public const int QpInitAttrSize = 64;

    /// <summary><c>sizeof(struct ibv_port_attr)</c> is 56; the buffer is larger in case a newer library writes more.</summary>
    public const int PortAttrBufferSize = 256;

    /// <summary><c>sizeof(struct ibv_wc)</c>.</summary>
    public const int WcSize = 48;

    /// <summary><c>sizeof(struct ibv_send_wr)</c>.</summary>
    public const int SendWrSize = 128;

    /// <summary><c>sizeof(struct ibv_recv_wr)</c>.</summary>
    public const int RecvWrSize = 32;

    // enum ibv_qp_attr_mask
    public const int QpState = 1;
    public const int QpAccessFlags = 8;
    public const int QpPkeyIndex = 16;
    public const int QpPort = 32;
    public const int QpAv = 128;
    public const int QpPathMtu = 256;
    public const int QpTimeout = 512;
    public const int QpRetryCount = 1024;
    public const int QpRnrRetry = 2048;
    public const int QpRqPsn = 4096;
    public const int QpMaxQpRdAtomic = 8192;
    public const int QpMinRnrTimer = 32768;
    public const int QpSqPsn = 65536;
    public const int QpMaxDestRdAtomic = 131072;
    public const int QpDestQpn = 1048576;

    // enum ibv_qp_state, ibv_qp_type, ibv_port_state, link layers, work request opcodes and flags, access flags
    public const int StateInit = 1;
    public const int StateRtr = 2;
    public const int StateRts = 3;
    public const int QpTypeRc = 2;
    public const int PortActive = 4;
    public const byte LinkLayerEthernet = 2;
    public const int OpcodeSend = 2;
    public const uint SendSignaled = 2;
    public const uint SendInline = 8;
    public const int AccessLocalWrite = 1;

    [LibraryImport(Verbs, EntryPoint = "ibv_get_device_list", SetLastError = true)]
    public static partial nint GetDeviceList(out int count);

    [LibraryImport(Verbs, EntryPoint = "ibv_free_device_list")]
    public static partial void FreeDeviceList(nint list);

    [LibraryImport(Verbs, EntryPoint = "ibv_get_device_name")]
    public static partial nint GetDeviceName(nint device);

    [LibraryImport(Verbs, EntryPoint = "ibv_open_device", SetLastError = true)]
    public static partial nint OpenDevice(nint device);

    [LibraryImport(Verbs, EntryPoint = "ibv_close_device")]
    public static partial int CloseDevice(nint context);

    [LibraryImport(Verbs, EntryPoint = "ibv_query_port")]
    public static partial int QueryPort(nint context, byte port, byte* attributes);

    [LibraryImport(Verbs, EntryPoint = "ibv_query_gid")]
    public static partial int QueryGid(nint context, byte port, int index, byte* gid);

    [LibraryImport(Verbs, EntryPoint = "ibv_alloc_pd", SetLastError = true)]
    public static partial nint AllocPd(nint context);

    [LibraryImport(Verbs, EntryPoint = "ibv_reg_mr", SetLastError = true)]
    public static partial nint RegMr(nint pd, nint address, nuint length, int access);

    [LibraryImport(Verbs, EntryPoint = "ibv_dereg_mr")]
    public static partial int DeregMr(nint mr);

    [LibraryImport(Verbs, EntryPoint = "ibv_create_comp_channel", SetLastError = true)]
    public static partial nint CreateCompChannel(nint context);

    [LibraryImport(Verbs, EntryPoint = "ibv_destroy_comp_channel")]
    public static partial int DestroyCompChannel(nint channel);

    [LibraryImport(Verbs, EntryPoint = "ibv_create_cq", SetLastError = true)]
    public static partial nint CreateCq(nint context, int entries, nint cqContext, nint channel, int vector);

    [LibraryImport(Verbs, EntryPoint = "ibv_destroy_cq")]
    public static partial int DestroyCq(nint cq);

    [LibraryImport(Verbs, EntryPoint = "ibv_get_cq_event")]
    public static partial int GetCqEvent(nint channel, out nint cq, out nint cqContext);

    [LibraryImport(Verbs, EntryPoint = "ibv_ack_cq_events")]
    public static partial void AckCqEvents(nint cq, uint count);

    [LibraryImport(Verbs, EntryPoint = "ibv_create_qp", SetLastError = true)]
    public static partial nint CreateQp(nint pd, byte* initAttributes);

    [LibraryImport(Verbs, EntryPoint = "ibv_destroy_qp")]
    public static partial int DestroyQp(nint qp);

    /// <returns>0, or an errno value.</returns>
    [LibraryImport(Verbs, EntryPoint = "ibv_modify_qp")]
    public static partial int ModifyQp(nint qp, byte* attributes, int mask);

    [LibraryImport(Libc, EntryPoint = "poll", SetLastError = true)]
    public static partial int Poll(PollFd* fds, nuint count, int timeoutMilliseconds);

    [LibraryImport(Libc, EntryPoint = "eventfd", SetLastError = true)]
    public static partial int EventFd(uint initial, int flags);

    [LibraryImport(Libc, EntryPoint = "write", SetLastError = true)]
    public static partial nint Write(int fd, void* buffer, nuint count);

    [LibraryImport(Libc, EntryPoint = "close")]
    public static partial int Close(int fd);

    /// <summary><c>ibv_poll_cq</c>: completions taken (≥ 0), or negative on error.</summary>
    public static int PollCq(nint cq, int count, byte* completions)
    {
        var function = (delegate* unmanaged<nint, int, byte*, int>)Operation(cq, PollCqOffset);
        return function(cq, count, completions);
    }

    /// <summary><c>ibv_req_notify_cq</c>: 0, or an errno value.</summary>
    public static int ReqNotifyCq(nint cq, int solicitedOnly)
    {
        var function = (delegate* unmanaged<nint, int, int>)Operation(cq, ReqNotifyCqOffset);
        return function(cq, solicitedOnly);
    }

    /// <summary><c>ibv_post_send</c>: 0, or an errno value.</summary>
    public static int PostSend(nint qp, byte* request)
    {
        nint bad;
        var function = (delegate* unmanaged<nint, byte*, nint*, int>)Operation(qp, PostSendOffset);
        return function(qp, request, &bad);
    }

    /// <summary><c>ibv_post_recv</c>: 0, or an errno value.</summary>
    public static int PostRecv(nint qp, byte* request)
    {
        nint bad;
        var function = (delegate* unmanaged<nint, byte*, nint*, int>)Operation(qp, PostRecvOffset);
        return function(qp, request, &bad);
    }

    /// <summary>A function pointer of the <c>ibv_context_ops</c> of the context an object (CQ, QP: its first field) belongs to.</summary>
    private static nint Operation(nint verbsObject, int offset)
    {
        nint context = *(nint*)verbsObject;
        return *(nint*)(context + offset);
    }
}
