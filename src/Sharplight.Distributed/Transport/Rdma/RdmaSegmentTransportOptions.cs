namespace Sharplight.Distributed.Transport;

/// <summary>Settings of <see cref="RdmaSegmentTransport"/>.</summary>
public sealed class RdmaSegmentTransportOptions
{
    /// <summary>
    /// The TCP bootstrap connection: connect timeout, TLS / mutual TLS (which authenticates the peer before any queue pair is connected) and the
    /// largest frame accepted (<see cref="TcpSegmentTransportOptions.MaxFrameBytes"/>, which applies to the RDMA frames too). The frames themselves
    /// travel over RDMA and are not encrypted: keep the RDMA fabric inside the node group.
    /// </summary>
    public TcpSegmentTransportOptions Bootstrap { get; set; } = new();

    /// <summary>
    /// The verbs device (<c>mlx5_0</c>, <c>rxe0</c>, ...). Null (the default): <c>SHARPLIGHT_RDMA_DEVICE</c>, else the first device whose
    /// <see cref="Port"/> is active.
    /// </summary>
    public string? Device { get; set; }

    /// <summary>The device port (1-based). Default 1.</summary>
    public int Port { get; set; } = 1;

    /// <summary>
    /// The GID table index. Null (the default): on RoCE the RoCE v2 entry of the bootstrap connection's local IPv4 address (else the first
    /// RoCE v2 IPv4 entry, else 0); on InfiniBand none (local routing by LID). Set it for InfiniBand across subnets.
    /// </summary>
    public int? GidIndex { get; set; }

    /// <summary>Bytes per registered message slot; larger frames are split into several messages. Default 256 KiB.</summary>
    public int SlotBytes { get; set; } = 256 << 10;

    /// <summary>Send slots per connection (messages in flight). Default 16.</summary>
    public int SendSlots { get; set; } = 16;

    /// <summary>Receive slots per connection (messages the peer may send before this end takes them). Default 32.</summary>
    public int ReceiveSlots { get; set; } = 32;

    /// <summary>
    /// How long a receive polls the completion queue before it blocks on the completion channel (latency against CPU). Default 50 µs.
    /// </summary>
    public TimeSpan SpinBeforeBlocking { get; set; } = TimeSpan.FromMicroseconds(50);

    /// <summary>
    /// Whether a connection continues over its TCP bootstrap connection (as <see cref="TcpSegmentTransport"/> does) when this end or the peer
    /// has no usable RDMA device. Default false: the connection fails. Set it on both ends.
    /// </summary>
    public bool AllowTcpFallback { get; set; }

    /// <summary>How long closing a connection waits for its last messages to be delivered. Default 1 s.</summary>
    public TimeSpan CloseTimeout { get; set; } = TimeSpan.FromSeconds(1);
}
