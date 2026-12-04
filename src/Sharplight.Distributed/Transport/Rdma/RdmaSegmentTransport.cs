using System.Net;
using System.Net.Sockets;
using Sharplight.Runtime;

namespace Sharplight.Distributed.Transport;

/// <summary>
/// Segment frames over RDMA (InfiniBand, RoCE) through rdma-core's verbs library (<c>libibverbs.so.1</c>): a TCP connection (optionally TLS)
/// bootstraps each link and exchanges the queue pair addresses, then the frames travel as reliable-connected sends between registered
/// slots, larger frames split into several messages. The TCP connection stays open as the liveness channel: a process that exits closes
/// it, which fails the other end at once, as with <see cref="TcpSegmentTransport"/>. Same frame semantics as TCP (<see cref="ISegmentConnection"/>).
/// </summary>
public sealed class RdmaSegmentTransport : ISegmentTransport
{
    private readonly RdmaSegmentTransportOptions _options;
    private readonly TcpSegmentTransport _bootstrap;
    private readonly Lazy<IRdmaProvider> _provider;

    /// <summary>Creates the transport (the verbs device is opened at the first connection).</summary>
    /// <param name="options">Device, slots, bootstrap TLS and limits, or null for the defaults.</param>
    public RdmaSegmentTransport(RdmaSegmentTransportOptions? options = null)
        : this(options, null)
    {
    }

    /// <summary>Creates the transport over a given queue pair provider (tests).</summary>
    internal RdmaSegmentTransport(RdmaSegmentTransportOptions? options, IRdmaProvider? provider)
    {
        _options = options ?? new RdmaSegmentTransportOptions();
        Validate(_options);
        _bootstrap = new TcpSegmentTransport(_options.Bootstrap);
        _provider = provider is null
            ? new Lazy<IRdmaProvider>(() => VerbsRdmaProvider.Open(_options.Device ?? NullIfEmpty(FeatureToggles.Read("SHARPLIGHT_RDMA_DEVICE")),
                _options.Port, _options.GidIndex), LazyThreadSafetyMode.ExecutionAndPublication)
            : new Lazy<IRdmaProvider>(provider);
    }

    /// <inheritdoc/>
    public string Name => "rdma";

    /// <summary>
    /// Whether this machine has a usable RDMA device (libibverbs loads, a device port is active and it creates a reliable-connected
    /// queue pair), and if not, why.
    /// </summary>
    /// <remarks>
    /// The queue pair probe matters on virtual machines whose network adapter is a verbs device without RDMA (GitHub's hosted
    /// runners: an active port, but <c>ibv_create_qp</c> fails with EOPNOTSUPP, #384).
    /// </remarks>
    /// <param name="device">The device name, or null for any.</param>
    /// <param name="reason">Why not, when false.</param>
    public static bool IsSupported(string? device, out string? reason)
    {
        var provider = VerbsRdmaProvider.Open(device, port: 1, gidIndex: null);
        reason = provider.UnavailableReason;
        if (!provider.Available)
        {
            return false;
        }

        try
        {
            provider.CreateQueuePair(new RdmaQueueShape(FrameHeader.Size + 1, 1, 1), localAddress: null).Dispose();
            return true;
        }
        catch (IOException e)
        {
            reason = $"{provider.DeviceName} creates no queue pair: {e.Message}";
            return false;
        }
    }

    /// <inheritdoc/>
    Task<ISegmentConnection> ISegmentTransport.ConnectAsync(SegmentEndpoint endpoint, CancellationToken cancellationToken) => ConnectAsync(endpoint, cancellationToken);

    /// <inheritdoc cref="ISegmentTransport.ConnectAsync"/>
    internal async Task<ISegmentConnection> ConnectAsync(SegmentEndpoint endpoint, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(endpoint);
        var (stream, socket) = await _bootstrap.ConnectStreamAsync(endpoint, cancellationToken).ConfigureAwait(false);
        return await HandshakeAsync(stream, socket, endpoint.ToString(), cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc/>
    ISegmentListener ISegmentTransport.Listen(SegmentEndpoint endpoint) => Listen(endpoint);

    /// <inheritdoc cref="ISegmentTransport.Listen"/>
    internal ISegmentListener Listen(SegmentEndpoint endpoint) => new RdmaSegmentListener(this, _bootstrap.ListenTcp(endpoint));

    /// <summary>Runs the server side of the bootstrap (TLS, then the queue pair exchange) on an accepted socket.</summary>
    internal async Task<ISegmentConnection> AcceptedAsync(Socket socket, CancellationToken cancellationToken)
    {
        string name = socket.RemoteEndPoint?.ToString() ?? "peer";
        var stream = await _bootstrap.AcceptedStreamAsync(socket, cancellationToken).ConfigureAwait(false);
        return await HandshakeAsync(stream, socket, name, cancellationToken).ConfigureAwait(false);
    }

    private async Task<ISegmentConnection> HandshakeAsync(Stream stream, Socket socket, string name, CancellationToken cancellationToken)
    {
        IRdmaQueuePair? queuePair = null;
        try
        {
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeout.CancelAfter(_options.Bootstrap.ConnectTimeout);
            var provider = _provider.Value;
            string? localReason = provider.UnavailableReason;
            if (provider.Available)
            {
                var local = (socket.LocalEndPoint as IPEndPoint)?.Address;
                try
                {
                    queuePair = provider.CreateQueuePair(new RdmaQueueShape(_options.SlotBytes, _options.SendSlots, _options.ReceiveSlots),
                        local is { IsIPv4MappedToIPv6: true } ? local.MapToIPv4() : local);
                }
                catch (IOException e)
                {
                    // A device that opens but creates no queue pair (a VM's verbs adapter without RDMA, #384) is no usable device:
                    // offer no RDMA, so the peer and this side agree on the TCP fallback (or on the error without it).
                    localReason = e.Message;
                }
            }

            var hello = new RdmaHello(queuePair is not null, _options.SlotBytes, _options.ReceiveSlots, queuePair?.Address);
            var remote = await RdmaHello.ExchangeAsync(stream, hello, timeout.Token).ConfigureAwait(false);
            if (queuePair is null || !remote.Rdma)
            {
                queuePair?.Dispose();
                queuePair = null;
                if (!_options.AllowTcpFallback)
                {
                    string why = !remote.Rdma ? $"{name} has no usable RDMA device" : $"this machine has no usable RDMA device ({localReason})";
                    throw new IOException($"Cannot connect to segment worker {name} over RDMA: {why} (AllowTcpFallback is off).");
                }

                return new StreamSegmentConnection(stream, owner: null, name, _options.Bootstrap.MaxFrameBytes, _options.Bootstrap.BufferPool);
            }

            if (remote.SlotBytes < FrameHeader.Size + 1 || remote.ReceiveSlots < 1)
            {
                throw new IOException($"Segment worker {name} offered an unusable RDMA slot layout ({remote.ReceiveSlots} x {remote.SlotBytes} bytes).");
            }

            for (int slot = 0; slot < _options.ReceiveSlots; slot++)
            {
                queuePair.PostReceive(slot);
            }

            queuePair.Connect(remote.Address!);
            await RdmaHello.SyncAsync(stream, timeout.Token).ConfigureAwait(false);
            var connection = new RdmaSegmentConnection(queuePair, stream, name, Math.Min(_options.SlotBytes, remote.SlotBytes), _options);
            queuePair = null;
            return connection;
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            queuePair?.Dispose();
            stream.Dispose();
            throw new IOException($"The RDMA handshake with {name} timed out after {_options.Bootstrap.ConnectTimeout.TotalSeconds:F0} s.");
        }
        catch (Exception e) when (e is EndOfStreamException or InvalidDataException or SocketException)
        {
            queuePair?.Dispose();
            stream.Dispose();
            throw new IOException($"The RDMA handshake with {name} failed: {e.Message}", e);
        }
        catch
        {
            queuePair?.Dispose();
            stream.Dispose();
            throw;
        }
    }

    private static void Validate(RdmaSegmentTransportOptions options)
    {
        ArgumentNullException.ThrowIfNull(options.Bootstrap);
        if (options.SlotBytes < 64 || options.SendSlots < 1 || options.ReceiveSlots < 1 || options.Port < 1 || options.Port > 255)
        {
            throw new ArgumentException("RDMA slots must be at least 64 bytes, slot counts and the port at least 1 (port at most 255).", nameof(options));
        }
    }

    private static string? NullIfEmpty(string? text) => string.IsNullOrWhiteSpace(text) ? null : text.Trim();
}
