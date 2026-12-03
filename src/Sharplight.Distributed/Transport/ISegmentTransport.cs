namespace Sharplight.Distributed.Transport;

/// <summary>
/// How segment frames travel between processes. <see cref="TcpSegmentTransport"/> is the implementation for Ethernet; a transport for
/// RDMA networks (InfiniBand, RoCE) implements the same contract, e.g. with registered buffers for large payloads.
/// Only the package's transports (<see cref="TcpSegmentTransport"/>, <see cref="RdmaSegmentTransport"/>) implement it: connecting and
/// listening deal in the package's internal frame types, so other assemblies cannot provide a transport.
/// </summary>
public interface ISegmentTransport
{
    /// <summary>Short name for messages (<c>tcp</c>).</summary>
    public string Name { get; }

    /// <summary>Opens a connection to a listening worker.</summary>
    /// <exception cref="IOException">The worker cannot be reached in time, or the handshake failed.</exception>
    internal Task<ISegmentConnection> ConnectAsync(SegmentEndpoint endpoint, CancellationToken cancellationToken);

    /// <summary>Starts listening on an address (port 0: a free port).</summary>
    internal ISegmentListener Listen(SegmentEndpoint endpoint);
}
