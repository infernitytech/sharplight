using Sharplight.Runtime;

namespace Sharplight.Distributed.Transport;

/// <summary>Segment transports by name (<c>tcp</c>, <c>rdma</c>, <c>rdma-or-tcp</c>), for command lines and the environment.</summary>
public static class SegmentTransports
{
    /// <summary>The environment variable that picks the default transport of coordinators and workers without an explicit one.</summary>
    public const string EnvironmentVariable = "SHARPLIGHT_SEGMENT_TRANSPORT";

    /// <summary>
    /// Creates a transport by name: <c>tcp</c> (or null / empty) is <see cref="TcpSegmentTransport"/>, <c>rdma</c> is
    /// <see cref="RdmaSegmentTransport"/> (fails without an RDMA device), <c>rdma-or-tcp</c> is RDMA that falls back to TCP where either end
    /// has no RDMA device. Both without TLS.
    /// </summary>
    /// <exception cref="ArgumentException">Another name.</exception>
    public static ISegmentTransport Create(string? name) => name?.Trim().ToLowerInvariant() switch
    {
        null or "" or "tcp" => new TcpSegmentTransport(),
        "rdma" => new RdmaSegmentTransport(),
        "rdma-or-tcp" => new RdmaSegmentTransport(new RdmaSegmentTransportOptions { AllowTcpFallback = true }),
        _ => throw new ArgumentException($"Unknown segment transport '{name}' (tcp, rdma, rdma-or-tcp).", nameof(name)),
    };

    /// <summary>The transport <see cref="EnvironmentVariable"/> names (TCP when unset).</summary>
    public static ISegmentTransport FromEnvironment() => Create(FeatureToggles.Read(EnvironmentVariable));
}
