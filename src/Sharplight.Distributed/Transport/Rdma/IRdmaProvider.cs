using System.Net;

namespace Sharplight.Distributed.Transport;

/// <summary>
/// Creates reliable-connected queue pairs for <see cref="RdmaSegmentTransport"/>: the verbs devices of the machine
/// (<see cref="VerbsRdmaProvider"/>), or an in-process fabric in tests.
/// </summary>
internal interface IRdmaProvider
{
    /// <summary>Whether queue pairs can be created here (a device with an active port); false makes the handshake offer no RDMA.</summary>
    public bool Available { get; }

    /// <summary>Why <see cref="Available"/> is false, for messages.</summary>
    public string? UnavailableReason { get; }

    /// <summary>Creates a queue pair with registered send and receive slots, ready to be connected.</summary>
    /// <param name="shape">Slot size and counts.</param>
    /// <param name="localAddress">The local IP address of the bootstrap connection (picks the RoCE GID), or null.</param>
    /// <exception cref="IOException">A verbs call failed.</exception>
    public IRdmaQueuePair CreateQueuePair(RdmaQueueShape shape, IPAddress? localAddress);
}
