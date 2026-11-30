using System.Net;
using Sharplight.Distributed.Transport;

namespace Sharplight.Distributed.Tests;

/// <summary>An in-process RDMA fabric for <see cref="RdmaSegmentTransport"/> tests (no RDMA hardware needed): <see cref="FakeRdmaQueuePair"/>s.</summary>
/// <param name="available">Whether this end offers RDMA.</param>
internal sealed class FakeRdmaProvider(bool available = true) : IRdmaProvider
{
    private readonly List<FakeRdmaQueuePair> _created = [];

    public bool Available => available;

    public string? UnavailableReason => available ? null : "fake: no device";

    /// <summary>The queue pairs created so far.</summary>
    public IReadOnlyList<FakeRdmaQueuePair> Created
    {
        get
        {
            lock (_created)
            {
                return [.. _created];
            }
        }
    }

    public IRdmaQueuePair CreateQueuePair(RdmaQueueShape shape, IPAddress? localAddress)
    {
        var queuePair = new FakeRdmaQueuePair(shape);
        lock (_created)
        {
            _created.Add(queuePair);
        }

        return queuePair;
    }
}
