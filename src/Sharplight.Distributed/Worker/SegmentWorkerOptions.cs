using Sharplight.Distributed.Transport;
using Sharplight.Runtime;

namespace Sharplight.Distributed.Worker;

/// <summary>Settings of a <see cref="SegmentWorker"/>: where it listens and the local devices its segments run on.</summary>
public sealed class SegmentWorkerOptions
{
    /// <summary>Address to listen on (<c>0.0.0.0</c> for every interface; port 0 picks a free one). Default <c>0.0.0.0:7070</c>.</summary>
    public SegmentEndpoint Listen { get; set; } = new("0.0.0.0", 7070);

    /// <summary>
    /// Address neighbouring workers use to reach this one, when it differs from the address the coordinator connects to (NAT, a separate
    /// data network); null (default) uses the coordinator's.
    /// </summary>
    public SegmentEndpoint? Advertise { get; set; }

    /// <summary>The worker's name in messages and status. Default: the machine name.</summary>
    public string Name { get; set; } = Environment.MachineName;

    /// <summary>The local devices in pipeline order: each segment a coordinator sends is placed over them like a model over local GPUs.</summary>
    public IList<DeviceSlot> Devices { get; set; } = [];

    /// <summary>Fallback device (the CPU) for layers that do not fit and ops the devices lack (CPU offload), or null.</summary>
    public DeviceSlot? Fallback { get; set; }

    /// <summary>Bytes kept free on every device for activations and other applications (null: the placement default, 1 GiB).</summary>
    public long? DeviceReserveBytes { get; set; }

    /// <summary>
    /// How the worker places and reads the routed experts of the segments it compiles (<see cref="Tasks.ExpertOptions"/>, as on a load): split
    /// from their layers when they do not fit, and with <see cref="Tasks.ExpertOptions.OnDisk"/> and a CPU <see cref="Fallback"/> left on disk and
    /// read into a cache (docs/hardware.md "Routed experts on disk"). The worker places its segments itself, so the prediction runs on the worker.
    /// </summary>
    public Tasks.ExpertOptions Experts { get; set; } = new();

    /// <summary>
    /// How the worker accepts connections and reaches its neighbours. Default: the transport <c>SHARPLIGHT_SEGMENT_TRANSPORT</c> names
    /// (<see cref="SegmentTransports"/>), else <see cref="TcpSegmentTransport"/> without TLS.
    /// </summary>
    public ISegmentTransport? Transport { get; set; }

    /// <summary>A coordinator silent this long (no request, no heartbeat) is considered gone; its segments are released. Default 15 s.</summary>
    public TimeSpan HeartbeatTimeout { get; set; } = TimeSpan.FromSeconds(15);

    /// <summary>Longest a connection handshake (and a neighbour's connect) may take. Default 10 s.</summary>
    public TimeSpan ConnectTimeout { get; set; } = TimeSpan.FromSeconds(10);

    /// <summary>
    /// Whether the requests of different compiled segments of one coordinator (e.g. two decoders' micro-batches) run concurrently, each
    /// segment's requests in order on a thread of its own. False runs every request of a connection in order on one thread. Default true.
    /// The process override <c>SHARPLIGHT_WORKER_CONCURRENT_SEGMENTS=0|1</c>, read when the <see cref="SegmentWorker"/> is created, takes
    /// precedence.
    /// </summary>
    public bool ConcurrentSegments { get; set; } = true;

    /// <summary>
    /// Whether the feature toggles coordinators set from code (<see cref="FeatureToggles"/>) apply to this process too. They are process-wide
    /// and stay set after the coordinator disconnects; a coordinator whose value differs from one already read here is refused. False
    /// ignores them. Default true.
    /// </summary>
    public bool AcceptFeatureToggles { get; set; } = true;

    /// <summary>Receives log lines (connections, compilations, failures), or null.</summary>
    public Action<string>? Log { get; set; }
}
