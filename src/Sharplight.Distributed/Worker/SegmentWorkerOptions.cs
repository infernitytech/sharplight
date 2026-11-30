using Sharplight.Distributed.Transport;
using Sharplight.Runtime;

namespace Sharplight.Distributed.Worker;

/// <summary>Settings of a <see cref="SegmentWorker"/>: where it listens and the local devices its segments run on.</summary>
public sealed class SegmentWorkerOptions
{
    /// <summary>Address to listen on, <c>host:port</c> (<c>0.0.0.0:7070</c> for every interface; port 0 picks a free one). Default <c>0.0.0.0:7070</c>.</summary>
    public string Listen { get; set; } = "0.0.0.0:7070";

    /// <summary>
    /// Address neighbouring workers use to reach this one, when it differs from the address the coordinator connects to (NAT, a separate
    /// data network); null (default) uses the coordinator's.
    /// </summary>
    public string? Advertise { get; set; }

    /// <summary>The worker's name in messages and status. Default: the machine name.</summary>
    public string Name { get; set; } = Environment.MachineName;

    /// <summary>The local devices in pipeline order: each segment a coordinator sends is placed over them like a model over local GPUs.</summary>
    public IList<DeviceSlot> Devices { get; set; } = [];

    /// <summary>Fallback device (the CPU) for layers that do not fit and ops the devices lack (CPU offload), or null.</summary>
    public DeviceSlot? Fallback { get; set; }

    /// <summary>Bytes kept free on every device for activations and other applications (null: the placement default, 1 GiB).</summary>
    public long? ReservePerDevice { get; set; }

    /// <summary>
    /// With a CPU <see cref="Fallback"/>: leave the routed experts that do not fit in memory on disk and read the ones each pass selects into
    /// a cache (docs/hardware.md "Routed experts on disk").
    /// </summary>
    public bool ExpertsOnDisk { get; set; }

    /// <summary>The expert cache size in bytes with <see cref="ExpertsOnDisk"/> (null: what host memory allows).</summary>
    public long? ExpertCacheBytes { get; set; }

    /// <summary>
    /// The expert reads in flight with <see cref="ExpertsOnDisk"/> (<see cref="Tasks.TaskLoadOptions.ExpertReadDepth"/>), at least 1; null
    /// (default) lets the store's probe pick it for the drive.
    /// </summary>
    public int? ExpertReadDepth { get; set; }

    /// <summary>
    /// How many routed layers ahead the worker's segments predict and read the experts on disk with <see cref="ExpertsOnDisk"/>
    /// (<see cref="Tasks.TaskLoadOptions.ExpertPredictionLayers"/>): 0 none, 1 (default) the next layer, 2 also the layer after it. The
    /// worker places its segments itself, so the prediction runs on the worker, between the disk layers of each segment it compiles.
    /// </summary>
    public int ExpertPredictionLayers { get; set; } = 1;

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: whether a GPU of this worker that streams from the expert cache (CUDA) runs the large passes (prefill)
    /// of the layers whose experts are on disk (<see cref="Tasks.TaskLoadOptions.ExpertPrefillOnDevices"/>, CLI <c>--expert-prefill</c>).
    /// Default true; false keeps those passes on the worker's CPU.
    /// </summary>
    public bool ExpertPrefillOnDevices { get; set; } = true;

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
    /// segment's requests in order on a thread of its own. False runs every request of a connection in order on one thread. Default true,
    /// unless <c>SHARPLIGHT_WORKER_CONCURRENT_SEGMENTS=0</c>.
    /// </summary>
    public bool ConcurrentSegments { get; set; } = FeatureToggles.Read("SHARPLIGHT_WORKER_CONCURRENT_SEGMENTS") != "0";

    /// <summary>
    /// Whether the feature toggles coordinators set from code (<see cref="FeatureToggles"/>) apply to this process too. They are process-wide
    /// and stay set after the coordinator disconnects; a coordinator whose value differs from one already read here is refused. False
    /// ignores them. Default true.
    /// </summary>
    public bool AcceptFeatureToggles { get; set; } = true;

    /// <summary>Receives log lines (connections, compilations, failures), or null.</summary>
    public Action<string>? Log { get; set; }
}
