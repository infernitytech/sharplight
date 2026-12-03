using Sharplight.Distributed.Transport;
using Sharplight.Runtime;

namespace Sharplight.Distributed;

/// <summary>Settings of the remote execution provider (<see cref="RemoteProvider"/>): the workers and the failure semantics.</summary>
public sealed class RemoteSegmentOptions
{
    /// <summary>The segment workers in pipeline order, as <c>host:port</c>.</summary>
    public IList<string> Workers { get; set; } = [];

    /// <summary>
    /// How the coordinator reaches the workers. Default: the transport <c>SHARPLIGHT_SEGMENT_TRANSPORT</c> names (<see cref="SegmentTransports"/>),
    /// else <see cref="TcpSegmentTransport"/> without TLS.
    /// </summary>
    public ISegmentTransport? Transport { get; set; }

    /// <summary>Heartbeat period on an idle connection. Default 1 s.</summary>
    public TimeSpan HeartbeatInterval { get; set; } = TimeSpan.FromSeconds(1);

    /// <summary>A worker silent for this long (no reply, no heartbeat) is considered dead and its requests fail. Default 5 s.</summary>
    public TimeSpan HeartbeatTimeout { get; set; } = TimeSpan.FromSeconds(5);

    /// <summary>Longest a single execution (one forward pass of a segment) may take before it fails. Default 10 min.</summary>
    public TimeSpan ExecuteTimeout { get; set; } = TimeSpan.FromMinutes(10);

    /// <summary>Longest a segment compilation (reading its weights, uploading them, compiling kernels) may take. Default 60 min.</summary>
    public TimeSpan CompileTimeout { get; set; } = TimeSpan.FromMinutes(60);

    /// <summary>How workers check their model copy against the coordinator's. Default <see cref="WeightVerification.Sampled"/>.</summary>
    public WeightVerification WeightVerification { get; set; } = WeightVerification.Sampled;

    /// <summary>
    /// Whether a boundary value between two remote segments goes straight from one worker to the next (default) instead of through the
    /// coordinator. The process override <c>SHARPLIGHT_REMOTE_FORWARDING=0|1</c> takes precedence where the provider uses it.
    /// </summary>
    public bool PeerForwarding { get; set; } = true;

    /// <summary>
    /// How f32 activations between stages on different machines travel: <see cref="BoundaryPrecision.Float32"/> (default, the results equal
    /// a run in one process) or narrowed to 16 bits, which halves the bytes per hop. The process override
    /// <c>SHARPLIGHT_REMOTE_BOUNDARY=f32|f16|bf16</c> takes precedence where the provider compiles segments. Graph inputs and outputs (logits,
    /// sampled tokens) are never narrowed.
    /// </summary>
    public BoundaryPrecision BoundaryPrecision { get; set; } = BoundaryPrecision.Float32;

    /// <summary>The transport to use: <see cref="Transport"/>, or the environment's (TCP without TLS by default).</summary>
    internal ISegmentTransport ResolvedTransport => Transport ?? SegmentTransports.FromEnvironment();

    /// <summary><see cref="PeerForwarding"/>, unless the process override <c>SHARPLIGHT_REMOTE_FORWARDING</c> is set (#1118).</summary>
    internal bool ResolvedPeerForwarding => ProcessOverrides.RemoteForwarding ?? PeerForwarding;

    /// <summary>
    /// <see cref="BoundaryPrecision"/>, unless the process override <c>SHARPLIGHT_REMOTE_BOUNDARY</c> names a known precision (an unknown
    /// name is ignored like an unset toggle, #1118).
    /// </summary>
    internal BoundaryPrecision ResolvedBoundaryPrecision => TryParseBoundaryPrecision(ProcessOverrides.RemoteBoundary) ?? BoundaryPrecision;

    /// <summary>Reads a boundary precision name (<c>f32</c>, <c>f16</c>, <c>bf16</c>; null or empty: f32).</summary>
    /// <exception cref="ArgumentException">Another name.</exception>
    internal static BoundaryPrecision ParseBoundaryPrecision(string? name) => string.IsNullOrWhiteSpace(name)
        ? BoundaryPrecision.Float32
        : TryParseBoundaryPrecision(name) ?? throw new ArgumentException($"Unknown boundary precision '{name}' (f32, f16 or bf16).", nameof(name));

    /// <summary>A boundary precision name as <see cref="ParseBoundaryPrecision"/> reads it, or null when it is null, empty or unknown.</summary>
    internal static BoundaryPrecision? TryParseBoundaryPrecision(string? name)
        => string.IsNullOrWhiteSpace(name) ? null : name.Trim().ToLowerInvariant() switch
        {
            "f32" or "float32" => BoundaryPrecision.Float32,
            "f16" or "fp16" or "half" or "float16" => BoundaryPrecision.Float16,
            "bf16" or "bfloat16" => BoundaryPrecision.BFloat16,
            _ => null,
        };
}
