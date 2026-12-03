using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Backend-neutral executable form of a graph segment: logical buffers, kernel launches in order
/// (with hazard info), and where segment inputs/outputs/states live. Vulkan/CUDA/Metal providers
/// only allocate buffers, create pipelines and replay the launches.
/// </summary>
internal sealed class KernelProgram
{
    /// <summary>All buffers; <see cref="BufferDecl.Id"/> is the index.</summary>
    public required IReadOnlyList<BufferDecl> Buffers { get; init; }
    /// <summary>Launches in execution order; consecutive launches need a barrier only when their ranges conflict.</summary>
    public required IReadOnlyList<KernelLaunch> Launches { get; init; }
    /// <summary>Launches that reset all states (zero fill), run on ResetState.</summary>
    public required IReadOnlyList<KernelLaunch> ResetLaunches { get; init; }
    /// <summary>Where each segment input is expected (host-written input buffers).</summary>
    public required IReadOnlyDictionary<Value, TensorRef> InputRefs { get; init; }
    /// <summary>Where each segment output is produced (dense, host-readable buffers).</summary>
    public required IReadOnlyDictionary<Value, TensorRef> OutputRefs { get; init; }
    /// <summary>Host-visible buffer of 32-bit runtime scalars (see <see cref="ScalarSlots"/>), written before each execution.</summary>
    public required BufferDecl RuntimeBuffer { get; init; }
    /// <summary>Slot index in the runtime buffer for each runtime scalar.</summary>
    public required IReadOnlyDictionary<string, int> ScalarSlots { get; init; }
    /// <summary>Symbolic dimensions the program depends on; every execution must bind all of them.</summary>
    public required IReadOnlyList<string> Symbols { get; init; }
    /// <summary>
    /// Data-dependent symbols the program computes (the counts of NonMaxSuppression and friends), each an i32 scalar a kernel writes into
    /// an <see cref="BufferKind.Output"/> buffer. They are not in <see cref="Symbols"/>: launches are recorded with each one at its
    /// compile-time bound (only the producer's own output depends on it, and the placement ends the segment there), and the backend
    /// reads the value back after the execution and publishes it in <see cref="Runtime.RunParameters.Symbols"/>.
    /// </summary>
    public IReadOnlyDictionary<string, TensorRef> ProducedSymbols { get; init; } = new Dictionary<string, TensorRef>();
    /// <summary>
    /// The device sums of the product input statistics (<see cref="LoweringOptions.MatMulInputStatistics"/>), one per collected weight;
    /// empty without collection. The backend zeroes them after allocation and flushes them through <see cref="InputStatisticsReadback"/>.
    /// </summary>
    public IReadOnlyList<InputStatisticsBuffer> InputStatistics { get; init; } = [];
    /// <summary>The collector <see cref="InputStatistics"/> belong to, or null.</summary>
    public Runtime.MatMulInputStatistics? InputStatisticsCollector { get; init; }

    /// <summary>
    /// The launches of the same program lowered under other arena placement rules (<see cref="ArenaPlacementRule"/>), over this program's
    /// buffers: they differ from <see cref="Launches"/> only in where activations lie in the arena (pointer offsets, accessed ranges and
    /// maybe the kernels of generated launches), so they compute the same outputs with other write-after-read hazards. A backend may run
    /// any of them; the arena holds the largest (#608). Empty unless <see cref="LoweringOptions.PlacementAlternatives"/> is set.
    /// </summary>
    public IReadOnlyList<IReadOnlyList<KernelLaunch>> PlacementAlternatives { get; internal set; } = [];

    /// <summary>
    /// Launches of the plain form at the end of <see cref="Launches"/> (#794, <see cref="RowInvariantSteps"/>): a program compiled with
    /// row-invariant rows holds the row-invariant launches for steps binding <see cref="Models.WellKnown.RowInvariantStepSymbol"/> to 1 (or
    /// not at all) and these for steps binding 0. 0: the program has one form.
    /// </summary>
    public int PlainStepLaunches { get; init; }
}
