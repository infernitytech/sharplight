namespace Sharplight.Models;

/// <summary>
/// Options passed to architecture adapters. Loads fill <see cref="ContextLength"/>, <see cref="KvCacheType"/>, <see cref="RecurrentStateType"/>
/// and <see cref="RequireKvCacheType"/> from <see cref="Tasks.TaskLoadOptions"/> (their one home for loads); set them yourself only when you
/// build a definition directly (<see cref="ModelLoader"/>).
/// </summary>
public sealed class AdapterOptions
{
    /// <summary>
    /// Data type of attention KV caches: f16 (default), f32, or the block-quantized q8_0 / q4_0 (see <see cref="KvCacheTypeFor"/>
    /// for rows that are not whole blocks). Loads set it from <see cref="Tasks.TaskLoadOptions.KvCacheType"/>.
    /// </summary>
    public Tensors.DataType KvCacheType { get; init; } = Tensors.DataType.F16;

    /// <summary>
    /// Whether a prebuilt definition (package) must use <see cref="KvCacheType"/> (default false: a package keeps the KV cache type it was
    /// built with). Loads set it when <see cref="Tasks.TaskLoadOptions.KvCacheType"/> is given; a package built with another type is then rebuilt
    /// (see <see cref="PackageGraphs"/>).
    /// </summary>
    public bool RequireKvCacheType { get; init; }

    /// <summary>What loading a package does with its stored graphs (default <see cref="Models.PackageGraphs.Auto"/>).</summary>
    public PackageGraphs PackageGraphs { get; set; } = PackageGraphs.Auto;

    /// <summary>Emit auxiliary graphs (multi-token prediction heads, embedding-input decode, ...).</summary>
    public bool IncludeAuxiliaryGraphs { get; set; } = true;

    /// <summary>
    /// Context length the model will run with (0 = unknown, use the model's maximum). Lets an adapter make context-dependent
    /// choices, e.g. longrope's short vs. long frequency factors. Loads set it from <see cref="Tasks.TaskLoadOptions.ContextLength"/>.
    /// </summary>
    public int ContextLength { get; init; }

    /// <summary>Pooling of the <see cref="WellKnown.EmbedGraph"/> ("mean", "cls", "last", "none"); null = what the model declares.</summary>
    public string? EmbeddingPooling { get; set; }

    /// <summary>Whether <see cref="WellKnown.EmbedGraph"/> L2-normalizes; null = what the model declares.</summary>
    public bool? EmbeddingNormalize { get; set; }

    /// <summary>
    /// Run the device-independent graph optimization phase (<see cref="Graph.Optimization.GraphOptimizer"/>) on the built definition
    /// when it was not optimized by the current pipeline yet (default true). Set false, or the environment variable
    /// <c>SHARPLIGHT_NO_GRAPH_OPT=1</c> (a process-wide override; <c>0</c> forces the phase on), to compile the graphs exactly as the adapter
    /// built them (debugging, bisecting).
    /// </summary>
    public bool OptimizeGraphs { get; set; } = true;

    /// <summary>
    /// Passes of the graph optimization phase to leave out, by name (<see cref="Graph.Optimization.GraphPasses"/>, e.g.
    /// <see cref="Graph.Optimization.GraphPasses.AttentionFusion"/> to keep attention written out with elementary ops); empty (default)
    /// runs the whole pipeline. A definition optimized without some passes records that, so a later load with the whole pipeline optimizes
    /// it again.
    /// </summary>
    public IReadOnlyCollection<string> DisabledGraphPasses { get; set; } = [];

    /// <summary>
    /// Element type of the recurrent state matrices of the ops that can keep their state in 16 bits (the gated delta rule, the
    /// selective scan of Mamba-1 / Mamba-2 / PLaMo-2 layers and the RWKV-6 / RWKV-7 recurrences): f32 (default), or bf16 / f16,
    /// which halve the state memory and its traffic in decode at reduced precision (the ops still compute in f32 and round the
    /// state after every token row). The causal-convolution windows of language-model layers take the type too, holding their inputs rounded
    /// to it (#2313, #2407, #2455): gated delta rule layers (Qwen3.5 / 3.6 / 3.8, Gated DeltaNet, the per-channel-decay delta attention), Mamba-1 /
    /// Mamba-2 / PLaMo-2 layers (Granite-4.0-H, Nemotron-H, Falcon-H1, ...), short-convolution layers (LFM2), the hybrid adapter's
    /// key / value, output and CCA convolutions and the block-residual decoder's key / value (static and per-token taps) and output
    /// windows (Inkling 2). The RWKV token shift (a one-row copy of the layer input, not a convolution over rounded taps), StripedHyena's
    /// short-filter and FIR windows and modal-scan state (Evo 1 / Evo 2: DNA likelihoods lose more than a decode step gains,
    /// docs/benchmarks/2455.md) and all other states stay f32. <see cref="ConvWindowType"/> sets the windows' type apart (#2415). Loads set it from
    /// <see cref="Tasks.TaskLoadOptions.RecurrentStateType"/>.
    /// </summary>
    public Tensors.DataType RecurrentStateType { get; init; } = Tensors.DataType.F32;

    /// <summary>
    /// Element type of the causal-convolution windows that <see cref="RecurrentStateType"/> lists (f32, bf16 or f16), when it differs from the
    /// recurrent state's; null (default) = <see cref="RecurrentStateType"/>. Loads set it from <see cref="Runtime.PerformanceOptions.Bf16ConvWindows"/>
    /// (#2415, owner decision Q104): bf16 windows beside an f32 delta-rule / scan state, as vLLM keeps them, at every precision. A 16-bit window
    /// holds its inputs rounded to the type, which equals a convolution over rounded inputs (no error builds up over the steps).
    /// </summary>
    public Tensors.DataType? ConvWindowType { get; init; }

    /// <summary>The element type of this build's causal-convolution windows: <see cref="ConvWindowType"/>, else <see cref="RecurrentStateType"/>.</summary>
    internal Tensors.DataType WindowType => ConvWindowType ?? RecurrentStateType;

    /// <summary>
    /// Fixed sizes for graphs whose spatial shapes depend on the input (e.g. <c>height</c> and <c>width</c> in pixels of an image
    /// generator's denoiser and VAE graphs), by name; empty for the model's native sizes. Adapters document the names they read;
    /// <c>TaskModel.DefinitionFor</c> rebuilds a model with other sizes through this option.
    /// </summary>
    public IReadOnlyDictionary<string, long> Dimensions { get; set; } = new Dictionary<string, long>();

    /// <summary>
    /// The type of a KV cache whose rows (per position and head) hold <paramref name="rowLength"/> values: <see cref="KvCacheType"/>,
    /// or f16 when that type is block-quantized and the row is not a whole number of blocks.
    /// </summary>
    public Tensors.DataType KvCacheTypeFor(long rowLength) => KvRowType(KvCacheType, rowLength);

    /// <summary>
    /// <paramref name="requested"/>, or f16 when it is block-quantized and rows of <paramref name="rowLength"/> values are not a
    /// whole number of blocks.
    /// </summary>
    public static Tensors.DataType KvRowType(Tensors.DataType requested, long rowLength)
        => requested.BlockSize > 1 && rowLength % requested.BlockSize != 0 ? Tensors.DataType.F16 : requested;

    /// <summary>Returns a copy of these options with another <see cref="ContextLength"/>.</summary>
    public AdapterOptions WithContext(int contextLength) => Copy(KvCacheType, RequireKvCacheType, contextLength, RecurrentStateType, ConvWindowType, Dimensions);

    /// <summary>Returns a copy of these options with other <see cref="Dimensions"/>.</summary>
    /// <param name="dimensions">The sizes by name.</param>
    public AdapterOptions WithDimensions(IReadOnlyDictionary<string, long> dimensions) => Copy(KvCacheType, RequireKvCacheType, ContextLength, RecurrentStateType, ConvWindowType, dimensions);

    /// <summary>
    /// The copy a load passes to the adapter: these options with the load's KV cache type, context length, recurrent state type and
    /// convolution window type.
    /// </summary>
    internal AdapterOptions ForLoad(Tensors.DataType kvCacheType, bool requireKvCacheType, int contextLength, Tensors.DataType recurrentStateType,
        Tensors.DataType? convWindowType)
        => Copy(kvCacheType, requireKvCacheType, contextLength, recurrentStateType, convWindowType, Dimensions);

    private AdapterOptions Copy(Tensors.DataType kvCacheType, bool requireKvCacheType, int contextLength, Tensors.DataType recurrentStateType,
        Tensors.DataType? convWindowType, IReadOnlyDictionary<string, long> dimensions) => new()
    {
        KvCacheType = kvCacheType, IncludeAuxiliaryGraphs = IncludeAuxiliaryGraphs, ContextLength = contextLength,
        EmbeddingPooling = EmbeddingPooling, EmbeddingNormalize = EmbeddingNormalize, OptimizeGraphs = OptimizeGraphs, DisabledGraphPasses = DisabledGraphPasses,
        RecurrentStateType = recurrentStateType, ConvWindowType = convWindowType == recurrentStateType ? null : convWindowType, Dimensions = dimensions, RequireKvCacheType = requireKvCacheType, PackageGraphs = PackageGraphs,
    };
}
