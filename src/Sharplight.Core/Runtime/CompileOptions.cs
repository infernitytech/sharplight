namespace Sharplight.Runtime;

/// <summary>Bounds for compilation: buffers are sized for the maximum and kernels specialized.</summary>
public sealed class CompileOptions
{
    /// <summary>Maximum tokens per execution (bound for the symbolic token dimension <c>T</c>).</summary>
    public long MaxTokens { get; init; } = 512;
    /// <summary>Context length (bound for the <c>ctx</c> symbol of caches).</summary>
    public long ContextLength { get; init; } = 4096;
    /// <summary>Additional symbol bounds.</summary>
    public IReadOnlyDictionary<string, long> SymbolBounds { get; init; } = new Dictionary<string, long>();
    /// <summary>
    /// Device features (<see cref="DeviceFeatures"/>) this compilation must not use, on top of the
    /// device-level disables — e.g. to A/B test or work around a driver bug for one model.
    /// </summary>
    public IReadOnlySet<string> DisabledFeatures { get; init; } = new HashSet<string>();

    /// <summary>
    /// Allow kernels to compute f32-weight ops at reduced precision (e.g. f16 tensor-core matmuls with
    /// f32 accumulation). Ops on f16/bf16/quantized weights may always use such paths, since their
    /// error is below the weights' own precision.
    /// </summary>
    public bool AllowReducedPrecision { get; init; }

    /// <summary>
    /// The format of the activations entering the products of the kernels that <see cref="AllowReducedPrecision"/> lets compute in 16
    /// bits (default: <see cref="ActivationPrecision.Half"/>). <see cref="ActivationPrecision.BFloat16"/> is for graphs whose activations
    /// exceed f16's range (measured with <see cref="ActivationRangeProbe"/>). Without reduced precision it has no effect.
    /// </summary>
    public ActivationPrecision ActivationPrecision { get; init; }

    /// <summary>
    /// Allow f32-weight matmuls on f16 tensor cores in the error-compensated split form (default: true): each row of the
    /// activations and of the weights is scaled by a power of two, each value becomes an f16 hi part plus an f16 lo part, and
    /// each product is hi·hi + hi·lo + lo·hi, summed in f32. The scaling keeps both parts in f16's normal range, so the pair
    /// holds 22-23 significant bits of every value, and the error against an f64 reference is at or below that of the f32
    /// SIMT GEMM. Set to false to keep f32 matmuls on the SIMT GEMM. Ignored where <see cref="AllowReducedPrecision"/>
    /// already permits plain f16 products, and on devices without f16 matrix products (<see cref="DeviceFeatures.MatrixF16"/>).
    /// </summary>
    public bool SplitHalfMatMul { get; init; } = true;

    /// <summary>
    /// Precision of the products in f32-weight matmuls, convolutions and attention (default: <see cref="MatrixPrecision.Strict"/>,
    /// or the value of the environment variable <c>SHARPLIGHT_MATRIX_PRECISION</c> = <c>strict</c> | <c>fast</c>, see
    /// <see cref="MatrixPrecisionFromEnvironment"/>). <see cref="MatrixPrecision.Fast"/> is an opt-in that trades accuracy for
    /// speed like TF32. <see cref="AllowReducedPrecision"/>, where set, takes precedence for the kernels it covers.
    /// </summary>
    public MatrixPrecision MatrixPrecision { get; init; } = MatrixPrecisionFromEnvironment();

    /// <summary>
    /// The matrix precision selected by the environment variable <c>SHARPLIGHT_MATRIX_PRECISION</c> (<c>fast</c> or
    /// <c>strict</c>, case-insensitive); <see cref="MatrixPrecision.Strict"/> when it is unset or holds another value.
    /// </summary>
    public static MatrixPrecision MatrixPrecisionFromEnvironment()
        => string.Equals(Environment.GetEnvironmentVariable("SHARPLIGHT_MATRIX_PRECISION"), "fast", StringComparison.OrdinalIgnoreCase)
            ? MatrixPrecision.Fast : MatrixPrecision.Strict;

    /// <summary>
    /// Steps of up to this many activation rows compute every row bit-identically to a step of that row alone (0: no such
    /// guarantee). Speculative decoding needs it for its verification rows (the pending token plus drafts of one sequence):
    /// greedy output then equals decoding without speculation. Matmuls and decode attention run their single-row arithmetic
    /// for these rows instead of the faster batched kernels (integer-dot or tensor-core matvecs with quantized or f16
    /// activations, fewer key splits). Backends honor it up to their matrix-vector range (8 rows on Vulkan).
    /// </summary>
    public long RowInvariantRows { get; init; }

    /// <summary>
    /// Whether single-row products on Q8_0 weights stay on the f32 matvec, exact in the activations (true), or take the integer-dot
    /// matvec on q8_1-quantized activations like the other block and K-quant formats (false; llama.cpp's MMVQ form). Null (default):
    /// the backend's choice (#157) — Vulkan (SPIR-V) compiles take the int-dot matvec, where row-invariant speculative verification
    /// (<see cref="RowInvariantRows"/>) then keeps every verification row on its single-row layout and runs at int-dot speed (NVIDIA's
    /// Vulkan driver runs the f32 split-K matvec slowly at 2-4 columns); CUDA and the other backends keep the f32 matvec, which is
    /// faster for single rows there. The 8-bit activations move logits by about 0.1-0.2, so the two forms give different greedy output.
    /// </summary>
    public bool? ExactSingleRowActivations { get; init; }

    /// <summary>
    /// Overrides of the backends' choice of prefill matmul kernels (int8 GEMM formats, workgroup-matrix GEMM), for A/B measurements and tests.
    /// Null (default): the backends' tuned defaults.
    /// </summary>
    public MatMulKernelOptions? MatMulKernels { get; init; }

    /// <summary>
    /// Compilation cache to use on a device (kernel binaries, pipeline caches): consulted before compiling and
    /// filled with everything the compilation used. Null = the provider's own per-user caches only.
    /// </summary>
    public Func<IComputeDevice, ICompilationCache?>? CacheFor { get; init; }

    /// <summary>
    /// Receives progress of the compilation: placement (<see cref="LoadStage.Placing"/>), kernel compilation and pipeline
    /// creation or op lowering (<see cref="LoadStage.Compiling"/>, with cache hits) and weight upload
    /// (<see cref="LoadStage.Uploading"/>), counted over all segments. Reports may come from worker threads. Null = no reports.
    /// </summary>
    public IProgress<LoadProgress>? Progress { get; init; }

    /// <summary>
    /// Cancels the compilation between segments, kernels and weight uploads; a cancelled compilation throws
    /// <see cref="OperationCanceledException"/> after releasing what it allocated.
    /// </summary>
    public CancellationToken CancellationToken { get; init; }

    /// <summary>
    /// Weight buffers shared with other compilations of the same model source (null: this compilation uploads its own copy of
    /// every weight). Devices that support it (<see cref="IComputeDevice.SharesWeights"/>) reuse buffers another compiled model
    /// on the same device already holds, e.g. a draft head reusing the decoder's embedding and LM head.
    /// </summary>
    public SharedWeights? SharedWeights { get; init; }

    /// <summary>
    /// Identifies the compiled graph a segment belongs to (set by <see cref="CompiledModel.Compile"/>, one object per graph): the segments
    /// compiled with the same scope on one device hold a single buffer per state, so nodes of a state that the placement splits into several
    /// segments of that device (other devices' nodes between them) see the same state. Null: every segment keeps its own states.
    /// </summary>
    public object? StateScope { get; init; }

    /// <summary>
    /// Whether the segment streams its weights instead of keeping them on the device: providers that support it
    /// (<see cref="IComputeDevice.StreamsWeights"/>) give the weight buffers of the streamed segments of one graph (<see cref="StateScope"/>)
    /// on a device the same memory and copy the weights in at every execution. <see cref="CompiledModel"/> compiles routed experts that the
    /// placement put on the CPU so for the GPU as well, and runs that copy for large batches (prefill).
    /// </summary>
    public bool StreamWeights { get; init; }

    /// <summary>
    /// With <see cref="StreamWeights"/>: which of the graph's streamed-weight memories the segment uses (0 or 1, see
    /// <see cref="PlacementOptions.StreamBuffers"/>); segments with different buffers can copy at the same time.
    /// </summary>
    public int StreamBuffer { get; init; }

    /// <summary>
    /// With <see cref="StreamWeights"/>, greater than 0: the segment holds only this many experts of each expert-indexed weight bank (the routed
    /// experts' <c>MatMulId</c> weights, [experts, ...]) and copies in, at every execution, just the experts its rows select: the provider
    /// rewrites the expert ids input to the slots it copied them to. Ids of -1 select no expert (the item's products are zero). Providers that
    /// support it compile such segments for few rows (decode), where a pass reads a few experts of a layer; others throw
    /// <see cref="NotSupportedException"/>. <see cref="CompiledModel"/> uses it to run part of a CPU layer's experts on the GPU.
    /// </summary>
    public int SparseExpertSlots { get; init; }

    /// <summary>
    /// The store of the model's routed experts left on disk (<see cref="Experts.ExpertStore"/>), shared by every compilation of the model, or null.
    /// When the placement leaves the experts the CPU runs on disk, it registers their weights here and the CPU reads the experts a pass
    /// selects into the store's cache instead of addressing the memory-mapped file.
    /// </summary>
    public Experts.ExpertStore? DiskExperts { get; init; }

    /// <summary>Features a compilation on <paramref name="device"/> may use.</summary>
    public IReadOnlySet<string> FeaturesFor(IComputeDevice device) => DeviceFeatures.Effective(device.EnabledFeatures, DisabledFeatures);

    /// <summary>
    /// Upper bound of a symbolic dimension: <see cref="MaxTokens"/> for the token symbol, <see cref="ContextLength"/> for the context symbol, otherwise from
    /// <see cref="SymbolBounds"/>. An expression (<c>12*N</c>) is bounded through the bounds of its symbols (<see cref="Tensors.SymbolicExpression.UpperBound"/>).
    /// </summary>
    /// <param name="symbol">Symbol name or expression text.</param>
    /// <exception cref="InvalidOperationException">No bound is known for a symbol.</exception>
    public long Bound(string symbol) => symbol switch
    {
        Models.WellKnown.TokenSymbol => MaxTokens,
        Models.WellKnown.ContextSymbol => ContextLength,
        _ when SymbolBounds.TryGetValue(symbol, out var v) => v,
        Models.WellKnown.LookaheadSymbol => MaxTokens,
        _ when !Tensors.SymbolicExpression.IsSymbolName(symbol) => Tensors.SymbolicExpression.Parse(symbol).UpperBound(Bound),
        _ => throw new InvalidOperationException($"No bound for symbol '{symbol}'."),
    };

    /// <summary>Whether <see cref="Bound"/> knows a bound for the symbol or for every symbol of the expression.</summary>
    public bool HasBound(string symbol) => symbol is Models.WellKnown.TokenSymbol or Models.WellKnown.ContextSymbol or Models.WellKnown.LookaheadSymbol || SymbolBounds.ContainsKey(symbol)
        || (!Tensors.SymbolicExpression.IsSymbolName(symbol) && Tensors.SymbolicExpression.Parse(symbol).Atoms().All(HasBound));

    /// <summary>A copy with additional symbol bounds (existing bounds of the same symbols are replaced).</summary>
    internal CompileOptions WithSymbolBounds(IEnumerable<KeyValuePair<string, long>> bounds)
    {
        var merged = new Dictionary<string, long>(SymbolBounds, StringComparer.Ordinal);
        foreach (var (k, v) in bounds)
        {
            merged[k] = v;
        }

        return Copy(merged, Progress);
    }

    /// <summary>
    /// A copy that additionally disables <paramref name="features"/> (<see cref="DeviceFeatures"/> names): what a provider compiles a
    /// segment with again when the kernels of an optional feature fail on the device, so that their portable fallbacks run instead.
    /// </summary>
    /// <param name="features">The features to disable as well.</param>
    /// <returns>The copy.</returns>
    public CompileOptions WithDisabledFeatures(IEnumerable<string> features)
    {
        ArgumentNullException.ThrowIfNull(features);
        return Copy(SymbolBounds, Progress, disabledFeatures: new HashSet<string>(DisabledFeatures.Concat(features)));
    }

    /// <summary>A copy reporting to <paramref name="progress"/>.</summary>
    internal CompileOptions WithProgress(IProgress<LoadProgress>? progress) => Copy(SymbolBounds, progress);

    /// <summary>A copy with the state scope <paramref name="scope"/>.</summary>
    internal CompileOptions WithStateScope(object scope) => Copy(SymbolBounds, Progress, scope);

    /// <summary>A copy that streams its weights (<see cref="StreamWeights"/>) through the streamed-weight memory <paramref name="buffer"/>.</summary>
    internal CompileOptions WithStreamedWeights(int buffer) => Copy(SymbolBounds, Progress, streamWeights: true, streamBuffer: buffer);

    /// <summary>
    /// A copy for passes of up to <paramref name="maxTokens"/> rows that streams the selected experts only (<see cref="SparseExpertSlots"/> =
    /// <paramref name="slots"/>).
    /// </summary>
    internal CompileOptions WithSparseExperts(long maxTokens, int slots)
    {
        var copy = Copy(SymbolBounds, Progress, streamWeights: true, streamBuffer: 0);
        return new CompileOptions
        {
            MaxTokens = maxTokens,
            ContextLength = copy.ContextLength,
            SymbolBounds = copy.SymbolBounds,
            DisabledFeatures = copy.DisabledFeatures,
            AllowReducedPrecision = copy.AllowReducedPrecision,
            ActivationPrecision = copy.ActivationPrecision,
            SplitHalfMatMul = copy.SplitHalfMatMul,
            MatrixPrecision = copy.MatrixPrecision,
            RowInvariantRows = copy.RowInvariantRows,
            ExactSingleRowActivations = copy.ExactSingleRowActivations,
            MatMulKernels = copy.MatMulKernels,
            CacheFor = copy.CacheFor,
            Progress = copy.Progress,
            CancellationToken = copy.CancellationToken,
            SharedWeights = copy.SharedWeights,
            StateScope = copy.StateScope,
            StreamWeights = true,
            StreamBuffer = 0,
            SparseExpertSlots = slots,
            DiskExperts = copy.DiskExperts,
        };
    }

    private CompileOptions Copy(IReadOnlyDictionary<string, long> symbolBounds, IProgress<LoadProgress>? progress, object? stateScope = null,
        IReadOnlySet<string>? disabledFeatures = null, bool? streamWeights = null, int? streamBuffer = null) => new()
    {
        MaxTokens = MaxTokens,
        ContextLength = ContextLength,
        SymbolBounds = symbolBounds,
        DisabledFeatures = disabledFeatures ?? DisabledFeatures,
        AllowReducedPrecision = AllowReducedPrecision,
        ActivationPrecision = ActivationPrecision,
        SplitHalfMatMul = SplitHalfMatMul,
        MatrixPrecision = MatrixPrecision,
        RowInvariantRows = RowInvariantRows,
        ExactSingleRowActivations = ExactSingleRowActivations,
        MatMulKernels = MatMulKernels,
        CacheFor = CacheFor,
        Progress = progress,
        CancellationToken = CancellationToken,
        SharedWeights = SharedWeights,
        StateScope = stateScope ?? StateScope,
        StreamWeights = streamWeights ?? StreamWeights,
        StreamBuffer = streamBuffer ?? StreamBuffer,
        SparseExpertSlots = SparseExpertSlots,
        DiskExperts = DiskExperts,
    };
}
