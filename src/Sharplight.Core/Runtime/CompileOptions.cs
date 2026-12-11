namespace Sharplight.Runtime;

/// <summary>Bounds for compilation: buffers are sized for the maximum and kernels specialized.</summary>
public sealed record CompileOptions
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
    /// Whether kernels may compute f32-weight ops at reduced precision (<see cref="MatrixPrecision"/> is <see cref="Runtime.MatrixPrecision.Reduced"/>):
    /// e.g. f16 tensor-core matmuls with f32 accumulation. Ops on f16/bf16/quantized weights may always use such paths, since their error is
    /// below the weights' own precision (f16 / bf16 weights: unless <see cref="MatrixPrecision"/> is <see cref="Runtime.MatrixPrecision.Full"/>).
    /// </summary>
    internal bool AllowReducedPrecision => MatrixPrecision == MatrixPrecision.Reduced;

    /// <summary>
    /// The format of the activations entering the products of the kernels that <see cref="Runtime.MatrixPrecision.Reduced"/> lets compute in 16
    /// bits (default: <see cref="ActivationPrecision.Half"/>). <see cref="ActivationPrecision.BFloat16"/> is for graphs whose activations
    /// exceed f16's range (measured with <see cref="ActivationRangeProbe"/>). Without reduced precision it has no effect.
    /// </summary>
    public ActivationPrecision ActivationPrecision { get; init; }

    /// <summary>
    /// Allow f32-weight matmuls on f16 tensor cores in the error-compensated split form (default: true): each row of the
    /// activations and of the weights is scaled by a power of two, each value becomes an f16 hi part plus an f16 lo part, and
    /// each product is hi·hi + hi·lo + lo·hi, summed in f32. The scaling keeps both parts in f16's normal range, so the pair
    /// holds 22-23 significant bits of every value, and the error against an f64 reference is at or below that of the f32
    /// SIMT GEMM. Set to false to keep f32 matmuls on the SIMT GEMM. A kernel choice inside <see cref="Runtime.MatrixPrecision.Strict"/> (and
    /// <see cref="Runtime.MatrixPrecision.Full"/>): ignored at <see cref="Runtime.MatrixPrecision.Fast"/> and <see cref="Runtime.MatrixPrecision.Reduced"/>,
    /// which use one f16 product, and on devices without f16 matrix products (<see cref="DeviceFeatures.MatrixF16"/>) other than Apple GPUs
    /// with Metal 4 tensor operations (<see cref="DeviceFeatures.MatrixTensorOps"/>), where f32 weights take the split form too. Not a load option.
    /// </summary>
    public bool SplitHalfMatMul { get; init; } = true;

    /// <summary>
    /// Precision of the products in f32-weight matmuls, convolutions and attention (default: <see cref="MatrixPrecision.Strict"/>).
    /// <see cref="MatrixPrecision.Fast"/> is an opt-in that trades accuracy for speed like TF32, <see cref="MatrixPrecision.Reduced"/> one that
    /// trades more (plain f16 products); <see cref="MatrixPrecision.Full"/> keeps f32-accurate activations for f16 / bf16 weights too.
    /// <see cref="CompiledModel.Compile"/> applies the feature toggle <c>SHARPLIGHT_MATRIX_PRECISION</c> = <c>strict</c> | <c>fast</c> |
    /// <c>full</c> | <c>reduced</c> over it (a process-wide override for measurements).
    /// </summary>
    public MatrixPrecision MatrixPrecision { get; init; }

    /// <summary>
    /// Receives the compilation's timing and memory lines (placement retries, device memory after compiling, weight warm-up), or null (default)
    /// for none unless the feature toggle <c>SHARPLIGHT_LOAD_TIMING=1</c> sends them to standard error. Loads set it from
    /// <see cref="Tasks.TaskLoadOptions.LoadTiming"/>.
    /// </summary>
    public Action<string>? TimingLog { get; init; }

    /// <summary>
    /// Whether memory-mapped weights are read ahead of their upload on background threads, where the host has the memory (default true; the
    /// feature toggle <c>SHARPLIGHT_WEIGHT_WARMUP=0|1</c> overrides it). Loads set it from <see cref="Tasks.TaskLoadOptions.WeightWarmup"/>.
    /// </summary>
    public bool WeightWarmup { get; init; } = true;

    /// <summary>Where the compilation writes its timing lines: <see cref="TimingLog"/>, or standard error when <c>SHARPLIGHT_LOAD_TIMING</c> is on.</summary>
    internal Action<string>? EffectiveTimingLog => TimingLog ?? (ProcessOverrides.LoadTiming == true ? Console.Error.WriteLine : null);

    /// <summary>Whether the compilation warms up mapped weights: <see cref="WeightWarmup"/> unless <c>SHARPLIGHT_WEIGHT_WARMUP</c> overrides it.</summary>
    internal bool EffectiveWeightWarmup => ProcessOverrides.WeightWarmup ?? WeightWarmup;

    /// <summary>
    /// Whether the compiled model times every segment's runs (host time per run; device, submit and wait times where the provider reports them)
    /// for <see cref="CompiledModel.TakeSegmentTimings"/>; a little host work per segment and run. Default false; the feature toggle
    /// <c>SHARPLIGHT_SEGMENT_TIMING=1|0</c> overrides it for measurements.
    /// </summary>
    public bool SegmentTiming { get; init; }

    /// <summary>
    /// Steps of up to this many activation rows compute every row bit-identically to a step of that row alone (0: no such
    /// guarantee). Speculative decoding needs it for its verification rows (the pending token plus drafts of one sequence):
    /// greedy output then equals decoding without speculation. Matmuls and decode attention run their single-row arithmetic
    /// for these rows instead of the faster batched kernels (integer-dot or tensor-core matvecs with quantized or f16
    /// activations, fewer key splits). Backends honor it up to their matrix-vector range (8 rows on Vulkan).
    /// The GPU lowerings compile both forms and choose per step (#794): steps binding <see cref="Models.WellKnown.RowInvariantStepSymbol"/>
    /// to 0 (a speculative decoder's prompt chunks and plain decode rows) run the kernels of a compile without this option, so they equal a
    /// session's; steps binding 1 or nothing take the row-invariant ones (<c>SHARPLIGHT_ROW_INVARIANT_STEPS=0</c>: the latter for every step).
    /// </summary>
    public long RowInvariantRows { get; init; }

    /// <summary>
    /// Whether multi-sequence steps choose their forms per sequence instead of per step (batch-invariant serving, #1453), so that a sequence's
    /// logits do not depend on what else the step holds: causal attention takes its kernel per run (runs shorter than
    /// <see cref="BatchInvariantFlashRunRows"/> rows on split-K decoding, whose key ranges follow each row's own keys, longer runs on flash
    /// attention; CUDA, where the hand-written flash kernel serves the attention). Off by default: a step's forms then follow its whole batch.
    /// Dense matmuls of 16-bit, Q8_0 and K-quant weights take one GEMM form with one K split at every row count (CUDA, #1471), block-scaled
    /// FP8 products the hand-written FP8 GEMM from one row without split-K (#1472; see <c>LlmLoadOptions.BatchInvariant</c>).
    /// </summary>
    public bool BatchInvariant { get; init; }

    /// <summary>
    /// Rows from which a run of a <see cref="BatchInvariant"/> multi-sequence step takes flash attention; shorter runs take split-K decoding.
    /// A run's form follows its own rows, so the serving decoder never pads a run shorter than this into a longer one (shape buckets).
    /// </summary>
    public const int BatchInvariantFlashRunRows = 16;

    /// <summary>
    /// Whether single-row products on Q8_0 weights stay on the f32 matvec, exact in the activations (true), or take the integer-dot
    /// matvec on q8_1-quantized activations like the other block and K-quant formats (false; llama.cpp's MMVQ form). Null (default):
    /// the backend's choice (#157) — Vulkan (SPIR-V) compiles take the int-dot matvec, where row-invariant speculative verification
    /// (<see cref="RowInvariantRows"/>) then keeps every verification row on its single-row layout and runs at int-dot speed (NVIDIA's
    /// Vulkan driver runs the f32 split-K matvec slowly at 2-4 columns); CUDA and the other backends keep the f32 matvec, which is
    /// faster for single rows there. On Metal the choice covers the K-quant and block formats too (#816): their single rows on the int-dot
    /// matvec would keep row-invariant verification rows on it, which Apple's compiler makes 10-30x slower from 4 columns (Llama-3.1-8B
    /// Q4_K_M, 8 verification rows: 278 ms against 79 ms on the f32 matvec), while the f32 matvec costs single rows 1.5-2.4 %.
    /// The 8-bit activations move logits by about 0.1-0.2, so the two forms give different greedy output. Independent of
    /// <see cref="MatrixPrecision"/>, which decides f32-weight and weight-only-format products.
    /// </summary>
    public bool? ExactSingleRowActivations { get; init; }

    /// <summary>
    /// Overrides of the backends' choice of prefill matmul kernels (int8 GEMM formats, workgroup-matrix GEMM), for A/B measurements and tests.
    /// Null (default): the backends' tuned defaults.
    /// </summary>
    public MatMulKernelOptions? MatMulKernels { get; init; }

    /// <summary>
    /// Overrides of the performance defaults that trade a little precision for speed (bf16 residual stream, bf16 intermediate stores, fused
    /// attention gate; #1966). Default: <see cref="PerformanceOptions.Default"/>, every choice left to the engine. Loads set it from
    /// <see cref="Tasks.TaskLoadOptions.Performance"/>.
    /// </summary>
    public PerformanceOptions Performance { get; init; } = PerformanceOptions.Default;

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
    /// The memory the graph's segments on this device share for the values that cross them (set by <see cref="CompiledModel.Compile"/> for
    /// devices with <see cref="IComputeDevice.SharedSegmentIoCopies"/> &gt; 0), or null: every segment has its own input and output buffers.
    /// </summary>
    internal SegmentIoPlan? SegmentIo { get; init; }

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
    /// With <see cref="StreamWeights"/>: the sizes of the weights, largest first, that the streamed segments of the graph need at most (the
    /// n-th entry covers every segment's n-th largest weight). Providers allocate the streamed-weight memories with them, so that banks of
    /// different sizes share one set of buffers whatever the order the segments compile in. Empty: the segment's own sizes.
    /// </summary>
    public IReadOnlyList<long> StreamedWeightSizes { get; init; } = [];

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
        Models.WellKnown.PrunedSymbol => MaxTokens,
        Models.WellKnown.PrunedLookaheadSymbol => MaxTokens,
        Models.WellKnown.RowInvariantStepSymbol => 1,
        Models.WellKnown.EmptyRunsStepSymbol => 1,
        Models.WellKnown.ShortRunsStepSymbol => 1,
        Models.WellKnown.ShortContextStepSymbol => 1,
        _ when !Tensors.SymbolicExpression.IsSymbolName(symbol) => Tensors.SymbolicExpression.Parse(symbol).UpperBound(Bound),
        _ => throw new InvalidOperationException($"No bound for symbol '{symbol}'."),
    };

    /// <summary>Whether <see cref="Bound"/> knows a bound for the symbol or for every symbol of the expression.</summary>
    public bool HasBound(string symbol) => symbol is Models.WellKnown.TokenSymbol or Models.WellKnown.ContextSymbol or Models.WellKnown.LookaheadSymbol or Models.WellKnown.PrunedSymbol
                                                 or Models.WellKnown.PrunedLookaheadSymbol
                                                 or Models.WellKnown.RowInvariantStepSymbol or Models.WellKnown.EmptyRunsStepSymbol
                                                 or Models.WellKnown.ShortRunsStepSymbol or Models.WellKnown.ShortContextStepSymbol || SymbolBounds.ContainsKey(symbol)
        || (!Tensors.SymbolicExpression.IsSymbolName(symbol) && Tensors.SymbolicExpression.Parse(symbol).Atoms().All(HasBound));

    /// <summary>A copy with additional symbol bounds (existing bounds of the same symbols are replaced).</summary>
    internal CompileOptions WithSymbolBounds(IEnumerable<KeyValuePair<string, long>> bounds)
    {
        var merged = new Dictionary<string, long>(SymbolBounds, StringComparer.Ordinal);
        foreach (var (k, v) in bounds)
        {
            merged[k] = v;
        }

        return this with { SymbolBounds = merged };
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
        return this with { DisabledFeatures = new HashSet<string>(DisabledFeatures.Concat(features)) };
    }

    /// <summary>A copy reporting to <paramref name="progress"/>.</summary>
    internal CompileOptions WithProgress(IProgress<LoadProgress>? progress) => this with { Progress = progress };

    /// <summary>A copy with the state scope <paramref name="scope"/>.</summary>
    internal CompileOptions WithStateScope(object scope) => this with { StateScope = scope };

    /// <summary>A copy that streams its weights (<see cref="StreamWeights"/>) through the streamed-weight memory <paramref name="buffer"/>.</summary>
    internal CompileOptions WithStreamedWeights(int buffer) => this with { StreamWeights = true, StreamBuffer = buffer };

    /// <summary>
    /// A copy for passes of up to <paramref name="maxTokens"/> rows that streams the selected experts only (<see cref="SparseExpertSlots"/> =
    /// <paramref name="slots"/>).
    /// </summary>
    internal CompileOptions WithSparseExperts(long maxTokens, int slots)
        => this with { MaxTokens = maxTokens, StreamWeights = true, StreamBuffer = 0, SparseExpertSlots = slots };
}
