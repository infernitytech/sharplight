using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

/// <summary>Target and device capabilities that <see cref="GraphLowerer"/> specializes kernels for.</summary>
internal sealed record LoweringOptions
{
    /// <summary>Code generation target.</summary>
    public ShaderTarget Target { get; init; } = ShaderTarget.SpirV;
    /// <summary>Lanes per subgroup of the device.</summary>
    public int SubgroupSize { get; init; } = 32;
    /// <summary>Shared (workgroup) memory per workgroup in bytes.</summary>
    public long MaxSharedMemory { get; init; } = 32768;
    /// <summary>
    /// Most threads of one workgroup on the device (Vulkan: <c>maxComputeWorkGroupInvocations</c>, at least 256). Kernels with larger
    /// workgroups shrink to it. Metal's limit also falls with a pipeline's registers, so kernels cap their workgroups there themselves.
    /// </summary>
    public int MaxWorkgroupThreads { get; init; } = 1024;
    /// <summary>
    /// Effective device features (<see cref="DeviceFeatures"/>) the generated code may use. Every
    /// feature-specific kernel has a portable fallback used when its feature is absent.
    /// </summary>
    public IReadOnlySet<string> Features { get; init; } = new HashSet<string>();
    /// <summary>True when <paramref name="feature"/> (a <see cref="DeviceFeatures"/> name) is available.</summary>
    public bool Has(string feature) => Features.Contains(feature);
    /// <summary>See <see cref="DeviceInfo.SubmissionBudgetMs"/>: when > 0, single dispatches whose work grows with the batch (attention) are sliced to about this duration.</summary>
    public double SubmissionBudgetMs { get; init; }
    /// <summary>See <see cref="DeviceInfo.ConcurrentWorkgroups"/>: workgroups the device runs at once, 0 = unknown (a large GPU).</summary>
    public int ConcurrentWorkgroups { get; init; }
    /// <summary>
    /// Compute units of the device (NVIDIA SMs, AMD CUs), 0 = unknown. Sizes the K splits of the tensor-core GEMMs: a device with
    /// fewer units fills its waves with fewer tiles, and a split it does not need only adds partial sums and a reduction.
    /// </summary>
    public int ComputeUnits { get; init; }
    /// <summary>
    /// GPU cores of an Apple GPU (Metal: the IORegistry's <c>gpu-core-count</c>), 0 = unknown or another provider. Unlike
    /// <see cref="ComputeUnits"/> it only sizes the key ranges of the decode attention (<c>GraphLowerer.WaveDecodeWorkgroups</c>) and of
    /// bidirectional flash attention on 8x8 fragments (<c>GraphLowerer.MetalFlashKeySplits</c>).
    /// </summary>
    public int GpuCores { get; init; }
    /// <summary>
    /// True (default) when workgroups of one dispatch can hand results to each other through device-scope fences and atomics (a
    /// workgroup publishes partial results, the last one to arrive acquires and merges them). False on Metal, whose memory model
    /// only has relaxed atomics and threadgroup-scope barriers within a dispatch, and on Vulkan devices without device scope in the
    /// Vulkan memory model: kernels then merge in a separate launch. Exception: split-K decode attention, whose hand-off uses
    /// <c>XWG_FENCE</c>, merges in place on Metal with <see cref="DeviceFeatures.CoherentDeviceMemory"/> (#934).
    /// </summary>
    public bool CrossWorkgroupFences { get; init; } = true;
    /// <summary>
    /// True when the target requires vector loads and stores to be aligned to the vector's size (CUDA: a 16-byte <c>uint4</c> load from an
    /// 8-byte aligned address faults with "misaligned address"). False (default) for SPIR-V and MSL, whose pointer accesses only assume the
    /// element alignment. Kernels whose row strides would misalign their vector accesses are then not chosen for such shapes.
    /// </summary>
    public bool AlignedVectorAccess { get; init; }
    /// <summary>
    /// True when the device runs every launch after the previous one has finished (WebGPU: each dispatch of a pass sees the storage
    /// writes of the one before). Sibling matmuls then gain nothing from separate split-K scratch buffers (#2291: 48-60 MiB per segment
    /// for SmolLM2-135M / Qwen3-0.6B at 512 rows), so the split-K partials are a scratch allocation of the activation arena, held for
    /// the unit that uses them (<c>GraphLowerer.SplitScratch</c>, #2453). False (default): three buffers in rotation, so a backend
    /// that runs launches by their conflicts can overlap sibling matmuls.
    /// </summary>
    public bool OrdersEveryDispatch { get; init; }
    /// <summary>
    /// Bytes of sibling output cells (#2460; 0, the default: none): the outputs of the units of a dependency level that holds several go
    /// to buffers of their own instead of the activation arena (<c>GraphLowerer.SiblingCells</c>), up to this many bytes in all. WebGPU
    /// sets it: wgpu orders two dispatches whenever one binds a buffer read-write that the other binds, so sibling launches writing the one
    /// arena never run together.
    /// </summary>
    public long SiblingCellBytes { get; init; }
    /// <summary>The device's choices of the single-row matvecs (#1051; Metal: per GPU family, <c>MetalMatvecTuning</c>).</summary>
    internal MatvecTuning Matvec { get; init; } = MatvecTuning.Default;
    /// <summary>
    /// Keep Q4Z_G32 / Q8Z_G32 weights whose zero points are all the midpoint code (<c>WeightInfo.SymmetricZero</c>: symmetric
    /// compressed-tensors / GPTQ checkpoints) as Q4_0 / Q8_0 blocks, the same values in 10 % / 6 % fewer bytes (<see cref="SymmetricBlockSource"/>,
    /// #1314). Metal sets it (its decode matvecs are bandwidth-bound); CUDA keeps Q4Z_G32 for its native MMQ GEMMs (#1330).
    /// </summary>
    internal bool SymmetricZeroBlocks { get; init; }
    /// <summary>Model-level compile options (symbol bounds, context length, precision policy).</summary>
    public required CompileOptions Compile { get; init; }

    /// <summary>
    /// Also lower the segment under the other arena placement rules where they place anything differently, and attach those launches as
    /// <see cref="KernelProgram.PlacementAlternatives"/> (#608): for a backend that runs launches by their conflicts (CUDA graph edges)
    /// and picks the fastest placement by measurement. Off with <c>SHARPLIGHT_ARENA_ALTERNATIVES=0</c>.
    /// </summary>
    public bool PlacementAlternatives { get; init; }
    /// <summary>Model-level compilation cache for this device (see <see cref="CompileOptions.CacheFor"/>).</summary>
    public Runtime.ICompilationCache? Cache { get; init; }
    /// <summary>
    /// Collects the input statistics of every product (<see cref="DeviceOptions.MatMulInputStatistics"/>): a launch before each MatMul /
    /// MatMulId whose weight the collector accepts sums its f32 activation rows into device buffers (<see cref="KernelProgram.InputStatistics"/>),
    /// and fusions that would leave the f32 rows unwritten (q8_1 / sorted f16 copies read in their place) keep them. Null: none.
    /// </summary>
    public MatMulInputStatistics? MatMulInputStatistics { get; init; }
}
