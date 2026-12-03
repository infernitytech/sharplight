namespace Sharplight.Runtime;

/// <summary>
/// Provider-neutral names of optional device features. A provider maps its own mechanisms onto these
/// (e.g. Vulkan VK_KHR_cooperative_matrix and CUDA tensor cores / mma.sync provide <see cref="MatrixF16"/>, Metal
/// simdgroup_matrix provides <see cref="MatrixF16Small"/>). Hosts can turn any of them off for a device or a single compilation.
/// </summary>
/// <remarks>
/// Diagnostic environment switches of Sharplight.Core:
/// <list type="bullet">
/// <item><c>SHARPLIGHT_DISABLE_FEATURES</c>: comma-separated feature names (or "all") disabled for every device, see <see cref="DisabledByEnvironment"/>.</item>
/// <item><c>SHARPLIGHT_LIMIT_DEVICE_MEMORY</c>, <c>SHARPLIGHT_LIMIT_HOST_VISIBLE_DEVICE_MEMORY</c>, <c>SHARPLIGHT_LIMIT_MAX_ALLOCATION</c>, <c>SHARPLIGHT_LIMIT_PINNED_HOST_MEMORY</c>: process-wide memory caps, see <see cref="DeviceMemoryLimits"/>.</item>
/// <item><c>SHARPLIGHT_SUBMISSION_BUDGET_MS</c>: process-wide override of <see cref="DeviceInfo.SubmissionBudgetMs"/>; read by the providers.</item>
/// </list>
/// </remarks>
public static class DeviceFeatures
{
    /// <summary>Subgroup/warp-level matrix multiply-accumulate on f16 inputs with f32 accumulation (tensor cores).</summary>
    public const string MatrixF16 = "matrix_f16";
    /// <summary>
    /// Subgroup-level matrix multiply-accumulate on 8x8 f16 fragments with f32 accumulation (Metal: simdgroup_matrix, Apple GPUs
    /// from the A14 / M1). The 16x16 fragments the <see cref="MatrixF16"/> kernels are written for are not available, so only the
    /// kernels written for 8x8 fragments use it (the prefill GEMM); the others take their SIMT fallbacks.
    /// </summary>
    public const string MatrixF16Small = "matrix_f16_8x8";
    /// <summary>
    /// Matrix multiply-accumulate on large f16 tiles executed cooperatively by several subgroups through the device's own tensor
    /// operation (Metal 4: <c>mpp::tensor_ops::matmul2d</c> on threadgroup tensors), on GPUs where it runs on dedicated matrix units and
    /// is faster than the <see cref="MatrixF16Small"/> fragments (Apple GPU family 10: M5 / M6 / A19 neural accelerators). The prefill
    /// GEMM on 8x8 fragments then runs its products on it.
    /// </summary>
    public const string MatrixTensorOps = "matrix_tensor_ops";
    /// <summary>Matrix multiply-accumulate on bf16 inputs with f32 accumulation.</summary>
    public const string MatrixBF16 = "matrix_bf16";
    /// <summary>Matrix multiply-accumulate on int8 inputs with int32 accumulation.</summary>
    public const string MatrixInt8 = "matrix_int8";
    /// <summary>
    /// Matrix multiply-accumulate on 8-bit floats (OCP E4M3) with f32 accumulation (Vulkan: VK_EXT_shader_float8 cooperative
    /// matrices with an f8E4m3 x f8E4m3 + f32 shape).
    /// </summary>
    public const string MatrixFp8 = "matrix_fp8";
    /// <summary>
    /// Workgroup-wide f16 matrix multiply-accumulate on large tiles whose operands are loaded straight from memory
    /// by tensor addressing (bounds-clamped slices, transposed views) and decoded on load from block formats
    /// (Vulkan: VK_NV_cooperative_matrix2). Lets the device stage tiles itself instead of the kernel.
    /// </summary>
    public const string MatrixWorkgroup = "matrix_workgroup";
    /// <summary>
    /// The 16x16 f16 subgroup fragments of <see cref="MatrixF16"/> (32-lane subgroups) hold their elements in the layout of
    /// the 16x8x16 MMA instructions: lane l has rows (A) / columns (B) l / 4 and l / 4 + 8 at K positions 2 (l % 4) + {0, 1, 8, 9}.
    /// Kernels can then fill fragments from registers instead of staging them in shared memory. Detected for NVIDIA GPUs;
    /// the kernels that rely on it verify the layout at run time.
    /// </summary>
    public const string MatrixMmaLayout = "matrix_mma_layout";
    /// <summary>Native 16-bit float arithmetic in kernels.</summary>
    public const string Float16 = "fp16";
    /// <summary>Native bfloat16 types in kernels.</summary>
    public const string BFloat16 = "bf16";
    /// <summary>Native 8-bit float types (E4M3 / E5M2) in kernels.</summary>
    public const string Float8 = "fp8";
    /// <summary>Packed int8 dot-product instructions (dp4a-style).</summary>
    public const string IntDot = "int_dot";
    /// <summary>Subgroup/warp collective operations (reductions, shuffles).</summary>
    public const string SubgroupOps = "subgroup_ops";
    /// <summary>
    /// The driver's f32 subgroup sum over a full 32-lane subgroup is known to be the pairwise butterfly over lane offsets 1, 2, 4, 8, 16, and
    /// its compiler's contraction of the split-K matvecs' product sums is known, so kernels may replace such sums with explicit
    /// shuffles without changing a bit (measured: NVIDIA Ada and Blackwell on Vulkan).
    /// </summary>
    public const string SubgroupSumTree = "subgroup_sum_tree";
    /// <summary>
    /// The driver's compiler splits 16-byte vector loads that declare only their element's alignment, and kernels that declare the 16 bytes
    /// are measured to gain (NVIDIA Ada and Blackwell on Vulkan, #517 / #626); which kernels do is up to the lowering.
    /// </summary>
    public const string AlignedVectorLoads = "aligned_vector_loads";
    /// <summary>
    /// With <see cref="AlignedVectorLoads"/>: the E4M3 skinny GEMM declares the 16 bytes too, measured to gain on NVIDIA Blackwell on Vulkan
    /// (#517, benchmarks §287) and to lose 0.4-1.8 % on the RTX 4090 (#626, benchmarks §379).
    /// </summary>
    public const string AlignedSkinnyLoads = "aligned_skinny_loads";
    /// <summary>
    /// The chunked scan's state pass splits its accumulators in registers (<c>REG_SPLIT</c>) on 16-column plans too, not only from 32 columns:
    /// measured faster there (NVIDIA Blackwell on Vulkan, #556, benchmarks §308: state pass -4 ... -15 %; slower on the RTX 4090, §229).
    /// </summary>
    public const string NarrowStateRegisterSplit = "narrow_state_register_split";
    /// <summary>
    /// f16 / bf16 tensor-core products with f32 accumulation run at half the rate of the f16-accumulating ones (NVIDIA GeForce cards;
    /// professional and data-center GPUs run both at full rate). Kernels may then sum small correction terms in f16: the CUDA row form of
    /// the chunked delta rule's state pass sums its cross products in f16 only here (<c>DCR_COR16</c>; RTX 4090 two parts 338 → 269 µs,
    /// while on the RTX PRO 6000 the f32 sums are 6-16 % faster, benchmarks §358).
    /// </summary>
    public const string HalfRateF32Accumulation = "half_rate_f32_accumulation";
    /// <summary>
    /// Workgroups of one dispatch can hand data to each other through coherent device-memory accesses and device-scope fences of the
    /// target language where the backend otherwise has no cross-workgroup fences (Metal: MSL 3.2's <c>coherent(device)</c> and
    /// <c>atomic_thread_fence(..., thread_scope_device)</c>, macOS 15 on). Split-K decode attention then merges its key ranges in the last
    /// workgroup of a row instead of a separate combine launch (#934).
    /// </summary>
    public const string CoherentDeviceMemory = "coherent_device_memory";
    /// <summary>The kernel can pin the subgroup size.</summary>
    public const string SubgroupSizeControl = "subgroup_size_control";
    /// <summary>
    /// Large matrix products of 16-bit float weights (f16, and bf16 stored as f16) run on the vendor's GEMM library where it is faster
    /// than the generated kernels, with the generated tensor-core GEMMs' f16 activations and precision (CUDA: cuBLASLt from the optional
    /// <c>Sharplight.Cuda.Blas</c> package). Reported only when the library is installed; disabling it keeps every product on the
    /// generated kernels.
    /// </summary>
    public const string LibraryGemm = "library_gemm";

    /// <summary>
    /// Large matrix products of block-scaled 8-bit float weights (E4M3 in 128-value scale groups) run on a hand-written GEMM of the
    /// provider instead of the generated tensor-core GEMM (CUDA, compute capability 8.9 and later: a CUDA C++ kernel with
    /// asynchronous copies into a multi-stage ring of dynamic shared memory). Disabling it keeps the generated kernel.
    /// </summary>
    public const string NativeGemmFp8 = "native_gemm_fp8";

    /// <summary>
    /// The device copies tiles of a tensor from device memory into a workgroup's shared memory with one asynchronous instruction
    /// described by a tensor map (CUDA: <c>cp.async.bulk.tensor</c>, compute capability 9.0 and later), completing on shared-memory
    /// barriers. The provider's hand-written GEMMs use it for warp-specialized main loops (a copy warp and computing warps);
    /// disabling it keeps their per-thread asynchronous copies.
    /// </summary>
    public const string TensorCopies = "tensor_copies";

    /// <summary>
    /// The tensor cores multiply E4M3 operands with a power-of-two (UE8M0) scale per 32 values of each row and column applied in the
    /// MMA itself (CUDA: <c>mma.sync ... kind::mxf8f6f4.block_scale</c>, compute capability 12.x). The provider's prompt-sized FP8 GEMM
    /// then accumulates a whole tile in the tensor cores instead of promoting every 128-value block in registers; it needs power-of-two
    /// activation and weight scales, so block-scaled E4M3 weights are requantized at load and activations get power-of-two scales (a
    /// numerics change, on by default where the model has such weights; <see cref="Tasks.TaskLoadOptions.DisabledFeatures"/> and
    /// <c>SHARPLIGHT_FP8_BLOCK_SCALED</c> turn it off). Disabling it keeps the f32 scales and the promoting GEMM.
    /// </summary>
    public const string BlockScaledFp8 = "block_scaled_fp8";

    /// <summary>
    /// The tensor cores multiply E2M1 (4-bit float) operands with an E4M3 scale per 16 values of each row and column applied in the MMA
    /// itself (CUDA: <c>mma.sync ... kind::mxf4nvf4.block_scale</c>, compute capability 12.x with a CUDA 12.9 driver or later). Matrix
    /// products of NVFP4 weights then run on the provider's FP4 GEMM from a few activation rows on, with the activations quantized to
    /// FP4 per 16 values (a numerics change: activations lose precision as in the W4A4 mode of the checkpoints' producers). Disabling it
    /// keeps the integer-dot matvecs and the GEMMs on dequantized weights.
    /// </summary>
    public const string BlockScaledFp4 = "block_scaled_fp4";

    /// <summary>
    /// Warps of a workgroup can hand registers to each other at run time (CUDA: <c>setmaxnreg</c>, in the family-specific PTX of compute
    /// capability 12.x; the CUDA provider reports it only while NVRTC compiles that kernel's machine code, since the driver's
    /// compilation of the PTX drops <c>setmaxnreg</c>). The provider's prompt-sized FP8 GEMM then runs a copy warpgroup on few registers
    /// and its computing warps on 232 instead of the 168 its block size allows. Disabling it keeps the 9-warp form.
    /// </summary>
    public const string RegisterReallocation = "register_reallocation";

    /// <summary>
    /// Large matrix products of 16-bit float weights (f16, and bf16 stored as f16) run on a hand-written f16 tensor-core GEMM of the
    /// provider, with the operands and precision of <see cref="LibraryGemm"/> but without the vendor library (CUDA, compute capability
    /// 8.0 and later); preferred over the library where both exist. Disabling it leaves those products to the library or the
    /// generated GEMMs.
    /// </summary>
    public const string NativeGemmF16 = "native_gemm_f16";

    /// <summary>
    /// The expert-grouped products of a mixture-of-experts layer with MXFP4 expert weights run, for batches with many rows per expert,
    /// on a hand-written grouped GEMM of the provider (asynchronous copies of the raw 4-bit codes into a multi-stage ring of dynamic
    /// shared memory, decoded per tensor-core MMA; CUDA, compute capability 8.0 and later). Disabling it keeps the generated grouped
    /// GEMMs.
    /// </summary>
    public const string NativeGemmMoe = "native_gemm_moe";

    /// <summary>
    /// Matrix products of K-quant weights (Q4_K, Q5_K, Q6_K) at decode batch sizes (17-64 activation rows) run on a hand-written GEMM of
    /// the provider that copies the raw blocks into shared memory and dequantizes each tensor-core MMA's weight fragments in registers
    /// (CUDA, compute capability 8.0 and later). Disabling it keeps the generated GEMMs on dequantized tiles.
    /// </summary>
    public const string NativeGemmKQuant = "native_gemm_kquant";

    /// <summary>
    /// Prompt-sized matrix products of K-quant and Q8_0 weights (Q4_K, Q5_K, Q6_K, Q8_0) run on a hand-written int8 tensor-core GEMM of
    /// the provider: activations quantized to 8 bits per 32 values, weights unpacked to int8 codes, the block scales applied per 32
    /// values in f32 (llama.cpp's MMQ scheme). Set where f16 tensor-core products with f32 accumulation run at half rate and int8 at
    /// four times that (CUDA, GeForce Ada, compute capability 8.9). Disabling it keeps the generated GEMMs on dequantized f16 tiles.
    /// </summary>
    public const string NativeGemmInt8 = "native_gemm_int8";

    /// <summary>
    /// With <see cref="NativeGemmInt8"/>: the hand-written int8 GEMM is preferred over the f16 GEMMs for all four formats from 65
    /// activation rows (GeForce Ada, where f16 products with f32 accumulation run at half rate), and K-quant steps of 5-8 rows keep the
    /// integer-dot matvec instead of the skinny f16 GEMM (benchmarks.md section 218.4). Without it (Blackwell 12.x, f16 at
    /// full rate and int8 at twice that) the int8 GEMM serves Q4_K and Q5_K from 256 rows and Q8_0 from 128 rows for the matmuls of
    /// at least 4096 x 4096; Q6_K and smaller batches keep the f16 GEMMs (RTX PRO 6000, benchmarks.md section 155).
    /// </summary>
    public const string NativeGemmInt8Preferred = "native_gemm_int8_preferred";

    /// <summary>
    /// Causal attention of many queries against an f16 KV cache (prefill, prompt chunks of a serving step) runs on a hand-written
    /// flash-attention kernel of the provider (query fragments, scores, softmax statistics and outputs in registers, key / value
    /// tiles copied asynchronously into a two-stage ring of shared memory; CUDA, compute capability 8.0 and later), including
    /// sliding windows, chunked attention, soft caps, attention sinks and grouped-query heads. Disabling it keeps the generated
    /// flash-attention kernels.
    /// </summary>
    public const string NativeAttention = "native_attention";

    /// <summary>
    /// A step whose launches repeat (the same kernels, grids and arguments, e.g. every decode step of a sequence) is recorded once
    /// into a device-side launch graph and replayed with one submission (CUDA graphs), instead of one host call per launch. Like
    /// <see cref="KernelBinaries"/> it does not change generated code, so it is not part of <see cref="DeviceInfo.Features"/>;
    /// disabling it launches every kernel from the host.
    /// </summary>
    public const string LaunchGraphs = "launch_graphs";

    /// <summary>
    /// A kernel may be launched before the previous one in its stream has finished: it waits for that kernel's completion and memory
    /// itself at its start, so the launch and the setup of its blocks overlap the previous kernel's last blocks (CUDA: programmatic
    /// dependent launch, compute capability 9.0 and later). Like <see cref="LaunchGraphs"/> it is not part of
    /// <see cref="DeviceInfo.Features"/>; disabling it launches every kernel after the previous one has finished.
    /// </summary>
    public const string DependentLaunches = "dependent_launches";

    /// <summary>The device reports a live memory budget / usage that accounts for other processes (Vulkan: VK_EXT_memory_budget); without it memory figures are estimates from our own allocations.</summary>
    public const string MemoryBudget = "memory_budget";

    /// <summary>
    /// The device copies directly from host memory it imports, such as the mapped pages of a weight file (Vulkan:
    /// VK_EXT_external_memory_host; CUDA page-locks the pages instead): streamed and selected expert weights then need no staging copy on
    /// the host. Without it they go through staging memory, and expert passes are not split onto the device. Like <see cref="MemoryBudget"/>
    /// it does not change generated code.
    /// </summary>
    public const string HostMemoryImport = "host_memory_import";

    /// <summary>
    /// The device binds one buffer to several memory allocations (Vulkan: sparseBinding on the compute queue), so a weight may be larger
    /// than the largest allocation. Without it (phones) larger weights are split into row ranges (<see cref="IComputeDevice.LargestWeightBuffer"/>).
    /// Disabling it simulates such a device; it does not change generated code.
    /// </summary>
    public const string SparseBinding = "sparse_binding";

    /// <summary>
    /// The driver exports and imports the compiled form of individual kernels as validated, content-keyed binaries (Vulkan:
    /// VK_KHR_pipeline_binary; Metal: binary archives), used for the device code of precompiled models
    /// (<see cref="IExecutionProvider.CompileDeviceSpecificAsync"/>). Without it a provider falls back to a whole-device cache blob
    /// (Vulkan: the pipeline cache). Like <see cref="MemoryBudget"/> it does not change generated code, so it is not part of
    /// <see cref="DeviceInfo.Features"/> or device profiles.
    /// </summary>
    public const string KernelBinaries = "kernel_binaries";

    /// <summary>
    /// Convolutional networks keep their activations channels-last (NHWC) from one convolution, pooling or elementwise op to
    /// the next, with layout conversions only where other ops read them (CPU: hosts with 256-bit or wider SIMD).
    /// </summary>
    public const string ChannelsLast = "channels_last";

    /// <summary>
    /// Paged KV cache for multi-sequence serving (block tables read by the cache-write and attention kernels) with prefix caching by
    /// block content. Detected per device from the support of the paged kernel forms; disabling it keeps the contiguous per-slot
    /// cache. Like <see cref="MemoryBudget"/> it is not part of <see cref="DeviceInfo.Features"/> (it does not change generated code).
    /// </summary>
    public const string PagedKv = "paged_kv";

    /// <summary>
    /// Window-sized KV caches with the paged cache: caches that only sliding-window attention reads keep the blocks a slot's window still
    /// reaches, in a pool of their own (<see cref="Graph.MultiSequence.WindowedCaches"/>); a single-sequence session runs the one-slot paged
    /// form with a ring of window rows for them (<c>InferenceSession</c>). Disabling it gives them a row per position of the pool (the
    /// context) like every other cache. Not part of <see cref="DeviceInfo.Features"/> (it does not change generated code).
    /// </summary>
    public const string WindowKv = "window_kv";

    /// <summary>Every feature name defined here.</summary>
    public static IReadOnlyList<string> All { get; } = [MemoryBudget, HostMemoryImport, KernelBinaries, ChannelsLast, PagedKv, WindowKv, MatrixF16, MatrixF16Small, MatrixTensorOps, MatrixBF16, MatrixInt8, MatrixFp8, MatrixWorkgroup, MatrixMmaLayout, Float16, BFloat16, Float8, IntDot, SubgroupOps, SubgroupSumTree, AlignedVectorLoads, AlignedSkinnyLoads, SubgroupSizeControl, LibraryGemm, NativeGemmFp8, NativeGemmF16, NativeGemmMoe, NativeGemmKQuant, NativeGemmInt8, NativeGemmInt8Preferred, NativeAttention, TensorCopies, BlockScaledFp8, BlockScaledFp4, RegisterReallocation, LaunchGraphs, DependentLaunches];

    /// <summary>
    /// Features disabled process-wide through the environment variable <c>SHARPLIGHT_DISABLE_FEATURES</c>
    /// (comma-separated names, or "all"), applied on top of the per-device/per-compile options.
    /// </summary>
    internal static IReadOnlySet<string> DisabledByEnvironment { get; } = ParseEnv();

    /// <summary>Effective feature set: detected minus every disable list.</summary>
    public static IReadOnlySet<string> Effective(IReadOnlySet<string> detected, params IEnumerable<string>?[] disabled)
    {
        var set = new HashSet<string>(detected, StringComparer.OrdinalIgnoreCase);
        set.ExceptWith(DisabledByEnvironment);
        foreach (var d in disabled)
        {
            if (d is not null)
            {
                set.ExceptWith(d);
            }
        }

        return set;
    }

    private static HashSet<string> ParseEnv()
    {
        var v = FeatureToggles.Read("SHARPLIGHT_DISABLE_FEATURES");
        var set = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (string.IsNullOrWhiteSpace(v))
        {
            return set;
        }

        foreach (var f in v.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (f.Equals("all", StringComparison.OrdinalIgnoreCase))
            {
                set.UnionWith(All);
            }
            else
            {
                set.Add(f);
            }
        }

        return set;
    }
}
