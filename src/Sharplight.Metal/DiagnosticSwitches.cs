using Sharplight.Runtime;

namespace Sharplight.Metal;

/// <summary>
/// Feature toggles (<see cref="Sharplight.Runtime.FeatureToggles"/>: options objects or environment variables) of the Metal provider (diagnostics and comparisons), read once at startup unless noted:
/// <list type="bullet">
/// <item><c>SHARPLIGHT_MTL_SERIAL=1</c>: encode with a serial dispatch type (every dispatch waits for the previous one) instead of
/// concurrent dispatches with the barriers of the hazard tracker; isolates missing barriers.</item>
/// <item><c>SHARPLIGHT_MTL_FAST_MATH=1</c>: compile kernels with Metal fast math (off by default: it reassociates sums, which breaks
/// row invariance, and assumes finite values, which masked softmax scores are not).</item>
/// <item><c>SHARPLIGHT_MTL_TRACE=1</c>: prints recordings and pipeline creation.</item>
/// <item><c>SHARPLIGHT_MTL_PROFILE=1</c>: runs every launch in its own command buffer and accumulates per-kernel GPU times.</item>
/// <item><c>SHARPLIGHT_MTL_ASYNC=0</c> (#624; on by default since #683): wait for each execution's command buffers. By default an execution
/// returns once its command buffers are committed (the host's work until the next access of the graph's buffers overlaps the GPU's), and a
/// step's first 64 launches are committed before the rest is encoded (as llama.cpp's Metal backend does). On the Mac mini (M6) both modes
/// decode at the same speed (the host gap is 0.2-0.4 ms per step there); asynchronous submission hides that gap where the CPU is slower.</item>
/// <item><c>SHARPLIGHT_MTL_QUEUE_PER_MODEL=1</c> (#1424): give each model its own command queue (<see cref="MetalDevice.AcquireQueue"/>) instead of
/// the device's one queue, so the command buffers of models sharing the GPU (a language model and its speech models) run at the same time
/// instead of in commit order. Off by default (measurements in docs/benchmarks/1424.md).</item>
/// <item><c>SHARPLIGHT_MTL_SINGLE_COMMAND_BUFFER=1</c>: with asynchronous submission, encode a step into one command buffer (up to 8192
/// launches) instead of committing its first 64 launches early.</item>
/// <item><c>SHARPLIGHT_MTL_CB_LOG=1</c> (#2435): one line per command buffer on standard error: host clock at commit / wait / completion and
/// Metal's kernel and GPU start / end times on the same clock (<see cref="MetalPendingWork"/>).</item>
/// <item><c>SHARPLIGHT_MTL_NO_COPY=0</c>: copy the weights into Metal buffers instead of wrapping each mapped model file once with
/// <c>newBufferWithBytesNoCopy</c> (on the CI's Apple GPU, warm page cache: 56 ms against 301 ms for the 0.49 GB smoke model).</item>
/// <item><c>SHARPLIGHT_MTL_PREFAULT_READ=0</c> (#932): bring a mapped model file in by touching its pages only (one small read-ahead cluster per
/// fault, 1.0-1.4 GB/s on the Mac mini) instead of reading it piece by piece with file reads first (<see cref="MappedFilePrefault"/>).</item>
/// <item><c>SHARPLIGHT_MTL_PREFAULT_LOCK=0</c> (#1052): do not <c>mlock</c> the wrapped parts of a mapped model file during the prefault
/// until the residency set has wired them (with it off, pages the prefault read can be evicted again before the wiring, which then
/// faults them in slowly when the file does not fit the free memory).</item>
/// <item><c>SHARPLIGHT_MTL_PREFAULT_EARLY=0</c> (#936): do not start the prefault of the mapped model files when the placement is known
/// (<see cref="MappedFileEarlyPrefault"/>, beside graph lowering and kernel loads); the first wrap of each mapping then reads it.</item>
/// <item><c>SHARPLIGHT_MTL_RESIDENCY_SET=0</c>: make each segment's buffers resident with <c>useResources</c> per command encoder
/// instead of the device's <c>MTLResidencySet</c> (macOS 15+, see <see cref="MetalResidencySet"/>).</item>
/// <item><c>SHARPLIGHT_MTL_RESIDENT_UPLOAD=0</c> (#2283): do not make a segment's buffers resident before its weights are copied into them;
/// the residency set is then committed at the first execution, and the upload writes unwired anonymous memory that the system may
/// compress under memory pressure.</item>
/// <item><c>SHARPLIGHT_MTL_METALLIB=0</c> (#648): neither build metallibs in the portable stage (with the Metal toolchain of Xcode) nor
/// create kernel libraries from stored ones at load; every library is then compiled from its MSL (<c>newLibraryWithSource</c>).</item>
/// <item><c>SHARPLIGHT_MTL_ARCHIVE_STORE=0</c> (#655): neither look pipelines up in the device's binary archive in the artifact store nor
/// write the pipelines a load compiled into it (models without a package then rely on macOS's own Metal cache).</item>
/// <item><c>SHARPLIGHT_MTL_DUMP_SOURCE=dir</c>: writes the MSL of every kernel a pipeline is created for into <c>dir</c>.</item>
/// <item>Single-row matvecs (decode, #1051; defaults per GPU family in <see cref="MetalMatvecTuning"/>): <c>SHARPLIGHT_MTL_MV_NR=q4_0[,q6_k,..]|all|0</c>
/// (rows-per-SIMD-group <c>matvec_nr</c>, llama.cpp's mul_mv layout; Apple7's default is <c>all</c>, <c>0</c> turns it off), <c>SHARPLIGHT_MTL_MV_NR_R0=n</c> / <c>_NR_SG=n</c> (its rows per SIMD-group /
/// SIMD-groups per threadgroup), <c>SHARPLIGHT_MTL_MV_SK_SG=1|2|4|8</c> (SIMD-groups per row of the split-K <c>matvec_sk</c>, 0: the shape rule),
/// <c>SHARPLIGHT_MTL_MV_Q4_HALF=0|1|2</c> (Q4_0 half-block steps; 2 with the codes unpacked four at a time, #2478), <c>SHARPLIGHT_MTL_MV_FP4_SUB=1|0</c> (NVFP4 sub-block steps, #1311), <c>SHARPLIGHT_MTL_MV_IQ_SUB=1|0</c> (IQ2 / IQ3 sub-block steps, #1298), <c>SHARPLIGHT_MTL_MV_G64_SUB=0|1|2|3</c> (Q4_1_G64 run steps, #2465: 1 with the weights decoded as before, 2 with the block's scale and offset applied to the sums), <c>SHARPLIGHT_MTL_MV_KQ_SUB=0|1|2|3|4</c> (Q4_K / Q6_K run steps, #2474: 1 with the weights decoded as before, 2 with the scales and mins applied to the sums; #2478: 3 as 2 with the codes unpacked four at a time, 4 as 3 with Q6_K's 32 applied to the sums), <c>SHARPLIGHT_MTL_MV_G64B_SUB=0|1|2</c> (Q8_1_G64 / Q6_1_G64 steps with the codes unpacked four at a time and the scale and offset applied to the sums, #2486: 1 one 8-weight group per step, 2 16 weights per step), <c>SHARPLIGHT_MTL_MV_MACROS=NAME=v,...</c>, <c>SHARPLIGHT_MTL_MV_FAMILY=n</c>
/// (the defaults of Apple GPU family n instead of the device's). Any of them set prints the resulting choice once per process.</item>
/// <item><c>SHARPLIGHT_LOAD_TIMING=1</c>, <c>SHARPLIGHT_SUBMISSION_BUDGET_MS</c>, <c>SHARPLIGHT_CONCURRENT_WORKGROUPS</c>,
/// <c>SHARPLIGHT_DEVICE_FORWARDING=0</c>: as for the Vulkan provider.</item>
/// </list>
/// </summary>
internal static class DiagnosticSwitches
{
    public static bool NoCopyWeights { get; } = ReadBool("SHARPLIGHT_MTL_NO_COPY") is not false;

    public static bool PrefaultRead { get; } = ReadBool("SHARPLIGHT_MTL_PREFAULT_READ") is not false;

    public static bool ResidencySet { get; } = ReadBool("SHARPLIGHT_MTL_RESIDENCY_SET") is not false;

    public static bool PrefaultEarly { get; } = ReadBool("SHARPLIGHT_MTL_PREFAULT_EARLY") is not false;

    public static bool ResidentUpload { get; } = ReadBool("SHARPLIGHT_MTL_RESIDENT_UPLOAD") is not false;

    public static bool PrefaultLock { get; } = ReadBool("SHARPLIGHT_MTL_PREFAULT_LOCK") is not false;

    public static bool Serial { get; } = IsSet("SHARPLIGHT_MTL_SERIAL");

    public static bool FastMath { get; } = IsSet("SHARPLIGHT_MTL_FAST_MATH");

    public static bool Trace { get; } = IsSet("SHARPLIGHT_MTL_TRACE");

    public static bool Profile { get; } = IsSet("SHARPLIGHT_MTL_PROFILE");

    public static bool Asynchronous { get; } = ReadBool("SHARPLIGHT_MTL_ASYNC") is not false;

    public static bool QueuePerModel { get; } = ReadBool("SHARPLIGHT_MTL_QUEUE_PER_MODEL") is true;

    public static bool SingleCommandBuffer { get; } = IsSet("SHARPLIGHT_MTL_SINGLE_COMMAND_BUFFER");

    public static bool CommandBufferLog { get; } = IsSet("SHARPLIGHT_MTL_CB_LOG");

    public static bool Metallibs { get; } = ReadBool("SHARPLIGHT_MTL_METALLIB") is not false;

    public static bool StoreArchive { get; } = ReadBool("SHARPLIGHT_MTL_ARCHIVE_STORE") is not false;

    public static string? DumpSourceDirectory { get; } = Read("SHARPLIGHT_MTL_DUMP_SOURCE");

    public static bool LoadTiming { get; } = FeatureToggles.ReadBool("SHARPLIGHT_LOAD_TIMING") == true;

    /// <summary>
    /// Where a compilation's [load] / [stream] lines go (#1105): the load's <see cref="CompileOptions.TimingLog"/> when it asks for them
    /// (<see cref="Sharplight.Tasks.TaskLoadOptions.LoadTiming"/>), otherwise standard error with <c>SHARPLIGHT_LOAD_TIMING</c>, otherwise null.
    /// </summary>
    internal static Action<string>? TimingLog(CompileOptions? options) => options?.TimingLog ?? (LoadTiming ? StandardError : null);

    private static readonly Action<string> StandardError = line => Console.Error.WriteLine(line);

    /// <summary><c>SHARPLIGHT_MTL_MV_NR</c>: formats of <c>matvec_nr</c> (comma-separated, <c>all</c>; <c>0</c> or empty: none), or null for the family default.</summary>
    public static string? MatvecRowsPerSimdgroup { get; } = Read("SHARPLIGHT_MTL_MV_NR");

    /// <summary><c>SHARPLIGHT_MTL_MV_NR_R0</c>: output rows per SIMD-group of <c>matvec_nr</c>, or null.</summary>
    public static int? MatvecNrRows { get; } = ReadInt("SHARPLIGHT_MTL_MV_NR_R0");

    /// <summary><c>SHARPLIGHT_MTL_MV_NR_SG</c>: SIMD-groups per threadgroup of <c>matvec_nr</c>, or null.</summary>
    public static int? MatvecNrSimdgroups { get; } = ReadInt("SHARPLIGHT_MTL_MV_NR_SG");

    /// <summary><c>SHARPLIGHT_MTL_MV_SK_SG</c>: SIMD-groups per output row of <c>matvec_sk</c> (1, 2, 4, 8; 0: the shape rule), or null.</summary>
    public static int? MatvecSplitKSimdgroups { get; } = ReadInt("SHARPLIGHT_MTL_MV_SK_SG");

    /// <summary>
    /// <c>SHARPLIGHT_MTL_SYMMETRIC_BLOCKS=0</c>: keeps symmetric Q4Z_G32 / Q8Z_G32 weights (W4A16 / W8A16 compressed-tensors, GPTQ <c>sym</c>) in
    /// their stored blocks instead of Q4_0 / Q8_0 (#1314, A/B).
    /// </summary>
    public static bool SymmetricZeroBlocks { get; } = ReadBool("SHARPLIGHT_MTL_SYMMETRIC_BLOCKS") ?? true;

    /// <summary><c>SHARPLIGHT_MTL_MV_Q4_HALF</c>: Q4_0 half-block steps in the split-K matvecs (0, 1, or 2: the codes unpacked four at a time, #2478), or null.</summary>
    public static int? MatvecQ4HalfSteps { get; } = ReadInt("SHARPLIGHT_MTL_MV_Q4_HALF");

    /// <summary><c>SHARPLIGHT_MTL_MV_FP4_SUB</c>: NVFP4 steps of one 16-value sub-block in the split-K matvecs (1 / 0), or null.</summary>
    public static bool? MatvecFp4SubBlockSteps { get; } = ReadBool("SHARPLIGHT_MTL_MV_FP4_SUB");

    /// <summary><c>SHARPLIGHT_MTL_MV_IQ_SUB</c>: IQ2 / IQ3 grid-format steps of one 32-value sub-block in the split-K matvecs (1 / 0), or null.</summary>
    public static bool? MatvecGridSubBlockSteps { get; } = ReadBool("SHARPLIGHT_MTL_MV_IQ_SUB");

    /// <summary><c>SHARPLIGHT_MTL_MV_G64_SUB</c>: Q4_1_G64 steps of one 8-byte run of codes in the split-K matvecs (0, 1, 2: scale and offset on the sums, or 3: 2 with the codes unpacked four at a time, #2473), or null.</summary>
    public static int? MatvecGroupRunSteps { get; } = ReadInt("SHARPLIGHT_MTL_MV_G64_SUB");

    /// <summary><c>SHARPLIGHT_MTL_MV_KQ_SUB</c>: Q4_K / Q5_K (#2476) / Q6_K steps of one 8-byte run of codes in the split-K matvecs (0, 1, 2: scales and mins on the sums, 3: 2 with the codes unpacked four at a time, or 4: 3 with Q6_K's 32 on the sums, #2478), or null.</summary>
    public static int? MatvecKQuantRunSteps { get; } = ReadInt("SHARPLIGHT_MTL_MV_KQ_SUB");

    /// <summary><c>SHARPLIGHT_MTL_MV_G64B_SUB</c>: Q8_1_G64 / Q8_1B_G64 / Q6_1_G64 steps with the codes unpacked four at a time and the scale and offset on the sums in the split-K matvecs (0, 1: one 8-weight group per step, or 2: 16 weights per step, #2486), or null.</summary>
    public static int? MatvecGroupByteSteps { get; } = ReadInt("SHARPLIGHT_MTL_MV_G64B_SUB");

    /// <summary><c>SHARPLIGHT_MTL_MV_MACROS=NAME=value,...</c>: extra macros of the single-row matvecs.</summary>
    public static IReadOnlyDictionary<string, string> MatvecExtraMacros { get; } = (Read("SHARPLIGHT_MTL_MV_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary><c>SHARPLIGHT_MTL_MV_FAMILY</c>: take the matvec defaults of this Apple GPU family, or null for the device's own.</summary>
    public static int? MatvecFamily { get; } = ReadInt("SHARPLIGHT_MTL_MV_FAMILY");

    /// <summary>True when any <c>SHARPLIGHT_MTL_MV_*</c> switch is set.</summary>
    public static bool MatvecSwitched => MatvecRowsPerSimdgroup is not null || MatvecNrRows is not null || MatvecNrSimdgroups is not null
                                         || MatvecSplitKSimdgroups is not null || MatvecQ4HalfSteps is not null
                                         || MatvecFp4SubBlockSteps is not null || MatvecGridSubBlockSteps is not null || MatvecGroupRunSteps is not null || MatvecKQuantRunSteps is not null || MatvecGroupByteSteps is not null || MatvecExtraMacros.Count > 0 || MatvecFamily is not null;

    private static string? Read(string name) => FeatureToggles.Read(name);
    private static bool? ReadBool(string name) => FeatureToggles.ReadBool(name);

    private static bool IsSet(string name) => ReadBool(name) is true;

    private static int? ReadInt(string name) => FeatureToggles.ReadInt(name);
}
