using Sharplight.Runtime;

namespace Sharplight.Cuda;

/// <summary>
/// Feature toggles (<see cref="Sharplight.Runtime.FeatureToggles"/>: options objects or environment variables) of the CUDA provider (diagnostics and comparisons), read once at startup:
/// <list type="bullet">
/// <item><c>SHARPLIGHT_CUDA_RUNTIME_DIR=dir</c>: directory with NVRTC, its builtins library and the floating-point headers, searched
/// before the application directory (e.g. an unpacked <c>Sharplight.Cuda.Runtime</c> package).</item>
/// <item><c>SHARPLIGHT_CUDA_DUMP_SOURCE=dir</c>: writes the CUDA C++ and the PTX of every kernel compiled with NVRTC into <c>dir</c>.</item>
/// <item><c>SHARPLIGHT_CUDA_TRACE=1</c>: prints module loads and recordings.</item>
/// <item><c>SHARPLIGHT_CUDA_PROFILE=1</c>: times every launch and accumulates per-kernel GPU times. The launches are queued behind a
/// stream gate with a timer stamp kernel between every two and then released, so they run back to back as without the profile (#1721).</item>
/// <item><c>SHARPLIGHT_CUDA_PROFILE_ISOLATED=1</c>: the profile (also bench tools' <c>--profile</c>) times each launch alone instead (event,
/// launch, event, wait; the profile before #1721): every launch then reads ~1-3 µs high, the time the device's front end takes to prepare
/// a launch it could not prepare while the previous one ran (docs/notes/cuda.md "Profiles").</item>
/// <item><c>SHARPLIGHT_CUDA_MAX_SHARED=bytes</c>: shared memory per block the kernels are lowered for (default: the device's opt-in
/// maximum; 49152 keeps CUDA's static limit, the size the Vulkan provider has).</item>
/// <item><c>SHARPLIGHT_CUDA_SYNC=1</c>: waits for the stream after every launch, so a faulting kernel is reported by name.</item>
/// <item><c>SHARPLIGHT_CUDA_CONCURRENT=0</c>: captured step graphs keep one launch after the other instead of running the launches between
/// two hazards (the Vulkan provider's barrier batches) side by side.</item>
/// <item><c>SHARPLIGHT_CUDA_GRAPH_EDGES=0</c>: captured step graphs join every barrier batch's launches before the next batch starts,
/// instead of giving each launch edges from the launches it conflicts with only (#603).</item>
/// <item><c>SHARPLIGHT_CUDA_STAGED_COPIES=1</c>: where the driver cannot page-lock the mapped expert banks (no read-only registration, as
/// driver 610 with HMM, #1427), sparse expert compilations copy the selected experts through the device's page-locked staging slots,
/// filled by host functions off the calling thread (<c>CudaStagedCopier</c>), instead of being dropped (the CPU then computes small
/// expert passes alone). Off by default: the fills take the CPU memory bandwidth the CPU share needs, and split decode measured slower
/// than the CPU alone on the RTX 4090 (docs/benchmarks/1427.md).</item>
/// <item><c>SHARPLIGHT_CUDA_HMM_COPIES=1</c>: where the driver cannot page-lock the mapped expert banks but the device reads pageable memory
/// (HMM, <c>CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS</c> = 1, as driver 610), sparse expert compilations copy the selected experts with a
/// kernel reading the mapping directly (<c>CudaHostGather</c>, after mapping the banks for the device at load), without CPU work (#1432).
/// Takes precedence over <c>SHARPLIGHT_CUDA_STAGED_COPIES</c>. Off by default: on the RTX 4090's PCIe 4.0 x8 link split decode measured on
/// par with the CPU alone, and the mapping adds ~2 s to the load (docs/benchmarks/1432.md).</item>
/// <item><c>SHARPLIGHT_LOAD_TIMING=1</c>, <c>SHARPLIGHT_SUBMISSION_BUDGET_MS</c>, <c>SHARPLIGHT_CONCURRENT_WORKGROUPS</c>,
/// <c>SHARPLIGHT_DEVICE_FORWARDING=0</c>: as for the Vulkan provider.</item>
/// </list>
/// The GPUs the provider sees are those the driver exposes: <c>CUDA_VISIBLE_DEVICES</c> selects them.
/// </summary>
internal static class DiagnosticSwitches
{
    public static string? DumpSourceDirectory { get; } = Read("SHARPLIGHT_CUDA_DUMP_SOURCE");

    public static bool Trace { get; } = IsSet("SHARPLIGHT_CUDA_TRACE");

    public static bool Profile { get; } = IsSet("SHARPLIGHT_CUDA_PROFILE");

    /// <summary><c>SHARPLIGHT_CUDA_PROFILE_ISOLATED=1</c>: profiles time each launch alone (#1721).</summary>
    public static bool ProfileIsolated { get; } = IsSet("SHARPLIGHT_CUDA_PROFILE_ISOLATED");

    /// <summary><c>SHARPLIGHT_CUDA_MIN_BLOCKS=file:entry:blocks[;...]</c>: launch bounds for matching kernels (see NvrtcTranslator.WithMinBlocks).</summary>
    public static string? MinBlocks { get; } = Read("SHARPLIGHT_CUDA_MIN_BLOCKS");

    /// <summary>
    /// <c>SHARPLIGHT_CUDA_PDL_SHARED_FLOOR=bytes</c>: the shared memory per multiprocessor a dependent may always need, whatever the previous
    /// kernel's share (see CudaSegment's dependent rule), or null for the default (twice the driver's reservation per block).
    /// </summary>
    public static long? DependentSharedFloor { get; } = ReadLong("SHARPLIGHT_CUDA_PDL_SHARED_FLOOR");

    /// <summary>
    /// <c>SHARPLIGHT_CUDA_PDL_WAVES=0</c>: a multi-wave kernel with an independent prologue is not launched as a programmatic dependent
    /// either (#1973; see CudaSegment's dependent rule): only kernels that, like the previous one, fit in one wave are.
    /// </summary>
    public static bool MultiWaveDependents { get; } = ReadBool("SHARPLIGHT_CUDA_PDL_WAVES") is not false;

    public static long? MaxSharedMemory { get; } = ReadLong("SHARPLIGHT_CUDA_MAX_SHARED");

    /// <summary><c>SHARPLIGHT_CUDA_CONCURRENT</c> (default on).</summary>
    public static bool ConcurrentLaunches { get; } = ReadBool("SHARPLIGHT_CUDA_CONCURRENT") is not false;

    /// <summary><c>SHARPLIGHT_CUDA_GRAPH_EDGES</c> (default on): captured graphs order launches by their conflicts, not by barrier batches.</summary>
    public static bool GraphEdges { get; } = ReadBool("SHARPLIGHT_CUDA_GRAPH_EDGES") is not false;

    /// <summary><c>SHARPLIGHT_CUDA_SYNC=1</c>.</summary>
    public static bool SyncEachLaunch { get; } = IsSet("SHARPLIGHT_CUDA_SYNC");

    /// <summary><c>SHARPLIGHT_CUDA_SLEEP_WAIT</c> (default on): sleep through most of a long execution before spinning for its end (#1653).</summary>
    public static bool SleepWait { get; } = ReadBool("SHARPLIGHT_CUDA_SLEEP_WAIT") is not false;

    /// <summary><c>SHARPLIGHT_CUDA_STAGED_COPIES</c> (default off).</summary>
    public static bool StagedCopies { get; } = IsSet("SHARPLIGHT_CUDA_STAGED_COPIES");

    /// <summary><c>SHARPLIGHT_CUDA_HMM_COPIES</c> (default off).</summary>
    public static bool HmmCopies { get; } = IsSet("SHARPLIGHT_CUDA_HMM_COPIES");

    public static bool LoadTiming { get; } = FeatureToggles.ReadBool("SHARPLIGHT_LOAD_TIMING") == true;

    /// <summary>
    /// Where a compilation's [load] / [stream] lines go (#1105): the load's <see cref="CompileOptions.TimingLog"/> when it asks for them
    /// (<see cref="Sharplight.Tasks.TaskLoadOptions.LoadTiming"/>), otherwise standard error with <c>SHARPLIGHT_LOAD_TIMING</c>, otherwise null.
    /// </summary>
    internal static Action<string>? TimingLog(CompileOptions? options) => options?.TimingLog ?? (LoadTiming ? StandardError : null);

    private static readonly Action<string> StandardError = line => Console.Error.WriteLine(line);

    /// <summary>
    /// <c>SHARPLIGHT_CUDA_NVRTC_SASS</c>: which kernels NVRTC also compiles to machine code (see NvrtcTranslator.CompilesSass): unset, the
    /// kernels that ask for it; <c>0</c> none (the driver compiles every kernel's PTX); <c>all</c> every kernel; <c>if:text</c> the kernels whose source contains the text
    /// (<c>if:a|b</c>: one of the texts).
    /// </summary>
    public static string? NvrtcSass { get; } = Read("SHARPLIGHT_CUDA_NVRTC_SASS");

    private static string? Read(string name) => FeatureToggles.Read(name) is { Length: > 0 } value ? value : null;
    private static bool? ReadBool(string name) => FeatureToggles.ReadBool(name);
    private static long? ReadLong(string name) => FeatureToggles.ReadLong(name);

    private static bool IsSet(string name) => ReadBool(name) is true;
}
