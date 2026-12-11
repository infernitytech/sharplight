using Sharplight.Runtime.Experts;

namespace Sharplight.Runtime;

/// <summary>
/// The one place that reads the feature toggles overriding typed load options for the whole process (measurements, A/B runs; #1081). Each
/// member is null when its toggle is unset or holds a value it does not understand, so the typed option applies. Option objects never read
/// the environment in their initializers; the code that resolves a load's settings asks here.
/// </summary>
internal static class ProcessOverrides
{
    /// <summary><c>SHARPLIGHT_MATRIX_PRECISION</c> = <c>strict</c> | <c>fast</c> | <c>full</c> | <c>reduced</c> (case-insensitive).</summary>
    public static MatrixPrecision? MatrixPrecision => FeatureToggles.Read("SHARPLIGHT_MATRIX_PRECISION")?.Trim().ToLowerInvariant() switch
    {
        "fast" => Runtime.MatrixPrecision.Fast,
        "full" => Runtime.MatrixPrecision.Full,
        "strict" => Runtime.MatrixPrecision.Strict,
        "reduced" => Runtime.MatrixPrecision.Reduced,
        _ => null,
    };

    /// <summary>
    /// <c>SHARPLIGHT_CONV_WINDOW_BF16=0|1</c>: whether the causal-convolution windows of recurrent layers are bf16 (1) or f32 (0) whatever the
    /// recurrent state type, over <see cref="PerformanceOptions.Bf16ConvWindows"/> (#2415; A/B runs of tools without a typed option, e.g. BatchBench).
    /// </summary>
    public static bool? Bf16ConvWindows => FeatureToggles.ReadBool("SHARPLIGHT_CONV_WINDOW_BF16");

    /// <summary><c>SHARPLIGHT_BATCH_INVARIANT=0|1</c>: whether multi-sequence steps compute every sequence as a step of it alone would (#1453).</summary>
    public static bool? BatchInvariant => FeatureToggles.ReadBool("SHARPLIGHT_BATCH_INVARIANT");

    /// <summary>
    /// <c>SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS</c>: the longest a spoken answer's voice holds the generation for its first audio (#1424; 0 = never), over
    /// <c>ChatSpokenAnswer.FirstAudioHold</c> / <c>ModelServiceOptions.SpokenFirstAudioHold</c>. Negative values count as 0.
    /// </summary>
    public static TimeSpan? SpokenFirstAudioHold => FeatureToggles.ReadInt("SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS") is { } ms ? TimeSpan.FromMilliseconds(Math.Max(0, ms)) : null;

    /// <summary><c>SHARPLIGHT_SEGMENT_RESERVE_MIB</c>: bytes kept free per extra device segment.</summary>
    public static long? SegmentReserveBytes => Mebibytes("SHARPLIGHT_SEGMENT_RESERVE_MIB");

    /// <summary><c>SHARPLIGHT_SPLIT_EXPERTS=0|1</c>: whether routed experts are placed apart from their layer.</summary>
    public static bool? SplitExperts => FeatureToggles.ReadBool("SHARPLIGHT_SPLIT_EXPERTS");

    /// <summary><c>SHARPLIGHT_NO_GRAPH_OPT=1</c>: false (skip the graph optimization phase) when set to an "on" value, true for an "off" value.</summary>
    public static bool? OptimizeGraphs => FeatureToggles.ReadBool(Graph.Optimization.GraphOptimizer.DisableEnvironmentVariable) is { } disabled ? !disabled : null;

    /// <summary><c>SHARPLIGHT_HF_QUANTIZED_HEAD=0|1</c>: whether Hugging Face imports store a quantized checkpoint's 16-bit output head as Q8_0 (#1314).</summary>
    public static bool? QuantizedOutputHead => FeatureToggles.ReadBool("SHARPLIGHT_HF_QUANTIZED_HEAD");

    /// <summary><c>SHARPLIGHT_WEIGHT_WARMUP=0|1</c>: whether memory-mapped weights are read ahead while a load compiles.</summary>
    public static bool? WeightWarmup => FeatureToggles.ReadBool("SHARPLIGHT_WEIGHT_WARMUP");

    /// <summary><c>SHARPLIGHT_TASK_WARMUP=0|1</c>: whether hosts prepare the task clients of a load (compile and a silent warm-up run, #1463).</summary>
    public static bool? TaskWarmUp => FeatureToggles.ReadBool("SHARPLIGHT_TASK_WARMUP");

    /// <summary><c>SHARPLIGHT_FRAGMENTATION_CHECK=0|1</c>: whether loads warn about fragmented model files.</summary>
    public static bool? FragmentationCheck => FeatureToggles.ReadBool("SHARPLIGHT_FRAGMENTATION_CHECK");

    /// <summary><c>SHARPLIGHT_LOAD_TIMING=0|1</c>: whether loads report their timing and memory lines.</summary>
    public static bool? LoadTiming => FeatureToggles.ReadBool("SHARPLIGHT_LOAD_TIMING");

    /// <summary><c>SHARPLIGHT_EXPERT_HOST_RESERVE_MIB</c>: host memory kept free beside the cache of experts read from disk.</summary>
    public static long? ExpertHostReserveBytes => Mebibytes(ExpertStore.HostReserveVariable);

    /// <summary><c>SHARPLIGHT_EXPERT_READER</c> = <c>io_uring</c> | <c>threads</c>.</summary>
    public static ExpertReaderKind? ExpertReader => FeatureToggles.Read("SHARPLIGHT_EXPERT_READER")?.Trim().ToLowerInvariant() switch
    {
        "io_uring" or "iouring" => ExpertReaderKind.IoUring,
        "threads" => ExpertReaderKind.Threads,
        "auto" => ExpertReaderKind.Auto,
        _ => null,
    };

    /// <summary><c>SHARPLIGHT_EXPERT_CACHE_POLICY</c> = <c>frequency</c> | <c>slru</c>.</summary>
    public static ExpertCachePolicy? ExpertCachePolicy => FeatureToggles.Read("SHARPLIGHT_EXPERT_CACHE_POLICY")?.Trim().ToLowerInvariant() switch
    {
        "slru" or "segmentedlru" => Experts.ExpertCachePolicy.SegmentedLru,
        "frequency" => Experts.ExpertCachePolicy.Frequency,
        _ => null,
    };

    /// <summary>A size toggle given in MiB, in bytes; null when unset, negative or not a number.</summary>
    private static long? Mebibytes(string name) => FeatureToggles.ReadLong(name) is { } mib && mib >= 0 ? mib << 20 : null;
}
