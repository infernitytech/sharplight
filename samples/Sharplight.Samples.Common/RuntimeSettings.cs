using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Runtime.Experts;
using Sharplight.Tensors;

namespace Sharplight.Samples;

/// <summary>Device and sizing choices shared by the LLM samples, as read from <see cref="RuntimeOptionSet"/>.</summary>
/// <param name="UseCpu">Run on the CPU provider instead of a GPU.</param>
/// <param name="DeviceIndex">Index of the device within the selected provider, or null for the preferred one (discrete GPUs first).</param>
/// <param name="ContextLength">Context length in tokens (per sequence).</param>
/// <param name="BatchTokens">Maximum rows per forward pass.</param>
/// <param name="KvCacheType">Element type of the attention KV caches (f16, f32, q8_0, f8e4m3_b32, q4_0), or null for the model's default.</param>
/// <param name="DisabledFeatures">Device features that must not be used (see <c>DeviceFeatures</c>).</param>
/// <param name="CpuOffload">Let layers that do not fit on the device and unsupported ops run on the CPU.</param>
/// <param name="ProviderName">The GPU provider to use (e.g. <c>metal</c>, <c>vulkan</c>), or <see langword="null"/> for the first available one.</param>
/// <param name="ExpertsOnDisk">With <paramref name="CpuOffload"/>: leave routed experts that do not fit host memory on disk.</param>
/// <param name="ExpertCacheBytes">With <paramref name="ExpertsOnDisk"/>: bytes of the expert cache, or null to size it from the free host memory.</param>
/// <param name="ExactQ8">Single-row products on Q8_0 weights on the f32 matvec (true) or the integer-dot matvec (false); null = the
/// backend's choice (<c>TaskLoadOptions.ExactSingleRowActivations</c>).</param>
/// <param name="ExpertPrefillOnDevices">With <paramref name="ExpertsOnDisk"/>: GPUs that stream from the expert cache run the disk layers'
/// prompt passes (<c>TaskLoadOptions.ExpertPrefillOnDevices</c>).</param>
/// <param name="FeatureToggles">The feature toggles of <c>--toggle</c> by canonical name, already set for the process; null = none.</param>
/// <param name="Threads">Threads of the CPU kernels (<c>DeviceOptions.Threads</c>), or null for the engine's default.</param>
/// <param name="MatrixPrecision">Precision of the products of f32-weight matmuls (<c>TaskLoadOptions.MatrixPrecision</c>), or null for the default.</param>
/// <param name="ExpertReadDepth">With <paramref name="ExpertsOnDisk"/>: reads in flight at most (<c>TaskLoadOptions.ExpertReadDepth</c>), or null for the reader's own.</param>
/// <param name="ExpertPredictionLayers">With <paramref name="ExpertsOnDisk"/>: routed layers predicted ahead, 0-2
/// (<c>TaskLoadOptions.ExpertPredictionLayers</c>), or null for the default (1).</param>
/// <param name="SegmentTiming">Time every segment's runs (<c>TaskLoadOptions.SegmentTiming</c>; printed by <c>--bench</c>).</param>
/// <param name="PackageGraphs">What loading an <c>.slm</c> package does with its stored graphs (<c>AdapterOptions.PackageGraphs</c>), or null for
/// the default (<c>auto</c>).</param>
/// <param name="ExpertReader">With <paramref name="ExpertsOnDisk"/>: how experts are read (<c>ExpertOptions.Reader</c>), or null for the default.</param>
/// <param name="ExpertCachePolicy">With <paramref name="ExpertsOnDisk"/>: which experts the cache keeps (<c>ExpertOptions.CachePolicy</c>), or null for the default.</param>
/// <param name="ExpertHostReserveBytes">With <paramref name="ExpertsOnDisk"/>: host memory kept free from the cache (<c>ExpertOptions.HostReserveBytes</c>), or null for the default.</param>
/// <param name="SplitExperts">Place experts apart from their layer (<c>ExpertOptions.SplitFromLayers</c>), or null for the default (true).</param>
/// <param name="LoadTiming">Write timing lines of the load phases to the log (<c>TaskLoadOptions.LoadTiming</c>).</param>
/// <param name="WeightWarmup"><c>TaskLoadOptions.WeightWarmup</c>, or null for the default (true).</param>
/// <param name="FragmentationCheck"><c>TaskLoadOptions.FragmentationCheck</c>, or null for the default (true).</param>
/// <param name="AudioFeatureExtraction">Where speech recognizers compute their log-mel features (<c>TaskLoadOptions.AudioFeatureExtraction</c>),
/// or null for the default (<c>auto</c>).</param>
/// <param name="WarmUp">Prepare task clients as part of the load (<c>TaskLoadOptions.WarmUp</c>), or null for the default (true).</param>
/// <param name="ReproducibleDecode">Decode passes split experts between CPU and GPU at a fixed share (<c>ExpertOptions.ReproducibleDecode</c>), or
/// null for the default (false).</param>
/// <param name="BatchInvariant">Batch-invariant serving (<c>LlmLoadOptions.BatchInvariant</c>), or null for the default (false).</param>
/// <param name="Bf16Residual"><c>PerformanceOptions.Bf16ResidualStream</c>, or null for the engine's choice.</param>
/// <param name="Bf16GatedActivations"><c>PerformanceOptions.Bf16GatedActivations</c>, or null for the engine's choice.</param>
/// <param name="Bf16ProjectionOutputs"><c>PerformanceOptions.Bf16ProjectionOutputs</c>, or null for the engine's choice.</param>
/// <param name="FusedAttentionGate"><c>PerformanceOptions.FusedAttentionGate</c>, or null for the engine's choice.</param>
/// <param name="F16RerankerAttention"><c>PerformanceOptions.F16RerankerAttention</c>, or null for the engine's choice.</param>
/// <param name="Bf16ConvWindows"><c>PerformanceOptions.Bf16ConvWindows</c>, or null for the engine's choice.</param>
/// <param name="QuantizedDenoiserActivations"><c>PerformanceOptions.QuantizedDenoiserActivations</c>, or null for the engine's choice.</param>
public sealed record RuntimeSettings(
    bool UseCpu,
    int? DeviceIndex,
    int ContextLength,
    int BatchTokens,
    DataType? KvCacheType,
    IReadOnlyList<string> DisabledFeatures,
    bool CpuOffload,
    string? ProviderName = null,
    bool ExpertsOnDisk = false,
    long? ExpertCacheBytes = null,
    bool? ExactQ8 = null,
    bool ExpertPrefillOnDevices = true,
    IReadOnlyDictionary<string, string>? FeatureToggles = null,
    int? Threads = null,
    MatrixPrecision? MatrixPrecision = null,
    int? ExpertReadDepth = null,
    int? ExpertPredictionLayers = null,
    bool SegmentTiming = false,
    PackageGraphs? PackageGraphs = null,
    ExpertReaderKind? ExpertReader = null,
    ExpertCachePolicy? ExpertCachePolicy = null,
    long? ExpertHostReserveBytes = null,
    bool? SplitExperts = null,
    bool LoadTiming = false,
    bool? WeightWarmup = null,
    bool? FragmentationCheck = null,
    Tasks.AudioFeatureExtraction? AudioFeatureExtraction = null,
    bool? ReproducibleDecode = null,
    bool? WarmUp = null,
    bool? BatchInvariant = null,
    bool? Bf16Residual = null,
    bool? Bf16GatedActivations = null,
    bool? Bf16ProjectionOutputs = null,
    bool? FusedAttentionGate = null,
    bool? F16RerankerAttention = null,
    bool? Bf16ConvWindows = null,
    bool? QuantizedDenoiserActivations = null)
{
    /// <summary>
    /// The performance options of the command line merged over <paramref name="fallback"/> member by member: a member the command line left
    /// unset keeps the fallback's value (null = the engine's choice).
    /// </summary>
    public PerformanceOptions Performance(PerformanceOptions? fallback = null)
    {
        fallback ??= PerformanceOptions.Default;
        return new PerformanceOptions
        {
            Bf16ResidualStream = Bf16Residual ?? fallback.Bf16ResidualStream,
            Bf16GatedActivations = Bf16GatedActivations ?? fallback.Bf16GatedActivations,
            Bf16ProjectionOutputs = Bf16ProjectionOutputs ?? fallback.Bf16ProjectionOutputs,
            FusedAttentionGate = FusedAttentionGate ?? fallback.FusedAttentionGate,
            F16RerankerAttention = F16RerankerAttention ?? fallback.F16RerankerAttention,
            Bf16ConvWindows = Bf16ConvWindows ?? fallback.Bf16ConvWindows,
            QuantizedDenoiserActivations = QuantizedDenoiserActivations ?? fallback.QuantizedDenoiserActivations,
        };
    }
}
