using System.Text.Json.Serialization;

namespace Sharplight.Tasks;

/// <summary>
/// Where a speech recognizer computes its log-mel features (<see cref="TaskLoadOptions.AudioFeatureExtraction"/>).
/// In JSON (hosting files) the names, case-insensitive: <c>auto</c>, <c>host</c>, <c>graph</c>.
/// </summary>
[JsonConverter(typeof(JsonStringEnumConverter<AudioFeatureExtraction>))]
public enum AudioFeatureExtraction
{
    /// <summary>On the host CPU in double precision.</summary>
    Host,

    /// <summary>
    /// As a graph on the model's devices (framing, window, DFT, power, mel filter bank and logarithm); the dynamic-range clamp and the
    /// per-channel normalization, which need the whole recording, stay on the host. Models whose front end is not log-mel ignore it.
    /// </summary>
    Graph,

    /// <summary>
    /// The default: <see cref="Graph"/> when the model's first device reports <see cref="Runtime.DeviceInfo.PrefersGraphFrontEnds"/> (today CUDA, Metal and discrete Vulkan GPUs: faster than the host
    /// there with the same parity bounds, docs/benchmarks.md §301.4, docs/benchmarks/1170.md, docs/benchmarks/1546.md), otherwise
    /// <see cref="Host"/> (the CPU graph and integrated / software Vulkan GPUs do not win consistently).
    /// </summary>
    Auto,
}
