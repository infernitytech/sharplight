using Sharplight.Samples;
using Sharplight.Samples.Hub;
using Sharplight.Vision;

namespace Sharplight.Cli;

/// <summary>Everything the command line selects, after parsing and validation.</summary>
/// <param name="ModelPath">
/// Model file or directory, stored model name or Hugging Face repository; null when only <see cref="ListDevices"/> was requested.
/// </param>
/// <param name="ListDevices">Print the available devices first.</param>
/// <param name="Runtime">Device and sizing options shared with the other samples.</param>
/// <param name="SplitWeights">Relative layer share per device slot; one entry per opened device (the same GPU may be opened several times).</param>
/// <param name="GpuCount">Physical GPUs the model is placed over, starting at the selected device (1: the selected device only).</param>
/// <param name="GpuMemoryLimitBytes">Hard memory cap per device slot, or null for what the device reports as available.</param>
/// <param name="MmprojPath">Vision projector for GGUF models, or null.</param>
/// <param name="DraftPath">Draft file for speculative decoding (the <c>draft</c> auxiliary source), or null.</param>
/// <param name="ImagePaths">Images to describe (the prompt is then formatted with the chat template).</param>
/// <param name="ImageTokens">Per-image token budget, or null for the model default.</param>
/// <param name="AudioPaths">Recordings (WAV) put in the user message after the prompt; they run through the serving engine (<see cref="MediaChat"/>).</param>
/// <param name="VideoPaths">Video files put in the user message before the prompt; they run through the serving engine like <paramref name="AudioPaths"/>.</param>
/// <param name="AudioTowerPath">Chat audio tower file (the <c>audio</c> auxiliary source), or null to use the one found beside the model.</param>
/// <param name="SavePath">Where to store the compiled model package, or null.</param>
/// <param name="BenchmarkTokens">Prompt length of the benchmark, or null to generate text instead.</param>
/// <param name="LogitsPath">Where to store the last-token logits of the prompt, or null.</param>
/// <param name="TracePath">Where to write the greedy trace (<see cref="Diagnostics.GreedyTracer"/>), or null.</param>
/// <param name="Generation">Prompt and sampling choices.</param>
/// <param name="StoreRoot">The model store that stored names resolve in and pulls go to.</param>
/// <param name="Pull">Whether and how a model that is not stored is pulled.</param>
/// <param name="Workers">Segment workers (<c>host:port</c>) that run the later pipeline stages on other machines; empty for a local run.</param>
/// <param name="RemoteOnly">Place no layers on the local devices: every stage runs on <paramref name="Workers"/>.</param>
internal sealed record CliSettings(
    string? ModelPath,
    bool ListDevices,
    RuntimeSettings Runtime,
    IReadOnlyList<double> SplitWeights,
    int GpuCount,
    long? GpuMemoryLimitBytes,
    string? MmprojPath,
    string? DraftPath,
    IReadOnlyList<string> ImagePaths,
    ImageTokenLimits? ImageTokens,
    IReadOnlyList<string> AudioPaths,
    IReadOnlyList<string> VideoPaths,
    string? AudioTowerPath,
    string? SavePath,
    int? BenchmarkTokens,
    string? LogitsPath,
    string? TracePath,
    GenerationSettings Generation,
    string StoreRoot,
    PullSettings Pull,
    IReadOnlyList<string> Workers,
    bool RemoteOnly);
