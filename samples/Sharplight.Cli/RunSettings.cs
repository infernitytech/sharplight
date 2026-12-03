using Sharplight.Samples.Hub;
using Sharplight.Samples;

namespace Sharplight.Cli;

/// <summary>Parsed <c>run</c> options.</summary>
/// <param name="Model">The model as typed: a file, a stored model or a Hub repository.</param>
/// <param name="Runtime">Device and sizing.</param>
/// <param name="Pull">How a missing model is pulled.</param>
/// <param name="Temperature">Sampling temperature (0 = greedy).</param>
/// <param name="MaxTokens">Maximum tokens per answer.</param>
/// <param name="SystemPrompt">System message that starts the conversation, or null.</param>
/// <param name="Prompt">Answer this one prompt and exit instead of chatting, or null.</param>
/// <param name="Think">Let reasoning models think before answering (templates that support switching it).</param>
/// <param name="AudioPaths">Recordings (WAV) attached to the first message (models with chat audio input, MiniCPM-o).</param>
/// <param name="VideoPaths">Video files attached to the first message (models with video input, Qwen2.5-Omni / Qwen2.5-VL).</param>
/// <param name="AudioTowerPath">Chat audio tower file (the <c>audio</c> auxiliary source), or null for the one found beside the model.</param>
internal sealed record RunSettings(
    string Model,
    RuntimeSettings Runtime,
    PullSettings Pull,
    float Temperature,
    int MaxTokens,
    string? SystemPrompt,
    string? Prompt,
    bool Think,
    IReadOnlyList<string> AudioPaths,
    IReadOnlyList<string> VideoPaths,
    string? AudioTowerPath);
