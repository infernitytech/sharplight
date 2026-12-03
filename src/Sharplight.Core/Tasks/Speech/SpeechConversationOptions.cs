using Sharplight.Llm;

namespace Sharplight.Speech;

/// <summary>Per-request settings of <see cref="ISpeechConversation"/>; implementations ignore what their model cannot do.</summary>
public sealed record SpeechConversationOptions
{
    /// <summary>
    /// Selection of the audio codes. Left at its defaults (only <see cref="SamplingOptions.Seed"/> set, or nothing), the model's own settings apply with that seed (Moshi: temperature
    /// 0.8, top-k 250). <see cref="SamplingOptions.Temperature"/> 0 selects greedily (deterministic, but full-duplex models tend to stay silent or repeat themselves).
    /// </summary>
    public SamplingOptions AudioSampling { get; init; } = new();

    /// <summary>
    /// Selection of the text tokens the model speaks (its inner monologue). Left at its defaults, the model's own settings apply (Moshi: temperature 0.7, top-k 25) with the seed of
    /// <see cref="AudioSampling"/>.
    /// </summary>
    public SamplingOptions TextSampling { get; init; } = new();

    /// <summary>How long the model keeps listening to silence after the user's audio ends, for its reply; default 5 s.</summary>
    public TimeSpan ListenAfter { get; init; } = TimeSpan.FromSeconds(5);

    /// <summary>
    /// The frames of model audio per streamed update of <see cref="ISpeechConversation.RespondStreamingAsync"/> (Moshi: 80 ms each); fewer means less latency and more decoder runs.
    /// Default 4 (320 ms).
    /// </summary>
    public int ChunkFrames { get; init; } = 4;

    /// <summary>
    /// The voice the model answers in, for models that have several (Qwen2.5-Omni: Chelsie, Ethan; matched case-insensitively), or <see langword="null"/> for the
    /// model's default. Models with one voice (Moshi) ignore it.
    /// </summary>
    public string? Voice { get; init; }
}
