namespace Sharplight.Speech;

/// <summary>
/// The audio tower of a language model with chat audio input (<see cref="Llm.Serving.AudioPrompts"/>): a recording at <see cref="SampleRate"/> → its
/// embedding rows. MiniCPM-o's pooled Whisper tower (<see cref="PooledWhisperAudioEncoder"/>), Qwen2.5-Omni's chunked Whisper tower
/// (<see cref="ChunkedWhisperAudioEncoder"/>), Gemma 4 unified's encoder-free waveform frames (<see cref="WaveformFramesAudioEncoder"/>) and Gemma 4 E2B / E4B's conformer (<see cref="Gemma4AudioEncoder"/>).
/// </summary>
internal interface IChatAudioEncoder : IDisposable
{
    /// <summary>The sample rate the encoder takes.</summary>
    public int SampleRate { get; }

    /// <summary>The width of an embedding row.</summary>
    public int Width { get; }

    /// <summary>Device memory of the compiled tower (weights and activations).</summary>
    public long DeviceMemoryBytes { get; }

    /// <summary>The embedding rows of a recording of <paramref name="samples"/> samples, without encoding it.</summary>
    /// <param name="samples">Samples at <see cref="SampleRate"/>.</param>
    public int RowsFor(int samples);

    /// <summary>The rows of each placeholder group of a recording of <paramref name="rows"/> rows in a layout of one group per second of audio.</summary>
    /// <param name="rows">The recording's rows.</param>
    public int[] PlaceholderGroups(int rows);

    /// <summary>Encodes a recording.</summary>
    /// <param name="samples">Mono samples at <see cref="SampleRate"/>.</param>
    public AudioEmbeddingRows Encode(ReadOnlySpan<float> samples);
}
