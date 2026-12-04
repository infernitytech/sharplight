using Sharplight.Speech;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A chat audio tower for tests (#1193): 16 kHz, one <see cref="Width"/>-wide row per 0.1 s of audio (at least one) in one placeholder group, each row filled with its
/// index + 1. With <see cref="Layout"/> a fake chat service hears recordings (<see cref="Llm.Serving.Chat.ModelService.SupportsAudio"/>).
/// </summary>
internal sealed class FakeChatAudioEncoder(int width) : IChatAudioEncoder
{
    /// <summary>
    /// A layout of the fake tokenizer's control tokens (<c>&lt;image|&gt;</c> opens a group, <c>&lt;think&gt;</c> is a row, <c>&lt;|channel&gt;</c> closes it); the
    /// template writes <c>[audio]</c> (plain bytes) where a recording goes.
    /// </summary>
    public static Llm.Serving.AudioPromptLayout Layout { get; } = new("<image|>", "<think>", "<|channel>", "[audio]", false, null,
        new Dictionary<string, object?>(StringComparer.Ordinal));

    public int SampleRate => 16000;

    public int Width => width;

    public long DeviceMemoryBytes => 0;

    /// <summary>The recordings encoded, in samples.</summary>
    public List<int> Encoded { get; } = [];

    public int RowsFor(int samples) => Math.Max(1, samples / 1600);

    public int[] PlaceholderGroups(int rows) => [rows];

    public AudioEmbeddingRows Encode(ReadOnlySpan<float> samples)
    {
        lock (Encoded)
        {
            Encoded.Add(samples.Length);
        }

        int rows = RowsFor(samples.Length);
        var values = new float[rows * width];
        for (int r = 0; r < rows; r++)
        {
            values.AsSpan(r * width, width).Fill(r + 1);
        }

        return new AudioEmbeddingRows(values, rows, width, [rows]);
    }

    public void Dispose()
    {
    }
}
