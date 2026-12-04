using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// A turn-based conversation at 24 kHz (as <c>ChatSpeechConversation</c>, Qwen2.5-Omni; #1193): it gathers the user's whole audio, then, after <see cref="AnswerDelay"/>,
/// answers with three 0.2 s chunks of constant 0.25 whose times start at the input's end, says "Hello" with the first chunk, and remembers the request.
/// <see cref="RespondAsync"/> returns silence as long as the input followed by the reply.
/// </summary>
internal sealed class FakeTurnConversation : ISpeechConversation
{
    public const int Chunk = 4800;

    public TaskClientMetadata Metadata { get; } = new("text-generation", "fake-omni", "fake");

    public int SampleRate => 24000;

    public int FrameSamples => 480;

    public SpeechConversationOptions? LastOptions { get; private set; }

    /// <summary>Samples of the user's audio the last conversation received (at the model's rate).</summary>
    public int ReceivedSamples { get; private set; }

    /// <summary>Updates produced before the input ended (a turn-based model has none).</summary>
    public int EarlyUpdates { get; private set; }

    /// <summary>How long the model "thinks" before its first chunk.</summary>
    public TimeSpan AnswerDelay { get; set; }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public async Task<SpeechConversationResult> RespondAsync(AudioBuffer input, SpeechConversationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var samples = new List<float>(new float[(int)Math.Round(input.Duration.TotalSeconds * SampleRate)]);
        var words = new List<SpeechConversationText>();
        await foreach (var update in RespondStreamingAsync(One(input), options, cancellationToken))
        {
            samples.AddRange(update.Audio.Samples.Span);
            words.AddRange(update.Words);
        }

        return new SpeechConversationResult(new AudioBuffer(samples.ToArray(), SampleRate), "Hello", words);
    }

    public async IAsyncEnumerable<SpeechConversationUpdate> RespondStreamingAsync(IAsyncEnumerable<AudioBuffer> input, SpeechConversationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        LastOptions = options;
        int received = 0;
        await foreach (var buffer in input.WithCancellation(cancellationToken))
        {
            received += buffer.ConvertTo(SampleRate, 1).Samples.Length;
        }

        ReceivedSamples = received;
        if (AnswerDelay > TimeSpan.Zero)
        {
            await Task.Delay(AnswerDelay, cancellationToken);
        }

        var start = TimeSpan.FromSeconds((double)received / SampleRate);
        for (int i = 0; i < 3; i++)
        {
            var audio = Enumerable.Repeat(0.25f, Chunk).ToArray();
            IReadOnlyList<SpeechConversationText> words = i == 0 ? [new("Hello", start)] : [];
            yield return new SpeechConversationUpdate(new AudioBuffer(audio, SampleRate), words, start + TimeSpan.FromSeconds((double)i * Chunk / SampleRate));
        }
    }

    public void Dispose()
    {
    }

    private static async IAsyncEnumerable<AudioBuffer> One(AudioBuffer buffer)
    {
        await Task.CompletedTask;
        yield return buffer;
    }
}
