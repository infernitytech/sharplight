using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// (Copied from Sharplight.Serving.Tests, plus <see cref="UpdateDelay"/>.) A conversation model at 24 kHz with 1920-sample frames that echoes the user's audio at half volume (then silence while it listens), says "Hi" in its first chunk
/// and " there" in its second, and remembers the request. <see cref="Hold"/> keeps a conversation open until it is completed.
/// </summary>
internal sealed class FakeSpeechConversation(string name = "fake-s2s") : ISpeechConversation
{
    public TaskClientMetadata Metadata { get; } = new("speech-to-speech", name, "fake");

    public int SampleRate => 24000;

    public int FrameSamples => 1920;

    public SpeechConversationOptions? LastOptions { get; private set; }

    /// <summary>Samples of the user's audio the last conversation received (at the model's rate).</summary>
    public int ReceivedSamples { get; private set; }

    /// <summary>Compute time per streamed update and per <see cref="RespondAsync"/> (a slow device), zero by default.</summary>
    public TimeSpan UpdateDelay { get; set; }

    /// <summary>When set, a streamed conversation waits for it after its first update.</summary>
    public TaskCompletionSource? Hold { get; set; }

    /// <summary>Signalled when a streamed conversation starts.</summary>
    public TaskCompletionSource Started { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public async Task<SpeechConversationResult> RespondAsync(AudioBuffer input, SpeechConversationOptions? options = null, CancellationToken cancellationToken = default)
    {
        LastOptions = options;
        if (UpdateDelay > TimeSpan.Zero)
        {
            await Task.Delay(UpdateDelay, cancellationToken);
        }

        var samples = input.ConvertTo(SampleRate, 1).Samples.ToArray();
        ReceivedSamples = samples.Length;
        int listen = (int)((options ?? new SpeechConversationOptions()).ListenAfter.TotalSeconds * SampleRate);
        var audio = new float[samples.Length + listen];
        for (int i = 0; i < samples.Length; i++)
        {
            audio[i] = samples[i] / 2;
        }

        SpeechConversationText[] words = [new("Hi", TimeSpan.Zero), new(" there", TimeSpan.FromSeconds(0.08))];
        return new SpeechConversationResult(new AudioBuffer(audio, SampleRate), "Hi there", words);
    }

    public async IAsyncEnumerable<SpeechConversationUpdate> RespondStreamingAsync(IAsyncEnumerable<AudioBuffer> input, SpeechConversationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        LastOptions = options;
        Started.TrySetResult();
        int chunk = (options ?? new SpeechConversationOptions()).ChunkFrames * FrameSamples;
        var pending = new List<float>();
        int sent = 0;
        int updates = 0;
        int received = 0;
        await foreach (var buffer in input.WithCancellation(cancellationToken))
        {
            var samples = buffer.ConvertTo(SampleRate, 1).Samples.ToArray();
            received += samples.Length;
            ReceivedSamples = received;
            pending.AddRange(samples.Select(s => s / 2));
            while (pending.Count >= chunk)
            {
                if (UpdateDelay > TimeSpan.Zero)
                {
                    await Task.Delay(UpdateDelay, cancellationToken);
                }

                yield return Update(pending.GetRange(0, chunk).ToArray(), sent, updates++);
                pending.RemoveRange(0, chunk);
                sent += chunk;
                if (Hold is { } hold)
                {
                    await hold.Task.WaitAsync(cancellationToken);
                }
            }
        }

        int listen = (int)((options ?? new SpeechConversationOptions()).ListenAfter.TotalSeconds * SampleRate);
        pending.AddRange(new float[listen]);
        while (pending.Count > 0)
        {
            int count = Math.Min(chunk, pending.Count);
            if (UpdateDelay > TimeSpan.Zero)
            {
                await Task.Delay(UpdateDelay, cancellationToken);
            }

            yield return Update(pending.GetRange(0, count).ToArray(), sent, updates++);
            pending.RemoveRange(0, count);
            sent += count;
        }
    }

    private SpeechConversationUpdate Update(float[] audio, int start, int index)
    {
        var time = TimeSpan.FromSeconds((double)start / SampleRate);
        IReadOnlyList<SpeechConversationText> words = index switch
        {
            0 => [new("Hi", time)],
            1 => [new(" there", time)],
            _ => [],
        };
        return new SpeechConversationUpdate(new AudioBuffer(audio, SampleRate), words, time);
    }

    public void Dispose()
    {
    }
}
