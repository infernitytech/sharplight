using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>A recognizer that reports what it received: two segments over the audio, the second naming the request's language and task.</summary>
internal sealed class FakeSpeechRecognizer : ISpeechRecognizer
{
    public TaskClientMetadata Metadata { get; } = new("speech-recognition", "fake-whisper", "fake");

    public int SampleRate => 16000;

    /// <summary>The languages a request can name; two or more make the fake require one (it still never fails a request without one).</summary>
    public IReadOnlyList<string> SupportedLanguages { get; init; } = [];

    public SpeechRecognitionOptions? LastOptions { get; private set; }

    public AudioBuffer? LastAudio { get; private set; }

    /// <summary>Transcriptions started (each pass of a live transcription counts).</summary>
    public int Calls => _calls;

    /// <summary>When set, each transcription waits for it after setting <see cref="Started"/>.</summary>
    public TaskCompletionSource? Hold { get; set; }

    /// <summary>Set when a transcription starts.</summary>
    public TaskCompletionSource Started { get; set; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    private int _calls;

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public async Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
    {
        var segments = new List<TranscriptionSegment>();
        await foreach (var segment in TranscribeStreamingAsync(audio, options, cancellationToken))
        {
            segments.Add(segment);
        }

        return new SpeechRecognitionResult(string.Concat(segments.Select(s => s.Text)).Trim(), options?.Language ?? "en", segments, audio.Duration);
    }

    public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        LastOptions = options;
        LastAudio = audio;
        Interlocked.Increment(ref _calls);
        Started.TrySetResult();
        if (Hold is { } hold)
        {
            await hold.Task.WaitAsync(cancellationToken);
        }

        await Task.Yield();
        var half = audio.Duration / 2;
        yield return new TranscriptionSegment
        {
            Start = TimeSpan.Zero,
            End = half,
            Text = " Hello",
            Words = options?.Timestamps == TimestampGranularity.Word ? [new WordTiming(" Hello", TimeSpan.FromSeconds(0.1), TimeSpan.FromSeconds(0.4))] : [],
        };
        yield return new TranscriptionSegment
        {
            Start = half,
            End = audio.Duration,
            Text = $" {(options?.Translate == true ? "translated" : "world")}.",
            AverageLogProbability = -0.25,
        };
    }

    public void Dispose()
    {
    }
}
