using System.Runtime.CompilerServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>
/// Pre-segmentation of long recordings by a voice activity detector (<see cref="SpeechRecognitionOptions.VoiceActivity"/>): the speech segments are grouped into
/// windows of at most <see cref="MaxWindow"/>, each window is transcribed on its own, and the segment and word times are moved back to the recording's timeline.
/// </summary>
internal static class VoiceActivityPresegmentation
{
    /// <summary>The longest window a recognizer takes in one pass.</summary>
    public static readonly TimeSpan MaxWindow = TimeSpan.FromSeconds(30);

    /// <summary>Transcribes the speech of <paramref name="audio"/> window by window with <paramref name="recognizer"/>.</summary>
    /// <param name="recognizer">The recognizer; called without <see cref="SpeechRecognitionOptions.VoiceActivity"/> for each window.</param>
    /// <param name="services">The container the detector is resolved from, or <see langword="null"/>.</param>
    /// <param name="audio">The recording.</param>
    /// <param name="options">The request, with <see cref="SpeechRecognitionOptions.VoiceActivity"/> set.</param>
    /// <param name="cancellationToken">Stops between windows and inside them.</param>
    /// <exception cref="InvalidOperationException">The container has no detector.</exception>
    public static IAsyncEnumerable<TranscriptionSegment> TranscribeAsync(ISpeechRecognizer recognizer, IServiceProvider? services, AudioBuffer audio, SpeechRecognitionOptions options,
        CancellationToken cancellationToken)
    {
        var detector = services?.GetService<IVoiceActivityDetector>()
            ?? throw new InvalidOperationException("SpeechRecognitionOptions.VoiceActivity needs a voice activity detector: register one with "
                + "services.AddTaskClient<IVoiceActivityDetector>(...), or attach one with recognizer.WithVoiceActivityDetector(detector).");
        return TranscribeAsync(recognizer, detector, audio, options, cancellationToken);
    }

    /// <summary>Transcribes the speech of <paramref name="audio"/> window by window with <paramref name="recognizer"/>.</summary>
    /// <param name="recognizer">The recognizer; called without <see cref="SpeechRecognitionOptions.VoiceActivity"/> for each window.</param>
    /// <param name="detector">The detector that finds the speech.</param>
    /// <param name="audio">The recording.</param>
    /// <param name="options">The request, with <see cref="SpeechRecognitionOptions.VoiceActivity"/> set.</param>
    /// <param name="cancellationToken">Stops between windows and inside them.</param>
    public static async IAsyncEnumerable<TranscriptionSegment> TranscribeAsync(ISpeechRecognizer recognizer, IVoiceActivityDetector detector, AudioBuffer audio,
        SpeechRecognitionOptions options, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var speech = await detector.DetectAsync(audio, options.VoiceActivity, cancellationToken).ConfigureAwait(false);
        var inner = options with { VoiceActivity = null };
        foreach (var (start, end) in Windows(speech, audio.SampleRate))
        {
            cancellationToken.ThrowIfCancellationRequested();
            var offset = TimeSpan.FromSeconds((double)start / audio.SampleRate);
            await foreach (var segment in recognizer.TranscribeStreamingAsync(Slice(audio, start, end), inner, cancellationToken).ConfigureAwait(false))
            {
                yield return segment with
                {
                    Start = segment.Start + offset,
                    End = segment.End + offset,
                    Words = [.. segment.Words.Select(w => w with { Start = w.Start + offset, End = w.End + offset })],
                };
            }
        }
    }

    /// <summary>Groups consecutive speech segments into windows of at most <see cref="MaxWindow"/> (a single longer segment is a window of its own).</summary>
    /// <param name="speech">The segments in time order.</param>
    /// <param name="sampleRate">The sample rate of the segment positions.</param>
    internal static IEnumerable<(long Start, long End)> Windows(IReadOnlyList<SpeechSegment> speech, int sampleRate)
    {
        long limit = (long)(MaxWindow.TotalSeconds * sampleRate);
        long start = -1;
        long end = 0;
        foreach (var segment in speech)
        {
            if (start >= 0 && segment.EndSample - start > limit)
            {
                yield return (start, end);
                start = -1;
            }

            if (start < 0)
            {
                start = segment.StartSample;
            }

            end = segment.EndSample;
        }

        if (start >= 0)
        {
            yield return (start, end);
        }
    }

    // A view of frames [start, end) of the recording (no copy; it owns nothing and is read while the recording is in use).
    private static AudioBuffer Slice(AudioBuffer audio, long start, long end)
    {
        int channels = audio.Channels;
        long first = Math.Clamp(start, 0, audio.FrameCount);
        long last = Math.Clamp(end, first, audio.FrameCount);
        return new AudioBuffer(audio.Samples.Slice((int)(first * channels), (int)((last - first) * channels)), audio.SampleRate, channels);
    }
}
