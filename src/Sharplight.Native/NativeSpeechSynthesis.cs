using System.Diagnostics;
using Sharplight.Audio;
using Sharplight.Speech;

namespace Sharplight.Native;

/// <summary>
/// Runs <c>sharplight_model_synthesize_speech</c> (#1485) on the calling thread: the whole audio at once, or with an audio callback piece by
/// piece (<see cref="ISpeechSynthesizer.SynthesizeStreamingAsync"/>), the pieces concatenated for the result.
/// </summary>
internal static unsafe class NativeSpeechSynthesis
{
    /// <summary>Speaks <paramref name="text"/>; <paramref name="onAudio"/> (may be null) gets the pieces as they come.</summary>
    public static NativeSpeechResult* Run(ISpeechSynthesizer synthesizer, string text, SpeechSynthesisOptions options,
        delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> onAudio, void* userData, long started, CancellationToken cancellationToken)
    {
        if (onAudio == null)
        {
            var whole = synthesizer.SynthesizeAsync(text, options, cancellationToken).GetAwaiter().GetResult();
            return NativeTaskResults.Speech(whole.Audio, whole.Voice, Stopwatch.GetElapsedTime(started));
        }

        var pieces = new List<AudioBuffer>();
        double startMs = 0;
        var stream = synthesizer.SynthesizeStreamingAsync(text, options, cancellationToken).GetAsyncEnumerator(cancellationToken);
        try
        {
            while (stream.MoveNextAsync().AsTask().GetAwaiter().GetResult())
            {
                var piece = stream.Current;
                if (piece.FrameCount == 0)
                {
                    continue;
                }

                pieces.Add(piece);
                Send(onAudio, userData, piece, startMs);
                startMs += piece.Duration.TotalMilliseconds;
            }
        }
        finally
        {
            stream.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }

        cancellationToken.ThrowIfCancellationRequested();
        return NativeTaskResults.Speech(Concatenate(pieces, synthesizer.SampleRate), voice: null, Stopwatch.GetElapsedTime(started));
    }

    /// <summary>Calls the host with one piece; the samples are pinned for the call.</summary>
    internal static void Send(delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> onAudio, void* userData, AudioBuffer piece, double startMs)
    {
        using var pin = piece.Samples.Pin();
        var chunk = new NativeAudioChunk
        {
            StructSize = (uint)sizeof(NativeAudioChunk),
            Channels = (uint)piece.Channels,
            Frames = (nuint)piece.FrameCount,
            StartMs = startMs,
            Samples = (float*)pin.Pointer,
            SampleRate = (uint)piece.SampleRate,
        };
        NativeCallbacks.Enter();
        try
        {
            onAudio(userData, &chunk);
        }
        finally
        {
            NativeCallbacks.Exit();
        }
    }

    /// <summary>The pieces one after the other, in the rate and channels of the first (later pieces are converted when they differ).</summary>
    private static AudioBuffer Concatenate(List<AudioBuffer> pieces, int sampleRate)
    {
        if (pieces.Count == 0)
        {
            return new AudioBuffer(ReadOnlyMemory<float>.Empty, sampleRate > 0 ? sampleRate : 24_000);
        }

        var first = pieces[0];
        var converted = pieces.Select(piece => piece.SampleRate == first.SampleRate && piece.Channels == first.Channels
            ? piece
            : piece.ConvertTo(first.SampleRate, first.Channels)).ToList();
        var samples = new float[converted.Sum(piece => piece.Samples.Length)];
        int at = 0;
        foreach (var piece in converted)
        {
            piece.Samples.Span.CopyTo(samples.AsSpan(at));
            at += piece.Samples.Length;
        }

        return new AudioBuffer(samples, first.SampleRate, first.Channels);
    }
}
