using System.Diagnostics;
using Sharplight.Audio;
using Sharplight.Speech;

namespace Sharplight.Native;

/// <summary>
/// Runs <c>sharplight_model_synthesize_speech</c> (#1485) on the calling thread: the whole audio at once, or with an audio callback piece by
/// piece (<see cref="ISpeechSynthesizer.SynthesizeStreamingAsync"/>), the pieces copied one after the other into the result (#1518: no
/// concatenated managed array).
/// </summary>
internal static unsafe class NativeSpeechSynthesis
{
    /// <summary>Speaks <paramref name="text"/>; <paramref name="onAudio"/> (may be null) gets the pieces as they come.</summary>
    public static NativeSpeechResult* Run(ISpeechSynthesizer synthesizer, string text, SpeechSynthesisOptions options,
        delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> onAudio, void* userData, long started, NativeOutput output,
        CancellationToken cancellationToken)
    {
        if (onAudio == null)
        {
            using var whole = synthesizer.SynthesizeAsync(text, options, cancellationToken).GetAwaiter().GetResult();
            return NativeTaskResults.Speech([whole.Audio], whole.Audio.SampleRate, whole.Audio.Channels, whole.Voice, Stopwatch.GetElapsedTime(started),
                output);
        }

        var pieces = new List<AudioBuffer>();
        try
        {
            return Stream(synthesizer, text, options, onAudio, userData, started, output, pieces, cancellationToken);
        }
        finally
        {
            foreach (var piece in pieces)
            {
                piece.Dispose();
            }
        }
    }

    private static NativeSpeechResult* Stream(ISpeechSynthesizer synthesizer, string text, SpeechSynthesisOptions options,
        delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> onAudio, void* userData, long started, NativeOutput output, List<AudioBuffer> pieces,
        CancellationToken cancellationToken)
    {
        double startMs = 0;
        var stream = synthesizer.SynthesizeStreamingAsync(text, options, cancellationToken).GetAsyncEnumerator(cancellationToken);
        try
        {
            while (stream.MoveNextAsync().AsTask().GetAwaiter().GetResult())
            {
                var piece = stream.Current;
                if (piece.FrameCount == 0)
                {
                    piece.Dispose();
                    continue;
                }

                // The result is in the rate and channels of the first piece; a later piece that differs is converted (rare).
                bool keep = pieces.Count == 0 || (piece.SampleRate == pieces[0].SampleRate && piece.Channels == pieces[0].Channels);
                try
                {
                    pieces.Add(keep ? piece : piece.ConvertTo(pieces[0].SampleRate, pieces[0].Channels));
                    Send(onAudio, userData, piece, startMs);
                    startMs += piece.Duration.TotalMilliseconds;
                }
                finally
                {
                    // A converted piece is kept as its copy; the original goes back to the pool once the host has seen it.
                    if (!keep)
                    {
                        piece.Dispose();
                    }
                }
            }
        }
        finally
        {
            stream.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }

        cancellationToken.ThrowIfCancellationRequested();
        int sampleRate = pieces.Count > 0 ? pieces[0].SampleRate : synthesizer.SampleRate > 0 ? synthesizer.SampleRate : 24_000;
        int channels = pieces.Count > 0 ? pieces[0].Channels : 1;
        return NativeTaskResults.Speech(pieces, sampleRate, channels, voice: null, Stopwatch.GetElapsedTime(started), output);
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
}
