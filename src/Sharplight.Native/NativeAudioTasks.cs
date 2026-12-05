using System.Collections.Concurrent;
using System.Diagnostics;
using Sharplight.Audio;

namespace Sharplight.Native;

/// <summary>
/// Runs the audio task requests with callbacks (#1489) on the calling thread: progress and audio pieces reach the host on that thread, one call at a
/// time and never after the request function returned, whichever thread the client works on.
/// </summary>
internal static unsafe class NativeAudioTasks
{
    /// <summary>Separates <paramref name="mixture"/>; <paramref name="onProgress"/> (may be null) gets the fraction done after every segment.</summary>
    public static IReadOnlyList<SeparatedStem> Separate(IAudioSeparator separator, AudioBuffer mixture, AudioSeparationOptions options,
        delegate* unmanaged[Cdecl]<void*, NativeAudioProgress*, void> onProgress, void* userData, long started, CancellationToken cancellationToken)
    {
        if (onProgress == null)
        {
            return separator.SeparateAsync(mixture, options, null, cancellationToken).GetAwaiter().GetResult();
        }

        // The client reports on its own thread: the fractions are queued and passed on here.
        using var reports = new BlockingCollection<double>();
        var reporter = new QueuedProgress(reports);
        var separation = separator.SeparateAsync(mixture, options, reporter, cancellationToken);
        _ = separation.ContinueWith(_ => reporter.Complete(), CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
        foreach (double fraction in reports.GetConsumingEnumerable(CancellationToken.None))
        {
            SendProgress(onProgress, userData, 0, 0, fraction, started);
        }

        return separation.GetAwaiter().GetResult();
    }

    /// <summary>
    /// Generates music; with <paramref name="onProgress"/> or <paramref name="onAudio"/> (each may be null) through the streaming call, its updates passed
    /// on as they come.
    /// </summary>
    public static AudioGenerationResult GenerateMusic(IMusicGenerator generator, MusicGenerationRequest request, MusicGenerationOptions options,
        delegate* unmanaged[Cdecl]<void*, NativeAudioProgress*, void> onProgress, delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> onAudio,
        void* userData, long started, CancellationToken cancellationToken)
    {
        if (onProgress == null && onAudio == null)
        {
            return generator.GenerateAsync(request, options, cancellationToken).GetAwaiter().GetResult();
        }

        return Stream(generator.GenerateStreamingAsync(request, options, cancellationToken), onProgress, onAudio, userData, started, cancellationToken);
    }

    /// <summary>Generates audio; with <paramref name="onProgress"/> (may be null) through the streaming call, a report per denoising step.</summary>
    public static AudioGenerationResult GenerateAudio(IAudioGenerator generator, AudioGenerationRequest request, AudioGenerationOptions options,
        delegate* unmanaged[Cdecl]<void*, NativeAudioProgress*, void> onProgress, void* userData, long started, CancellationToken cancellationToken)
    {
        if (onProgress == null)
        {
            return generator.GenerateAsync(request, options, cancellationToken).GetAwaiter().GetResult();
        }

        return Stream(generator.GenerateStreamingAsync(request, options, cancellationToken), onProgress, null, userData, started, cancellationToken);
    }

    /// <summary>Reads a generation's updates, passes progress and previews on, and returns the last update's result.</summary>
    private static AudioGenerationResult Stream(IAsyncEnumerable<AudioGenerationUpdate> updates, delegate* unmanaged[Cdecl]<void*, NativeAudioProgress*, void> onProgress,
        delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> onAudio, void* userData, long started, CancellationToken cancellationToken)
    {
        AudioGenerationResult? result = null;
        double previewMs = 0;
        var stream = updates.GetAsyncEnumerator(cancellationToken);
        try
        {
            while (stream.MoveNextAsync().AsTask().GetAwaiter().GetResult())
            {
                var update = stream.Current;
                bool kept = false;
                try
                {
                    if (update.Preview is { FrameCount: > 0 } preview && onAudio != null)
                    {
                        SendAudio(onAudio, userData, preview, previewMs);
                        previewMs += preview.Duration.TotalMilliseconds;
                    }

                    if (onProgress != null)
                    {
                        double fraction = update.TotalSteps > 0 ? Math.Clamp((double)update.Step / update.TotalSteps, 0, 1) : 0;
                        SendProgress(onProgress, userData, update.Step, update.TotalSteps, fraction, started);
                    }

                    if (update.Result is { } final)
                    {
                        // The result goes to the caller (who disposes it); the rest of the update is ours.
                        result?.Dispose();
                        result = final;
                        kept = true;
                    }
                }
                finally
                {
                    if (kept)
                    {
                        update.Preview?.Dispose();
                    }
                    else
                    {
                        update.Dispose();
                    }
                }
            }

            cancellationToken.ThrowIfCancellationRequested();
            return result ?? throw new InvalidOperationException("The generation ended without a result.");
        }
        catch
        {
            result?.Dispose();
            throw;
        }
        finally
        {
            stream.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
    }

    private static void SendProgress(delegate* unmanaged[Cdecl]<void*, NativeAudioProgress*, void> onProgress, void* userData, long step, long total,
        double fraction, long started)
    {
        var progress = new NativeAudioProgress
        {
            StructSize = (uint)sizeof(NativeAudioProgress),
            Step = (ulong)Math.Max(0, step),
            TotalSteps = (ulong)Math.Max(0, total),
            Fraction = fraction,
            ElapsedMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds,
        };
        NativeCallbacks.Enter();
        try
        {
            onProgress(userData, &progress);
        }
        finally
        {
            NativeCallbacks.Exit();
        }
    }

    /// <summary>Calls the host with one piece of audio; the samples are pinned for the call.</summary>
    private static void SendAudio(delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> onAudio, void* userData, AudioBuffer piece, double startMs)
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
