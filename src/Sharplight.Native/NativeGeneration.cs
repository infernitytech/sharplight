using System.Diagnostics;
using System.Runtime.CompilerServices;
using Sharplight.ImageGeneration;
using Sharplight.Tasks;
using Sharplight.ThreeD;
using Sharplight.VideoEnhancement;
using Sharplight.VideoGeneration;

namespace Sharplight.Native;

/// <summary>
/// Runs the generation functions of the C API (#1488) on the calling thread: the whole result at once, or the streaming call when the host
/// wants progress (its reports go to the host as they come, the result is the stream's last update). One generation of a client runs at a
/// time (as the server's image endpoints gate them): generators keep per-run state on their devices.
/// </summary>
internal static unsafe class NativeGeneration
{
    private static readonly ConditionalWeakTable<ITaskClient, SemaphoreSlim> s_gates = [];

    /// <summary>Generates images.</summary>
    public static nint Image(IImageGenerator generator, ImageGenerationRequest request, ImageGenerationOptions options,
        GenerationProgressSink progress, long started, NativeOutput output, CancellationToken cancellationToken) => Exclusive(generator, cancellationToken, () =>
    {
        ImageGenerationResult? result;
        if (!progress.Active)
        {
            result = generator.GenerateAsync(request, options, cancellationToken).GetAwaiter().GetResult();
        }
        else
        {
            result = Stream(generator.GenerateStreamingAsync(request, options, cancellationToken), cancellationToken, update =>
            {
                if (update.Result is null)
                {
                    progress.Report(GenerationProgressSink.Denoising, update.Step, update.TotalSteps, update.Preview is { } preview ? [preview] : null);
                }

                return update.Result;
            });
        }

        // The images own pooled pixels: copied into the native block, then returned to the pool (#1514).
        using var owned = result ?? throw new InvalidOperationException("The image generation ended without a result.");
        return (nint)NativeGenerationResults.Images(owned, Stopwatch.GetElapsedTime(started), output);
    });

    /// <summary>Generates a video.</summary>
    public static nint Video(IVideoGenerator generator, VideoGenerationRequest request, VideoGenerationOptions options,
        GenerationProgressSink progress, long started, NativeOutput output, CancellationToken cancellationToken) => Exclusive(generator, cancellationToken, () =>
    {
        VideoGenerationResult? result;
        if (!progress.Active)
        {
            result = generator.GenerateAsync(request, options, cancellationToken).GetAwaiter().GetResult();
        }
        else
        {
            result = Stream(generator.GenerateStreamingAsync(request, options, cancellationToken), cancellationToken, update =>
            {
                if (update.Phase != VideoGenerationPhase.Completed && update.Result is null)
                {
                    var phase = update.Phase switch
                    {
                        VideoGenerationPhase.Conditioning => GenerationProgressSink.Conditioning,
                        VideoGenerationPhase.Decoding => GenerationProgressSink.Decoding,
                        _ => GenerationProgressSink.Denoising,
                    };
                    progress.Report(phase, update.Step, update.TotalSteps, update.Preview?.Frames);
                }

                return update.Result;
            });
        }

        if (result is null)
        {
            throw new InvalidOperationException("The video generation ended without a result.");
        }

        using var owned = result;
        return (nint)NativeGenerationResults.Video(owned.Video, owned.Seed, Stopwatch.GetElapsedTime(started), output);
    });

    /// <summary>Restores and upscales frames.</summary>
    public static nint Enhance(IVideoEnhancer enhancer, VideoEnhancementRequest request, VideoEnhancementOptions options,
        GenerationProgressSink progress, long started, NativeOutput output, CancellationToken cancellationToken) => Exclusive(enhancer, cancellationToken, () =>
    {
        VideoEnhancementResult? result;
        if (!progress.Active)
        {
            result = enhancer.EnhanceAsync(request, options, cancellationToken).GetAwaiter().GetResult();
        }
        else
        {
            result = Stream(enhancer.EnhanceStreamingAsync(request, options, cancellationToken), cancellationToken, update =>
            {
                if (update.Phase != VideoEnhancementPhase.Completed && update.Result is null)
                {
                    var phase = update.Phase switch
                    {
                        VideoEnhancementPhase.Encoding => GenerationProgressSink.Encoding,
                        VideoEnhancementPhase.Decoding => GenerationProgressSink.Decoding,
                        _ => GenerationProgressSink.Restoring,
                    };
                    progress.Report(phase, update.Step, update.TotalSteps, update.Preview?.Frames);
                }

                return update.Result;
            });
        }

        if (result is null)
        {
            throw new InvalidOperationException("The video enhancement ended without a result.");
        }

        using var owned = result;
        return (nint)NativeGenerationResults.Video(owned.Video, owned.Seed, Stopwatch.GetElapsedTime(started), output);
    });

    /// <summary>Generates a 3D object; the client's progress (any thread) reaches the host on the calling thread.</summary>
    public static nint Mesh(IMeshGenerator generator, MeshGenerationRequest request, MeshGenerationOptions options, bool glb, NativeOutput output,
        GenerationProgressSink progress, long started, CancellationToken cancellationToken) => Exclusive(generator, cancellationToken, () =>
    {
        MeshGenerationResult result;
        if (!progress.Active)
        {
            result = generator.GenerateAsync(request, options, progress: null, cancellationToken).GetAwaiter().GetResult();
        }
        else
        {
            using var queue = new ProgressQueue();
            var work = Task.Run(() => generator.GenerateAsync(request, options, queue, cancellationToken), cancellationToken);
            result = queue.Drain(work, progress.Report);
        }

        using var owned = result;
        return (nint)NativeGenerationResults.Mesh(owned.Mesh, owned.Seed, glb, Stopwatch.GetElapsedTime(started), output);
    });

    /// <summary>Enumerates <paramref name="updates"/> on the calling thread; <paramref name="take"/> reports each and returns its result, if any.</summary>
    private static TResult? Stream<TUpdate, TResult>(IAsyncEnumerable<TUpdate> updates, CancellationToken cancellationToken, Func<TUpdate, TResult?> take)
        where TResult : class
    {
        TResult? result = null;
        var stream = updates.GetAsyncEnumerator(cancellationToken);
        try
        {
            while (stream.MoveNextAsync().AsTask().GetAwaiter().GetResult())
            {
                result = take(stream.Current) ?? result;
            }
        }
        finally
        {
            stream.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }

        cancellationToken.ThrowIfCancellationRequested();
        return result;
    }

    /// <summary>Runs <paramref name="body"/> while no other generation of <paramref name="client"/> runs.</summary>
    private static T Exclusive<T>(ITaskClient client, CancellationToken cancellationToken, Func<T> body)
    {
        var gate = s_gates.GetValue(client, _ => new SemaphoreSlim(1, 1));
        gate.Wait(cancellationToken);
        try
        {
            return body();
        }
        finally
        {
            gate.Release();
        }
    }
}
