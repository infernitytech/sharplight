using System.Runtime.CompilerServices;
using Sharplight.Tasks;
using Sharplight.Video;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// A video generator that streams the phases with previews and decoded frames in chunks; records what it was asked. The default is
/// Wan-shaped (a start image, guidance, 1 + 4k frames); <see cref="FirstLastFrame"/> and <see cref="References"/> are the two MiniMax H3
/// checkpoints (guidance-distilled, 22 + 17k frames at 24 fps, a stereo sound track in the result).
/// </summary>
internal sealed class FakeVideoGenerator : IVideoGenerator
{
    /// <summary>The defaults the model reports.</summary>
    public VideoGenerationDefaults Defaults { get; set; } = new(64, 48, 9, 12, 4, 5f, "unipc", "blurry, static");

    /// <summary>What the model reports it accepts.</summary>
    public VideoGenerationCapabilities Capabilities { get; set; } = new() { SupportsImage = true, SizeMultiple = 16, FrameStep = 4 };

    /// <summary>The requests and options received.</summary>
    public List<(VideoGenerationRequest Request, VideoGenerationOptions Options)> Requests { get; } = [];

    /// <summary>When set, the stream waits on it after the first step (until cancelled).</summary>
    public TaskCompletionSource? Gate { get; set; }

    public TaskClientMetadata Metadata { get; init; } = new(Sharplight.Models.ModelKinds.VideoGeneration, "fake-wan", "wan");

    /// <summary>MiniMax H3's first / last frame checkpoint: an optional first and / or last frame, no references.</summary>
    public static FakeVideoGenerator FirstLastFrame() => new()
    {
        Defaults = new VideoGenerationDefaults(64, 32, 124, 24, 4, 1f, "euler", null),
        Capabilities = MiniMaxH3(references: false),
        Metadata = new TaskClientMetadata(Sharplight.Models.ModelKinds.VideoGeneration, "fake-h3-fl2va", "minimax_h3"),
    };

    /// <summary>MiniMax H3's reference checkpoint: up to 9 pictures, 3 videos and 3 audio clips, 12 in total; no keyframes.</summary>
    public static FakeVideoGenerator References() => new()
    {
        Defaults = new VideoGenerationDefaults(64, 32, 124, 24, 4, 1f, "euler", null),
        Capabilities = MiniMaxH3(references: true),
        Metadata = new TaskClientMetadata(Sharplight.Models.ModelKinds.VideoGeneration, "fake-h3-ref2va", "minimax_h3"),
    };

    private static VideoGenerationCapabilities MiniMaxH3(bool references) => new()
    {
        SupportsImage = !references,
        SupportsLastImage = !references,
        SupportsLastImageAlone = !references,
        MaxReferences = references ? 12 : 0,
        MaxReferenceImages = references ? 9 : 0,
        MaxReferenceVideos = references ? 3 : 0,
        MaxReferenceAudio = references ? 3 : 0,
        GeneratesAudio = true,
        UsesGuidance = false,
        FixedSampler = true,
        SizeMultiple = 32,
        FrameStep = 17,
        FrameBase = 22,
    };

    public Task<VideoGenerationResult> GenerateAsync(VideoGenerationRequest request, VideoGenerationOptions? options = null, CancellationToken cancellationToken = default)
        => throw new NotSupportedException("The page streams.");

    public async IAsyncEnumerable<VideoGenerationUpdate> GenerateStreamingAsync(VideoGenerationRequest request, VideoGenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        options ??= VideoGenerationOptions.Default;
        Requests.Add((request, options));
        yield return new VideoGenerationUpdate(VideoGenerationPhase.Conditioning, 0, 0);
        int steps = options.Steps ?? 4;
        for (int step = 1; step <= steps; step++)
        {
            await Task.Yield();
            cancellationToken.ThrowIfCancellationRequested();
            var preview = options.PreviewInterval > 0 && step % options.PreviewInterval == 0 ? new VideoClip([Frame(8, 8, step)], 1) : null;
            yield return new VideoGenerationUpdate(VideoGenerationPhase.Denoising, step, steps, Preview: preview);
            if (step == 1 && Gate is { } gate)
            {
                await gate.Task.WaitAsync(cancellationToken);
            }
        }

        int width = options.Width ?? Defaults.Width;
        int height = options.Height ?? Defaults.Height;
        int count = options.Frames ?? Defaults.Frames;
        var frames = Enumerable.Range(0, count).Select(i => Frame(width, height, i * 20)).ToList();
        double fps = options.FramesPerSecond ?? Defaults.FramesPerSecond;
        for (int start = 0; start < count; start += 4)
        {
            yield return new VideoGenerationUpdate(VideoGenerationPhase.Decoding, Math.Min(count, start + 4), count, Preview: new VideoClip(frames.Skip(start).Take(4).ToList(), fps));
        }

        long seed = options.Seed ?? 424242;
        var clip = new VideoClip(frames, fps);
        if (Capabilities.GeneratesAudio)
        {
            // A stereo tone as long as the clip, at MiniMax H3's 32 kHz.
            int sampleFrames = (int)Math.Round(count / fps * 32000);
            var samples = new float[sampleFrames * 2];
            for (int i = 0; i < sampleFrames; i++)
            {
                samples[2 * i] = samples[2 * i + 1] = 0.2f * MathF.Sin(i * 0.05f);
            }

            clip = clip with { Audio = new Sharplight.Audio.AudioBuffer(samples, 32000, 2) };
        }

        var result = new VideoGenerationResult(clip, seed);
        yield return new VideoGenerationUpdate(VideoGenerationPhase.Completed, steps, steps, result);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }

    private static RgbImage Frame(int width, int height, int tint) => FakeImageGenerator.Gradient(width, height, tint);
}
