using System.Diagnostics;
using System.Globalization;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.ImageCodecs;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Tasks;
using Sharplight.Video;
using Sharplight.Vision;
using Sharplight.VideoGeneration;

namespace Sharplight.GenerateVideo;

/// <summary>Loads the model through the <see cref="SampleRuntime"/> container, creates its <see cref="IVideoGenerator"/> and writes the video.</summary>
internal sealed class VideoGenerationRunner(GenerateVideoSettings settings)
{
    /// <summary>Formats tried, in order, when the requested one has no encoder on this machine.</summary>
    private static readonly string[] s_fallbacks = [".webm", ".mp4", ".apng", ".gif"];

    /// <summary>The extensions of --reference files read as pictures.</summary>
    private static readonly string[] s_imageExtensions = [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"];

    /// <summary>The extensions only the bundled FFmpeg encoders write (GIF and APNG have managed encoders as well).</summary>
    private static readonly string[] s_bundledExtensions = [".mp4", ".m4v", ".webm", ".mov", ".mkv"];

    public async Task<int> RunAsync(CancellationToken cancellationToken)
    {
        using var runtime = new SampleRuntime();
        var encoders = runtime.Services.GetRequiredService<VideoEncoderCatalog>();
        string output = ResolveOutput(encoders);
        var provider = runtime.SelectProvider(settings.Cpu);
        using var device = provider.OpenDevice(SampleRuntime.GetDevice(provider, settings.Device));
        var stopwatch = Stopwatch.StartNew();
        using var model = await TaskModel.LoadAsync(runtime.Loader, new TaskLoadOptions
        {
            ModelPath = settings.Model,
            Auxiliary = Companions(),
            MatrixPrecision = settings.ReducedPrecision ? MatrixPrecision.Reduced : MatrixPrecision.Strict,
            Devices = [new DeviceSlot { Device = device }],
            Log = message => Console.Error.WriteLine(message.Split('\n')[0]),
        }, cancellationToken);
        using var generator = runtime.Services.GetRequiredService<TaskClientProvider>().Create<IVideoGenerator>(model);
        Console.WriteLine($"Loaded {generator.Metadata.ModelName} ({generator.Metadata.Architecture}) on {device.Info.Name} in {stopwatch.Elapsed.TotalSeconds:F1} s");
        var request = await RequestAsync(runtime.Services, cancellationToken);
        try
        {
            using var result = await GenerateAsync(generator, request, cancellationToken);
            await WriteAsync(encoders, output, result, cancellationToken);
        }
        finally
        {
            // The generator borrows the reference media.
            foreach (var reference in request.References)
            {
                reference.Image?.Dispose();
                reference.Video?.Audio?.Dispose();
                reference.Video?.Dispose();
                reference.Audio?.Dispose();
            }
        }

        return ExitCodes.Success;
    }

    /// <summary>The auxiliary sources: a companion folder for the text encoder and VAE, a second (low-noise) expert file, an image encoder folder.</summary>
    private Dictionary<string, string> Companions()
    {
        var companions = new Dictionary<string, string>(StringComparer.Ordinal);
        if (settings.Companions is { } folder)
        {
            companions[AuxiliaryRoles.TextEncoder] = folder;
            companions[AuxiliaryRoles.Vae] = folder;
        }

        if (settings.SecondTransformer is { } second)
        {
            companions[AuxiliaryRoles.SecondTransformer] = second;
        }

        if (settings.Vae is { } vae)
        {
            companions[AuxiliaryRoles.Vae] = vae;
        }

        if (settings.ImageEncoder is { } imageEncoder)
        {
            companions[AuxiliaryRoles.ImageEncoder] = imageEncoder;
        }

        if (settings.TextEncoder is { } textEncoder)
        {
            companions[AuxiliaryRoles.TextEncoder] = textEncoder;
        }

        if (settings.AudioVae is { } audioVae)
        {
            companions[AuxiliaryRoles.AudioVae] = audioVae;
        }

        return companions;
    }

    /// <summary>One generation with progress and timings per phase.</summary>
    private async Task<VideoGenerationResult> GenerateAsync(IVideoGenerator generator, VideoGenerationRequest request, CancellationToken cancellationToken)
    {
        var stopwatch = Stopwatch.StartNew();
        var phaseStart = new Dictionary<VideoGenerationPhase, double>();
        VideoGenerationResult? result = null;
        await foreach (var update in generator.GenerateStreamingAsync(request, Options(), cancellationToken))
        {
            phaseStart.TryAdd(update.Phase, stopwatch.Elapsed.TotalSeconds);
            result = update.Result ?? result;
            Console.Write($"\r{update.Phase,-12} {update.Step}/{update.TotalSteps}  {stopwatch.Elapsed.TotalSeconds:F1} s   ");
        }

        Console.WriteLine();
        double denoise = phaseStart.GetValueOrDefault(VideoGenerationPhase.Decoding) - phaseStart.GetValueOrDefault(VideoGenerationPhase.Denoising);
        double decode = phaseStart.GetValueOrDefault(VideoGenerationPhase.Completed) - phaseStart.GetValueOrDefault(VideoGenerationPhase.Decoding);
        Console.WriteLine($"total {stopwatch.Elapsed.TotalSeconds:F1} s (conditioning {phaseStart.GetValueOrDefault(VideoGenerationPhase.Denoising):F1} s, "
            + $"denoising {denoise:F1} s, decoding {decode:F1} s)");
        return result ?? throw new InvalidOperationException("Video generation produced no result.");
    }

    /// <summary>The request: the prompts, the keyframes and the reference media, each read by its file extension.</summary>
    private async Task<VideoGenerationRequest> RequestAsync(IServiceProvider services, CancellationToken cancellationToken)
    {
        var references = new List<VideoReference>();
        foreach (string path in settings.References)
        {
            if (!File.Exists(path))
            {
                throw new SampleException($"Reference '{path}' does not exist.", ExitCodes.InvalidInput);
            }

            string extension = Path.GetExtension(path).ToLowerInvariant();
            references.Add(extension == ".wav" ? VideoReference.FromAudio(services.GetRequiredService<IAudioFileDecoder>().Decode(path))
                : s_imageExtensions.Contains(extension) ? VideoReference.FromImage(ReadImage(path))
                : VideoReference.FromVideo(await services.GetRequiredService<VideoDecoderCatalog>().ReadClipAsync(path, cancellationToken: cancellationToken)));
        }

        return new VideoGenerationRequest
        {
            Prompt = settings.Prompt,
            NegativePrompt = settings.NegativePrompt,
            Image = settings.Image is null ? null : ReadImage(settings.Image),
            LastImage = settings.LastImage is null ? null : ReadImage(settings.LastImage),
            References = references,
        };
    }

    private VideoGenerationOptions Options() => new()
    {
        Width = settings.Width,
        Height = settings.Height,
        Frames = settings.Frames,
        FramesPerSecond = settings.FramesPerSecond,
        Steps = settings.Steps,
        GuidanceScale = settings.Guidance,
        GuidanceScale2 = settings.Guidance2,
        DynamicGuidance = settings.DynamicGuidance,
        TiledDecode = settings.TiledDecode,
        Seed = settings.Seed,
        Sampler = settings.Sampler,
        InitialNoise = settings.Noise is null ? null : ReadFloats(settings.Noise),
    };

    /// <summary>
    /// The output path, checked before the model loads: a format of the bundled FFmpeg (MP4, WebM, MOV, MKV) in a build without its
    /// libraries falls back to another available format (the managed GIF / APNG encoders) with a message; an unknown extension is an error.
    /// </summary>
    private string ResolveOutput(VideoEncoderCatalog encoders)
    {
        string output = settings.Output;
        if (!Path.HasExtension(output) || encoders.TryFindForPath(output, out _))
        {
            return output;
        }

        string extension = Path.GetExtension(output).ToLowerInvariant();
        string available = string.Join(", ", encoders.Available.SelectMany(e => e.FileExtensions));
        bool bundledFormat = s_bundledExtensions.Contains(extension);
        string? reason = bundledFormat && !BundledFfmpeg.IsAvailable
            ? $"{extension} needs the bundled FFmpeg libraries, which this build does not include ({BundledFfmpeg.UnavailableReason}; build them with native/ffmpeg/build.sh)"
            : null;
        string? fallback = s_fallbacks.FirstOrDefault(candidate => encoders.TryFindForPath("video" + candidate, out _));
        if (reason is null || fallback is null)
        {
            throw new SampleException($"No available encoder writes '{extension}' files (available: {available}).", ExitCodes.InvalidInput);
        }

        string replaced = Path.ChangeExtension(output, fallback);
        Console.Error.WriteLine($"warning: {reason}; writing {replaced} instead.");
        return replaced;
    }

    /// <summary>Writes a video file (the encoder chosen by the extension) or, without an extension, numbered PNGs into a folder.</summary>
    private async Task WriteAsync(VideoEncoderCatalog encoders, string output, VideoGenerationResult result, CancellationToken cancellationToken)
    {
        VideoClip video = result.Video;
        if (Path.HasExtension(output))
        {
            await encoders.SaveAsync(video, output, cancellationToken: cancellationToken);
            Console.WriteLine($"wrote {output} ({video.Frames.Count} frames, {video.Duration.TotalSeconds:F2} s at {video.FramesPerSecond} fps, seed {result.Seed})");
            return;
        }

        Directory.CreateDirectory(output);
        for (int i = 0; i < video.Frames.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            PngCodec.Write(Path.Combine(output, string.Create(CultureInfo.InvariantCulture, $"frame-{i:D4}.png")), video.Frames[i]);
        }

        Console.WriteLine($"wrote {video.Frames.Count} frames ({video.Duration.TotalSeconds:F2} s at {video.FramesPerSecond} fps, seed {result.Seed}) to {output}");
    }

    private static RgbImage ReadImage(string path)
        => File.Exists(path) ? ImageCodec.Read(path) : throw new SampleException($"Image '{path}' does not exist.", ExitCodes.InvalidInput);

    private static float[] ReadFloats(string path)
    {
        var bytes = File.ReadAllBytes(path);
        var values = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, values, 0, values.Length * sizeof(float));
        return values;
    }
}
