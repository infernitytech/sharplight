using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Storage;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Video;
using Sharplight.Vision;

namespace Sharplight.Hosting.Loaders;

/// <summary>Loads <see cref="HostedModelKind.Chat"/> models with <see cref="LlmChatModelLoader"/> (one engine and scheduler per model).</summary>
internal sealed class ChatModelLoaderFactory : IHostedModelLoaderFactory
{
    /// <inheritdoc/>
    public bool CanLoad(HostedModelSettings model) => model.Kind == HostedModelKind.Chat;

    /// <inheritdoc/>
    public IHostedModelLoader CreateLoader(HostedModelLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        var settings = context.Settings;
        var loader = context.Services.GetRequiredService<ModelLoader>();
        var auxiliary = settings.Projector is { } projector ? settings.Auxiliary.Values.Append(projector) : settings.Auxiliary.Values;
        return new PlacedModelLoader(HostedModelKind.Chat, context,
            () => FileFootprint.Estimate(settings.Path, auxiliary) + LlmChatModelLoader.EstimateOwnVoiceFootprint(loader, settings.Path, new ChatModelOptions { OwnVoice = settings.OwnVoice }).Total,
            placement => new LlmChatModelLoader(loader, settings.Name, settings.Path, CreateLoadOptions(context, placement), CreateChatOptions(context)));
    }

    /// <inheritdoc/>
    public ModelFootprint EstimateFootprint(HostedModelLoadContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        var load = CreateLoadOptions(context, new DevicePlacement([], null));
        var loader = context.Services.GetRequiredService<ModelLoader>();
        // Sizing needs only the start of the files: the header of a partial download is enough.
        using var model = new LlmModel(TaskModel.Load(loader, context.Sources ?? loader.OpenHeader(context.Settings.Path, load.Auxiliary), load, cancellationToken));
        var chat = CreateChatOptions(context);
        var footprint = LlmChatModelLoader.EstimateFootprint(model, chat, load.ContextLength);
        // The model's own voice (#1187): its speech models' memory is admitted with the model.
        var voice = LlmChatModelLoader.EstimateOwnVoiceFootprint(loader, context.Settings.Path, chat);
        return new ModelFootprint(footprint.WeightBytes + voice.WeightBytes, footprint.StateBytes + voice.StateBytes, footprint.ActivationBytes + voice.ActivationBytes);
    }

    /// <inheritdoc/>
    public void Compile(HostedModelLoadContext context, DevicePlacement placement, CompilationArtifacts artifacts, IProgress<LoadProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(placement);
        ArgumentNullException.ThrowIfNull(artifacts);
        var load = CreateLoadOptions(context, placement);
        load.Artifacts = artifacts;
        load.Progress = progress;
        var loader = context.Services.GetRequiredService<ModelLoader>();
        new LlmChatModelLoader(loader, context.Settings.Name, context.Settings.Path, load, CreateChatOptions(context)).Compile(cancellationToken);
    }

    private static LlmLoadOptions CreateLoadOptions(HostedModelLoadContext context, DevicePlacement placement)
    {
        var settings = context.Settings;
        var auxiliary = new Dictionary<string, string>(settings.Auxiliary, StringComparer.Ordinal);
        if (settings.Projector is { } projector)
        {
            auxiliary[AuxiliaryRoles.Mmproj] = projector;
        }

        var load = new LlmLoadOptions
        {
            ModelPath = settings.Path,
            Devices = [.. placement.Devices],
            Fallback = placement.Fallback,
            Experts = settings.Experts.Clone(),
            MatrixPrecision = settings.MatrixPrecision,
            BatchInvariant = settings.BatchInvariant,
            Adapter = { PackageGraphs = settings.PackageGraphs },
            AudioFeatureExtraction = settings.AudioFeatureExtraction,
            ContextLength = settings.ContextLength,
            MaxBatchTokens = settings.BatchTokens,
            Slots = Math.Max(1, settings.Slots),
            KvCacheType = settings.KvCacheType is { } type ? DataType.Get(type) : null,
            Auxiliary = auxiliary,
        };
        load.DisabledFeatures.UnionWith(settings.DisabledFeatures);
        context.Options.ConfigureLoad?.Invoke(settings, load);
        load.Log ??= HostedLoadWarnings.For(context);
        return load;
    }

    /// <summary>The chat model's options for a hosted model: its engine settings, speculators and service defaults.</summary>
    internal static ChatModelOptions CreateChatOptions(HostedModelLoadContext context)
    {
        var settings = context.Settings;
        var chat = new ChatModelOptions
        {
            Slots = settings.Slots,
            MicroBatches = settings.MicroBatches,
            KvCacheTokens = settings.KvCacheTokens,
            KvStateSnapshots = settings.KvStateSnapshots,
            KvWindowSlots = settings.KvWindowSlots,
            Engine = new EngineOptions
            {
                MaxQueue = settings.MaxQueue,
                PrefillChunk = settings.PrefillChunk,
                PrefixCache = settings.PrefixCache,
                MaxBatchTokens = settings.StepTokens ?? 0,
                MinBatchTokens = settings.MinStepTokens ?? new EngineOptions().MinBatchTokens,
                MaxInterTokenLatency = settings.MaxInterTokenLatency,
                MaxStepStretch = settings.MaxStepStretch ?? new EngineOptions().MaxStepStretch,
                MaxWaveHold = settings.MaxWaveHold,
                KvAdmission = settings.KvAdmission ?? new EngineOptions().KvAdmission,
                SpeculationMaxBatch = settings.SpeculationMaxBatch,
                RequestFinished = LogFailures(context),
            },
            NgramDraftTokens = settings.NgramDraftTokens,
            MtpDraftTokens = settings.MtpDraftTokens,
            DraftMinConfidence = settings.DraftMinConfidence,
            OwnVoice = settings.OwnVoice,
            Service = new ModelServiceOptions
            {
                ChatTemplate = settings.ChatTemplate is { } path ? ReadTemplate(path) : null, ImageDecoder = ImageDecoder(context),
                VideoDecoder = VideoDecoder(context),
                ResponseFormatHint = settings.ResponseFormatHint ?? true,
            },
            VoiceLibrary = context.Services.GetService<StorageLayout>() is { } storage ? new Speech.VoiceLibrary(storage) : null,
        };
        context.Options.ConfigureChat?.Invoke(settings, chat);
        return chat;
    }

    /// <summary>
    /// Chat image parts decode through the registered <see cref="IImageDecoder"/> (<c>services.AddImageCodecs()</c>, which
    /// <c>AddSharplight()</c> includes); without one the chat layer reads PNG only and refuses other formats with an error naming that call (#1055).
    /// </summary>
    private static Func<ImageData, RgbImage>? ImageDecoder(HostedModelLoadContext context) =>
        context.Services.GetService<IImageDecoder>() is { } decoder ? image => decoder.DecodeRgb(image.Bytes.Span) : null;

    /// <summary>
    /// Chat video parts with file bytes decode through the registered <see cref="IVideoDecoder"/> (<c>services.AddSharplightVideo()</c>, which
    /// <c>AddSharplight()</c> includes; the bundled FFmpeg), sampled as Qwen does (<see cref="ChatVideoDecoder"/>, 2 frames per second); without an
    /// available decoder only decoded frames are accepted.
    /// </summary>
    private static Func<VideoData, VideoClip>? VideoDecoder(HostedModelLoadContext context) =>
        context.Services.GetService<VideoDecoderCatalog>() is { } catalog && catalog.TryFind(out IVideoDecoder? decoder)
            ? new ChatVideoDecoder(decoder, storage: context.Services.GetService<StorageLayout>()).Decode
            : null;

    /// <summary>Writes requests that failed, timed out or ended without a token to the host's log (<c>ConfigureChat</c> can set another callback).</summary>
    private static Action<FinishedRequest>? LogFailures(HostedModelLoadContext context)
    {
        var logger = context.Services.GetService<ILoggerFactory>()?.CreateLogger<ModelHostManager>();
        Action<string>? log = context.Options.Log ?? (logger is null ? null : message => logger.LogWarning("{Message}", message));
        if (log is null)
        {
            return null;
        }

        string model = context.Settings.Name;
        return request =>
        {
            if (FailureLine(model, request) is { } line)
            {
                log(line);
            }
        };
    }

    /// <summary>The log line of a request worth one (null: it was answered, or cancelled).</summary>
    internal static string? FailureLine(string model, FinishedRequest request)
    {
        string? what = request.Finish switch
        {
            FinishReason.Error => "failed",
            FinishReason.Timeout => "timed out",
            FinishReason.Stop when request.Usage.CompletionTokens == 0 => "ended without a token",
            _ => null,
        };
        return what is null
            ? null
            : $"model '{model}': request {request.Id} {what} ({request.Finish}, {request.Usage.PromptTokens} prompt tokens, {request.Usage.CompletionTokens} completion tokens){(request.Error is { } error ? ": " + error : "")}";
    }

    private static string ReadTemplate(string path)
    {
        return File.Exists(path) ? File.ReadAllText(path) : throw new FileNotFoundException($"Chat template '{path}' does not exist.", path);
    }
}
