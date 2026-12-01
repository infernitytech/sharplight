using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Speculative;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Hosting.Loaders;

/// <summary>Loads <see cref="ModelKind.Chat"/> models with <see cref="LlmChatModelLoader"/> (one engine and scheduler per model).</summary>
public sealed class ChatModelLoaderFactory : IHostedModelLoaderFactory
{
    /// <inheritdoc/>
    public bool CanLoad(HostedModelSettings model) => model.Kind == ModelKind.Chat;

    /// <inheritdoc/>
    public IHostedModelLoader CreateLoader(HostedModelLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        var settings = context.Settings;
        var loader = context.Services.GetRequiredService<ModelLoader>();
        var auxiliary = settings.Projector is { } projector ? settings.Auxiliary.Values.Append(projector) : settings.Auxiliary.Values;
        return new PlacedModelLoader(ModelKind.Chat, context, () => FileFootprint.Estimate(settings.Path, auxiliary),
            placement => new LlmChatModelLoader(loader, settings.Name, settings.Path, CreateLoadOptions(context, placement), CreateChatOptions(context)));
    }

    /// <inheritdoc/>
    public ModelFootprint EstimateFootprint(HostedModelLoadContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        var load = CreateLoadOptions(context, new DevicePlacement([], null));
        var loader = context.Services.GetRequiredService<ModelLoader>();
        using var model = context.Sources is { } sources
            ? LlmModel.Load(loader, sources, load, cancellationToken)
            : LlmModel.LoadHeader(loader, context.Settings.Path, load, cancellationToken);
        return LlmChatModelLoader.EstimateFootprint(model, CreateChatOptions(context), load.ContextLength);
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
            Devices = [.. placement.Devices],
            Fallback = placement.Fallback,
            ExpertsOnDisk = settings.ExpertsOnDisk,
            ExpertCacheBytes = settings.ExpertCacheBytes,
            ExpertReadDepth = settings.ExpertReadDepth,
            ExpertPredictionLayers = settings.ExpertPredictionLayers,
            MatrixPrecision = settings.MatrixPrecision,
            ContextLength = settings.ContextLength,
            MaxBatchTokens = settings.BatchTokens,
            Sequences = Math.Max(1, settings.Slots),
            KvCacheType = settings.KvCacheType is { } type ? DataType.Get(type) : null,
            AllowReducedPrecision = settings.ReducedPrecision,
            BlockScaledFp8 = settings.BlockScaledFp8,
            Auxiliary = auxiliary,
        };
        context.Options.ConfigureLoad?.Invoke(settings, load);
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
                StepFloor = settings.StepFloor ?? new EngineOptions().StepFloor,
                BatchTokensPerSequence = settings.StepRowsPerSequence ?? new EngineOptions().BatchTokensPerSequence,
                KvAdmission = settings.KvAdmission ?? new EngineOptions().KvAdmission,
                StepShapeBuckets = settings.StepShapeBuckets ?? new EngineOptions().StepShapeBuckets,
                SpeculationMaxBatch = settings.SpeculationMaxBatch,
            },
            Speculator = settings.NgramDraftTokens > 0 ? _ => new NgramSpeculator(settings.NgramDraftTokens) : null,
            MtpDraftTokens = settings.MtpDraftTokens,
            Service = new ModelServiceOptions { ChatTemplate = settings.ChatTemplate is { } path ? ReadTemplate(path) : null, ImageDecoder = ChatImageDecoder.Decode },
        };
        context.Options.ConfigureChat?.Invoke(settings, chat);
        return chat;
    }

    private static string ReadTemplate(string path)
    {
        return File.Exists(path) ? File.ReadAllText(path) : throw new FileNotFoundException($"Chat template '{path}' does not exist.", path);
    }
}
