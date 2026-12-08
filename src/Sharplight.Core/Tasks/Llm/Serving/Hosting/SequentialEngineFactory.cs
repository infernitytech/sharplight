using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// The open engine (the default of every open package): requests run one at a time on a session of the model, each with its own sampling, and
/// further requests wait in a bounded FIFO queue (<see cref="ChatModelOptions.MaxQueue"/>; past it <see cref="QueueFullException"/>, HTTP 429).
/// <see cref="ChatModelOptions.MaxConcurrentRequests"/> &gt; 1 runs that many independent sessions side by side (each with its own KV cache and
/// activations over the shared weights), never merging their sequences into one step. Inside a session a request keeps the session's own prefix
/// (multi-turn KV reuse: a prompt that extends the session's context skips the shared part) and output constraints. Continuous batching,
/// the cross-request prefix cache and speculative decoding are Sharplight Server features.
/// </summary>
public sealed class SequentialEngineFactory : IGenerationEngineFactory
{
    /// <summary>The shared instance (the factory has no state).</summary>
    public static SequentialEngineFactory Default { get; } = new();

    /// <inheritdoc/>
    public string Name => "sequential";

    /// <summary>Sessions of an engine for <paramref name="chat"/>.</summary>
    internal static int SessionsFor(ChatModelOptions chat) => Math.Max(1, chat.MaxConcurrentRequests ?? 1);

    /// <inheritdoc/>
    public ModelFootprint EstimateFootprint(LlmModel model, ChatModelOptions options, int contextLength, IReadOnlyList<DeviceInfo> devices)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        var one = SessionFootprint(model, options, contextLength);
        // Every session has its own state and activations over the shared weights; the scratch share of the weights is the engine's, not a
        // session's. The media towers are the engine's one vision encoder / audio tower (one image or clip at a time), so they count once:
        // counted per session, 4 sessions of Gemma 4 E2B with 2,560 image tokens were estimated at 13.8 GB, 7.4 GB loaded (#2333).
        int sessions = SessionsFor(options);
        long shared = PlacementPlanner.ScratchBytes(one.WeightBytes);
        var towers = ChatEngineBuilder.MediaFootprint(model, options);
        return new ModelFootprint(one.WeightBytes + towers.WeightBytes, one.StateBytes * sessions + towers.StateBytes,
            (one.ActivationBytes - shared) * sessions + shared + towers.ActivationBytes);
    }

    /// <inheritdoc/>
    public long? EstimateSmallestBytes(LlmModel model, ChatModelOptions options, int contextLength, IReadOnlyList<DeviceInfo> devices) => null;

    /// <inheritdoc/>
    public IGenerationEngine Create(GenerationEngineContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        var (model, chat) = (context.Model, context.Options);
        bool media = ChatEngineBuilder.TakesMedia(model, chat);
        long? limit = null;
        if (context.MemoryLimit is { } total)
        {
            // Placement sees the decoders' weights + state only, so their activations and the towers leave room.
            var fp = EstimateFootprint(model, chat, context.ContextLength, context.Devices);
            var towers = ChatEngineBuilder.MediaFootprint(model, chat);
            limit = Math.Max(0, total - (fp.ActivationBytes - towers.ActivationBytes) - towers.Total);
        }

        var decoders = CreateSessions(model, SessionsFor(chat), context.ContextLength, limit, media, cancellationToken);
        GenerationEngineMedia? prompts = null;
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            prompts = ChatEngineBuilder.CreateMedia(model, chat, media, decoders[0]);
            return new SequentialEngine(decoders, model.Tokenizer, chat)
            {
                ChatTemplate = model.ChatTemplate,
                RecommendedSampling = model.RecommendedSampling,
                Media = prompts,
            };
        }
        catch
        {
            prompts?.Dispose();
            Release(decoders);
            throw;
        }
    }

    /// <inheritdoc/>
    public void Compile(GenerationEngineContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        var (model, chat) = (context.Model, context.Options);
        bool media = ChatEngineBuilder.TakesMedia(model, chat);
        // One session compiles every kernel the others run.
        var decoders = CreateSessions(model, 1, context.ContextLength, null, media, cancellationToken);
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            ChatEngineBuilder.CompileMedia(model, chat, media, decoders[0]);
        }
        finally
        {
            Release(decoders);
        }
    }

    /// <summary>
    /// One session: the single-sequence decoder (an <see cref="InferenceSession"/>) with its context, and the media embedding rows of the
    /// multimodal graph when it takes media rows (the towers are the engine's, <see cref="ChatEngineBuilder.MediaFootprint"/>).
    /// </summary>
    private static ModelFootprint SessionFootprint(LlmModel model, ChatModelOptions chat, int contextLength)
    {
        var fp = model.EstimateFootprint(1, contextLength, null, 0, false, null, null, false, null, singleSlotSession: true);
        return ChatEngineBuilder.TakesMedia(model, chat) && model.SupportsMediaInput && !model.IsDiffusion
            ? fp with { ActivationBytes = fp.ActivationBytes + model.MediaRowBytes }
            : fp;
    }

    /// <summary>The decoder of every session; released again when one fails.</summary>
    private static List<IBatchDecoder> CreateSessions(LlmModel model, int sessions, int contextLength, long? limit, bool media,
        CancellationToken cancellationToken)
    {
        var decoders = new List<IBatchDecoder>(sessions);
        try
        {
            for (int i = 0; i < sessions; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                decoders.Add(model.CreateBatchDecoder(1, contextLength, limit, media));
            }
        }
        catch
        {
            Release(decoders);
            throw;
        }

        return decoders;
    }

    private static void Release(List<IBatchDecoder> decoders)
    {
        foreach (var d in decoders)
        {
            d.Dispose();
        }
    }
}
