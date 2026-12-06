using Sharplight.Llm.Serving.Speculative;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// The open engine (the default of every open package): requests run one at a time on a session of the model, each with its own sampling, and
/// further requests wait in a bounded FIFO queue (<see cref="ChatModelOptions.MaxQueue"/>; past it <see cref="QueueFullException"/>, HTTP 429).
/// <see cref="ChatModelOptions.MaxConcurrentRequests"/> &gt; 1 runs that many independent sessions side by side (each with its own KV cache and
/// activations over the shared weights), never merging their sequences into one step. Inside a session a request keeps the session's own prefix
/// (multi-turn KV reuse), single-sequence speculative decoding (draft head or n-gram drafts) and output constraints. Continuous batching is a
/// Sharplight Server feature.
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
        var one = SessionFootprint(model, options, contextLength, ChatEngineBuilder.UsesDraftHead(model, options));
        // Every session has its own state and activations over the shared weights.
        int sessions = SessionsFor(options);
        return one with { StateBytes = one.StateBytes * sessions, ActivationBytes = one.ActivationBytes * sessions };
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
            // As the batching engine: placement sees weights + state only, so the activations, the draft head and the towers leave room.
            bool mtp = ChatEngineBuilder.UsesDraftHead(model, chat);
            var fp = EstimateFootprint(model, chat, context.ContextLength, context.Devices);
            long headBytes = mtp ? SessionFootprint(model, chat, context.ContextLength, true).Total - SessionFootprint(model, chat, context.ContextLength, false).Total : 0;
            limit = Math.Max(0, total - fp.ActivationBytes - headBytes * SessionsFor(chat) - ChatEngineBuilder.MediaBytes(model, chat));
        }

        var (decoders, speculators) = CreateSessions(model, chat, SessionsFor(chat), context.ContextLength, limit, media, cancellationToken);
        GenerationEngineMedia? prompts = null;
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            prompts = ChatEngineBuilder.CreateMedia(model, chat, media, decoders[0]);
            return new SequentialEngine(decoders, speculators, model.Tokenizer, chat)
            {
                ChatTemplate = model.ChatTemplate,
                RecommendedSampling = model.RecommendedSampling,
                Media = prompts,
            };
        }
        catch
        {
            prompts?.Dispose();
            Release(decoders, speculators);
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
        var (decoders, speculators) = CreateSessions(model, chat, 1, context.ContextLength, null, media, cancellationToken);
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            ChatEngineBuilder.CompileMedia(model, chat, media, decoders[0]);
        }
        finally
        {
            Release(decoders, speculators);
        }
    }

    /// <summary>
    /// One session: the single-sequence decoder (an <see cref="InferenceSession"/>, or with drafts a one-slot decoder that rolls back rejected
    /// drafts) with its context, the draft head when it speculates with one, and the multimodal graph's activations when it takes media rows.
    /// </summary>
    private static ModelFootprint SessionFootprint(LlmModel model, ChatModelOptions chat, int contextLength, bool draftHead)
    {
        int drafts = ChatEngineBuilder.DraftTokens(model, chat);
        return model.EstimateFootprint(1, contextLength, null, drafts, draftHead, drafts > 0 ? drafts + 1 : null, null,
            ChatEngineBuilder.TakesMedia(model, chat), null, singleSlotSession: true);
    }

    /// <summary>The decoder and speculator of every session; released again when one fails.</summary>
    private static (List<IBatchDecoder> Decoders, List<ISpeculator?> Speculators) CreateSessions(LlmModel model, ChatModelOptions chat, int sessions,
        int contextLength, long? limit, bool media, CancellationToken cancellationToken)
    {
        var decoders = new List<IBatchDecoder>(sessions);
        var speculators = new List<ISpeculator?>(sessions);
        try
        {
            for (int i = 0; i < sessions; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var speculator = ChatEngineBuilder.CreateSpeculator(model, chat, 1, contextLength, null, media);
                speculators.Add(speculator);
                int drafts = speculator?.MaxDraftTokens ?? 0;
                decoders.Add(model.CreateBatchDecoder(1, contextLength, limit, drafts > 0 ? drafts + 1 : null, null, drafts, null, media,
                    singleSlotSession: true));
            }
        }
        catch
        {
            Release(decoders, speculators);
            throw;
        }

        return (decoders, speculators);
    }

    private static void Release(List<IBatchDecoder> decoders, List<ISpeculator?> speculators)
    {
        foreach (var d in decoders)
        {
            d.Dispose();
        }

        foreach (var s in speculators)
        {
            s?.Dispose();
        }
    }
}
