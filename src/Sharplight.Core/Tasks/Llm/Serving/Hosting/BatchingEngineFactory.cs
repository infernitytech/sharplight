using Sharplight.Llm.Serving.Speculative;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// The continuous-batching engine (<c>InferenceEngine</c>): several sequences per forward pass, chunked prefill mixed with decoding, a paged KV
/// cache shared by the slots with a cross-request prefix cache, decode micro-batches over pipelines and latency-bounded steps. Batching is a
/// Sharplight Server feature: this factory and the engine behind it move to Sharplight Server (open-core split, #1946 step 2); until then the
/// server registers it explicitly, and the open packages serve the sequential engine (<see cref="SequentialEngineFactory"/>).
/// </summary>
/// <param name="options">Slots, cache and scheduler settings; defaults when null.</param>
public sealed class BatchingEngineFactory(BatchingEngineOptions? options = null) : IGenerationEngineFactory
{
    /// <summary>Bytes a shrunk default cache leaves unused for the placement's rounding.</summary>
    private const long ShrinkMargin = 256L << 20;

    /// <summary>The engine settings.</summary>
    public BatchingEngineOptions Options { get; } = options ?? new();

    /// <inheritdoc/>
    public string Name => "batching";

    /// <inheritdoc/>
    public ModelFootprint EstimateFootprint(LlmModel model, ChatModelOptions options, int contextLength, IReadOnlyList<DeviceInfo> devices)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(devices);
        var fp = Footprint(model, options, contextLength, ChatEngineBuilder.UsesDraftHead(model, options));
        // Micro-batches: the lanes' decoders share the weights and split the slots and the cache; each has its own activations.
        int lanes = Lanes(options, Speculates(model, options), devices, null);
        return fp with { ActivationBytes = fp.ActivationBytes * lanes };
    }

    /// <inheritdoc/>
    public long? EstimateSmallestBytes(LlmModel model, ChatModelOptions options, int contextLength, IReadOnlyList<DeviceInfo> devices)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(devices);
        if (options.KvCacheTokens is not null || devices.Count != 1 || DefaultKvCache(model, options, contextLength) is not { } kv)
        {
            return null;
        }

        return EstimateFootprint(model, options, contextLength, devices).Total - (kv.Tokens - kv.Least) * kv.PerToken + ShrinkMargin;
    }

    /// <inheritdoc/>
    public IGenerationEngine Create(GenerationEngineContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        var (model, chat) = (context.Model, context.Options);
        bool media = ChatEngineBuilder.TakesMedia(model, chat);
        int lanes = Lanes(chat, Speculates(model, chat), context.Devices, context.Log);
        long? limit = null;
        if (context.MemoryLimit is { } total)
        {
            // The limit covers the whole engine on the primary device; placement only sees weights + state, so leave room for activations.
            // The draft head (compiled first) and the vision encoder take their shares of the limit too.
            bool mtp = ChatEngineBuilder.UsesDraftHead(model, chat);
            var fp = EstimateFootprint(model, chat, context.ContextLength, context.Devices);
            long headBytes = mtp ? fp.Total - Footprint(model, chat, context.ContextLength, draftHead: false).Total : 0;
            limit = Math.Max(0, total - fp.ActivationBytes - headBytes - ChatEngineBuilder.MediaBytes(model, chat));
        }

        var (speculator, engineOptions, decoders) = CreateDecoders(model, chat, context.ContextLength, limit,
            KvTokensFor(model, chat, context, context.MemoryLimit), media, lanes, cancellationToken);
        GenerationEngineMedia? prompts = null;
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            prompts = ChatEngineBuilder.CreateMedia(model, chat, media, decoders[0]);
            return new InferenceEngine(decoders, model.Tokenizer, engineOptions)
            {
                ChatTemplate = model.ChatTemplate,
                RecommendedSampling = model.RecommendedSampling,
                Media = prompts,
            };
        }
        catch
        {
            prompts?.Dispose();
            foreach (var d in decoders)
            {
                d.Dispose();
            }

            speculator?.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public void Compile(GenerationEngineContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        var (model, chat) = (context.Model, context.Options);
        bool media = ChatEngineBuilder.TakesMedia(model, chat);
        int lanes = Lanes(chat, Speculates(model, chat), context.Devices, context.Log);
        var (speculator, _, decoders) = CreateDecoders(model, chat, context.ContextLength, null, chat.KvCacheTokens, media, lanes, cancellationToken);
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            ChatEngineBuilder.CompileMedia(model, chat, media, decoders[0]);
        }
        finally
        {
            foreach (var d in decoders)
            {
                d.Dispose();
            }

            speculator?.Dispose();
        }
    }

    /// <summary>Whether the engine speculates at all (draft head, n-gram drafts or an engine-level speculator).</summary>
    internal bool Speculates(LlmModel model, ChatModelOptions chat)
        => ChatEngineBuilder.UsesDraftHead(model, chat) || chat.NgramDraftTokens > 0 || Options.Scheduler.Speculator is not null;

    /// <summary>
    /// Whether a one-slot engine runs on a single-sequence session (<see cref="LlmModel.CreateBatchDecoder(int, int?, long?, int?, long?, int, int?, bool, int?)"/>'s
    /// default) rather than a one-slot multi-sequence decoder: only without prefix caching. The session can only continue its whole context,
    /// so every prompt that does not extend the previous request's prompt and reply (a shared system prompt, the same prompt again, a chat
    /// template that drops the previous turn's thinking) was computed from scratch; the one-slot decoder truncates and attaches cached
    /// blocks like more slots do (#714). With drafts a one-slot decoder is multi-sequence anyway.
    /// </summary>
    internal bool SingleSlotSession(int drafts) => drafts > 0 || !Options.Scheduler.PrefixCache;

    /// <summary>
    /// Scheduler lanes of the engine: <see cref="BatchingEngineOptions.MicroBatches"/> (at most one per slot), when 0 the automatic rule over the
    /// pipeline's stages (<see cref="BatchingEngineOptions.AutomaticMicroBatches"/>), one when speculating.
    /// </summary>
    /// <param name="chat">The serving options.</param>
    /// <param name="speculating">Whether the engine speculates (<see cref="Speculates"/>).</param>
    /// <param name="devices">The placement's devices in pipeline order.</param>
    /// <param name="log">Receives the lane decision, or null.</param>
    internal int Lanes(ChatModelOptions chat, bool speculating, IReadOnlyList<DeviceInfo> devices, Action<string>? log)
    {
        int slots = Options.SlotsFor(chat);
        if (Options.MicroBatches <= 0)
        {
            int auto = speculating ? 1 : BatchingEngineOptions.AutomaticMicroBatches(slots, BatchingEngineOptions.ConcurrentStages(devices));
            if (auto > 1)
            {
                log?.Invoke($"Decode micro-batches: {auto} lanes of {slots / auto} slots over {devices.Count} pipeline stages (automatic).");
            }

            return auto;
        }

        int lanes = Math.Clamp(Options.MicroBatches, 1, slots);
        if (lanes > 1 && speculating)
        {
            log?.Invoke($"Decode micro-batches ({lanes}) are not combined with speculative decoding; serving one lane.");
            return 1;
        }

        return lanes;
    }

    /// <summary>
    /// Speculation with the model's MTP head: rollback records, verification logits rows and (with <paramref name="draftHead"/>) the head
    /// itself. (A custom speculator's draft count is known only once it is created at load; its records are not reserved here.) Image input:
    /// the multimodal decode graph and the vision encoder, loaded with the model and counted in its footprint. One lane.
    /// </summary>
    internal ModelFootprint Footprint(LlmModel model, ChatModelOptions chat, int contextLength, bool draftHead)
    {
        int slots = Options.SlotsFor(chat);
        int drafts = ChatEngineBuilder.UsesDraftHead(model, chat) ? chat.MtpDraftTokens : 0;
        int? rows = drafts > 0 ? slots + Math.Min(slots, Options.Scheduler.SpeculationMaxBatch) * drafts : null;
        return model.EstimateFootprint(slots, contextLength, chat.KvCacheTokens, drafts, draftHead, rows, Options.KvStateSnapshots,
            ChatEngineBuilder.TakesMedia(model, chat), Options.KvWindowSlots, SingleSlotSession(drafts));
    }

    /// <summary>The default paged cache's tokens, the fewest it may shrink to and its bytes per token; null without one.</summary>
    private (long Tokens, long Least, long PerToken)? DefaultKvCache(LlmModel model, ChatModelOptions chat, int contextLength)
    {
        int slots = Options.SlotsFor(chat);
        long tokens = model.DefaultKvCacheTokens(slots, contextLength);
        long perToken = model.KvBytesPerToken;
        if (tokens <= 0 || perToken <= 0)
        {
            return null;
        }

        return (tokens, Math.Min(tokens, contextLength + (long)slots * MultiSequenceDecoder.DefaultKvBlockSize), perToken);
    }

    /// <summary>
    /// The paged cache size: the configured one, or by default every slot's full context, shrunk (to at least one full context) when the
    /// host loads the model into <paramref name="limit"/> bytes, less than it needs: the cache gives way before layers are offloaded.
    /// </summary>
    private long? KvTokensFor(LlmModel model, ChatModelOptions chat, GenerationEngineContext context, long? limit)
    {
        if (chat.KvCacheTokens is not null || limit is not { } bytes)
        {
            return chat.KvCacheTokens;
        }

        long total = EstimateFootprint(model, chat, context.ContextLength, context.Devices).Total;
        if (bytes >= total || DefaultKvCache(model, chat, context.ContextLength) is not { } kv)
        {
            return null;
        }

        // One allocation granule of margin: placement rounds cache rows to whole blocks and groups to sub-allocation blocks, so a pool
        // sized to the last byte did not fit (Qwen3-8B-FP8, 256 slots: 6 MiB short, benchmarks.md §105).
        var (tokens, least, perToken) = kv;
        long fit = (bytes - ShrinkMargin - (total - tokens * perToken)) / perToken;
        long shrunk = Math.Clamp(fit, least, tokens);
        if (shrunk < tokens)
        {
            context.Log?.Invoke($"Paged KV cache shrunk to {shrunk} tokens ({shrunk * perToken / 1048576.0:F0} MiB) to fit {bytes / 1048576.0:F0} MiB.");
        }

        return shrunk;
    }

    /// <summary>The speculator, the engine options and the batch decoders of every lane; released again when one fails.</summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="chat">The serving options.</param>
    /// <param name="contextLength">Context per sequence.</param>
    /// <param name="limit">Device memory the decoders' weights and state may take on the primary device, or null.</param>
    /// <param name="kvTokens">The paged KV cache size (null: the default, 0: contiguous).</param>
    /// <param name="media">Whether the decoders take image / audio rows.</param>
    /// <param name="lanes">Scheduler lanes (<see cref="Lanes"/>).</param>
    /// <param name="cancellationToken">Cancels between the compilations.</param>
    internal (ISpeculator? Speculator, EngineOptions Options, List<IBatchDecoder> Decoders) CreateDecoders(LlmModel model, ChatModelOptions chat,
        int contextLength, long? limit, long? kvTokens, bool media, int lanes, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int slotCount = Options.SlotsFor(chat);
        var speculator = ChatEngineBuilder.CreateSpeculator(model, chat, slotCount, contextLength, kvTokens, media);
        var options = Options.Scheduler.Copy();
        options.Speculator = speculator ?? Options.Scheduler.Speculator;
        options.MaxQueue = chat.MaxQueue;
        options.DefaultTimeout = chat.DefaultTimeout ?? options.DefaultTimeout;
        options.DefaultQueueTimeout = chat.DefaultQueueTimeout ?? options.DefaultQueueTimeout;
        options.RequestFinished = chat.RequestFinished ?? options.RequestFinished;
        int? logitsRows = options.Speculator is { } spec
            ? slotCount + Math.Min(slotCount, options.SpeculationMaxBatch) * spec.MaxDraftTokens
            : null;
        var decoders = new List<IBatchDecoder>(lanes);
        try
        {
            // Lane i takes its share of the slots (the first ones one more where they do not divide evenly), of the cache and of the
            // window pool.
            for (int i = 0; i < lanes; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int slots = slotCount / lanes + (i < slotCount % lanes ? 1 : 0);
                long? laneKv = lanes == 1 || kvTokens is not > 0 ? kvTokens : Math.Max(1, kvTokens.Value * slots / slotCount);
                int? windowSlots = lanes == 1 || Options.KvWindowSlots is not { } w ? Options.KvWindowSlots : Math.Max(1, (w * slots + slotCount - 1) / slotCount);
                int drafts = options.Speculator?.MaxDraftTokens ?? 0;
                decoders.Add(model.CreateBatchDecoder(slots, contextLength, limit, logitsRows, laneKv,
                    drafts, Options.KvStateSnapshots, media, SingleSlotSession(drafts), windowSlots));
            }
        }
        catch
        {
            foreach (var d in decoders)
            {
                d.Dispose();
            }

            speculator?.Dispose();
            throw;
        }

        return (speculator, options, decoders);
    }
}
