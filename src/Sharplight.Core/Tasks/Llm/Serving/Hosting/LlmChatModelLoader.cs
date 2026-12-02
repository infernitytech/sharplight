using Sharplight.Llm.Serving.Chat;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>Loads a chat model file (any format with an importer registered) onto devices shared with other models.</summary>
/// <param name="loader">Opens and builds the model file.</param>
/// <param name="name">Model name reported by the APIs.</param>
/// <param name="path">Model file or directory.</param>
/// <param name="load">Devices and compile settings; the devices may be shared with other loaders.</param>
/// <param name="chat">Slots, engine and chat-service settings.</param>
public sealed class LlmChatModelLoader(ModelLoader loader, string name, string path, LlmLoadOptions load, ChatModelOptions? chat = null) : IHostedModelLoader
{
    private readonly ChatModelOptions _chat = chat ?? new();
    /// <inheritdoc/>
    public ModelKind Kind => ModelKind.Chat;
    /// <summary>The model file or directory.</summary>
    public string Path => path;

    /// <inheritdoc/>
    public IPreparedModel Prepare(CancellationToken cancellationToken = default)
    {
        // The token stays with the model: it also cancels the compilations and uploads of the prepared model's Load.
        var model = new LlmModel(Tasks.TaskModel.Load(loader, path, load, cancellationToken));
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            bool mtp = UsesDraftHead(model, _chat);
            bool media = TakesMedia(model, _chat);
            // Micro-batches: the lanes' decoders share the weights and split the slots and the cache; each has its own activations.
            int lanes = Lanes(mtp);
            var fp = EstimateFootprint(model, _chat, load.ContextLength, mtp);
            fp = fp with { ActivationBytes = fp.ActivationBytes * lanes };
            long headBytes = mtp ? fp.Total - EstimateFootprint(model, _chat, load.ContextLength, draftHead: false).Total : 0;
            long visionBytes = (TakesImages(model, _chat) ? model.EstimateVisionFootprint().Total : 0) + (TakesAudio(model, _chat) ? model.EstimateAudioFootprint().Total : 0);
            // The model is split over the pipeline devices in proportion to their weights (equal when unset).
            var devs = load.Devices;
            double sum = devs.Sum(d => d.Weight ?? 1);
            var reqs = devs.Select(d => new MemoryRequirement(new DeviceMemoryDomain(d.Device), (long)(fp.Total * ((d.Weight ?? 1) / sum)))).ToList();
            return new Prepared(this, model, fp, headBytes, visionBytes, media, reqs, lanes);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Compiles what <see cref="Prepare"/> and its <see cref="IPreparedModel.Load(long?, CancellationToken)"/> compile (the batch decoders of
    /// every lane, the draft head, the vision encoder) on the devices of the load options, without starting an engine, and releases it all:
    /// with <see cref="Sharplight.Tasks.TaskLoadOptions.Artifacts"/> that record into an artifact store, a later load finds every kernel there. Meant for
    /// compile-only devices (no weights are uploaded); on other devices the weights are uploaded and released again.
    /// </summary>
    /// <param name="cancellationToken">Cancels between and during the compilations.</param>
    public void Compile(CancellationToken cancellationToken = default)
    {
        using var prepared = (Prepared)Prepare(cancellationToken);
        prepared.Compile(cancellationToken);
    }

    /// <summary>
    /// The footprint a load of <paramref name="model"/> with <paramref name="chat"/> is admitted by, before micro-batch lanes multiply its
    /// activations (one lane unless a pipeline spans several devices).
    /// </summary>
    /// <param name="model">The model (a header-only load, <see cref="ModelLoader.OpenHeader"/>, is enough).</param>
    /// <param name="chat">Slots, cache, speculation and image settings.</param>
    /// <param name="contextLength">Context per sequence.</param>
    public static ModelFootprint EstimateFootprint(LlmModel model, ChatModelOptions chat, int contextLength)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(chat);
        return EstimateFootprint(model, chat, contextLength, UsesDraftHead(model, chat));
    }

    /// <summary>
    /// Speculation with the model's MTP head: rollback records, verification logits rows and (with <paramref name="draftHead"/>) the head
    /// itself. (A custom speculator's draft count is known only once it is created at load; its records are not reserved here.) Image input:
    /// the multimodal decode graph and the vision encoder, loaded with the model and counted in its footprint.
    /// </summary>
    private static ModelFootprint EstimateFootprint(LlmModel model, ChatModelOptions chat, int contextLength, bool draftHead)
    {
        int drafts = UsesDraftHead(model, chat) ? chat.MtpDraftTokens : 0;
        int? rows = drafts > 0 ? chat.Slots + Math.Min(chat.Slots, chat.Engine.SpeculationMaxBatch) * drafts : null;
        return model.EstimateFootprint(chat.Slots, contextLength, chat.KvCacheTokens, drafts, draftHead, rows, chat.KvStateSnapshots,
            TakesMedia(model, chat), chat.KvWindowSlots, SingleSlotSession(chat, drafts));
    }

    /// <summary>
    /// Whether a one-slot engine runs on a single-sequence session (<see cref="LlmModel.CreateBatchDecoder(int, int?, long?, int?, long?, int, int?, bool, int?)"/>'s
    /// default) rather than a one-slot multi-sequence decoder: only without prefix caching. The session can only continue its whole context,
    /// so every prompt that does not extend the previous request's prompt and reply (a shared system prompt, the same prompt again, a chat
    /// template that drops the previous turn's thinking) was computed from scratch; the one-slot decoder truncates and attaches cached
    /// blocks like more slots do (#714). With drafts a one-slot decoder is multi-sequence anyway.
    /// </summary>
    private static bool SingleSlotSession(ChatModelOptions chat, int drafts) => drafts > 0 || !chat.Engine.PrefixCache;

    private static bool UsesDraftHead(LlmModel model, ChatModelOptions chat) => chat.MtpDraftTokens > 0 && model.HasDraftHead;

    private static bool TakesMedia(LlmModel model, ChatModelOptions chat) => TakesImages(model, chat) || TakesAudio(model, chat);

    private static bool TakesImages(LlmModel model, ChatModelOptions chat)
        => chat.ImageInput && model.SupportsImages && model.SupportsMediaInput && model.Architectures.TryFindMultimodal(model.Definition.Architecture, out _);

    private static bool TakesAudio(LlmModel model, ChatModelOptions chat) => chat.AudioInput && model.SupportsAudio;

    /// <summary>
    /// Scheduler lanes of the engine: <see cref="ChatModelOptions.MicroBatches"/> (at most one per slot), when 0 the automatic rule over the
    /// pipeline's stages (<see cref="ChatModelOptions.AutomaticMicroBatches"/>), one when speculating.
    /// </summary>
    private int Lanes(bool mtp)
    {
        bool speculating = mtp || _chat.Speculator is not null || _chat.Engine.Speculator is not null;
        if (_chat.MicroBatches <= 0)
        {
            int auto = speculating ? 1 : ChatModelOptions.AutomaticMicroBatches(_chat.Slots, ConcurrentStages());
            if (auto > 1)
            {
                load.Log?.Invoke($"Decode micro-batches: {auto} lanes of {_chat.Slots / auto} slots over {load.Devices.Count} pipeline stages (automatic).");
            }

            return auto;
        }

        int lanes = Math.Clamp(_chat.MicroBatches, 1, Math.Max(1, _chat.Slots));
        if (lanes > 1 && speculating)
        {
            load.Log?.Invoke($"Decode micro-batches ({lanes}) are not combined with speculative decoding; serving one lane.");
            return 1;
        }

        return lanes;
    }

    /// <summary>Pipeline stages whose steps overlap for the automatic rule (<see cref="ChatModelOptions.ConcurrentStages"/> of the placement's devices).</summary>
    private int ConcurrentStages() => ChatModelOptions.ConcurrentStages([.. load.Devices.Select(d => d.Device.Info)]);

    private sealed class Prepared(LlmChatModelLoader owner, LlmModel model, ModelFootprint fp, long headBytes, long visionBytes, bool media,
        IReadOnlyList<MemoryRequirement> reqs, int lanes) : IPreparedModel
    {
        private bool _consumed;
        public IReadOnlyList<MemoryRequirement> Requirements => reqs;
        public bool CanOffload => owner.Fallback is not null;

        /// <summary>Bytes a shrunk default cache leaves unused for the placement's rounding.</summary>
        private const long ShrinkMargin = 256L << 20;

        /// <summary>
        /// With a default-sized paged KV cache on one device: the footprint with the smallest cache <see cref="KvTokensFor"/> shrinks
        /// to (one full context plus a block per slot).
        /// </summary>
        public long? ShrinkableTo
        {
            get
            {
                if (owner._chat.KvCacheTokens is not null || reqs.Count != 1 || DefaultKvCache() is not { } kv)
                {
                    return null;
                }

                return fp.Total - (kv.Tokens - kv.Least) * kv.PerToken + ShrinkMargin;
            }
        }

        /// <summary>The default paged cache's tokens, the fewest it may shrink to and its bytes per token; null without one.</summary>
        private (long Tokens, long Least, long PerToken)? DefaultKvCache()
        {
            int ctx = owner.Load.ContextLength;
            long tokens = model.DefaultKvCacheTokens(owner._chat.Slots, ctx);
            long perToken = model.KvBytesPerToken;
            if (tokens <= 0 || perToken <= 0)
            {
                return null;
            }

            return (tokens, Math.Min(tokens, ctx + (long)owner._chat.Slots * MultiSequenceDecoder.DefaultKvBlockSize), perToken);
        }
        public ModelFootprint Footprint => fp;

        public LoadedModel Load(long? primaryLimit) => Load(primaryLimit, CancellationToken.None);

        /// <summary>Builds the parts of <see cref="Load(long?, CancellationToken)"/> without an engine and releases them.</summary>
        public void Compile(CancellationToken cancellationToken)
        {
            var (speculator, _, decoders) = CreateDecoders(null, cancellationToken);
            try
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (media && decoders[0].EmbeddingWidth > 0)
                {
                    if (TakesImages(model, owner._chat))
                    {
                        model.CreateVisionEncoder().Dispose();
                    }

                    if (TakesAudio(model, owner._chat))
                    {
                        model.CreateAudioPrompts().Dispose();
                    }
                }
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

        public LoadedModel Load(long? primaryLimit, CancellationToken cancellationToken)
        {
            var (speculator, options, decoders) = CreateDecoders(primaryLimit, cancellationToken);
            ImagePrompts? images = null;
            AudioPrompts? audio = null;
            InferenceEngine? engine = null;
            try
            {
                // The vision encoder before the engine starts its scheduler thread (which prepares the decode steps on the device).
                cancellationToken.ThrowIfCancellationRequested();
                bool rows = media && decoders[0].EmbeddingWidth > 0;
                images = rows && TakesImages(model, owner._chat) ? new ImagePrompts(model.CreateVisionEncoder(), model.Tokenizer, ownsEncoder: true) : null;
                audio = rows && TakesAudio(model, owner._chat) ? model.CreateAudioPrompts() : null;
                engine = new InferenceEngine(decoders, model.Tokenizer, options);
                var serviceOptions = owner._chat.Service.Copy();
                serviceOptions.ModelName = owner.ModelName;
                var service = new ModelService(engine, model.ChatTemplate, serviceOptions, images, audio);
                _consumed = true;   // the instance owns the model now
                long head = speculator?.DeviceMemoryBytes ?? 0;
                return new ChatModelInstance(model, engine, service,
                    decoders.Sum(d => d.DeviceMemoryBytes) + head + (images?.DeviceMemoryBytes ?? 0) + (audio?.DeviceMemoryBytes ?? 0), images: images, audio: audio);
            }
            catch
            {
                images?.Dispose();
                audio?.Dispose();
                if (engine is null)
                {
                    foreach (var d in decoders)
                    {
                        d.Dispose();
                    }

                    speculator?.Dispose();
                }
                else
                {
                    engine.Dispose();
                }

                throw;
            }
        }

        /// <summary>The speculator, the engine options and the batch decoders of every lane; released again when one fails.</summary>
        private (Speculative.ISpeculator? Speculator, EngineOptions Options, List<IBatchDecoder> Decoders) CreateDecoders(long? primaryLimit, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            // The limit covers the whole model on the primary device; placement only sees weights + state, so leave room for activations.
            // The draft head (compiled first) and the vision encoder take their shares of the limit too.
            long? limit = primaryLimit is { } l ? Math.Max(0, l - fp.ActivationBytes - headBytes - visionBytes) : null;
            var chat = owner._chat;
            long? kvTokens = KvTokensFor(primaryLimit);
            var speculator = chat.MtpDraftTokens > 0 && model.HasDraftHead
                ? model.CreateMtpSpeculator(chat.Slots, chat.MtpDraftTokens, owner.Load.ContextLength, kvTokens, media)
                : chat.Speculator?.Invoke(model);
            if (speculator is Speculative.BlockDraftSpeculator block)
            {
                block.MinConfidence = chat.DraftMinConfidence;
            }
            var options = owner._chat.Engine.Copy();
            options.Speculator = speculator ?? owner._chat.Engine.Speculator;
            int? logitsRows = options.Speculator is { } spec
                ? owner._chat.Slots + Math.Min(owner._chat.Slots, options.SpeculationMaxBatch) * spec.MaxDraftTokens
                : null;
            var decoders = new List<IBatchDecoder>(lanes);
            try
            {
                // Lane i takes its share of the slots (the first ones one more where they do not divide evenly), of the cache and of the
                // window pool.
                for (int i = 0; i < lanes; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int slots = chat.Slots / lanes + (i < chat.Slots % lanes ? 1 : 0);
                    long? laneKv = lanes == 1 || kvTokens is not > 0 ? kvTokens : Math.Max(1, kvTokens.Value * slots / chat.Slots);
                    int? windowSlots = lanes == 1 || chat.KvWindowSlots is not { } w ? chat.KvWindowSlots : Math.Max(1, (w * slots + chat.Slots - 1) / chat.Slots);
                    int drafts = options.Speculator?.MaxDraftTokens ?? 0;
                    decoders.Add(model.CreateBatchDecoder(slots, owner.Load.ContextLength, limit, logitsRows, laneKv,
                        drafts, chat.KvStateSnapshots, media, SingleSlotSession(chat, drafts), windowSlots));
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

        /// <summary>
        /// The paged cache size: the configured one, or by default every slot's full context, shrunk (to at least one full context) when the
        /// host loads the model into <paramref name="primaryLimit"/> bytes, less than it needs: the cache gives way before layers are offloaded.
        /// </summary>
        private long? KvTokensFor(long? primaryLimit)
        {
            var chat = owner._chat;
            if (chat.KvCacheTokens is not null || primaryLimit is not { } limit || limit >= fp.Total)
            {
                return chat.KvCacheTokens;
            }

            if (DefaultKvCache() is not { } kv)
            {
                return null;
            }

            // One allocation granule of margin: placement rounds cache rows to whole blocks and groups to sub-allocation blocks, so a pool
            // sized to the last byte did not fit (Qwen3-8B-FP8, 256 slots: 6 MiB short, benchmarks.md §105).
            var (tokens, least, perToken) = kv;
            long fit = (limit - ShrinkMargin - (fp.Total - tokens * perToken)) / perToken;
            long shrunk = Math.Clamp(fit, least, tokens);
            if (shrunk < tokens)
            {
                owner.Load.Log?.Invoke($"Paged KV cache shrunk to {shrunk} tokens ({shrunk * perToken / 1048576.0:F0} MiB) to fit {limit / 1048576.0:F0} MiB.");
            }

            return shrunk;
        }

        public void Dispose()
        {
            if (!_consumed)
            {
                model.Dispose();
            }
        }
    }

    private DeviceSlot? Fallback => load.Fallback;
    private LlmLoadOptions Load => load;
    private string ModelName => name;
}
