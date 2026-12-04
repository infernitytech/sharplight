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
    public HostedModelKind Kind => HostedModelKind.Chat;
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
            bool mtp = ChatEngineBuilder.UsesDraftHead(model, _chat);
            bool media = ChatEngineBuilder.TakesMedia(model, _chat);
            // Micro-batches: the lanes' decoders share the weights and split the slots and the cache; each has its own activations.
            int lanes = ChatEngineBuilder.Lanes(_chat, ChatEngineBuilder.Speculates(model, _chat), [.. load.Devices.Select(d => d.Device.Info)], load.Log);
            var fp = EstimateFootprint(model, _chat, load.ContextLength, mtp);
            fp = fp with { ActivationBytes = fp.ActivationBytes * lanes };
            long headBytes = mtp ? fp.Total - EstimateFootprint(model, _chat, load.ContextLength, draftHead: false).Total : 0;
            long visionBytes = (ChatEngineBuilder.TakesImages(model, _chat) ? model.EstimateVisionFootprint().Total : 0) + (ChatEngineBuilder.TakesAudio(model, _chat) ? model.EstimateAudioFootprint().Total : 0);
            // The model is split over the pipeline devices in proportion to their weights (equal when unset).
            var devs = load.Devices;
            double sum = devs.Sum(d => d.Weight ?? 1);
            var reqs = devs.Select(d => new MemoryRequirement(new DeviceMemoryDomain(d.Device), (long)(fp.Total * ((d.Weight ?? 1) / sum)))).ToList();
            // The model's own voice loads lazily on its first device; the host admits the model with that room (#1187).
            var speech = ChatSpeechModels.Find(loader.Importers, path, _chat);
            long speechBytes = speech is not null && reqs.Count > 0 ? speech.Footprint.Total : 0;
            if (speechBytes > 0)
            {
                reqs[0] = reqs[0] with { Bytes = reqs[0].Bytes + speechBytes };
            }

            return new Prepared(this, model, fp, headBytes, visionBytes, media, reqs, lanes, speech, speechBytes, cancellationToken);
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
        return EstimateFootprint(model, chat, contextLength, ChatEngineBuilder.UsesDraftHead(model, chat));
    }

    /// <summary>
    /// The device memory of the model's own voice (<see cref="ChatModelOptions.OwnVoice"/>: MiniCPM-o 4.5's speech models beside the model file,
    /// sized from their files' starts) that a load of <paramref name="path"/> with <paramref name="chat"/> adds to its primary device's requirement;
    /// all zero when the option is off, the service brings its own speech output, or there are no such models.
    /// </summary>
    /// <param name="loader">The model loader whose importers find and size the models.</param>
    /// <param name="path">The chat model file or directory.</param>
    /// <param name="chat">The chat model's options.</param>
    public static ModelFootprint EstimateOwnVoiceFootprint(ModelLoader loader, string path, ChatModelOptions chat)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(chat);
        return ChatSpeechModels.Find(loader.Importers, path, chat)?.Footprint ?? default;
    }

    /// <summary>
    /// Speculation with the model's MTP head: rollback records, verification logits rows and (with <paramref name="draftHead"/>) the head
    /// itself. (A custom speculator's draft count is known only once it is created at load; its records are not reserved here.) Image input:
    /// the multimodal decode graph and the vision encoder, loaded with the model and counted in its footprint.
    /// </summary>
    private static ModelFootprint EstimateFootprint(LlmModel model, ChatModelOptions chat, int contextLength, bool draftHead)
    {
        int drafts = ChatEngineBuilder.UsesDraftHead(model, chat) ? chat.MtpDraftTokens : 0;
        int? rows = drafts > 0 ? chat.Slots + Math.Min(chat.Slots, chat.Engine.SpeculationMaxBatch) * drafts : null;
        return model.EstimateFootprint(chat.Slots, contextLength, chat.KvCacheTokens, drafts, draftHead, rows, chat.KvStateSnapshots,
            ChatEngineBuilder.TakesMedia(model, chat), chat.KvWindowSlots, ChatEngineBuilder.SingleSlotSession(chat, drafts));
    }

    private sealed class Prepared(LlmChatModelLoader owner, LlmModel model, ModelFootprint fp, long headBytes, long visionBytes, bool media,
        IReadOnlyList<MemoryRequirement> reqs, int lanes, ChatSpeechModels? speech, long speechBytes, CancellationToken lifetime) : IPreparedModel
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

                return fp.Total + speechBytes - (kv.Tokens - kv.Least) * kv.PerToken + ShrinkMargin;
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

        /// <summary>The bytes of the own-voice models the primary device's requirement includes (0 without them).</summary>
        public long SpeechBytes => speechBytes;

        /// <summary>Builds the parts of <see cref="Load(long?, CancellationToken)"/> without an engine and releases them.</summary>
        public void Compile(CancellationToken cancellationToken)
        {
            var (speculator, _, decoders) = CreateDecoders(null, cancellationToken);
            try
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (media && decoders[0].EmbeddingWidth > 0)
                {
                    if (ChatEngineBuilder.TakesImages(model, owner._chat))
                    {
                        model.CreateVisionEncoder().Dispose();
                    }

                    if (ChatEngineBuilder.TakesAudio(model, owner._chat))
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

        public LoadedModel Load(long? primaryLimit, CancellationToken cancellationToken = default)
        {
            var (speculator, options, decoders) = CreateDecoders(primaryLimit, cancellationToken);
            var engine = ChatEngineBuilder.Start(model, owner._chat, speculator, options, decoders, media, cancellationToken);
            try
            {
                var serviceOptions = owner._chat.Service.Copy();
                serviceOptions.ModelName = owner.ModelName;
                var voice = serviceOptions.SpeechOutput is null && speech is not null ? owner.CreateSpeechOutput(speech, model, lifetime) : null;
                serviceOptions.SpeechOutput ??= voice;
                var service = new ModelService(engine, serviceOptions);
                _consumed = true;   // the instance owns the model now
                long head = speculator?.DeviceMemoryBytes ?? 0;
                return new ChatModelInstance(model, engine, service,
                    decoders.Sum(d => d.DeviceMemoryBytes) + head + (engine.Images?.DeviceMemoryBytes ?? 0) + (engine.Audio?.DeviceMemoryBytes ?? 0)) { Speech = voice as IDisposable };
            }
            catch
            {
                engine.Dispose();
                throw;
            }
        }

        /// <summary>The speculator, the engine options and the batch decoders of every lane; released again when one fails.</summary>
        private (Speculative.ISpeculator? Speculator, EngineOptions Options, List<IBatchDecoder> Decoders) CreateDecoders(long? primaryLimit, CancellationToken cancellationToken)
        {
            // The limit covers the whole model on the primary device; placement only sees weights + state, so leave room for activations.
            // The draft head (compiled first) and the vision encoder take their shares of the limit too, the own-voice models theirs.
            primaryLimit = primaryLimit is { } p ? Math.Max(0, p - speechBytes) : null;
            long? limit = primaryLimit is { } l ? Math.Max(0, l - fp.ActivationBytes - headBytes - visionBytes) : null;
            return ChatEngineBuilder.CreateDecoders(model, owner._chat, owner.Load.ContextLength, limit, KvTokensFor(primaryLimit), media, lanes, cancellationToken);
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

    /// <summary>
    /// The model's own voice when its speech models lie beside it (<see cref="ModelImporterCatalog.FindPairedModels"/>): MiniCPM-o 4.5's TTS GGUF and token2wav
    /// set (#1058), or Qwen2.5-Omni's talker and token2wav (#1029, a thinker marked by <see cref="Architectures.Qwen25OmniChatSpeech.Speaks"/>), or MiniCPM-o 2.6's
    /// TTS folder alone (#1162, a generator without a decoder, for a vocabulary with <c>&lt;|spk|&gt;</c>; else null). They load on the first spoken answer, on
    /// the device <see cref="ChatSpeechModels.PickDevice"/> picks then; their memory is part of the primary device's requirement (#1187).
    /// </summary>
    private IChatSpeechOutput? CreateSpeechOutput(ChatSpeechModels speech, LlmModel model, CancellationToken lifetime)
    {
        string generator = speech.Generator;
        if (speech.Decoder is not { } decoder)
        {
            if (!Architectures.MiniCpmo26ChatSpeech.Speaks(model.Tokenizer))
            {
                return null;
            }

            load.Log?.Invoke($"Speech output: {generator}, {speech.Footprint} (loaded on the first spoken answer).");
            return new Architectures.MiniCpmo26ChatSpeech(model.Tokenizer, token => Tasks.TaskModel.Load(loader, generator, PairedLoadOptions(speech), token), lifetime);
        }

        load.Log?.Invoke($"Speech output: {generator} and {decoder}, {speech.Footprint} (loaded on the first spoken answer).");
        (Tasks.TaskModel, Tasks.TaskModel) Load(CancellationToken token)
        {
            var options = PairedLoadOptions(speech);
            var first = Tasks.TaskModel.Load(loader, generator, options, token);
            try
            {
                return (first, Tasks.TaskModel.Load(loader, decoder, options, token));
            }
            catch
            {
                first.Dispose();
                throw;
            }
        }

        return Architectures.Qwen25OmniChatSpeech.Speaks(model.Definition)
            ? new Architectures.Qwen25OmniChatSpeech(model.Definition, Load, lifetime)
            : new Architectures.MiniCpmoChatSpeech(Load, lifetime, _chat.VoiceLibrary);
    }

    private Tasks.TaskLoadOptions PairedLoadOptions(ChatSpeechModels speech) => new()
    {
        Devices = speech.PickDevice(load.Devices, load.Fallback, load.Log) is { } device ? [device] : [],
        Artifacts = load.Artifacts,
        Log = load.Log,
    };

    private DeviceSlot? Fallback => load.Fallback;
    private LlmLoadOptions Load => load;
    private string ModelName => name;
}
