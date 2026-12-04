using Sharplight.Llm.Serving.Speculative;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// Builds the engine of a chat model from <see cref="ChatModelOptions"/>: the speculator, the batch decoders of every scheduler lane and the
/// image / audio prompt builders the engine owns. Shared by <see cref="LlmModel.CreateEngine"/> and <see cref="LlmChatModelLoader"/>.
/// </summary>
internal static class ChatEngineBuilder
{
    /// <summary>Whether the engine takes image or audio rows.</summary>
    internal static bool TakesMedia(LlmModel model, ChatModelOptions chat) => TakesImages(model, chat) || TakesAudio(model, chat);

    /// <summary>Whether image parts are served: image input is on and the model has a vision tower and a multimodal decode graph.</summary>
    internal static bool TakesImages(LlmModel model, ChatModelOptions chat)
        => chat.RgbImage && model.SupportsImages && model.SupportsMediaInput && model.Architectures.TryFindMultimodal(model.Definition.Architecture, out _);

    /// <summary>Whether audio parts are served: audio input is on and the model has chat audio input.</summary>
    internal static bool TakesAudio(LlmModel model, ChatModelOptions chat) => chat.AudioInput && model.SupportsAudio;

    /// <summary>Whether the model's own draft head speculates (<see cref="ChatModelOptions.MtpDraftTokens"/>).</summary>
    internal static bool UsesDraftHead(LlmModel model, ChatModelOptions chat) => chat.MtpDraftTokens > 0 && model.HasDraftHead;

    /// <summary>Whether the engine speculates at all (draft head, n-gram drafts or an engine-level speculator).</summary>
    internal static bool Speculates(LlmModel model, ChatModelOptions chat)
        => UsesDraftHead(model, chat) || chat.NgramDraftTokens > 0 || chat.Engine.Speculator is not null;

    /// <summary>
    /// Whether a one-slot engine runs on a single-sequence session (<see cref="LlmModel.CreateBatchDecoder(int, int?, long?, int?, long?, int, int?, bool, int?)"/>'s
    /// default) rather than a one-slot multi-sequence decoder: only without prefix caching. The session can only continue its whole context,
    /// so every prompt that does not extend the previous request's prompt and reply (a shared system prompt, the same prompt again, a chat
    /// template that drops the previous turn's thinking) was computed from scratch; the one-slot decoder truncates and attaches cached
    /// blocks like more slots do (#714). With drafts a one-slot decoder is multi-sequence anyway.
    /// </summary>
    internal static bool SingleSlotSession(ChatModelOptions chat, int drafts) => drafts > 0 || !chat.Engine.PrefixCache;

    /// <summary>
    /// Scheduler lanes of the engine: <see cref="ChatModelOptions.MicroBatches"/> (at most one per slot), when 0 the automatic rule over the
    /// pipeline's stages (<see cref="ChatModelOptions.AutomaticMicroBatches"/>), one when speculating.
    /// </summary>
    /// <param name="chat">The serving options.</param>
    /// <param name="speculating">Whether the engine speculates (<see cref="Speculates"/>).</param>
    /// <param name="devices">The placement's devices in pipeline order.</param>
    /// <param name="log">Receives the lane decision, or null.</param>
    internal static int Lanes(ChatModelOptions chat, bool speculating, IReadOnlyList<DeviceInfo> devices, Action<string>? log)
    {
        if (chat.MicroBatches <= 0)
        {
            int auto = speculating ? 1 : ChatModelOptions.AutomaticMicroBatches(chat.Slots, ChatModelOptions.ConcurrentStages(devices));
            if (auto > 1)
            {
                log?.Invoke($"Decode micro-batches: {auto} lanes of {chat.Slots / auto} slots over {devices.Count} pipeline stages (automatic).");
            }

            return auto;
        }

        int lanes = Math.Clamp(chat.MicroBatches, 1, Math.Max(1, chat.Slots));
        if (lanes > 1 && speculating)
        {
            log?.Invoke($"Decode micro-batches ({lanes}) are not combined with speculative decoding; serving one lane.");
            return 1;
        }

        return lanes;
    }

    /// <summary>The speculator, the engine options and the batch decoders of every lane; released again when one fails.</summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="chat">The serving options.</param>
    /// <param name="contextLength">Context per sequence.</param>
    /// <param name="limit">Device memory the decoders' weights and state may take on the primary device, or null.</param>
    /// <param name="kvTokens">The paged KV cache size (null: the default, 0: contiguous).</param>
    /// <param name="media">Whether the decoders take image / audio rows (<see cref="TakesMedia"/>).</param>
    /// <param name="lanes">Scheduler lanes (<see cref="Lanes"/>).</param>
    /// <param name="cancellationToken">Cancels between the compilations.</param>
    internal static (ISpeculator? Speculator, EngineOptions Options, List<IBatchDecoder> Decoders) CreateDecoders(LlmModel model, ChatModelOptions chat,
        int contextLength, long? limit, long? kvTokens, bool media, int lanes, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ISpeculator? speculator = UsesDraftHead(model, chat)
            ? model.CreateMtpSpeculator(chat.Slots, chat.MtpDraftTokens, contextLength, kvTokens, media)
            : chat.NgramDraftTokens > 0 ? new NgramSpeculator(chat.NgramDraftTokens) : null;
        if (speculator is BlockDraftSpeculator block)
        {
            block.MinConfidence = chat.DraftMinConfidence;
        }

        var options = chat.Engine.Copy();
        options.Speculator = speculator ?? chat.Engine.Speculator;
        int? logitsRows = options.Speculator is { } spec
            ? chat.Slots + Math.Min(chat.Slots, options.SpeculationMaxBatch) * spec.MaxDraftTokens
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
                decoders.Add(model.CreateBatchDecoder(slots, contextLength, limit, logitsRows, laneKv,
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
    /// Starts the engine over <paramref name="decoders"/> with the model's chat template and, where the decoders take media rows, the image /
    /// audio prompt builders (owned by the engine). Takes ownership of the decoders and the speculator, also when it fails.
    /// </summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="chat">The serving options.</param>
    /// <param name="speculator">The speculator <see cref="CreateDecoders"/> created (also in <paramref name="options"/>), or null.</param>
    /// <param name="options">The engine options <see cref="CreateDecoders"/> returned.</param>
    /// <param name="decoders">The decoders of every lane.</param>
    /// <param name="media">Whether the decoders were created with media input.</param>
    /// <param name="cancellationToken">Cancels before the engine starts.</param>
    internal static InferenceEngine Start(LlmModel model, ChatModelOptions chat, ISpeculator? speculator, EngineOptions options, List<IBatchDecoder> decoders,
        bool media, CancellationToken cancellationToken)
    {
        ImagePrompts? images = null;
        AudioPrompts? audio = null;
        try
        {
            // The vision encoder before the engine starts its scheduler thread (which prepares the decode steps on the device).
            cancellationToken.ThrowIfCancellationRequested();
            bool rows = media && decoders[0].EmbeddingWidth > 0;
            images = rows && TakesImages(model, chat) ? new ImagePrompts(model.CreateVisionEncoder(), model.Tokenizer, ownsEncoder: true) : null;
            audio = rows && TakesAudio(model, chat) ? model.CreateAudioPrompts() : null;
            return new InferenceEngine(decoders, model.Tokenizer, options)
            {
                ChatTemplate = model.ChatTemplate,
                RecommendedSampling = model.RecommendedSampling,
                Images = images,
                Audio = audio,
            };
        }
        catch
        {
            images?.Dispose();
            audio?.Dispose();
            foreach (var d in decoders)
            {
                d.Dispose();
            }

            speculator?.Dispose();
            throw;
        }
    }
}
