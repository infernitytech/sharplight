using Sharplight.Llm.Serving.Chat;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>Loads a chat model file (any format with an importer registered) onto devices shared with other models.</summary>
/// <param name="loader">Opens and builds the model file.</param>
/// <param name="name">Model name reported by the APIs.</param>
/// <param name="path">Model file or directory.</param>
/// <param name="load">Devices and compile settings; the devices may be shared with other loaders.</param>
/// <param name="chat">Engine, concurrency and chat-service settings.</param>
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
            var devices = ChatEngineBuilder.DevicesOf(load);
            var factory = ChatEngineBuilder.FactoryOf(_chat);
            var fp = factory.EstimateFootprint(model, _chat, load.ContextLength, devices);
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

            long? smallest = factory.EstimateSmallestBytes(model, _chat, load.ContextLength, devices) is { } bytes ? bytes + speechBytes : null;
            return new Prepared(this, model, factory, fp, reqs, smallest, speech, speechBytes, cancellationToken);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Compiles what <see cref="Prepare"/> and its <see cref="IPreparedModel.Load(long?, CancellationToken)"/> compile (the engine's decoders, the
    /// draft head, the vision encoder) on the devices of the load options, without starting an engine, and releases it all: with
    /// <see cref="Sharplight.Tasks.TaskLoadOptions.Artifacts"/> that record into an artifact store, a later load finds every kernel there. Meant for
    /// compile-only devices (no weights are uploaded); on other devices the weights are uploaded and released again.
    /// </summary>
    /// <param name="cancellationToken">Cancels between and during the compilations.</param>
    public void Compile(CancellationToken cancellationToken = default)
    {
        using var prepared = (Prepared)Prepare(cancellationToken);
        prepared.Compile(cancellationToken);
    }

    /// <summary>
    /// The footprint a load of <paramref name="model"/> with <paramref name="chat"/> is admitted by (the engine's: its decoders, draft heads and media
    /// towers, <see cref="IGenerationEngineFactory.EstimateFootprint"/>), on the devices of an unplaced load.
    /// </summary>
    /// <param name="model">The model (a header-only load, <see cref="ModelLoader.OpenHeader"/>, is enough).</param>
    /// <param name="chat">Engine, concurrency, speculation and media settings.</param>
    /// <param name="contextLength">Context per sequence.</param>
    public static ModelFootprint EstimateFootprint(LlmModel model, ChatModelOptions chat, int contextLength)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(chat);
        return ChatEngineBuilder.FactoryOf(chat).EstimateFootprint(model, chat, contextLength, []);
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

    private sealed class Prepared(LlmChatModelLoader owner, LlmModel model, IGenerationEngineFactory factory, ModelFootprint fp,
        IReadOnlyList<MemoryRequirement> reqs, long? smallest, ChatSpeechModels? speech, long speechBytes, CancellationToken lifetime) : IPreparedModel
    {
        private bool _consumed;
        public IReadOnlyList<MemoryRequirement> Requirements => reqs;
        public bool CanOffload => owner.Fallback is not null;

        /// <summary>The footprint of the smallest engine the factory can load the model into on one device (a shrunk shared KV pool), or null.</summary>
        public long? ShrinkableTo => owner._chat.KvCacheTokens is null && reqs.Count == 1 ? smallest : null;

        /// <summary>The reserve the load's compilations (decoders, draft heads, media towers) keep free: the load's, else its devices' default.</summary>
        public long PlacementReserveBytes => owner.Load.DeviceReserveBytes ?? PlacementOptions.DefaultReserveFor(owner.Load.Devices);

        public ModelFootprint Footprint => fp;

        /// <summary>The bytes of the own-voice models the primary device's requirement includes (0 without them).</summary>
        public long SpeechBytes => speechBytes;

        /// <summary>What the engine factory builds from the model, with the primary device's limit (less the own-voice models), or none.</summary>
        private GenerationEngineContext Context(long? primaryLimit) => new()
        {
            Model = model,
            Options = owner._chat,
            ContextLength = owner.Load.ContextLength,
            Devices = ChatEngineBuilder.DevicesOf(owner.Load),
            MemoryLimit = primaryLimit is { } p ? Math.Max(0, p - speechBytes) : null,
            Log = owner.Load.Log,
        };

        /// <summary>Builds the parts of <see cref="Load(long?, CancellationToken)"/> without an engine and releases them.</summary>
        public void Compile(CancellationToken cancellationToken) => factory.Compile(Context(null), cancellationToken);

        public LoadedModel Load(long? primaryLimit, CancellationToken cancellationToken = default)
        {
            var engine = factory.Create(Context(primaryLimit), cancellationToken);
            try
            {
                var serviceOptions = owner._chat.Service.Copy();
                serviceOptions.ModelName = owner.ModelName;
                var voice = serviceOptions.SpeechOutput is null && speech is not null ? owner.CreateSpeechOutput(speech, model, lifetime) : null;
                serviceOptions.SpeechOutput ??= voice;
                var service = new ModelService(engine, serviceOptions);
                _consumed = true;   // the instance owns the model now
                return new ChatModelInstance(model, engine, service, engine.DeviceMemoryBytes) { Speech = voice as IDisposable };
            }
            catch
            {
                engine.Dispose();
                throw;
            }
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
