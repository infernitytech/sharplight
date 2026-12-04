using Sharplight.Llm.Serving.Chat;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>How a chat model is served: batching slots, engine and chat-service settings.</summary>
public sealed class ChatModelOptions
{
    /// <summary>Concurrent sequences batched per forward pass, each with the load option's context length.</summary>
    public int Slots { get; set; } = 4;
    /// <summary>
    /// Paged KV cache shared by the slots, in tokens. With paging, admission is bounded by free cache blocks rather than slots, so
    /// <see cref="Slots"/> can exceed what fixed per-slot contexts would fit, and prompts share cached blocks by content (prefix
    /// caching). Null (the default): paged with every slot's full context (<c>DefaultKvCacheTokens</c>) where the
    /// devices run the paged kernels, shrunk to fit when the model host has to load the model into less memory than it needs;
    /// 0: the contiguous per-slot cache.
    /// </summary>
    public long? KvCacheTokens { get; set; }
    /// <summary>
    /// Recurrent-state snapshots of a paged cache for prefix caching of models with recurrent state (null: <c>DefaultStateSnapshots</c>,
    /// 0: none). Each costs one slot's recurrent state.
    /// </summary>
    public int? KvStateSnapshots { get; set; }
    /// <summary>
    /// Paged cache of a model with sliding-window layers (Gemma 3 / 4, gpt-oss): the slots whose full windows the pool of the window-sized
    /// caches holds at once (null: all <see cref="Slots"/>). Fewer save memory when few of the sequences are longer than a window; the engine
    /// then admits and preempts by free window blocks too.
    /// </summary>
    public int? KvWindowSlots { get; set; }
    /// <summary>
    /// Serve image input through the engine for a model with a vision tower (default on): its decoder is compiled from the multimodal graph
    /// and its vision encoder is loaded with it (both counted in the model's
    /// footprint), so image requests are batched with text requests and share the prefix cache. Off: text only (image parts are rejected).
    /// </summary>
    public bool RgbImage { get; set; } = true;
    /// <summary>
    /// Serve audio input through the engine for a model with chat audio input (<see cref="LlmModel.SupportsAudio"/>, default on): as
    /// <see cref="RgbImage"/>, with the audio tower loaded beside the decoder. Off: audio parts are rejected.
    /// </summary>
    public bool AudioInput { get; set; } = true;
    /// <summary>
    /// Speak answers in the model's own voice when its speech models lie beside it (default on; MiniCPM-o 4.5's TTS GGUF and token2wav set,
    /// <see cref="ModelImporterCatalog.FindPairedModels"/>): they load on the first spoken answer, on the model's first device (its fallback
    /// device when that has no room left by then), and their memory is part of what the host admits the model with. Off: the paired models
    /// are not looked for and take no memory. Ignored when <see cref="ModelServiceOptions.SpeechOutput"/> is set.
    /// </summary>
    public bool OwnVoice { get; set; } = true;
    /// <summary>
    /// Decode micro-batches: scheduler lanes of the model's engine, each with its own decoder over <c>Slots / MicroBatches</c> slots (and its
    /// share of the paged KV cache), stepping as soon as its previous step returned.
    /// Over a pipeline of stages (remote segment workers, docs/multinode.md) the lanes' steps overlap on the stages; in one process on one
    /// device they only cost the other lanes' activation memory. 0 (default): automatic, one lane per pipeline stage of the placement (remote
    /// segment workers or several local GPUs) while every lane keeps at least 16 slots, else one lane. Ignored
    /// (one lane) for speculative decoding.
    /// </summary>
    public int MicroBatches { get; set; }

    /// <summary>Slots each lane of the automatic micro-batch rule keeps at least (benchmarks §274.1).</summary>
    internal const int AutomaticLaneSlots = 16;

    /// <summary>
    /// The automatic decode micro-batches (<see cref="MicroBatches"/> = 0): one lane per pipeline stage while every lane keeps at least
    /// <see cref="AutomaticLaneSlots"/> slots, else as many lanes as keep that many, at least one. On GPU stages a decode step barely shrinks
    /// with its rows, so lanes of half a 16-slot batch lose (Qwen3-8B Q4_K_M over two GPUs: 0.93x) while lanes of 16 and 32 slots gain
    /// 1.11x and 1.34x (benchmarks §274.1).
    /// </summary>
    /// <param name="slots">Slots of the model's engine.</param>
    /// <param name="stages">Pipeline stages that run concurrently (1 in one process).</param>
    internal static int AutomaticMicroBatches(int slots, int stages) => Math.Max(1, Math.Min(stages, slots / AutomaticLaneSlots));

    /// <summary>
    /// Pipeline stages of a placement whose steps overlap, for <see cref="AutomaticMicroBatches"/>: every device when one of them is a
    /// remote segment worker (provider <c>remote</c>; benchmarks §274.1), else the distinct local devices other than the native CPU provider
    /// (several GPUs in one process, e.g. <c>cuda:0,cuda:1</c>: two lanes gain as over a worker, §286), else 1 — one device's lanes only cost,
    /// and CPU stages next to GPUs are unmeasured. The same GPU listed twice (or under two providers, by <see cref="DeviceInfo.Uuid"/>) is
    /// one stage.
    /// </summary>
    /// <param name="devices">The placement's devices in pipeline order.</param>
    internal static int ConcurrentStages(IReadOnlyList<DeviceInfo> devices)
    {
        if (devices.Count > 1 && devices.Any(d => d.Provider == RemoteProviderName))
        {
            return devices.Count;
        }

        int local = devices.Where(d => d.Provider != CpuProviderName).Select(d => d.Uuid ?? $"{d.Provider}:{d.Index}").Distinct().Count();
        return Math.Max(1, local);
    }

    /// <summary>Provider name of segment-worker devices (<c>Sharplight.Distributed.RemoteProvider.ProviderName</c>).</summary>
    private const string RemoteProviderName = "remote";

    /// <summary>Provider name of the native CPU provider.</summary>
    private const string CpuProviderName = "cpu";
    /// <summary>Scheduler settings of the model's engine.</summary>
    public EngineOptions Engine { get; set; } = new();
    /// <summary>Name reported by the API is the registration name; the other settings (chat template override, tool formats, default max tokens) apply.</summary>
    public ModelServiceOptions Service { get; set; } = new();

    /// <summary>
    /// Where the model's own voice (MiniCPM-o 4.5's speech models found beside it, <see cref="ModelServiceOptions.SpeechOutput"/>) saves the voices it takes from
    /// recordings (<see cref="IChatSpeechOutput.CreateVoiceAsync"/>) and finds saved ones by name; <see langword="null"/> (default) keeps them in memory.
    /// Hosting sets the application's library (<c>StorageLayout</c>'s <c>voices</c> folder, shared with Studio).
    /// </summary>
    public Speech.VoiceLibrary? VoiceLibrary { get; set; }
    /// <summary>
    /// N-gram (prompt lookup) speculation: draft tokens per step copied from the sequence's own context where its last tokens occurred before,
    /// verified by the model in one pass; 0 (default) for none. Used for models without a draft head, or when <see cref="MtpDraftTokens"/> is 0.
    /// The decoder is then sized for the verification rows (drafts + 1 per speculating sequence), and models with recurrent state get their
    /// recurrent ops compiled for rollback of rejected drafts.
    /// </summary>
    public int NgramDraftTokens { get; set; }
    /// <summary>
    /// Multi-token-prediction speculation: drafts per step from the model's own MTP or block-draft head, 0 (default) for none. Takes
    /// precedence over <see cref="NgramDraftTokens"/> for models that have a draft head (<see cref="LlmModel.HasDraftHead"/>); others fall back to it.
    /// </summary>
    public int MtpDraftTokens { get; set; }
    /// <summary>
    /// With <see cref="MtpDraftTokens"/>: the smallest confidence a draft of a block drafter with a confidence head (DSpark) needs; a proposal
    /// ends before the first draft below it (llama.cpp <c>--spec-draft-p-min</c>). 0: off.
    /// </summary>
    public float DraftMinConfidence { get; set; }
}
