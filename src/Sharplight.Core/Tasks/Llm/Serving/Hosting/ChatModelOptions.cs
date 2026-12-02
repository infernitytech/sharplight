using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Speculative;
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
    /// caching). Null (the default): paged with every slot's full context (<see cref="LlmModel.DefaultKvCacheTokens"/>) where the
    /// devices run the paged kernels, shrunk to fit when the model host has to load the model into less memory than it needs;
    /// 0: the contiguous per-slot cache.
    /// </summary>
    public long? KvCacheTokens { get; set; }
    /// <summary>
    /// Recurrent-state snapshots of a paged cache for prefix caching of models with recurrent state (null: <see cref="LlmModel.DefaultStateSnapshots"/>,
    /// 0: none). Each costs one slot's recurrent state.
    /// </summary>
    public int? KvStateSnapshots { get; set; }
    /// <summary>
    /// Paged cache of a model with sliding-window layers (Gemma 3 / 4, gpt-oss): the slots whose full windows the pool of the window-sized
    /// caches holds at once (null: all <see cref="Slots"/>). Fewer save memory when few of the sequences are longer than a window; the engine
    /// then admits and preempts by free window blocks too (<see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/>'s <c>windowSlots</c>).
    /// </summary>
    public int? KvWindowSlots { get; set; }
    /// <summary>
    /// Serve image input through the engine for a model with a vision tower (default on): its decoder is compiled from the multimodal graph
    /// (<see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> with media input) and its vision encoder is loaded with it (both counted in the model's
    /// footprint), so image requests are batched with text requests and share the prefix cache. Off: text only (image parts are rejected).
    /// </summary>
    public bool ImageInput { get; set; } = true;
    /// <summary>
    /// Serve audio input through the engine for a model with chat audio input (<see cref="LlmModel.SupportsAudio"/>, default on): as
    /// <see cref="ImageInput"/>, with the audio tower (<see cref="LlmModel.CreateAudioPrompts"/>) loaded beside the decoder. Off: audio parts are rejected.
    /// </summary>
    public bool AudioInput { get; set; } = true;
    /// <summary>
    /// Decode micro-batches: scheduler lanes of the model's engine, each with its own decoder over <c>Slots / MicroBatches</c> slots (and its
    /// share of the paged KV cache), stepping as soon as its previous step returned (<see cref="InferenceEngine(IReadOnlyList{IBatchDecoder}, Sharplight.Tokenizers.ITokenizer, EngineOptions?)"/>).
    /// Over a pipeline of stages (remote segment workers, docs/multinode.md) the lanes' steps overlap on the stages; in one process on one
    /// device they only cost the other lanes' activation memory. 0 (default): automatic, <see cref="AutomaticMicroBatches"/> over the
    /// placement's pipeline stages (<see cref="ConcurrentStages"/>: remote segment workers or several local GPUs), else one lane. Ignored
    /// (one lane) for speculative decoding.
    /// </summary>
    public int MicroBatches { get; set; }

    /// <summary>Slots each lane of the automatic micro-batch rule keeps at least (benchmarks §274.1).</summary>
    public const int AutomaticLaneSlots = 16;

    /// <summary>
    /// The automatic decode micro-batches (<see cref="MicroBatches"/> = 0): one lane per pipeline stage while every lane keeps at least
    /// <see cref="AutomaticLaneSlots"/> slots, else as many lanes as keep that many, at least one. On GPU stages a decode step barely shrinks
    /// with its rows, so lanes of half a 16-slot batch lose (Qwen3-8B Q4_K_M over two GPUs: 0.93x) while lanes of 16 and 32 slots gain
    /// 1.11x and 1.34x (benchmarks §274.1).
    /// </summary>
    /// <param name="slots">Slots of the model's engine.</param>
    /// <param name="stages">Pipeline stages that run concurrently (1 in one process).</param>
    public static int AutomaticMicroBatches(int slots, int stages) => Math.Max(1, Math.Min(stages, slots / AutomaticLaneSlots));

    /// <summary>
    /// Pipeline stages of a placement whose steps overlap, for <see cref="AutomaticMicroBatches"/>: every device when one of them is a
    /// remote segment worker (provider <c>remote</c>; benchmarks §274.1), else the distinct local devices other than the native CPU provider
    /// (several GPUs in one process, e.g. <c>cuda:0,cuda:1</c>: two lanes gain as over a worker, §286), else 1 — one device's lanes only cost,
    /// and CPU stages next to GPUs are unmeasured. The same GPU listed twice (or under two providers, by <see cref="DeviceInfo.Uuid"/>) is
    /// one stage.
    /// </summary>
    /// <param name="devices">The placement's devices in pipeline order.</param>
    public static int ConcurrentStages(IReadOnlyList<DeviceInfo> devices)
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
    /// Creates the speculator of each loaded instance (speculative decoding), or null for none. A factory rather than an
    /// instance because the engine owns and disposes its speculator, and a model may be loaded again after eviction.
    /// The decoder is then sized for the verification rows (<see cref="ISpeculator.MaxDraftTokens"/> + 1 per speculating
    /// sequence), and models with recurrent state get their recurrent ops compiled for rollback of rejected drafts.
    /// </summary>
    public Func<LlmModel, ISpeculator?>? Speculator { get; set; }
    /// <summary>
    /// Multi-token-prediction speculation: drafts per step from the model's own MTP head (<see cref="LlmModel.CreateMtpSpeculator"/>),
    /// 0 for none. Takes precedence over <see cref="Speculator"/> for models that have a draft head; others fall back to it.
    /// </summary>
    public int MtpDraftTokens { get; set; }
    /// <summary>
    /// With <see cref="MtpDraftTokens"/>: the smallest confidence a draft of a block drafter with a confidence head (DSpark) needs; a proposal
    /// ends before the first draft below it (<see cref="BlockDraftSpeculator.MinConfidence"/>, llama.cpp <c>--spec-draft-p-min</c>). 0: off.
    /// </summary>
    public float DraftMinConfidence { get; set; }
}
