using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// Settings of the continuous-batching engine (<see cref="BatchingEngineFactory"/>): batching slots, the paged KV cache's snapshots and window
/// pool, decode micro-batches and the scheduler's step budgets, prefix cache and latency bounds (<see cref="Scheduler"/>). Moves to Sharplight
/// Server with the engine (open-core split, #1946): batching is a Sharplight Server feature.
/// </summary>
public sealed class BatchingEngineOptions
{
    /// <summary>
    /// Concurrent sequences batched per forward pass, each with the load option's context length; null (default):
    /// <see cref="ChatModelOptions.MaxConcurrentRequests"/>, else 4.
    /// </summary>
    public int? Slots { get; set; }
    /// <summary>
    /// Recurrent-state snapshots of a paged cache for prefix caching of models with recurrent state (null: <c>DefaultStateSnapshots</c>,
    /// 0: none). Each costs one slot's recurrent state.
    /// </summary>
    public int? KvStateSnapshots { get; set; }
    /// <summary>
    /// Paged cache of a model with sliding-window layers (Gemma 3 / 4, gpt-oss): the slots whose full windows the pool of the window-sized
    /// caches holds at once (null: all slots). Fewer save memory when few of the sequences are longer than a window; the engine then admits and
    /// preempts by free window blocks too.
    /// </summary>
    public int? KvWindowSlots { get; set; }
    /// <summary>
    /// Decode micro-batches: scheduler lanes of the model's engine, each with its own decoder over <c>Slots / MicroBatches</c> slots (and its
    /// share of the paged KV cache), stepping as soon as its previous step returned. Over a pipeline of stages (remote segment workers,
    /// docs/multinode.md) the lanes' steps overlap on the stages; in one process on one device they only cost the other lanes' activation memory.
    /// 0 (default): automatic, one lane per pipeline stage of the placement (remote segment workers or several local GPUs) while every lane keeps
    /// at least 16 slots, else one lane. Ignored (one lane) for speculative decoding.
    /// </summary>
    public int MicroBatches { get; set; }
    /// <summary>
    /// Scheduler settings (step budgets, prefill chunks, prefix cache, latency bounds, wave hold, KV admission, speculation batch). Its queue
    /// length, timeouts and finish callback are <see cref="ChatModelOptions"/>' (<see cref="ChatModelOptions.MaxQueue"/>, ...).
    /// </summary>
    public EngineOptions Scheduler { get; set; } = new();

    /// <summary>Default slots when neither these options nor <see cref="ChatModelOptions.MaxConcurrentRequests"/> set them.</summary>
    internal const int DefaultSlots = 4;

    /// <summary>Slots each lane of the automatic micro-batch rule keeps at least (benchmarks §274.1).</summary>
    internal const int AutomaticLaneSlots = 16;

    /// <summary>The slots of an engine for <paramref name="chat"/>: <see cref="Slots"/>, else the chat options' concurrency, else 4.</summary>
    internal int SlotsFor(ChatModelOptions chat) => Math.Max(1, Slots ?? chat.MaxConcurrentRequests ?? DefaultSlots);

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
    /// and CPU stages next to GPUs are unmeasured. The same GPU listed twice (or under two providers: the same <see cref="DeviceInfo.PhysicalId"/>) is
    /// one stage.
    /// </summary>
    /// <param name="devices">The placement's devices in pipeline order.</param>
    internal static int ConcurrentStages(IReadOnlyList<DeviceInfo> devices)
    {
        if (devices.Count > 1 && devices.Any(d => d.Provider == ChatModelOptions.RemoteProviderName))
        {
            return devices.Count;
        }

        int local = devices.Where(d => d.Provider != ChatModelOptions.CpuProviderName).Select(d => d.PhysicalId).Distinct().Count();
        return Math.Max(1, local);
    }
}
