using Sharplight.Runtime;
using Sharplight.Runtime.Experts;

namespace Sharplight.Tasks;

/// <summary>
/// How the routed experts of mixture-of-experts models are placed and read (<see cref="TaskLoadOptions.Experts"/>): whether they are split from
/// their layers when the model does not fit the devices, and whether experts that fit neither the devices nor host memory stay on disk
/// (<see cref="OnDisk"/>, docs/memory.md). Every property except <see cref="SplitFromLayers"/> and
/// <see cref="ReproducibleDecode"/> applies only with <see cref="OnDisk"/>. The
/// <c>SHARPLIGHT_EXPERT_*</c> / <c>SHARPLIGHT_SPLIT_EXPERTS</c> feature toggles named on each property override it for the whole process
/// (measurements).
/// </summary>
public sealed class ExpertOptions
{
    /// <summary>
    /// With a fallback device (<see cref="TaskLoadOptions.Fallback"/>), whether the routed experts of mixture-of-experts layers are placed apart
    /// from the rest of their layer (<see cref="PlacementOptions.SplitExperts"/>): when the model does not fit, the routed experts of the first
    /// layers go to the fallback (as llama.cpp's <c>--n-cpu-moe</c>) and attention, shared experts, dense layers and the output head stay on the
    /// devices. Default true; false moves whole layers. The feature toggle <c>SHARPLIGHT_SPLIT_EXPERTS=0|1</c> overrides it.
    /// </summary>
    public bool SplitFromLayers { get; set; } = true;

    /// <summary>
    /// With routed experts on a CPU fallback and a CUDA GPU (<see cref="PlacementOptions.ReproducibleSplitDecode"/>): whether decode passes
    /// (up to 4 rows), which compute the experts a row selects partly on the GPU and partly on the CPU, give the GPU a fixed half of each row's
    /// slots, so the same prompt gives the same logits and greedy text from run to run. Default false: the GPU's share follows the measured pass
    /// times (the fastest share on the machine, re-probed every few passes), and since the two devices round their products differently the
    /// logits then move by up to a few tenths of a nat with the timing, enough to flip a near tie (#1411). Prompt passes are reproducible either way.
    /// </summary>
    public bool ReproducibleDecode { get; set; }

    /// <summary>
    /// Opt-in: with a CPU <see cref="TaskLoadOptions.Fallback"/>, routed experts that fit neither the devices nor host memory stay in the model
    /// file and the CPU reads the ones each pass selects into a cache (<see cref="ExpertStore"/>), so mixture-of-experts models larger than RAM
    /// and VRAM together run (decode at the disk's speed; a fast NVMe drive gives about 1 token/s on models of several hundred GB). The results
    /// equal those of resident experts. Without it such a model pages its mapped experts in and out (slow) or does not load.
    /// </summary>
    public bool OnDisk { get; set; }

    /// <summary>
    /// Bytes of host memory for the cache of experts read from disk, or null (default) to size it from the free host memory less
    /// <see cref="HostReserveBytes"/>. A cache smaller than the experts on the CPU leaves them on disk even when they would fit.
    /// </summary>
    public long? CacheBytes { get; set; }

    /// <summary>
    /// Bytes of host memory kept free beside the cache when it is sized from the free memory (and when deciding whether the experts fit host
    /// memory at all), or null (default) for 4 GiB. The feature toggle <c>SHARPLIGHT_EXPERT_HOST_RESERVE_MIB</c> overrides it.
    /// </summary>
    public long? HostReserveBytes { get; set; }

    /// <summary>
    /// Whether a GPU that streams from the expert cache (CUDA) runs the large passes (prefill) of the layers whose experts are on disk, copying
    /// each pass's experts from the cache into its memory (default true; the results equal the CPU's placement-for-streaming results with
    /// resident experts). False keeps those passes on the CPU.
    /// </summary>
    public bool PrefillOnDevices { get; set; } = true;

    /// <summary>
    /// How experts are read from disk: <see cref="ExpertReaderKind.Auto"/> (default; io_uring on Linux, threads elsewhere),
    /// <see cref="ExpertReaderKind.IoUring"/> or <see cref="ExpertReaderKind.Threads"/>. The feature toggle
    /// <c>SHARPLIGHT_EXPERT_READER=io_uring|threads</c> overrides it.
    /// </summary>
    public ExpertReaderKind Reader { get; set; }

    /// <summary>
    /// Reads of experts in flight at most (the reader's queue depth), or null (default) for the reader's own (32 with io_uring, 8 threads),
    /// which the store widens up to 64 where its probe finds a latency per read (a network volume; <see cref="ExpertReadTuning"/>). A depth set
    /// here is kept. The feature toggle <c>SHARPLIGHT_EXPERT_READ_DEPTH</c> overrides it.
    /// </summary>
    public int? ReadDepth { get; set; }

    /// <summary>
    /// How many routed layers ahead each layer with experts on disk predicts the experts the next layers select and reads them ahead
    /// (<see cref="ExpertStore.PredictionLayers"/>): 0 none, 1 (default) the next layer, 2 also the layer after it (for a slow drive: its reads
    /// get two layers of compute to finish, docs/benchmarks.md section 151). Predictions only decide what is read ahead; results do not change.
    /// The feature toggles <c>SHARPLIGHT_EXPERT_PREDICT</c> and <c>SHARPLIGHT_EXPERT_PREDICT_AHEAD</c> override it.
    /// </summary>
    public int PredictionLayers { get; set; } = 1;

    /// <summary>
    /// Which cached expert is evicted for a new one: <see cref="ExpertCachePolicy.Frequency"/> (default) or
    /// <see cref="ExpertCachePolicy.SegmentedLru"/> (for comparisons). The feature toggle <c>SHARPLIGHT_EXPERT_CACHE_POLICY=frequency|slru</c>
    /// overrides it.
    /// </summary>
    public ExpertCachePolicy CachePolicy { get; set; }

    /// <summary>A copy of these options.</summary>
    public ExpertOptions Clone() => (ExpertOptions)MemberwiseClone();
}
