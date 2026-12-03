using Sharplight.Runtime.Experts;
using Sharplight.Tasks;

namespace Sharplight.Hosting;

/// <summary>
/// The routed-expert settings of hosted models (<see cref="HostedModelOptions.Experts"/> per model, <see cref="HostedModelDefaults.Experts"/> for
/// all): the hosting form of <see cref="ExpertOptions"/>, with sizes in GiB. A null member takes the defaults' value, then the engine's default.
/// JSON: <c>"experts": { "onDisk": true, "cacheGiB": 64, "readDepth": 32, ... }</c>.
/// </summary>
public sealed class HostedExpertOptions
{
    /// <summary>Split routed experts from their layers when the model does not fit the devices (<see cref="ExpertOptions.SplitFromLayers"/>, default true).</summary>
    public bool? SplitFromLayers { get; set; }

    /// <summary>
    /// With CPU offload: leave routed experts that fit neither the GPU nor host memory on disk and read them on demand (MoE models larger than
    /// RAM + VRAM, decode at the disk's speed; <see cref="ExpertOptions.OnDisk"/>, default false).
    /// </summary>
    public bool? OnDisk { get; set; }

    /// <summary>With <see cref="OnDisk"/>: GiB of host memory for the cache of experts read from disk; null = sized from the free host memory.</summary>
    public double? CacheGiB { get; set; }

    /// <summary>With <see cref="OnDisk"/>: GiB of host memory kept free beside the cache (<see cref="ExpertOptions.HostReserveBytes"/>, default 4).</summary>
    public double? HostReserveGiB { get; set; }

    /// <summary>With <see cref="OnDisk"/>: whether CUDA GPUs run the prefill of layers with experts on disk (<see cref="ExpertOptions.PrefillOnDevices"/>, default true).</summary>
    public bool? PrefillOnDevices { get; set; }

    /// <summary>With <see cref="OnDisk"/>: the reader, <c>auto</c> (default), <c>ioUring</c> or <c>threads</c> (<see cref="ExpertOptions.Reader"/>).</summary>
    public ExpertReaderKind? Reader { get; set; }

    /// <summary>With <see cref="OnDisk"/>: reads of experts in flight at most, at least 1 (<see cref="ExpertOptions.ReadDepth"/>); null = the reader's own depth.</summary>
    public int? ReadDepth { get; set; }

    /// <summary>With <see cref="OnDisk"/>: routed layers ahead whose experts are predicted and read ahead, 0, 1 (default) or 2 (<see cref="ExpertOptions.PredictionLayers"/>).</summary>
    public int? PredictionLayers { get; set; }

    /// <summary>With <see cref="OnDisk"/>: the cache's eviction policy, <c>frequency</c> (default) or <c>segmentedLru</c> (<see cref="ExpertOptions.CachePolicy"/>).</summary>
    public ExpertCachePolicy? CachePolicy { get; set; }

    /// <summary>A copy of these options.</summary>
    public HostedExpertOptions Clone() => (HostedExpertOptions)MemberwiseClone();

    /// <summary>The engine's options: each member of <paramref name="model"/>, else of <paramref name="defaults"/>, else the engine's default.</summary>
    /// <param name="model">The model's own settings, or null.</param>
    /// <param name="defaults">The host's defaults, or null.</param>
    /// <param name="name">The model name, for error messages.</param>
    /// <exception cref="ArgumentException">A read depth below 1, prediction layers other than 0, 1 or 2, or a negative size.</exception>
    internal static ExpertOptions Resolve(HostedExpertOptions? model, HostedExpertOptions? defaults, string name)
    {
        var engine = new ExpertOptions();
        var resolved = new ExpertOptions
        {
            SplitFromLayers = model?.SplitFromLayers ?? defaults?.SplitFromLayers ?? engine.SplitFromLayers,
            OnDisk = model?.OnDisk ?? defaults?.OnDisk ?? engine.OnDisk,
            CacheBytes = (model?.CacheGiB ?? defaults?.CacheGiB) is double cache && cache > 0 ? Bytes(cache) : null,
            HostReserveBytes = (model?.HostReserveGiB ?? defaults?.HostReserveGiB) is double reserve && reserve >= 0 ? Bytes(reserve) : null,
            PrefillOnDevices = model?.PrefillOnDevices ?? defaults?.PrefillOnDevices ?? engine.PrefillOnDevices,
            Reader = model?.Reader ?? defaults?.Reader ?? engine.Reader,
            ReadDepth = model?.ReadDepth ?? defaults?.ReadDepth,
            PredictionLayers = model?.PredictionLayers ?? defaults?.PredictionLayers ?? engine.PredictionLayers,
            CachePolicy = model?.CachePolicy ?? defaults?.CachePolicy ?? engine.CachePolicy,
        };
        if (resolved.ReadDepth is < 1)
        {
            throw new ArgumentException($"Model '{name}': experts.readDepth must be at least 1.");
        }

        if (resolved.PredictionLayers is < 0 or > 2)
        {
            throw new ArgumentException($"Model '{name}': experts.predictionLayers must be 0, 1 or 2.");
        }

        if ((model?.CacheGiB ?? defaults?.CacheGiB) is < 0 || (model?.HostReserveGiB ?? defaults?.HostReserveGiB) is < 0)
        {
            throw new ArgumentException($"Model '{name}': experts.cacheGiB and experts.hostReserveGiB must not be negative.");
        }

        return resolved;
    }

    private static long Bytes(double gib) => (long)(gib * (1L << 30));
}
