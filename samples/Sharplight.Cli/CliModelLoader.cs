using Sharplight.Cpu;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Cli;

/// <summary>Opens the requested devices, loads the model onto them and creates the decode session.</summary>
internal static class CliModelLoader
{
    public static LoadedModel Load(SampleRuntime sampleRuntime, CliSettings settings, string modelPath, CancellationToken cancellationToken)
    {
        var runtime = settings.Runtime;
        var provider = sampleRuntime.SelectProvider(runtime);
        var deviceInfo = SampleRuntime.GetDevice(provider, runtime.DeviceIndex);

        var deviceOptions = new DeviceOptions { Threads = runtime.Threads };
        foreach (var feature in runtime.DisabledFeatures)
        {
            deviceOptions.DisabledFeatures.Add(feature);
        }

        var slots = settings.Workers.Count > 0
            ? RemoteStages.Place(settings.RemoteOnly ? [] : [provider.OpenDevice(deviceInfo, deviceOptions)], settings.Workers, settings.SplitWeights, settings.GpuMemoryLimitBytes)
            : settings.GpuCount > 1
            ? OpenGpus(provider, runtime.DeviceIndex, settings, deviceOptions)
            : settings.SplitWeights
                .Select(weight => new DeviceSlot
                {
                    Device = provider.OpenDevice(deviceInfo, deviceOptions),
                    Weight = weight,
                    MemoryLimit = settings.GpuMemoryLimitBytes,
                })
                .ToList();
        var fallback = runtime.CpuOffload ? OpenCpuFallback(runtime.Threads) : null;
        var progress = new ConsoleLoadProgress();
        foreach (var slot in fallback is null ? slots : [.. slots, fallback])
        {
            if (CappedIsaNote(slot.Device.Info) is { } note)
            {
                progress.Log(note);
            }
        }

        var loadOptions = new LlmLoadOptions
        {
            ModelPath = modelPath,
            Auxiliary = Auxiliary(settings.MmprojPath, settings.DraftPath, settings.AudioTowerPath),
            ImageTokens = settings.ImageTokens,
            Devices = slots,
            Fallback = fallback,
            Experts = Experts(runtime),
            MatrixPrecision = runtime.MatrixPrecision ?? default,
            BatchInvariant = runtime.BatchInvariant ?? false,
            Performance = runtime.Performance(),
            Adapter = { PackageGraphs = runtime.PackageGraphs ?? default },
            SegmentTiming = runtime.SegmentTiming,
            ContextLength = runtime.ContextLength,
            MaxBatchTokens = runtime.BatchTokens,
            KvCacheType = runtime.KvCacheType,
            ExactSingleRowActivations = runtime.ExactQ8,
            Log = progress.Log,
            Progress = progress,
            LoadTiming = runtime.LoadTiming,
            WeightWarmup = runtime.WeightWarmup ?? true,
            FragmentationCheck = runtime.FragmentationCheck ?? true,
            AudioFeatureExtraction = runtime.AudioFeatureExtraction ?? Tasks.AudioFeatureExtraction.Auto,
        };

        var model = new LlmModel(TaskModel.Load(sampleRuntime.Loader, loadOptions, cancellationToken));
        var graph = settings.ImagePaths.Count > 0 ? WellKnown.DecodeMultimodalGraph : WellKnown.DecodeGraph;
        return new LoadedModel(model, graph, slots, fallback);
    }

    /// <summary>The expert placement and reading options the command line chose (<c>--experts-on-disk</c>, <c>--expert-*</c>, <c>--split-experts</c>).</summary>
    public static Tasks.ExpertOptions Experts(RuntimeSettings runtime)
    {
        var experts = new Tasks.ExpertOptions
        {
            OnDisk = runtime.ExpertsOnDisk,
            CacheBytes = runtime.ExpertCacheBytes,
            HostReserveBytes = runtime.ExpertHostReserveBytes,
            PrefillOnDevices = runtime.ExpertPrefillOnDevices,
            ReadDepth = runtime.ExpertReadDepth,
            PredictionLayers = runtime.ExpertPredictionLayers ?? 1,
        };
        if (runtime.ExpertReader is { } reader)
        {
            experts.Reader = reader;
        }

        if (runtime.ExpertCachePolicy is { } policy)
        {
            experts.CachePolicy = policy;
        }

        if (runtime.SplitExperts is { } split)
        {
            experts.SplitFromLayers = split;
        }

        if (runtime.ReproducibleDecode is { } reproducible)
        {
            experts.ReproducibleDecode = reproducible;
        }

        return experts;
    }

    /// <summary>
    /// One slot per physical GPU from <paramref name="first"/> on (the preferred ones without it); the layer shares are the <c>--split</c> weights when there is one per GPU,
    /// else every GPU's available memory.
    /// </summary>
    private static List<DeviceSlot> OpenGpus(IExecutionProvider provider, int? first, CliSettings settings, DeviceOptions deviceOptions)
    {
        bool weighted = settings.SplitWeights.Count == settings.GpuCount;
        return [.. SampleRuntime.GetDevices(provider, first, settings.GpuCount).Select((device, i) => new DeviceSlot
        {
            Device = provider.OpenDevice(device, deviceOptions),
            Weight = weighted ? settings.SplitWeights[i] : null,
            MemoryLimit = settings.GpuMemoryLimitBytes,
        })];
    }

    private static Dictionary<string, string> Auxiliary(string? mmproj, string? draft, string? audioTower)
    {
        var auxiliary = new Dictionary<string, string>(StringComparer.Ordinal);
        if (mmproj is not null)
        {
            auxiliary[AuxiliaryRoles.Mmproj] = mmproj;
        }

        if (draft is not null)
        {
            auxiliary[AuxiliaryRoles.Draft] = draft;
        }

        if (audioTower is not null)
        {
            auxiliary[AuxiliaryRoles.Audio] = audioTower;
        }

        return auxiliary;
    }

    /// <summary>
    /// A note when <c>SHARPLIGHT_CPU_ISA</c> holds a CPU device below the host's own kernel tier: the tiers round int-dot products
    /// differently, so such a process gives other logits than an uncapped one on the same host (a near tie may flip; #897).
    /// </summary>
    internal static string? CappedIsaNote(DeviceInfo info)
        => info.Capabilities.TryGetValue("isa", out var isa) && info.Capabilities.TryGetValue("isa_detected", out var detected) && isa != detected
            ? $"note: {info.Name}: CPU kernels at tier {isa}, capped by {CpuIsaVariable} (host: {detected}); logits differ from the host's default tier"
            : null;

    private const string CpuIsaVariable = "SHARPLIGHT_CPU_ISA";

    private static DeviceSlot OpenCpuFallback(int? threads)
    {
        var cpu = new CpuProvider();
        return new DeviceSlot { Device = cpu.OpenDevice(cpu.GetDevices()[0], new DeviceOptions { Threads = threads }) };
    }
}
