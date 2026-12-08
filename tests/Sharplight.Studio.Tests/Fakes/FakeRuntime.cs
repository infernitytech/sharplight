using Sharplight.Hosting.Fit;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A runtime whose loads create <see cref="FakeModel"/>s.</summary>
internal sealed class FakeRuntime : IModelRuntime
{
    public static readonly ComputeDeviceOption Gpu = new("vulkan:0", "Test GPU", "Vulkan", true, 16L << 30, ["fp16", "subgroups"]);

    public static readonly ComputeDeviceOption Cpu = new("cpu", "CPU", "Cpu", false, 32L << 30, []);

    private readonly List<ILoadedModel> _models = [];

    private IReadOnlyList<ComputeDeviceOption> _devices = [Gpu, Cpu];

    public IReadOnlyList<ComputeDeviceOption> Devices
    {
        get => DevicesSource?.Invoke() ?? _devices;
        set => _devices = value;
    }

    /// <summary>Computes the devices on every read (a selector that follows the settings), when set.</summary>
    public Func<IReadOnlyList<ComputeDeviceOption>>? DevicesSource { get; set; }

    /// <summary>Computes the physical GPUs on every read, when set; none otherwise.</summary>
    public Func<IReadOnlyList<PhysicalGpu>>? GpuSource { get; set; }

    public IReadOnlyList<PhysicalGpu> Gpus => GpuSource?.Invoke() ?? [];

    /// <summary>The GPU's own reserve estimate in <see cref="GetDeviceUsage"/> (<see cref="DeviceUsage.PlacementReserveBytes"/>), 0 = none.</summary>
    public long GpuPlacementReserveBytes { get; set; }

    /// <summary>The footprint estimates return (unless <see cref="Estimator"/> is set).</summary>
    public ModelFootprint Footprint { get; set; } = new(4L << 30, 1L << 30, 512L << 20);

    /// <summary>Computes the footprint of a request, when set.</summary>
    public Func<ModelLoadRequest, ModelFootprint>? Estimator { get; set; }

    /// <summary>Requests estimated so far.</summary>
    public List<ModelLoadRequest> Estimates { get; } = [];

    /// <summary>The devices' memory; by default the GPU minus what the models hold, and 24 GB of 32 GB system memory free.</summary>
    public Func<IReadOnlyList<DeviceMemory>>? Memory { get; set; }

    public IReadOnlyList<ILoadedModel> LoadedModels
    {
        get
        {
            lock (_models)
            {
                return [.. _models];
            }
        }
    }

    public List<ModelLoadRequest> Requests { get; } = [];

    /// <summary>Called with every model a load creates, before it is registered (to give it task clients).</summary>
    public Action<FakeModel>? Customize { get; set; }

    public event EventHandler? ModelsChanged;

    public event EventHandler<RequestRecord>? RequestCompleted;

    public FakeModel Add(FakeModel model)
    {
        lock (_models)
        {
            _models.Add(model);
        }

        ModelsChanged?.Invoke(this, EventArgs.Empty);
        return model;
    }

    public Task<ILoadedModel> LoadAsync(ModelLoadRequest request, IProgress<LoadStatus>? progress, CancellationToken cancellationToken)
    {
        Requests.Add(request);
        progress?.Report(new LoadStatus(0.5, "Compiling kernels 1 / 2"));
        var created = new FakeModel(request.Id) { Settings = request.Settings, Kind = request.Kind, Auxiliary = request.Auxiliary ?? [] };
        Customize?.Invoke(created);
        ILoadedModel model = Add(created);
        return Task.FromResult(model);
    }

    public Task UnloadAsync(string id)
    {
        lock (_models)
        {
            _models.RemoveAll(model => model.Id == id);
        }

        ModelsChanged?.Invoke(this, EventArgs.Empty);
        return Task.CompletedTask;
    }

    public IReadOnlyList<DeviceUsage> GetDeviceUsage() =>
        [new DeviceUsage(Gpu.Id, Gpu.Name, LoadedModels.Sum(model => model.ResidentBytes), Gpu.TotalMemory, true, GpuPlacementReserveBytes)];

    public Task<ModelFootprint> EstimateFootprintAsync(ModelLoadRequest request, CancellationToken cancellationToken)
    {
        lock (Estimates)
        {
            Estimates.Add(request);
        }

        return Task.FromResult(Estimator?.Invoke(request) ?? Footprint);
    }

    /// <summary>What <see cref="EstimateHeaderFootprintAsync"/> reports for a fetched GGUF header (null: it cannot be sized from it).</summary>
    public Func<IReadOnlyList<ReadOnlyMemory<byte>>, LoadSettings, ModelFootprint?>? HeaderEstimator { get; set; }

    /// <summary>Headers given to <see cref="EstimateHeaderFootprintAsync"/>, in order.</summary>
    public List<IReadOnlyList<ReadOnlyMemory<byte>>> HeaderEstimates { get; } = [];

    public Task<ModelFootprint?> EstimateHeaderFootprintAsync(IReadOnlyList<ReadOnlyMemory<byte>> header, LoadSettings settings, CancellationToken cancellationToken)
    {
        lock (HeaderEstimates)
        {
            HeaderEstimates.Add(header);
        }

        return Task.FromResult(HeaderEstimator?.Invoke(header, settings));
    }

    /// <summary>The routed experts' bytes <see cref="EstimateExpertBytesAsync"/> reports (0: a dense model).</summary>
    public long ExpertBytes { get; set; }

    public Task<long> EstimateExpertBytesAsync(ModelLoadRequest request, CancellationToken cancellationToken) => Task.FromResult(ExpertBytes);

    /// <summary>The experts-per-token share <see cref="EstimateExpertActiveShareAsync"/> reports.</summary>
    public double ExpertActiveShare { get; set; }

    public Task<double> EstimateExpertActiveShareAsync(ModelLoadRequest request, CancellationToken cancellationToken) => Task.FromResult(ExpertActiveShare);

    /// <summary>The weight formats <see cref="DescribeWeightFormatsAsync"/> reports.</summary>
    public ModelWeightFormats WeightFormats { get; set; } = ModelWeightFormats.None;

    public Task<ModelWeightFormats> DescribeWeightFormatsAsync(ModelLoadRequest request, CancellationToken cancellationToken) => Task.FromResult(WeightFormats);

    /// <summary>The KV cache type <see cref="ResolveKvCacheTypeAsync"/> reports for Auto loads (the model's own).</summary>
    public string ModelKvCacheType { get; set; } = LoadSettings.DefaultKvCacheType;

    public Task<string> ResolveKvCacheTypeAsync(ModelLoadRequest request, CancellationToken cancellationToken)
        => Task.FromResult(request.Settings.ConcreteKvCacheType(ModelKvCacheType));

    public Task<IReadOnlyList<DeviceMemory>> GetDeviceMemoryAsync(IReadOnlyList<string> disabledFeatures, CancellationToken cancellationToken) =>
        Task.FromResult(Memory?.Invoke() ??
        [
            new DeviceMemory(Gpu.Id, Gpu.Name, true, Gpu.TotalMemory, Gpu.TotalMemory - LoadedModels.Sum(model => model.ResidentBytes), true),
            new DeviceMemory(Cpu.Id, Cpu.Name, false, Cpu.TotalMemory, 24L << 30, true),
        ]);

    /// <summary>The companion files by role per model path (<see cref="FindCompanions"/>); empty for paths not listed.</summary>
    public Dictionary<string, IReadOnlyDictionary<string, string>> Companions { get; } = [];

    public IReadOnlyDictionary<string, string> FindCompanions(string path) => Companions.GetValueOrDefault(path) ?? new Dictionary<string, string>();

    /// <summary>The companion files a model path needs (<see cref="DescribeCompanions"/>); none for paths not listed.</summary>
    public Dictionary<string, IReadOnlyList<Sharplight.Models.CompanionFile>> CompanionFiles { get; } = [];

    public IReadOnlyList<Sharplight.Models.CompanionFile> DescribeCompanions(string path) => CompanionFiles.GetValueOrDefault(path) ?? [];

    public void RaiseCompleted(RequestRecord record) => RequestCompleted?.Invoke(this, record);

    public void Dispose()
    {
    }
}
