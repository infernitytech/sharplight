using System.Collections.Concurrent;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using Sharplight.Hosting.Fit;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Hosting;

/// <summary>
/// The default <see cref="IModelHostManager"/>: builds the <see cref="ModelHost"/> from <see cref="SharplightHostingOptions"/> (registering every
/// configured model, and the on-demand models of the <see cref="IHostedModelResolver"/> when enabled) and owns it. Dispose (normally the
/// container does) to unload every model.
/// </summary>
internal sealed class ModelHostManager : IModelHostManager, IDisposable
{
    private readonly SharplightHostingOptions _options;
    private readonly IModelPlacementPolicy _placement;
    private readonly IReadOnlyList<IHostedModelLoaderFactory> _factories;
    private readonly IServiceProvider _services;
    private readonly IHostedModelResolver? _resolver;
    private readonly ConcurrentDictionary<string, HostedModelSettings> _settings = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, bool> _freeUnknownLogged = new(StringComparer.Ordinal);
    private readonly Action<string>? _log;

    /// <summary>Creates the host and registers the configured models (nothing is loaded yet).</summary>
    /// <param name="options">The hosting options.</param>
    /// <param name="devices">The devices.</param>
    /// <param name="placement">The placement policy.</param>
    /// <param name="factories">The loader factories (the last registered is asked first).</param>
    /// <param name="services">The application's services (model loader, task clients, optional <see cref="IHostedModelResolver"/> and logging).</param>
    /// <exception cref="ArgumentException">A configured model is invalid or no factory loads it.</exception>
    /// <exception cref="InvalidOperationException">Two configured models have the same name.</exception>
    public ModelHostManager(IOptions<SharplightHostingOptions> options, DeviceInventory devices, IModelPlacementPolicy placement,
        IEnumerable<IHostedModelLoaderFactory> factories, IServiceProvider services)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(devices);
        ArgumentNullException.ThrowIfNull(placement);
        ArgumentNullException.ThrowIfNull(factories);
        ArgumentNullException.ThrowIfNull(services);
        _options = options.Value;
        Devices = devices;
        _placement = placement;
        _factories = [.. factories.Reverse()];
        _services = services;
        _resolver = _options.OnDemand ? services.GetService<IHostedModelResolver>() : null;
        var logger = services.GetService<ILoggerFactory>()?.CreateLogger<ModelHostManager>();
        _log = _options.Log ?? (logger is null ? null : message => LogLoadMessage(logger, message));
        Host = new ModelHost(new ModelHostOptions
        {
            // Null keeps each pool's own reserve (its device's PlacementReserveBytes, else 1 GiB), as ReserveFor does here.
            ReserveBytes = _options.ReserveBytes,
            MaxLoadedModels = _options.MaxLoadedModels,
            Log = _log,
            Resolve = _resolver is null ? null : ResolveOnDemand,
            DeviceLost = RetireLostDevice,
            RestartRequired = OnRestartRequired,
            Time = services.GetService<TimeProvider>() ?? TimeProvider.System,
        });

        foreach (var model in _options.Models)
        {
            Register(model);
        }

        foreach (var model in _resolver?.List() ?? [])
        {
            if (!Host.Contains(model.Name))
            {
                Register(model);
            }
        }
    }

    /// <inheritdoc/>
    public ModelHost Host { get; }

    /// <summary>A load / host log line for the logger: a fragmented model file (#938) as a warning, the rest as information.</summary>
    private static void LogLoadMessage(ILogger logger, string message)
    {
        if (message.StartsWith(ModelFileFragmentation.WarningPrefix, StringComparison.Ordinal))
        {
            logger.LogWarning("{Message}", message);
        }
        else
        {
            logger.LogInformation("{Message}", message);
        }
    }

    /// <summary>
    /// After a model's device was lost and the model unloaded: the reload must open a new device, not the lost one. The device is opened again
    /// right away, so that a driver that refuses it for the rest of the process (<see cref="DeviceLostException.RequiresRestart"/>, CUDA after a
    /// sticky error) is reported at once (<see cref="ModelHost.RestartRequired"/>), also when the idle sweep unloaded the model and no request
    /// reloads it; a device that opens is the one the reload uses.
    /// </summary>
    private void RetireLostDevice(string model, DeviceLostException lost)
    {
        if (lost.ComputeDevice is not { } device || !Devices.Retire(device))
        {
            return;
        }

        _log?.Invoke($"Device {device.Info.Provider}:{device.Info.Index} ({device.Info.Name}) was lost (model '{model}'); it is opened again for the next load.");
        if (Devices.Devices.FirstOrDefault(known => known.Info.Provider == device.Info.Provider && known.Info.Index == device.Info.Index) is not { } physical)
        {
            return;
        }

        try
        {
            Devices.Open(physical);
        }
        catch (Exception error) when (DeviceLostException.Find(error) is { RequiresRestart: true } refused)
        {
            Host.ReportRestartRequired(refused);
        }
        catch (Exception error)
        {
            // The reload reports it.
            _log?.Invoke($"Device {physical.Id} could not be opened again after the loss: {error.Message}");
        }
    }

    /// <summary>Replaces <see cref="Environment.Exit"/> in tests.</summary>
    internal Action<int> ExitProcess { get; set; } = Environment.Exit;

    /// <summary>A loss needs a process restart: exit after the delay when <see cref="SharplightHostingOptions.RestartExitCode"/> is set.</summary>
    private void OnRestartRequired(DeviceLostException loss)
    {
        if (_options.RestartExitCode is not { } code)
        {
            return;
        }

        var delay = _options.RestartExitDelay > TimeSpan.Zero ? _options.RestartExitDelay : TimeSpan.Zero;
        _log?.Invoke($"Exiting with code {code} in {delay.TotalSeconds:0.#} s so that the process is restarted (restartExitCode).");
        var exit = new Thread(() =>
        {
            Thread.Sleep(delay);
            ExitProcess(code);
        })
        {
            IsBackground = true,
            Name = "Sharplight restart exit",
        };
        exit.Start();
    }

    /// <inheritdoc/>
    public DeviceInventory Devices { get; }

    /// <inheritdoc/>
    public HostedModelSettings Register(HostedModelOptions model)
    {
        var (settings, registration) = CreateRegistration(model);
        Host.Register(registration);
        _settings[settings.Name] = settings;
        return settings;
    }

    /// <inheritdoc/>
    public HostedModelSettings? Find(string name) => _settings.TryGetValue(name, out var settings) && Host.Contains(name) ? settings : null;

    /// <inheritdoc/>
    public Task LoadAsync(string name, CancellationToken cancellationToken = default) => Host.LoadAsync(name, cancellationToken);

    /// <inheritdoc/>
    public bool CancelLoad(string name) => Host.CancelLoad(name);

    /// <inheritdoc/>
    public Task<bool> UnloadAsync(string name, TimeSpan? drainTimeout = null, bool force = false, CancellationToken cancellationToken = default)
        => Host.UnloadAsync(name, drainTimeout, force, cancellationToken);

    /// <inheritdoc/>
    public async Task<bool> UnregisterAsync(string name, TimeSpan? drainTimeout = null, bool force = false, CancellationToken cancellationToken = default)
    {
        bool removed = await Host.UnregisterAsync(name, drainTimeout, force, cancellationToken);
        if (removed)
        {
            _settings.TryRemove(name, out _);
        }

        return removed;
    }

    /// <inheritdoc/>
    public HostStatus GetStatus()
    {
        var models = Host.List();
        var instances = Host.LoadedInstances().ToDictionary(entry => entry.Name, entry => entry.Instance, StringComparer.Ordinal);
        var modelStatus = models.Select(model => ToStatus(model, instances.GetValueOrDefault(model.Name))).ToList();
        var restart = Host.RestartRequired;
        return new HostStatus
        {
            Timestamp = Host.Options.Time.GetUtcNow(),
            ReserveBytes = _options.ReserveBytes,
            MaxLoadedModels = _options.MaxLoadedModels,
            Devices = DeviceStatuses(modelStatus, restart),
            Models = modelStatus,
            RestartRequired = restart.Count > 0,
            RestartReason = restart.Count > 0 ? restart[0].Message : null,
        };
    }

    /// <inheritdoc/>
    public FitReport PlanFit(ModelFootprint footprint, FitPlacement? placement = null)
    {
        placement ??= new FitPlacement();
        string? device = placement.Device;
        bool cpuOffload = placement.CpuOffload;
        var mode = placement.MemoryMode ?? _options.FitMemory;
        var memory = CurrentMemory().Select(entry => entry.In(mode)).ToList();
        var targets = new List<DeviceMemory>();
        foreach (var part in DeviceSpecifications.Split(device ?? _options.Defaults.Device ?? DeviceSpecifications.Auto))
        {
            if (FindTarget(memory, part, footprint.Total, cpuOffload) is { } target && !targets.Any(known => PhysicalIdOf(known) == PhysicalIdOf(target)))
            {
                targets.Add(target);
            }
        }

        var system = Devices.Cpu is { } cpu ? memory.First(entry => entry.Id == cpu.Id) : null;
        if (mode == FitMemoryMode.Available)
        {
            LogUnknownFreeMemory(system is null ? targets : targets.Append(system));
        }

        var residents = Host.List()
            .Where(model => model.State == ModelState.Loaded)
            .Select(model => new ResidentUsage(model.Name, model.Devices ?? [], Math.Max(model.ResidentBytes, model.EstimatedBytes),
                !model.Pinned && model.ActiveLeases == 0, model.LastUsed))
            .ToList();
        return FitPlanner.Plan(new FitQuery
        {
            Footprint = footprint,
            Targets = targets,
            SystemMemory = system,
            ReserveBytes = _options.ReserveFor(null),
            Residents = residents,
            CpuOffload = cpuOffload,
            ExpertsOnDisk = placement.ExpertsOnDisk,
        });
    }

    /// <inheritdoc/>
    public FitReport PlanFit(HostedModelOptions model, CancellationToken cancellationToken = default)
    {
        return PlanFrom(model, null, cancellationToken);
    }

    /// <inheritdoc/>
    public FitReport PlanFit(HostedModelOptions model, ModelSourceSet sources, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sources);
        try
        {
            return PlanFrom(model, sources, cancellationToken);
        }
        finally
        {
            foreach (var resource in sources.Auxiliary.Values.Prepend(sources.Primary).SelectMany(source => source.OwnedResources))
            {
                resource.Dispose();
            }
        }
    }

    private FitReport PlanFrom(HostedModelOptions model, ModelSourceSet? sources, CancellationToken cancellationToken)
    {
        var (settings, factory) = Resolve(model);
        var footprint = factory.EstimateFootprint(new HostedModelLoadContext(settings, _options, _placement, _services) { Sources = sources }, cancellationToken);
        return PlanFit(footprint, Placement(settings));
    }

    private static FitPlacement Placement(HostedModelSettings settings)
        => new() { Device = settings.Device, CpuOffload = settings.CpuOffload, ExpertsOnDisk = settings.Experts.OnDisk };

    /// <inheritdoc/>
    public Task<ModelPrecompileResult> PrecompileAsync(HostedModelOptions model, ModelPrecompileOptions? options = null, CancellationToken cancellationToken = default)
    {
        var (settings, factory) = Resolve(model);
        var context = new HostedModelLoadContext(settings, _options, _placement, _services);
        var report = PlanFit(factory.EstimateFootprint(context, cancellationToken), Placement(settings));
        var targets = report.Devices.Select(fit => Devices.Devices.FirstOrDefault(device => device.Id == fit.Device.Id)
            ?? throw new NotSupportedException($"Model '{settings.Name}': device {fit.Device.Id} is no device of this machine and cannot be precompiled for here.")).ToList();
        if (settings.Workers.Count > 0)
        {
            throw new NotSupportedException($"Model '{settings.Name}' runs partly on remote workers; precompile it on each of them.");
        }

        var precompilation = new ModelPrecompilation(context, factory, Devices, options ?? new ModelPrecompileOptions());
        // Compiling blocks for seconds to minutes: a thread of its own, not one of the host's pool (#386).
        return Task.Factory.StartNew(() => precompilation.RunAsync(targets, cancellationToken), cancellationToken,
            TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default).Unwrap();
    }

    /// <summary>
    /// The memory entry of one part of a device specification: a pool id as listed, else the inventory device it names; <c>auto</c> is the
    /// GPU the default placement takes (<see cref="AutoPlacement"/>; else the CPU).
    /// </summary>
    private DeviceMemory? FindTarget(List<DeviceMemory> memory, string part, long bytes, bool offload)
    {
        if (memory.FirstOrDefault(entry => entry.Id.Equals(part, StringComparison.OrdinalIgnoreCase)) is { } listed)
        {
            return listed;
        }

        if (Devices.Resolve(part)[0] is { } named)
        {
            return memory.First(entry => entry.Id == named.Id);
        }

        return AutoPlacement.Choose(memory.Where(entry => entry.IsGpu && !IsAlias(entry)), Rank, entry => (entry.PlanningFreeBytes, entry.UsableBytes), bytes,
                entry => entry.ReserveBytes ?? _options.ReserveFor(null),
                offload && Devices.Cpu is not null)
            ?? (Devices.Cpu is { } cpu ? memory.FirstOrDefault(entry => entry.Id == cpu.Id) : null)
            ?? memory.FirstOrDefault(entry => !entry.IsGpu);
    }

    /// <summary>The physical device of a memory entry (<see cref="DeviceInfo.PhysicalId"/>; pools that are no inventory device: their id).</summary>
    private string PhysicalIdOf(DeviceMemory entry)
        => Devices.Devices.FirstOrDefault(device => device.Id == entry.Id)?.Info.PhysicalId ?? entry.Id;

    /// <summary>Whether a memory entry is another provider's view of a GPU an earlier inventory device lists (<see cref="DeviceInventory.IsAlias"/>).</summary>
    private bool IsAlias(DeviceMemory entry)
        => Devices.Devices.FirstOrDefault(device => device.Id == entry.Id) is { } device && Devices.IsAlias(device);

    // Pools that are no device of this machine (segment workers) come after every local GPU: the placement does not choose them.
    private int Rank(DeviceMemory entry)
        => DevicePreference.Rank(Devices.Devices.FirstOrDefault(device => device.Id == entry.Id)?.Info.Kind ?? DeviceKind.Other);

    /// <summary>Unloads every model.</summary>
    public void Dispose() => Host.Dispose();

    private (HostedModelSettings Settings, ModelRegistration Registration) CreateRegistration(HostedModelOptions model)
    {
        var (settings, factory) = Resolve(model);
        var loader = factory.CreateLoader(new HostedModelLoadContext(settings, _options, _placement, _services));
        var registration = new ModelRegistration
        {
            Name = settings.Name,
            Loader = loader,
            Lazy = settings.Lazy,
            Pinned = settings.Pinned,
            IdleTimeout = settings.IdleTimeout,
            Description = settings.Description,
        };
        return (settings, registration);
    }

    private (HostedModelSettings Settings, IHostedModelLoaderFactory Factory) Resolve(HostedModelOptions model)
    {
        var settings = HostedModelSettings.Resolve(model, _options.Defaults);
        var factory = _factories.FirstOrDefault(candidate => candidate.CanLoad(settings))
            ?? throw new ArgumentException($"No loader is registered for model '{settings.Name}' of kind {settings.Kind}.", nameof(model));
        return (settings, factory);
    }

    private ModelRegistration? ResolveOnDemand(string name)
    {
        try
        {
            if (_resolver!.Resolve(name) is not { } model)
            {
                return null;
            }

            // On-demand models always load on their first request.
            model.Lazy = true;
            var (settings, registration) = CreateRegistration(model);
            _settings[settings.Name] = settings;
            return registration;
        }
        catch (Exception error) when (error is ArgumentException or InvalidOperationException or IOException)
        {
            Host.Options.Log?.Invoke($"cannot resolve model '{name}': {error.Message}");
            return null;
        }
    }

    private HostedModelStatus ToStatus(ModelInfo model, LoadedModel? instance)
    {
        var metrics = (instance as IChatModel)?.Engine.GetMetrics();
        var disk = instance?.DiskExperts;
        return new HostedModelStatus
        {
            Name = model.Name,
            Kind = model.Kind,
            Task = _settings.TryGetValue(model.Name, out var settings) ? settings.Task : null,
            State = model.State,
            Pinned = model.Pinned,
            Devices = model.Devices ?? [],
            ResidentBytes = model.ResidentBytes,
            EstimatedBytes = model.EstimatedBytes,
            ActiveLeases = model.ActiveLeases,
            QueueDepth = metrics?.QueueDepth ?? 0,
            ActiveSequences = metrics?.ActiveSequences ?? 0,
            Slots = metrics?.SlotCount ?? 0,
            TokensPerSecond = metrics?.RecentTokensPerSecond ?? 0,
            RequestsSubmitted = metrics?.RequestsSubmitted ?? 0,
            RequestsRejected = metrics?.RequestsRejected ?? 0,
            PromptTokens = metrics?.PromptTokens ?? 0,
            CompletionTokens = metrics?.CompletionTokens ?? 0,
            LoadedAt = model.LoadedAt,
            LastUsed = model.LastUsed,
            Error = model.Error,
            ExpertsFromDisk = disk is not null,
            DiskExpertBytes = disk?.DiskBackedBytes ?? 0,
            ExpertCache = disk?.Statistics,
            ExpertReadBytesPerSecond = disk?.MeasuredReadBytesPerSecond,
            LoadStatistics = model.State == ModelState.Loaded ? instance?.LoadStatistics : null,
        };
    }

    /// <summary>Free and total memory of every device and model-host pool, as the fit planner sees it.</summary>
    private List<DeviceMemory> CurrentMemory()
    {
        var memory = new List<DeviceMemory>();
        foreach (var device in Devices.Devices)
        {
            if (Devices.FindOpened(device) is { } opened)
            {
                // Free: the reported figure (other processes' use off). Capacity: what placements can fill (AvailableMemory), which on
                // unified memory (Metal) leaves the host's free pages out, as the installed figure did before the device was opened (#801).
                var info = opened.GetMemoryInfo();
                long capacity = Math.Min(info.Total > 0 ? info.Total : long.MaxValue, info.UsedByUs + Math.Max(info.Available, opened.AvailableMemory));
                memory.Add(new DeviceMemory(device.Id, device.Name, device.IsGpu, info.Total, info.Available, info.IsExact, capacity)
                {
                    StableFreeBytes = info.StableAvailable,
                    ReserveBytes = _options.ReserveFor(opened.Info),
                });
                continue;
            }

            // Not opened yet: the provider's live figures where it can read them without opening the device (RAM's MemAvailable, the
            // GPU driver's free memory), else the installed memory. The capacity stays unknown (the installed memory in that mode).
            if (QueryMemory(device) is { } live)
            {
                long total = live.Total > 0 ? live.Total : device.TotalBytes;
                memory.Add(new DeviceMemory(device.Id, device.Name, device.IsGpu, total, Math.Min(total, live.Available), live.IsExact)
                {
                    StableFreeBytes = live.StableAvailable,
                    ReserveBytes = _options.ReserveFor(device.Info),
                });
                continue;
            }

            memory.Add(new DeviceMemory(device.Id, device.Name, device.IsGpu, device.TotalBytes, device.TotalBytes, false) { ReserveBytes = _options.ReserveFor(device.Info) });
        }

        foreach (var (domain, info) in Host.MemoryPools().Where(pool => memory.All(entry => entry.Id != pool.Domain.Id)))
        {
            memory.Add(new DeviceMemory(domain.Id, domain.Name, true, info.Total, info.Available, info.IsExact)
            {
                StableFreeBytes = info.StableAvailable,
                ReserveBytes = Host.Options.ReserveFor(domain),
            });
        }

        return memory;
    }

    /// <summary>Says once per device that <see cref="FitMemoryMode.Available"/> has no free memory figure and counts the installed memory.</summary>
    private void LogUnknownFreeMemory(IEnumerable<DeviceMemory> devices)
    {
        foreach (var device in devices.Where(device => device.IsFreeUnknown && _freeUnknownLogged.TryAdd(device.Id, true)))
        {
            _log?.Invoke($"The free memory of {device.Id} ({device.Name}) is unknown: fit planning counts its installed "
                + $"{device.TotalBytes >> 20} MiB although only available memory was asked for.");
        }
    }

    private static DeviceMemoryInfo? QueryMemory(HostDevice device)
    {
        try
        {
            return device.Provider.QueryMemory(device.Info);
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            // A provider that cannot read its figures leaves them unknown.
            return null;
        }
    }

    private List<DeviceStatus> DeviceStatuses(IReadOnlyList<HostedModelStatus> models, IReadOnlyList<DeviceLostException> restart)
    {
        var refused = restart.Select(ModelHost.RestartDeviceKey).ToHashSet(StringComparer.Ordinal);
        var loaded = models.Where(model => model.State == ModelState.Loaded && model.Devices.Count > 0).ToList();
        return [.. CurrentMemory().Select(device =>
        {
            var onDevice = loaded.Where(model => model.Devices.Contains(device.Id)).ToList();
            long modelBytes = onDevice.Sum(model => Math.Max(model.ResidentBytes, model.EstimatedBytes) / model.Devices.Count);
            long reserve = device.ReserveBytes ?? _options.ReserveFor(null);
            return new DeviceStatus
            {
                Id = device.Id,
                Name = device.Name,
                IsGpu = device.IsGpu,
                // Pools that are no inventory device (segment workers) are open; probed figures of unopened devices are exact too.
                IsOpen = Devices.OpenedDevices.Any(opened => $"{opened.Info.Provider}:{opened.Info.Index}" == device.Id)
                    || Devices.Devices.All(known => known.Id != device.Id),
                TotalBytes = device.TotalBytes,
                UsedBytes = Math.Max(0, device.TotalBytes - device.FreeBytes),
                FreeBytes = device.FreeBytes,
                AvailableBytes = Math.Max(0, device.FreeBytes - reserve),
                ReserveBytes = reserve,
                ModelBytes = modelBytes,
                IsExact = device.IsExact,
                Models = [.. onDevice.Select(model => model.Name)],
                RestartRequired = refused.Contains(device.Id),
            };
        })];
    }
}
