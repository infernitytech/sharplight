using Microsoft.Extensions.Options;
using Sharplight.Runtime;
using Sharplight.Storage;

namespace Sharplight.Hosting;

/// <summary>
/// The devices of the available execution providers (GPUs first) and the pool they are opened from: each physical device is opened
/// once (with the host's budget and disabled features) and shared by every model on it. Thread-safe; dispose to close the devices
/// (after the model host that uses them).
/// </summary>
public sealed class DeviceInventory : IDisposable
{
    private readonly ExecutionProviderCatalog _providers;
    private readonly SharplightHostingOptions _options;
    private readonly StorageLayout? _storage;
    private readonly DevicePool _pool = new();
    private readonly Lazy<IReadOnlyList<HostDevice>> _devices;
    private readonly Lazy<IReadOnlyList<HostDevice>> _physical;

    /// <summary>Creates the inventory.</summary>
    /// <param name="providers">The execution providers (<c>services.AddSharplight()</c>).</param>
    /// <param name="options">The hosting options (budget and disabled features of opened GPUs).</param>
    /// <param name="storage">Where opened devices keep their caches (<c>services.AddSharplightStorage(...)</c>), or null for the layout of this process.</param>
    public DeviceInventory(ExecutionProviderCatalog providers, IOptions<SharplightHostingOptions> options, StorageLayout? storage = null)
    {
        ArgumentNullException.ThrowIfNull(providers);
        ArgumentNullException.ThrowIfNull(options);
        _providers = providers;
        _options = options.Value;
        _storage = storage;
        _devices = new(Discover);
        _physical = new(() => [.. Devices.DistinctBy(device => device.Info.PhysicalId, StringComparer.Ordinal)]);
    }

    /// <summary>
    /// Every device of every available provider, GPUs first and otherwise in the providers' order (which indices refer to, so an integrated
    /// GPU may come before a discrete one); providers that fail to enumerate are skipped.
    /// </summary>
    public IReadOnlyList<HostDevice> Devices => _devices.Value;

    /// <summary>
    /// <see cref="Devices"/> with each physical device once (#1754): a GPU that several providers list (the same <see cref="DeviceInfo.PhysicalId"/>,
    /// e.g. <c>cuda:0</c> and <c>vulkan:0</c> on one NVIDIA card) is kept under the first of them in <see cref="Devices"/>' order, i.e. the provider
    /// registered first. Automatic placement chooses among these; the other entries stay addressable by id.
    /// </summary>
    public IReadOnlyList<HostDevice> PhysicalDevices => _physical.Value;

    /// <summary>
    /// Whether <paramref name="device"/> is another provider's view of a physical device that <see cref="PhysicalDevices"/> lists under an
    /// earlier entry (the same <see cref="DeviceInfo.PhysicalId"/>).
    /// </summary>
    /// <param name="device">The device.</param>
    public bool IsAlias(HostDevice device)
    {
        ArgumentNullException.ThrowIfNull(device);
        return !PhysicalDevices.Contains(device) && Devices.Contains(device);
    }

    /// <summary>The devices opened so far.</summary>
    public IReadOnlyList<IComputeDevice> OpenedDevices => _pool.Devices;

    /// <summary>
    /// The CPU device: the device of the <c>cpu</c> provider (<c>CpuProvider.ProviderName</c>), else the first non-GPU device;
    /// null when there is none. Software Vulkan devices (Mesa's llvmpipe) report <see cref="DeviceKind.Cpu"/> and are listed before
    /// the CPU provider, so the first non-GPU device alone would pick them over the much faster native CPU path.
    /// </summary>
    public HostDevice? Cpu => Devices.FirstOrDefault(device => device.Provider.Name == CpuProviderName)
        ?? Devices.FirstOrDefault(device => !device.IsGpu);

    /// <summary>The name of the native CPU provider (<c>CpuProvider.ProviderName</c>; Hosting does not reference it).</summary>
    internal const string CpuProviderName = "cpu";

    /// <summary>Opens <paramref name="device"/> (once; later calls return the same instance).</summary>
    /// <param name="device">The device.</param>
    /// <returns>The opened device, owned by the inventory.</returns>
    public IComputeDevice Open(HostDevice device)
    {
        ArgumentNullException.ThrowIfNull(device);
        return _pool.Open(device.Provider, device.Info, OptionsFor(device));
    }

    /// <summary>
    /// The options devices of <paramref name="device"/> are opened with (budget, threads, disabled features, toggles, storage), e.g. for a
    /// device of one's own or a compile-only device of its profile that must use the same artifact store.
    /// </summary>
    /// <param name="device">The device.</param>
    /// <returns>New options.</returns>
    public DeviceOptions OptionsFor(HostDevice device)
    {
        ArgumentNullException.ThrowIfNull(device);
        var options = new DeviceOptions { MemoryBudget = device.IsGpu ? _options.BudgetBytes : null, Threads = device.IsGpu ? null : _options.CpuThreads, Storage = _storage };
        foreach (var feature in _options.DisabledFeatures)
        {
            options.DisabledFeatures.Add(feature);
        }

        FeatureToggles.Apply(_options.FeatureToggles);
        return options;
    }

    /// <summary>
    /// Takes a lost device out of the inventory (<see cref="DevicePool.Retire"/>): the next <see cref="Open"/> of its physical device opens a new
    /// one. A device opened again since is not affected. The model host calls it after unloading a model whose device was lost.
    /// </summary>
    /// <param name="device">The lost device (<see cref="DeviceLostException.ComputeDevice"/>).</param>
    /// <returns>True when the device was retired now.</returns>
    public bool Retire(IComputeDevice device) => _pool.Retire(device);

    /// <summary>The opened device of <paramref name="device"/>, or null when it was not opened yet.</summary>
    /// <param name="device">The device.</param>
    public IComputeDevice? FindOpened(HostDevice device)
    {
        ArgumentNullException.ThrowIfNull(device);
        return _pool.Devices.FirstOrDefault(opened => opened.Info.Provider == device.Info.Provider && opened.Info.Index == device.Info.Index);
    }

    /// <summary>
    /// The devices a specification names (<see cref="DeviceSpecifications"/>), in order; <see cref="DeviceSpecifications.Auto"/> entries
    /// are kept as null (the placement policy chooses them).
    /// </summary>
    /// <param name="specification">The specification.</param>
    /// <returns>One entry per part; null for <c>auto</c>.</returns>
    /// <exception cref="InvalidOperationException">A part names no available device.</exception>
    public IReadOnlyList<HostDevice?> Resolve(string? specification)
    {
        return [.. DeviceSpecifications.Split(specification).Select(ResolveOne)];
    }

    /// <summary>
    /// The device <see cref="DeviceSpecifications.Auto"/> places a model of <paramref name="requiredBytes"/> on: the GPU of the best class
    /// (<see cref="DevicePreference"/>) with the most free memory beyond the reserve, one where the model fits first, and the CPU when
    /// there is no GPU. Each physical GPU is compared once (<see cref="PhysicalDevices"/>). Opens the GPUs it compares.
    /// </summary>
    /// <param name="requiredBytes">The estimated footprint, or 0 when no model is known yet.</param>
    /// <param name="cpuOffload">What does not fit runs on the CPU, so the best class takes every model.</param>
    /// <returns>The device.</returns>
    /// <exception cref="InvalidOperationException">No device is available.</exception>
    public HostDevice ChooseAuto(long requiredBytes = 0, bool cpuOffload = false)
        => AutoPlacement.Choose(PhysicalDevices.Where(device => device.IsGpu), device => DevicePreference.Rank(device.Info.Kind), FreeMemory, requiredBytes,
            device => _options.ReserveFor(device.Info), cpuOffload)
            ?? Cpu ?? throw new InvalidOperationException("No device is available.");

    private (long Available, long Capacity) FreeMemory(HostDevice device)
    {
        var info = Open(device).GetMemoryInfo();
        return (info.Available, info.Capacity);
    }

    private HostDevice? ResolveOne(string part)
    {
        if (part.Equals(DeviceSpecifications.Auto, StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        if (part.Equals(DeviceSpecifications.Cpu, StringComparison.OrdinalIgnoreCase))
        {
            return Cpu ?? throw new InvalidOperationException("The CPU provider is not available.");
        }

        if (part.Equals(DeviceSpecifications.Gpu, StringComparison.OrdinalIgnoreCase))
        {
            var first = Devices.FirstOrDefault(device => device.IsGpu) ?? throw new InvalidOperationException($"Device '{part}': no GPU is available (use 'cpu').");
            return Preferred(first.Provider.Name);
        }

        if (int.TryParse(part, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int index))
        {
            var gpus = Devices.Where(device => device.IsGpu).ToList();
            var provider = gpus.FirstOrDefault()?.Provider.Name;
            var ofProvider = gpus.Where(device => device.Provider.Name == provider).ToList();
            return index < ofProvider.Count
                ? ofProvider[index]
                : throw new InvalidOperationException(gpus.Count == 0
                    ? $"Device '{part}': no GPU is available (use 'cpu')."
                    : $"Device '{part}': provider '{provider}' has {ofProvider.Count} device(s).");
        }

        return Devices.FirstOrDefault(device => device.Id.Equals(part, StringComparison.OrdinalIgnoreCase))
            ?? Preferred(part)
            ?? throw new InvalidOperationException($"Device '{part}' is neither 'auto', 'gpu', 'cpu', a GPU index, an available provider nor an available device id ({string.Join(", ", Devices.Select(device => device.Id))}).");
    }

    private HostDevice? Preferred(string provider)
        => Devices.Where(device => device.Provider.Name.Equals(provider, StringComparison.OrdinalIgnoreCase)).MinBy(device => DevicePreference.Rank(device.Info.Kind));

    /// <summary>
    /// Closes every opened device, which the next <see cref="Open"/> opens anew: an idle host then holds no driver context, pipeline or memory
    /// pool. Only when no model is loaded or loading and no call uses a device (the caller ensures that, e.g. after unloading and removing
    /// every model of the host).
    /// </summary>
    public void CloseDevices() => _pool.CloseAll();

    /// <summary>Closes every opened device.</summary>
    public void Dispose() => _pool.Dispose();

    private List<HostDevice> Discover()
    {
        var found = new List<HostDevice>();
        foreach (var (provider, availability) in _providers.Discover())
        {
            if (!availability.IsAvailable)
            {
                continue;
            }

            IReadOnlyList<DeviceInfo> devices;
            try
            {
                devices = provider.GetDevices();
            }
            catch (Exception)
            {
                continue;
            }

            found.AddRange(devices.Select(info => new HostDevice($"{info.Provider}:{info.Index}", info.Name, provider, info)));
        }

        return [.. found.OrderBy(device => device.IsGpu ? 0 : 1)];
    }
}
