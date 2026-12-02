namespace Sharplight.Runtime;

/// <summary>
/// Opens each physical device once and hands the same <see cref="IComputeDevice"/> to every model that asks for it, so
/// several models share one logical device (one VkDevice, queue, pipeline cache and memory allocator per GPU) and
/// their memory is accounted for in one place. Devices are owned by the pool: dispose the pool, not the devices.
/// Opened devices are safe to use from several threads (each model runs its own scheduler thread).
/// </summary>
public sealed class DevicePool : IDisposable
{
    private readonly Dictionary<string, IComputeDevice> _devices = [];
    /// <summary>Devices taken out of the pool by <see cref="Retire"/>: models may still hold them, so they are disposed with the pool.</summary>
    private readonly List<IComputeDevice> _retired = [];
    private readonly Lock _lock = new();
    private bool _disposed;

    /// <summary>
    /// Opens <paramref name="device"/> on <paramref name="provider"/>, or returns the device already opened for it.
    /// <paramref name="options"/> only apply to the first open; per-model tweaks belong in compile options
    /// (<see cref="CompileOptions.DisabledFeatures"/>).
    /// </summary>
    public IComputeDevice Open(IExecutionProvider provider, DeviceInfo device, DeviceOptions? options = null)
    {
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var key = $"{device.Provider}:{device.Index}";
            if (!_devices.TryGetValue(key, out var d))
            {
                _devices[key] = d = provider.OpenDevice(device, options);
            }

            return d;
        }
    }

    /// <summary>
    /// Takes <paramref name="device"/> out of the pool after it was lost (<see cref="DeviceLostException.ComputeDevice"/>), so that the next
    /// <see cref="Open(IExecutionProvider, DeviceInfo, DeviceOptions?)"/> of its physical device opens a new one. Only that instance is retired:
    /// a device opened again since stays. The old device stays alive until the pool is disposed, since models that were loaded on it may still
    /// release their resources through it; unload them before loading again.
    /// </summary>
    /// <param name="device">The lost device.</param>
    /// <returns>True when the pool held the device and retired it; false when it was retired already or not opened through this pool.</returns>
    public bool Retire(IComputeDevice device)
    {
        ArgumentNullException.ThrowIfNull(device);
        lock (_lock)
        {
            var key = $"{device.Info.Provider}:{device.Info.Index}";
            if (_disposed || !_devices.TryGetValue(key, out var opened) || !ReferenceEquals(opened, device))
            {
                return false;
            }

            _devices.Remove(key);
            _retired.Add(opened);
            return true;
        }
    }

    /// <summary>
    /// The <paramref name="index"/>-th device of the first available provider named <paramref name="providerName"/>, or the provider's
    /// preferred device (discrete GPUs first, <see cref="DevicePreference"/>) without an index.
    /// </summary>
    /// <param name="providers">The providers to choose from.</param>
    /// <param name="providerName">The provider name, e.g. <c>vulkan</c>.</param>
    /// <param name="index">The position in the provider's device list, or <see langword="null"/> for the preferred device.</param>
    /// <param name="options">Device options for the first open, or <see langword="null"/>.</param>
    /// <exception cref="InvalidOperationException">No available provider has this name.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The provider has no device with this index.</exception>
    public IComputeDevice Open(ExecutionProviderCatalog providers, string providerName, int? index = null, DeviceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(providers);
        if (!providers.TryFind(providerName, out var provider))
        {
            throw new InvalidOperationException($"No available execution provider named '{providerName}'.");
        }

        var devices = provider.GetDevices();
        int position = index ?? 0;
        if (position < 0 || position >= devices.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(index), $"Provider '{providerName}' has {devices.Count} device(s).");
        }

        return Open(provider, index is null ? DevicePreference.Order(devices)[0] : devices[position], options);
    }

    /// <summary>Snapshot of the devices opened so far.</summary>
    public IReadOnlyList<IComputeDevice> Devices
    {
        get
        {
            lock (_lock)
            {
                return [.. _devices.Values];
            }
        }
    }

    /// <summary>
    /// Disposes every device opened so far; later <see cref="Open(IExecutionProvider, DeviceInfo, DeviceOptions?)"/> calls open them anew.
    /// Only when nothing uses them any more (no model, no compiled segment).
    /// </summary>
    public void CloseAll()
    {
        List<IComputeDevice> all;
        lock (_lock)
        {
            all = [.. _devices.Values];
            _devices.Clear();
        }

        foreach (var d in all)
        {
            d.Dispose();
        }
    }

    /// <summary>Disposes every device that was opened through the pool.</summary>
    public void Dispose()
    {
        List<IComputeDevice> all;
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            all = [.. _devices.Values, .. _retired];
            _devices.Clear();
            _retired.Clear();
        }

        foreach (var d in all)
        {
            d.Dispose();
        }
    }
}
