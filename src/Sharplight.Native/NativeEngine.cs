using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.Hosting;
using Sharplight.Runtime;
using Sharplight.Storage;

namespace Sharplight.Native;

/// <summary>What an engine handle stands for: the service container with the registered providers and the model host.</summary>
internal sealed class NativeEngine : IDisposable
{
    private const string Category = "sharplight";

    private static readonly Dictionary<string, Action<IServiceCollection>> s_providers = new(StringComparer.Ordinal)
    {
        ["metal"] = services => services.AddMetalProvider(),
        ["vulkan"] = services => services.AddVulkanProvider(),
        ["cpu"] = services => services.AddCpuProvider(),
    };

    private readonly ServiceProvider _services;
    private readonly LogSink _log;
    private int _providersLogged;

    /// <summary>Creates the engine.</summary>
    /// <param name="storageRoot">The folder of everything the engine writes.</param>
    /// <param name="providers">The providers to register; empty = all.</param>
    /// <param name="log">The log; owned by the engine.</param>
    public NativeEngine(string storageRoot, IReadOnlyList<string> providers, LogSink log)
    {
        if (!Path.IsPathFullyQualified(storageRoot))
        {
            throw NativeApiException.InvalidArgument($"storage_root '{storageRoot}' is not an absolute path.");
        }

        if (providers.FirstOrDefault(name => !s_providers.ContainsKey(name)) is { } unknown)
        {
            throw NativeApiException.InvalidArgument($"There is no provider '{unknown}' (known: {string.Join(", ", s_providers.Keys)}).");
        }

        if (!StorageWriteProbe.CanWrite(storageRoot))
        {
            throw new NativeApiException(NativeStatus.File, $"The storage folder '{storageRoot}' cannot be created or written.");
        }

        NativeLibraries.Register();
        _log = log;
        var services = new ServiceCollection();
        services.AddSharplightStorage(StorageLayout.Create(StorageMode.Custom, storageRoot, StorageEnvironment.Process));
        services.AddSingleton<ILoggerFactory>(new CallbackLoggerFactory(log));
        services.AddBuiltinArchitectures().AddGgufImporter().AddPackageImporter().AddSharplightTasks().AddSharplightHosting();

        // In the table's order, which is the order of preference.
        foreach (var (name, register) in s_providers)
        {
            if (providers.Count == 0 || providers.Contains(name))
            {
                register(services);
            }
        }

        _services = services.BuildServiceProvider();
        if (log.HasCallback)
        {
            DiagnosticOutput.Attach(log);
        }

        log.Write(LogLevel.Debug, Category, $"Sharplight {NativeVersion.Text}, storage in {storageRoot}");
    }

    private void LogUnavailableProviders()
    {
        if (Interlocked.Exchange(ref _providersLogged, 1) != 0)
        {
            return;
        }

        foreach (var (provider, availability) in _services.GetRequiredService<ExecutionProviderCatalog>().Discover().Where(entry => !entry.Availability.IsAvailable))
        {
            _log.Write(LogLevel.Information, Category, $"Provider {provider.Name} is not available: {availability.Reason}");
        }
    }

    private IModelHostManager Manager => _services.GetRequiredService<IModelHostManager>();

    /// <summary>The devices with their memory, GPUs first.</summary>
    public IReadOnlyList<(HostDevice Device, DeviceStatus? Status)> Devices()
    {
        LogUnavailableProviders();
        var status = Manager.GetStatus().Devices.ToDictionary(device => device.Id, StringComparer.Ordinal);
        return [.. Manager.Devices.Devices.Select(device => (device, status.GetValueOrDefault(device.Id)))];
    }

    /// <summary>The device a selection names.</summary>
    /// <param name="selection">One device specification (<see cref="DeviceSpecifications"/>).</param>
    public (HostDevice Device, DeviceStatus? Status) Select(string selection)
    {
        IReadOnlyList<HostDevice?> resolved;
        try
        {
            resolved = Manager.Devices.Resolve(selection);
        }
        catch (InvalidOperationException error)
        {
            throw NativeApiException.InvalidArgument(error.Message);
        }

        if (resolved.Count != 1)
        {
            throw NativeApiException.InvalidArgument($"The selection '{selection}' names {resolved.Count} devices, not one.");
        }

        var device = resolved[0] ?? Manager.Devices.ChooseAuto();
        _log.Write(LogLevel.Information, Category, $"Selected device {device.Id} ({device.Name}) for '{selection}'");
        return (device, Manager.GetStatus().Devices.FirstOrDefault(status => status.Id == device.Id));
    }

    /// <summary>Unloads everything, closes the devices and ends the callbacks.</summary>
    public void Dispose()
    {
        try
        {
            _services.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
        finally
        {
            DiagnosticOutput.Detach(_log);
            _log.Close();
        }
    }
}
