using Microsoft.Extensions.DependencyInjection;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Samples;

/// <summary>
/// The Sharplight services a sample uses: a container with <c>services.AddSharplight()</c> (the GGUF, Hugging Face, ONNX and package
/// formats, the built-in architectures, the Vulkan and CPU providers and the task layer). Create one in <c>Program.cs</c> and pass it
/// to the steps that load or convert models; dispose it at exit.
/// </summary>
public sealed class SampleRuntime : IDisposable
{
    private const string CpuProviderName = "cpu";
    private readonly ServiceProvider _services;

    /// <summary>Builds the container.</summary>
    /// <param name="configure">Adds further services, or <see langword="null"/>.</param>
    public SampleRuntime(Action<IServiceCollection>? configure = null)
    {
        _services = SharplightDefaults.CreateServiceProvider(services =>
        {
            // The built-in WAV IAudioFileDecoder / IAudioFileEncoder the speech samples read and write their files with.
            services.AddWavAudioCodecs();
            configure?.Invoke(services);
        });
    }

    /// <summary>The container.</summary>
    public IServiceProvider Services => _services;

    /// <summary>Opens and builds models.</summary>
    public ModelLoader Loader => _services.GetRequiredService<ModelLoader>();

    /// <summary>The execution providers (Vulkan, then CPU).</summary>
    public ExecutionProviderCatalog Providers => _services.GetRequiredService<ExecutionProviderCatalog>();

    /// <summary>Converts models to <c>.slm</c> packages.</summary>
    public PackageTools Packages => _services.GetRequiredService<PackageTools>();

    /// <summary>
    /// Registers this runtime's model loader, execution providers and task client provider in another container (e.g. a web
    /// application's), so both use the same opened providers. The runtime keeps ownership.
    /// </summary>
    /// <param name="services">The other container's services.</param>
    public void AddSharedServices(IServiceCollection services)
    {
        ArgumentNullException.ThrowIfNull(services);
        services.AddSingleton(Loader);
        services.AddSingleton(Providers);
        services.AddSingleton(_services.GetRequiredService<TaskClientProvider>());
        // Image inputs of served requests (chat image parts, visual document embeddings) decode through it (#1055).
        services.AddSingleton(_services.GetRequiredService<IImageDecoder>());
    }

    /// <summary>Returns the first available provider: the CPU provider when <paramref name="cpu"/> is set, otherwise a GPU provider.</summary>
    /// <param name="cpu">Select the CPU provider.</param>
    /// <returns>The provider; owned by the runtime.</returns>
    /// <exception cref="SampleException">No matching provider is available on this machine.</exception>
    public IExecutionProvider SelectProvider(bool cpu) => SelectProvider(Providers, cpu);

    /// <summary>
    /// Returns the provider for <paramref name="settings"/>: the CPU provider with <see cref="RuntimeSettings.UseCpu"/>, the named provider
    /// with <see cref="RuntimeSettings.ProviderName"/>, otherwise the first available GPU provider.
    /// </summary>
    /// <param name="settings">The runtime settings.</param>
    /// <returns>The provider; owned by the runtime.</returns>
    /// <exception cref="SampleException">No matching provider is available on this machine.</exception>
    public IExecutionProvider SelectProvider(RuntimeSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        if (settings.UseCpu || settings.ProviderName is null)
        {
            return SelectProvider(Providers, settings.UseCpu);
        }

        return Providers.TryFind(settings.ProviderName, out var provider)
            ? provider
            : throw new SampleException($"The provider '{settings.ProviderName}' is not available: " + string.Join("; ", Providers.Discover().Select(d => $"{d.Provider.Name}: {d.Availability.Reason}")));
    }

    /// <summary>Returns the first available provider of <paramref name="providers"/>: the CPU provider when <paramref name="cpu"/> is set, otherwise a GPU provider.</summary>
    /// <param name="providers">The providers of a container.</param>
    /// <param name="cpu">Select the CPU provider.</param>
    /// <returns>The provider; owned by the container.</returns>
    /// <exception cref="SampleException">No matching provider is available on this machine.</exception>
    public static IExecutionProvider SelectProvider(ExecutionProviderCatalog providers, bool cpu)
    {
        ArgumentNullException.ThrowIfNull(providers);
        foreach (var (provider, availability) in providers.Discover())
        {
            bool isCpu = provider.Name == CpuProviderName;
            if (availability.IsAvailable && isCpu == cpu)
            {
                return provider;
            }
        }

        throw new SampleException(cpu ? "The CPU provider is not available." : "No GPU provider is available; use --cpu to run on the CPU.");
    }

    /// <summary>
    /// Returns the device at <paramref name="index"/> of <paramref name="provider"/>'s list, or its preferred device (discrete GPUs first,
    /// <see cref="DevicePreference"/>) without an index.
    /// </summary>
    /// <param name="provider">The provider.</param>
    /// <param name="index">The position in the provider's list, or <see langword="null"/> for the preferred device.</param>
    /// <returns>The device description.</returns>
    /// <exception cref="SampleException">The index is out of range.</exception>
    public static DeviceInfo GetDevice(IExecutionProvider provider, int? index) => GetDevices(provider, index, 1)[0];

    /// <summary>
    /// Returns <paramref name="count"/> devices of <paramref name="provider"/>: consecutive ones of its list from <paramref name="first"/>
    /// on, or its most preferred ones without it.
    /// </summary>
    /// <param name="provider">The provider.</param>
    /// <param name="first">The position of the first device in the provider's list, or <see langword="null"/> for the preferred devices.</param>
    /// <param name="count">The number of devices.</param>
    /// <returns>The device descriptions.</returns>
    /// <exception cref="SampleException">The provider does not have these devices.</exception>
    public static IReadOnlyList<DeviceInfo> GetDevices(IExecutionProvider provider, int? first, int count)
    {
        ArgumentNullException.ThrowIfNull(provider);
        var devices = provider.GetDevices();
        int start = first ?? 0;
        if (start < 0 || start + count > devices.Count)
        {
            throw new SampleException(first is null
                ? $"{count} device(s) requested, but provider '{provider.Name}' has {devices.Count} device(s)."
                : $"Device index {Math.Max(start, start + count - 1)} is out of range: provider '{provider.Name}' has {devices.Count} device(s).");
        }

        return [.. (first is null ? DevicePreference.Order(devices) : devices).Skip(start).Take(count)];
    }

    /// <summary>Disposes the container (and the providers it created).</summary>
    public void Dispose() => _services.Dispose();
}
