using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hub;

namespace Sharplight.Samples.Hub;

/// <summary>The Hub client, downloader, model store and puller one command uses, on one HTTP client (token from <c>HF_TOKEN</c>).</summary>
public sealed class HubContext : IDisposable
{
    private readonly ServiceProvider _services;

    /// <summary>Creates the clients (<c>services.AddSharplightHub()</c>); pulled models are converted with the runtime's converter.</summary>
    /// <param name="runtime">The Sharplight services.</param>
    /// <param name="storeRoot">The model store directory.</param>
    public HubContext(SampleRuntime runtime, string storeRoot)
    {
        var services = new ServiceCollection();
        services.AddSingleton(runtime.Converter);
        services.AddSingleton(new ModelStore(storeRoot));
        services.AddSharplightHub();
        _services = services.BuildServiceProvider();
        Hub = _services.GetRequiredService<HubClient>();
        Store = _services.GetRequiredService<ModelStore>();
        Puller = _services.GetRequiredService<ModelPuller>();
    }

    public HubClient Hub { get; }

    public ModelStore Store { get; }

    public ModelPuller Puller { get; }

    public void Dispose() => _services.Dispose();
}
