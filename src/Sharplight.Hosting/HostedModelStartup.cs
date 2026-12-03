using Microsoft.Extensions.Hosting;

namespace Sharplight.Hosting;

/// <summary>Loads the models that are not lazy (<see cref="HostedModelTuning.Lazy"/>) when the application starts.</summary>
internal sealed class HostedModelStartup(IModelHostManager manager) : IHostedService
{
    public Task StartAsync(CancellationToken cancellationToken) => manager.Host.LoadStartupModelsAsync(cancellationToken);

    public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;
}
