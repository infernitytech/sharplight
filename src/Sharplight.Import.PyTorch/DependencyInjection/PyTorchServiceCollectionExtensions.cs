using Microsoft.Extensions.Options;
using Sharplight.Import.PyTorch;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the PyTorch checkpoint importers (super-resolution <c>.pth</c> files and TripoSR).</summary>
public static class PyTorchServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the super-resolution importer (<see cref="SuperResolutionImporter"/>: RRDBNet <c>.pth</c> files). Idempotent. The pickle
        /// limits are the <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options; configure them with
        /// <c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSuperResolutionImporter()
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddOptions<TorchCheckpointOptions>();
            return services.AddModelImporter(provider => new SuperResolutionImporter(provider.GetRequiredService<IOptions<TorchCheckpointOptions>>().Value));
        }

        /// <summary>
        /// Adds the TripoSR importer (<see cref="TripoSrImporter"/>). Idempotent. The pickle limits are the
        /// <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options; configure them with
        /// <c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTripoSrImporter()
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddOptions<TorchCheckpointOptions>();
            return services.AddModelImporter(provider => new TripoSrImporter(provider.GetRequiredService<IOptions<TorchCheckpointOptions>>().Value));
        }
    }
}
