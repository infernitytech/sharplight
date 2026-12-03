using Microsoft.Extensions.Options;
using Sharplight.Import.PyTorch;
using Sharplight.Import.Xtts;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the XTTS v2 checkpoint format.</summary>
public static class XttsServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the XTTS importer (<see cref="XttsImporter"/>), so the model loader opens XTTS v2 checkpoint folders (<c>config.json</c>, <c>model.pth</c>,
        /// <c>vocab.json</c>, optionally <c>speakers_xtts.pth</c>). Idempotent. Reads pickle checkpoints with the <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options (<c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>).
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddXttsImporter()
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddOptions<TorchCheckpointOptions>();
            return services.AddModelImporter(provider => new XttsImporter(provider.GetRequiredService<IOptions<TorchCheckpointOptions>>().Value));
        }
    }
}
