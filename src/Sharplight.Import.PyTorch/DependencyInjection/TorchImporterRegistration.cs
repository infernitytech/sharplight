using Microsoft.Extensions.Options;
using Sharplight.Import.PyTorch;
using Sharplight.Models;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>The one registration path of importers that read pickle checkpoints with the configured <see cref="TorchCheckpointOptions"/> (#1533).</summary>
internal static class TorchImporterRegistration
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds an importer created from the <see cref="TorchCheckpointOptions"/> of Microsoft.Extensions.Options
        /// (<c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>); a second registration of the same type is ignored.
        /// </summary>
        /// <typeparam name="TImporter">The importer type.</typeparam>
        /// <param name="create">Creates the importer from the configured options.</param>
        /// <returns>The service collection.</returns>
        internal IServiceCollection AddTorchModelImporter<TImporter>(Func<TorchCheckpointOptions, TImporter> create)
            where TImporter : class, IModelImporter
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(create);
            services.AddOptions<TorchCheckpointOptions>();
            return services.AddModelImporter(provider => create(provider.GetRequiredService<IOptions<TorchCheckpointOptions>>().Value));
        }
    }
}
