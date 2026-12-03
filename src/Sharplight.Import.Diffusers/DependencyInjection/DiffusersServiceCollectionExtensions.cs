using Microsoft.Extensions.Options;
using Sharplight.Import.Diffusers;
using Sharplight.Import.PyTorch;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the diffusion checkpoint formats (diffusers folders and single-file Stable Diffusion checkpoints).</summary>
public static class DiffusersServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the diffusers importer (<see cref="DiffusersImporter"/>), so the model loader opens diffusers folders and single-file
        /// Stable Diffusion checkpoints; it ranks above the generic safetensors and GGUF importers for the files it claims. Idempotent.
        /// Reads pickle checkpoints (<c>.ckpt</c> / <c>.pt</c> / <c>.pth</c>, <c>pytorch_model*.bin</c> components) with the
        /// <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options (<c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>).
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddDiffusersImporter()
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddOptions<TorchCheckpointOptions>();
            return services.AddModelImporter(provider => new DiffusersImporter(provider.GetRequiredService<IOptions<TorchCheckpointOptions>>().Value));
        }
    }
}
