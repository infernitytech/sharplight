using Microsoft.Extensions.Options;
using Sharplight.Import.PyTorch;
using Sharplight.Import.VoxCpm;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the VoxCPM checkpoint format.</summary>
public static class VoxCpmServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the VoxCPM importer (<see cref="VoxCpmImporter"/>), so the model loader opens VoxCPM2 checkpoint directories (<c>config.json</c> with
        /// <c>"architecture": "voxcpm2"</c>, <c>model.safetensors</c>, <c>audiovae.pth</c> or <c>audiovae.safetensors</c>, <c>tokenizer.json</c>). Idempotent. Reads pickle checkpoints with the <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options (<c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>).
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddVoxCpmImporter()
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddOptions<TorchCheckpointOptions>();
            return services.AddModelImporter(provider => new VoxCpmImporter(provider.GetRequiredService<IOptions<TorchCheckpointOptions>>().Value));
        }
    }
}
