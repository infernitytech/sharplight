using Microsoft.Extensions.Options;
using Sharplight.Import.PyTorch;
using Sharplight.Import.SeedVr;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the SeedVR2 checkpoint format.</summary>
public static class SeedVrServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the SeedVR2 importer (<see cref="SeedVrImporter"/>), so the model loader opens SeedVR2 model folders (the DiT checkpoint,
        /// <c>ema_vae.pth</c> and <c>pos_emb.pt</c>). The architecture comes from <c>services.AddVideoEnhancementArchitectures()</c>. Idempotent. Reads pickle checkpoints with the <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options (<c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>).
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSeedVrImporter()
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddOptions<TorchCheckpointOptions>();
            return services.AddModelImporter(provider => new SeedVrImporter(provider.GetRequiredService<IOptions<TorchCheckpointOptions>>().Value));
        }
    }
}
