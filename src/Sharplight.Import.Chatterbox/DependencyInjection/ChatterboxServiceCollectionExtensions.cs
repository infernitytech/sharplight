using Microsoft.Extensions.Options;
using Sharplight.Import.PyTorch;
using Sharplight.Import.Chatterbox;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the Chatterbox checkpoint format.</summary>
public static class ChatterboxServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the Chatterbox importer (<see cref="ChatterboxImporter"/>), so the model loader opens Chatterbox checkpoint directories
        /// (<c>t3_cfg.safetensors</c>, <c>s3gen.safetensors</c>, <c>tokenizer.json</c>, optionally <c>ve.safetensors</c> and <c>conds.pt</c>). Idempotent. Reads pickle checkpoints with the <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options (<c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>).
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddChatterboxImporter()
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddOptions<TorchCheckpointOptions>();
            return services.AddModelImporter(provider => new ChatterboxImporter(provider.GetRequiredService<IOptions<TorchCheckpointOptions>>().Value));
        }
    }
}
