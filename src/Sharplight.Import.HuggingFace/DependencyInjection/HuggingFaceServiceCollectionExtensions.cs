using Microsoft.Extensions.Options;
using Sharplight.Import.HuggingFace;
using Sharplight.Import.PyTorch;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the Hugging Face checkpoint format (safetensors directories).</summary>
public static class HuggingFaceServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the Hugging Face importer (<see cref="HuggingFaceImporter"/>), so the model loader opens checkpoint directories (safetensors or PyTorch <c>pytorch_model*.bin</c> shards, read with the <see cref="TorchCheckpointOptions"/> of <c>services.AddPyTorchImporter()</c>), with
        /// <see cref="HuggingFaceImportOptions"/> from Microsoft.Extensions.Options, the Hunyuan3D importer (<see cref="Hunyuan3DImporter"/>) the Pocket TTS importer (<see cref="PocketTtsImporter"/>), the Moshi importer (<see cref="MoshiImporter"/>), the GLiNER importer (<see cref="GlinerImporter"/>) the Demucs importer (<see cref="DemucsImporter"/>: the demucs package's Hub layout) and the Qwen2.5-Omni token2wav importer (<see cref="Qwen25OmniToken2WavImporter"/>: a release folder's <c>spk_dict.pt</c>). Idempotent; each call adds <paramref name="configure"/>.
        /// </summary>
        /// <param name="configure">Configures the import options, or <see langword="null"/> for the defaults.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddHuggingFaceImporter(Action<HuggingFaceImportOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddPyTorchImporter();
            var options = services.AddOptions<HuggingFaceImportOptions>();
            options.PostConfigure<IOptions<TorchCheckpointOptions>>((hf, torch) => hf.PyTorch = torch.Value);

            if (configure is not null)
            {
                options.Configure(configure);
            }

            services.AddModelImporter<Hunyuan3DImporter>();
            services.AddModelImporter<PocketTtsImporter>();
            services.AddModelImporter<MoshiImporter>();
            services.AddModelImporter(provider => new GlinerImporter(provider.GetRequiredService<IOptions<HuggingFaceImportOptions>>().Value));
            services.AddModelImporter(provider => new DemucsImporter(provider.GetRequiredService<IOptions<HuggingFaceImportOptions>>().Value));
            services.AddModelImporter(provider => new Qwen25OmniToken2WavImporter(provider.GetRequiredService<IOptions<HuggingFaceImportOptions>>().Value));
            return services.AddModelImporter(provider => new HuggingFaceImporter(provider.GetRequiredService<IOptions<HuggingFaceImportOptions>>().Value));
        }
    }
}
