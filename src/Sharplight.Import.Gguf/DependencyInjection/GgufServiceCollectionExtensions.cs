using Sharplight.Import.Gguf;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the GGUF model format.</summary>
public static class GgufServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the GGUF importer (<see cref="GgufImporter"/>), so the model loader opens <c>.gguf</c> files, and the importer of MiniCPM-o's token2wav
        /// GGUF set (<see cref="MiniCpmoToken2WavImporter"/>). Idempotent.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddGgufImporter() => services.AddModelImporter<GgufImporter>().AddModelImporter<MiniCpmoToken2WavImporter>();
    }
}
