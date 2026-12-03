using Microsoft.Extensions.DependencyInjection.Extensions;
using Sharplight.ImageCodecs;
using Sharplight.Runtime;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the image codecs of <c>Sharplight.ImageCodecs</c> as the engine's <see cref="IImageDecoder"/>.</summary>
public static class ImageCodecsServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds <see cref="ImageCodecDecoder"/> as the <see cref="IImageDecoder"/> unless another decoder is registered: chat image parts
        /// (<c>Sharplight.Hosting</c>), visual document embeddings (<c>Sharplight.AspNetCore</c>) and the IR <c>ImageDecode</c> op (CPU provider)
        /// decode through it. <c>services.AddSharplight()</c> calls it (<c>AddOnnxImporter()</c> registers <c>OnnxImageDecoder</c>, over the same codecs); a host built from the individual packages
        /// calls it when it serves image inputs (without it, chat reads only PNG images and other image inputs are refused with an error naming
        /// this call). Idempotent.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageCodecs()
        {
            ArgumentNullException.ThrowIfNull(services);
            services.TryAddSingleton<IImageDecoder, ImageCodecDecoder>();
            return services;
        }
    }
}
