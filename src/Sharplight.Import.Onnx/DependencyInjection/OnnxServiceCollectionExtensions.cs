using Microsoft.Extensions.Options;
using Sharplight.Import.Onnx;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the ONNX model format.</summary>
public static class OnnxServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the ONNX importer (<see cref="OnnxImporter"/>) and the generic graph adapter that translates ONNX graphs into Sharplight
        /// graphs (<see cref="OnnxGraphAdapter"/>), and registers the image decoders of the IR <c>ImageDecode</c> op
        /// (<see cref="OnnxImageDecoding.Register"/>). The importer opens every model with the <see cref="OnnxImportOptions"/> of the options
        /// system (configure them here or bind them from configuration). Idempotent: a second call only adds its <paramref name="configure"/>.
        /// </summary>
        /// <param name="configure">Adjusts the <see cref="OnnxImportOptions"/>, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddOnnxImporter(Action<OnnxImportOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            OnnxImageDecoding.Register();
            var options = services.AddOptions<OnnxImportOptions>();
            if (configure is not null)
            {
                options.Configure(configure);
            }

            return services.AddModelImporter(provider => new OnnxImporter(provider.GetRequiredService<IOptions<OnnxImportOptions>>().Value))
                .AddModelAdapter<OnnxGraphAdapter>();
        }
    }
}
