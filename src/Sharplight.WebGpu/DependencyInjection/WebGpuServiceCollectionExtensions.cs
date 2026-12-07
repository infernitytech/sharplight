using Microsoft.Extensions.Options;
using Sharplight.WebGpu;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the WebGPU execution provider.</summary>
public static class WebGpuServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>Adds the <see cref="WebGpuProvider"/> (first part, #2093: runs models on WebGPU through wgpu-native or Dawn).</summary>
        /// <param name="configure">Configures the provider options, or <see langword="null"/> for the defaults.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddWebGpuProvider(Action<WebGpuProviderOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            var options = services.AddOptions<WebGpuProviderOptions>();
            if (configure is not null)
            {
                options.Configure(configure);
            }

            return services.AddExecutionProvider(provider => new WebGpuProvider(provider.GetRequiredService<IOptions<WebGpuProviderOptions>>().Value));
        }
    }
}
