using Microsoft.Extensions.Options;
using Sharplight.Hip;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the HIP execution provider.</summary>
public static class HipServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the HIP execution provider (<see cref="HipProvider"/>) with <see cref="HipProviderOptions"/> from
        /// Microsoft.Extensions.Options. It compiles models for AMD RDNA and Instinct (CDNA) GPUs (precompilation for known models) but does not run them
        /// yet, so it always reports itself unavailable and never becomes the default provider. Idempotent; each call adds
        /// <paramref name="configure"/>.
        /// </summary>
        /// <param name="configure">Configures the provider options, or <see langword="null"/> for the defaults.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddHipProvider(Action<HipProviderOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            var options = services.AddOptions<HipProviderOptions>();
            if (configure is not null)
            {
                options.Configure(configure);
            }

            return services.AddExecutionProvider(provider => new HipProvider(provider.GetRequiredService<IOptions<HipProviderOptions>>().Value));
        }
    }
}
