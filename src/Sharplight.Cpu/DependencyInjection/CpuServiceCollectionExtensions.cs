using Microsoft.Extensions.Options;
using Sharplight.Cpu;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the CPU execution provider.</summary>
public static class CpuServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the CPU execution provider (<see cref="CpuProvider"/>) with <see cref="CpuProviderOptions"/> from the options system
        /// (configure them here or bind them from configuration). Register it after GPU providers so that discovery lists the GPUs
        /// first. Idempotent: a second call only adds its <paramref name="configure"/>.
        /// </summary>
        /// <param name="configure">Adjusts the <see cref="CpuProviderOptions"/>, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddCpuProvider(Action<CpuProviderOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            var options = services.AddOptions<CpuProviderOptions>();
            if (configure is not null)
            {
                options.Configure(configure);
            }

            return services.AddExecutionProvider(provider => new CpuProvider(provider.GetRequiredService<IOptions<CpuProviderOptions>>().Value));
        }
    }
}
