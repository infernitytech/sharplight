using Microsoft.Extensions.DependencyInjection.Extensions;
using Sharplight.Hub;
using Sharplight.Hub.DependencyInjection;
using Sharplight.Package;
using Sharplight.Storage;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the model Hub services.</summary>
public static class HubServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds <see cref="HubClientOptions"/> (<see cref="HubClientOptions.FromEnvironment"/>, then <paramref name="configure"/>),
        /// <see cref="HubClient"/> and <see cref="FileDownloader"/> (on one <see cref="HttpClient"/> that the container owns),
        /// the <see cref="ModelStore"/> and the <see cref="ModelPuller"/>. The store is resolved like the tools do
        /// (<c>SHARPLIGHT_MODELS</c>, the <c>store.json</c> setting, else the models folder of the registered <see cref="StorageLayout"/>
        /// or of <see cref="StorageLayout.Resolve"/>); register your own <see cref="ModelStore"/> first to choose another directory. The puller
        /// converts with the <see cref="ModelConverter"/>, which <c>services.AddSharplight()</c> registers. Idempotent: services that are
        /// registered already are kept, and <paramref name="configure"/> only applies the first time.
        /// </summary>
        /// <param name="configure">Adjusts the connection options (token, endpoint, timeouts), or <see langword="null"/>.</param>
        /// <returns>The services.</returns>
        public IServiceCollection AddSharplightHub(Action<HubClientOptions>? configure = null)
        {
            services.TryAddSingleton(_ =>
            {
                var options = HubClientOptions.FromEnvironment();
                configure?.Invoke(options);
                return options;
            });
            services.TryAddSingleton<HubHttpClient>();
            services.TryAddSingleton(provider => new HubClient(provider.GetRequiredService<HubHttpClient>().Client, provider.GetRequiredService<HubClientOptions>()));
            services.TryAddSingleton(provider => new FileDownloader(provider.GetRequiredService<HubHttpClient>().Client, provider.GetRequiredService<HubClientOptions>()));
            services.TryAddSingleton(provider =>
            {
                var layout = provider.GetService<StorageLayout>() ?? StorageLayout.Resolve(StorageEnvironment.Process);
                var settings = ModelStoreSettings.Load(ModelStoreSettings.FileFor(layout));
                return new ModelStore(ModelStore.Resolve(null, settings, layout).Root);
            });
            services.TryAddSingleton(provider => new ModelPuller(provider.GetRequiredService<HubClient>(), provider.GetRequiredService<FileDownloader>(),
                provider.GetRequiredService<ModelStore>(), provider.GetRequiredService<ModelConverter>()));
            return services;
        }
    }
}
