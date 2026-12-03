using Microsoft.Extensions.DependencyInjection.Extensions;
using Sharplight.ModelFeed.Client;
using Sharplight.ModelFeed.Resolution;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the model feed services.</summary>
public static class ModelFeedServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the stateless feed services: <see cref="DependencyResolver"/>, <see cref="PackageDownloader"/> and an in-memory
        /// <see cref="IFeedStateStore"/> (replace it with a persistent one for rollback protection across restarts). Feed clients are
        /// registered with <c>AddModelFeedClient</c> or created per feed with <see cref="FeedClient"/>. Idempotent.
        /// </summary>
        /// <returns>The services.</returns>
        public IServiceCollection AddModelFeed()
        {
            services.TryAddSingleton<DependencyResolver>();
            services.TryAddSingleton<PackageDownloader>();
            services.TryAddSingleton<IFeedStateStore, MemoryFeedStateStore>();
            return services;
        }

        /// <summary>
        /// Adds the feed services (<c>AddModelFeed</c>) and one <see cref="FeedClient"/> for the feed at <see cref="FeedClientOptions.Location"/>,
        /// configured by <paramref name="configure"/> when the client is first resolved. The client keeps its rollback state in the
        /// registered <see cref="IFeedStateStore"/>, reads the clock from a registered <see cref="TimeProvider"/> (the system clock otherwise) and
        /// reads HTTP feeds with an <see cref="HttpClient"/> the container owns. Applications that follow several feeds create a
        /// <see cref="FeedClient"/> per feed instead.
        /// </summary>
        /// <param name="configure">Sets the location, channel and trusted root keys.</param>
        /// <returns>The services.</returns>
        /// <exception cref="InvalidOperationException">Resolving the client: no location is configured.</exception>
        public IServiceCollection AddModelFeedClient(Action<FeedClientOptions> configure)
        {
            ArgumentNullException.ThrowIfNull(configure);
            services.AddModelFeed();
            services.TryAddSingleton<FeedHttpClient>();
            services.TryAddSingleton(provider =>
            {
                var options = new FeedClientOptions();
                configure(options);
                if (string.IsNullOrWhiteSpace(options.Location))
                {
                    throw new InvalidOperationException("AddModelFeedClient needs FeedClientOptions.Location (the feed URL or folder).");
                }

                var transport = FeedTransports.Create(options.Location, provider.GetRequiredService<FeedHttpClient>().Http);
                return new FeedClient(transport, options, provider.GetRequiredService<IFeedStateStore>(), provider.GetService<TimeProvider>());
            });
            return services;
        }
    }
}
