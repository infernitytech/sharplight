using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Options;
using Sharplight;
using Sharplight.Hosting;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>
/// Registers Sharplight hosting: the <see cref="IModelHostManager"/> (and its <see cref="ModelHost"/>), the <see cref="DeviceInventory"/>,
/// the <see cref="DefaultModelPlacementPolicy"/>, the chat, embedding, reranker and task loader factories and a hosted service that loads
/// the models that are not lazy when the application starts. Needs the Sharplight services (<c>services.AddSharplight()</c>: model loader,
/// execution providers, task layer).
/// </summary>
/// <example>
/// <code>
/// builder.Services.AddSharplight();
/// builder.Services.AddSharplightHosting(options =>
/// {
///     options.ReserveBytes = 2L &lt;&lt; 30;
///     options.Models.Add(new HostedModelOptions { Name = "qwen3", Path = "/models/qwen3-4b.slm" });
///     options.Models.Add(new HostedModelOptions { Name = "bge", Path = "/models/bge-small.slm", Kind = HostedModelKind.Embedding, Lazy = true });
/// });
///
/// // or from configuration in the JSON form of docs/hosting.md: a "hosting" section of appsettings.json (environment variables such as
/// // hosting__reserve=2G override its keys), or a hosting file of its own
/// builder.Services.AddSharplightHosting(builder.Configuration.GetSection("hosting"));
/// builder.Services.AddSharplightHosting(new ConfigurationBuilder().AddJsonFile("hosting.json").Build());
/// </code>
/// </example>
public static class HostingServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>Registers hosting; <paramref name="configure"/> adds the models and sets the policy. Idempotent (configurations add up).</summary>
        /// <param name="configure">Adjusts the <see cref="SharplightHostingOptions"/>, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightHosting(Action<SharplightHostingOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            var options = services.AddOptions<SharplightHostingOptions>();
            if (configure is not null)
            {
                options.Configure(configure);
            }

            // The pool of hosted models, audio encoders and per-request buffers (#1517); an application's own registration wins.
            services.TryAddSingleton<BufferPool>(provider => provider.GetRequiredService<IOptions<SharplightHostingOptions>>().Value.ClearBuffersOnReturn
                ? new ArrayBufferPool { ClearOnReturn = true }
                : BufferPool.Shared);
            services.TryAddSingleton<IGenerationEngineFactory>(SequentialEngineFactory.Default);
            services.TryAddSingleton<DeviceInventory>();
            services.AddSharplightRemoteSegments();
            services.TryAddSingleton<IModelPlacementPolicy, DefaultModelPlacementPolicy>();
            services.TryAddSingleton<ModelHostManager>();
            services.TryAddSingleton<IModelHostManager>(provider => provider.GetRequiredService<ModelHostManager>());
            services.TryAddSingleton(provider => provider.GetRequiredService<IModelHostManager>().Host);
            services.TryAddEnumerable(ServiceDescriptor.Singleton<IHostedModelLoaderFactory, ChatModelLoaderFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<IHostedModelLoaderFactory, TaskModelLoaderFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<IHostedService, HostedModelStartup>());
            return services;
        }

        /// <summary>
        /// Registers hosting with the options of a configuration section in the JSON form of docs/hosting.md (<c>reserve</c>, <c>defaults</c>,
        /// <c>models</c>, ...; sizes such as <c>"2G"</c> and spans such as <c>"10m"</c> as in the JSON file; unknown keys are errors when the options
        /// are first read), then <paramref name="configure"/>. The section is read when the options are built, not at registration; keys it does not
        /// name keep the values earlier configurations set. A hosting file of its own is a configuration of its own
        /// (<c>new ConfigurationBuilder().AddJsonFile("hosting.json").Build()</c>), or a section of the application's configuration.
        /// </summary>
        /// <param name="configuration">The hosting section, or the root of a configuration that holds only hosting keys.</param>
        /// <param name="configure">Further adjustments (delegates such as logging), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightHosting(IConfiguration configuration, Action<SharplightHostingOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(configuration);
            services.AddSharplightHosting(options => ModelHostingJson.Bind(configuration, options));
            return configure is null ? services : services.AddSharplightHosting(configure);
        }
    }
}
