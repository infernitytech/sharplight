using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Options;
using Sharplight.Embeddings;
using Sharplight.Extensions.AI;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Dependency-injection registration of the Microsoft.Extensions.AI adapters over Sharplight models and task clients.</summary>
public static class SharplightAIServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Registers a singleton <see cref="IChatClient"/> over one model, configured like the task clients: the model is loaded on first
        /// use through the container's <see cref="ModelLoader"/> with the <see cref="LlmLoadOptions"/> named
        /// <c>TaskLoadOptions.NameFor&lt;IChatClient&gt;(serviceKey)</c> (configured by <paramref name="configure"/> and any other options
        /// configuration, e.g. <c>services.AddOptions&lt;LlmLoadOptions&gt;(name).Configure&lt;TDep&gt;(...)</c> for settings that need other
        /// services, or bound from <c>IConfiguration</c>), and the container disposes it. Returns the <see cref="ChatClientBuilder"/> so
        /// middleware can be added.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings, or <see langword="null"/> when they are configured elsewhere.</param>
        /// <param name="client">Configures the <see cref="SharplightChatClientOptions"/>, or <see langword="null"/> for the defaults.</param>
        /// <param name="serviceKey">The service key of the client, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The chat client builder.</returns>
        /// <example>
        /// <code>
        /// services.AddSharplight();
        /// services.AddSharplightChatClient(o => { o.ModelPath = "qwen3-4b-q4_k_m.gguf"; o.Devices = [slot]; })
        ///     .UseFunctionInvocation();
        /// var chat = services.BuildServiceProvider().GetRequiredService&lt;IChatClient&gt;();
        /// </code>
        /// </example>
        public ChatClientBuilder AddSharplightChatClient(Action<LlmLoadOptions>? configure = null, Action<SharplightChatClientOptions>? client = null,
            object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            string name = TaskLoadOptions.NameFor<IChatClient>(serviceKey);
            services.AddSharplightTasks();
            var load = services.AddOptions<LlmLoadOptions>(name);
            if (configure is not null)
            {
                load.Configure(configure);
            }

            var clientOptions = services.AddOptions<SharplightChatClientOptions>(name);
            if (client is not null)
            {
                clientOptions.Configure(client);
            }

            IChatClient Create(IServiceProvider provider)
            {
                var load = provider.GetRequiredService<IOptionsMonitor<LlmLoadOptions>>().Get(name);
                var options = provider.GetRequiredService<IOptionsMonitor<SharplightChatClientOptions>>().Get(name);
                RequirePath(load.ModelPath);
                options.ImageDecoder ??= ImageDecoding.From(provider.GetService<IImageDecoder>());
                return new SharplightChatClient(new LlmModel(TaskModel.Load(provider.GetRequiredService<ModelLoader>(), load)), options, ownsModel: true);
            }

            return serviceKey is null ? services.AddChatClient(Create) : services.AddKeyedChatClient(serviceKey, Create);
        }

        /// <summary>Registers a client over an already loaded model (not disposed by the container).</summary>
        /// <param name="model">The loaded model.</param>
        /// <param name="configure">Adjusts the <see cref="SharplightChatClientOptions"/>, or <see langword="null"/>.</param>
        /// <returns>The chat client builder.</returns>
        public ChatClientBuilder AddSharplightChatClient(LlmModel model, Action<SharplightChatClientOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(model);
            return services.AddChatClient(provider =>
            {
                var options = new SharplightChatClientOptions();
                configure?.Invoke(options);
                options.ImageDecoder ??= ImageDecoding.From(provider.GetService<IImageDecoder>());
                return new SharplightChatClient(model, options);
            });
        }

        /// <summary>
        /// Registers a singleton <see cref="IEmbeddingGenerator{TInput, TEmbedding}"/> over one embedding model: the model is registered
        /// as an <see cref="ITextEmbedder"/> with <c>services.AddTextEmbedder(configure, serviceKey)</c> (loaded on first use, disposed by
        /// the container) and the generator wraps it; with <paramref name="serviceKey"/>, both are keyed services of that key. Returns the
        /// builder for middleware (e.g. <c>.UseDistributedCache()</c>).
        /// </summary>
        /// <param name="configure">Configures the model path, devices and batch settings, or <see langword="null"/> when they are configured elsewhere.</param>
        /// <param name="serviceKey">The service key of the embedder and the generator, or <see langword="null"/>.</param>
        /// <returns>The embedding generator builder.</returns>
        public EmbeddingGeneratorBuilder<string, Embedding<float>> AddSharplightEmbeddingGenerator(Action<TaskLoadOptions>? configure = null,
            object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddTextEmbedder(configure, serviceKey);
            return serviceKey is null
                ? services.AddEmbeddingGenerator(provider => new SharplightEmbeddingGenerator(provider.GetRequiredService<ITextEmbedder>()))
                : services.AddKeyedEmbeddingGenerator(serviceKey, provider => new SharplightEmbeddingGenerator(provider.GetRequiredKeyedService<ITextEmbedder>(serviceKey)));
        }

        /// <summary>Registers a generator over an already loaded embedder (not disposed by the container).</summary>
        /// <param name="model">The loaded embedder.</param>
        /// <returns>The embedding generator builder.</returns>
        public EmbeddingGeneratorBuilder<string, Embedding<float>> AddSharplightEmbeddingGenerator(ITextEmbedder model)
        {
            ArgumentNullException.ThrowIfNull(model);
            return services.AddEmbeddingGenerator(_ => new SharplightEmbeddingGenerator(model));
        }

        /// <summary>
        /// Registers an <see cref="ISpeechToTextClient"/> over the container's <see cref="ISpeechRecognizer"/> (register one with
        /// <c>services.AddSpeechRecognizer(...)</c>); with <paramref name="serviceKey"/>, both are keyed services of that key.
        /// </summary>
        /// <param name="serviceKey">The service key of the recognizer and the client, or <see langword="null"/>.</param>
        public IServiceCollection AddSharplightSpeechToTextClient(object? serviceKey = null)
            => services.AddAdapter<ISpeechToTextClient, ISpeechRecognizer>(serviceKey, recognizer => new SharplightSpeechToTextClient(recognizer));

        /// <summary>
        /// Registers an <see cref="ITextToSpeechClient"/> over the container's <see cref="ISpeechSynthesizer"/> (register one with
        /// <c>services.AddSpeechSynthesizer(...)</c>); with <paramref name="serviceKey"/>, both are keyed services of that key.
        /// </summary>
        /// <param name="serviceKey">The service key of the synthesizer and the client, or <see langword="null"/>.</param>
        public IServiceCollection AddSharplightTextToSpeechClient(object? serviceKey = null)
            => services.AddAdapter<ITextToSpeechClient, ISpeechSynthesizer>(serviceKey, synthesizer => new SharplightTextToSpeechClient(synthesizer));

        /// <summary>
        /// Registers a Microsoft.Extensions.AI <see cref="IImageGenerator"/> over the container's Sharplight image generator (register one
        /// with <c>services.AddImageGenerator(...)</c>); with <paramref name="serviceKey"/>, both are keyed services of that key. Original
        /// images of image-to-image requests decode through the container's <see cref="IImageDecoder"/>
        /// (<c>services.AddImageCodecs()</c>, part of <c>services.AddSharplight()</c>); without one only PNG originals are read.
        /// </summary>
        /// <param name="serviceKey">The service key of the Sharplight generator and the adapter, or <see langword="null"/>.</param>
        public IServiceCollection AddSharplightImageGenerator(object? serviceKey = null)
            => services.AddAdapter<IImageGenerator, Sharplight.ImageGeneration.IImageGenerator>(serviceKey,
                (generator, provider) => new SharplightImageGenerator(generator, provider.GetService<IImageDecoder>()));

        private IServiceCollection AddAdapter<TAdapter, TClient>(object? serviceKey, Func<TClient, TAdapter> create)
            where TAdapter : class
            where TClient : class
            => services.AddAdapter<TAdapter, TClient>(serviceKey, (client, _) => create(client));

        private IServiceCollection AddAdapter<TAdapter, TClient>(object? serviceKey, Func<TClient, IServiceProvider, TAdapter> create)
            where TAdapter : class
            where TClient : class
        {
            ArgumentNullException.ThrowIfNull(services);
            if (serviceKey is null)
            {
                services.TryAddSingleton(provider => create(provider.GetRequiredService<TClient>(), provider));
            }
            else
            {
                services.TryAddKeyedSingleton(serviceKey, (provider, key) => create(provider.GetRequiredKeyedService<TClient>(key), provider));
            }

            return services;
        }
    }


    private static string RequirePath(string? path)
        => string.IsNullOrEmpty(path) ? throw new InvalidOperationException("The load options have no ModelPath: set it in the configure callback.") : path;
}
