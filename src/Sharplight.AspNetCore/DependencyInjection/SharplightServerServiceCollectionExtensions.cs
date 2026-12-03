using System.Diagnostics.Metrics;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Options;
using Sharplight.AspNetCore;
using Sharplight.ImageGeneration;
using Sharplight.Llm.Classification;
using Sharplight.Llm.Embeddings;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Speech;
using Sharplight.TimeSeries;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>
/// Registers the models an ASP.NET Core host serves and the <see cref="SharplightServerOptions"/> (Microsoft.Extensions.Options, so
/// they can also be bound from configuration). Pair with <c>app.UseSharplightServer()</c> and <c>app.MapSharplightServer()</c>.
/// </summary>
public static class SharplightServerServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Registers a single chat model and the server options. The model becomes the pinned default model, and requests naming
        /// an unknown model are answered by it (<see cref="SharplightServerOptions.UnknownModelFallsBackToDefault"/>).
        /// The caller keeps ownership of the engine behind <paramref name="model"/> (dispose it after the host stops).
        /// </summary>
        /// <param name="model">The chat service to expose.</param>
        /// <param name="configure">Adjusts the <see cref="SharplightServerOptions"/>, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightServer(ModelService model, Action<SharplightServerOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(model);
            return services.AddServerContext((_, options) => new SharplightServerContext(model, options), configure);
        }

        /// <summary>
        /// Registers a model host (several models, loaded on demand within the device memory budget) and the server options.
        /// The caller disposes the host after the server stops.
        /// </summary>
        /// <param name="host">The models to serve; clients select one with the <c>model</c> request field.</param>
        /// <param name="configure">Adjusts the <see cref="SharplightServerOptions"/>, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightServer(ModelHost host, Action<SharplightServerOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(host);
            return services.AddServerContext((_, options) => new SharplightServerContext(host, options), configure);
        }

        /// <summary>
        /// Registers the server options for the <see cref="ModelHost"/> of the container, e.g. the one of
        /// <c>services.AddSharplightHosting(...)</c> (Sharplight.Hosting), which owns and disposes it.
        /// </summary>
        /// <param name="configure">Adjusts the <see cref="SharplightServerOptions"/>, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightServer(Action<SharplightServerOptions>? configure = null)
        {
            return services.AddServerContext((provider, options) => new SharplightServerContext(provider.GetRequiredService<ModelHost>(), options), configure);
        }

        /// <summary>Serves <paramref name="embedder"/> on <c>/v1/embeddings</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="embedder">The embedding model; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the embedder's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="RetrievalModels"/> (e.g. the default model), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightEmbeddings(ITextEmbedder embedder, string? name = null, Action<RetrievalModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(embedder);
            var models = services.RetrievalModels();
            models.Embedders[name ?? embedder.Metadata.ModelName] = embedder;
            models.DefaultEmbedder ??= name ?? embedder.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>
        /// Serves the sparse (SPLADE) <paramref name="embedder"/> on <c>/v1/embeddings</c> under <paramref name="name"/> (default: its own name); its
        /// embeddings are <c>{"indices": [...], "values": [...]}</c> objects.
        /// </summary>
        /// <param name="embedder">The sparse embedding model; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the embedder's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="RetrievalModels"/> (e.g. the default model), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightSparseEmbeddings(ISparseEmbedder embedder, string? name = null, Action<RetrievalModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(embedder);
            var models = services.RetrievalModels();
            models.SparseEmbedders[name ?? embedder.Metadata.ModelName] = embedder;
            models.DefaultEmbedder ??= name ?? embedder.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>
        /// Serves the multi-vector (ColBERT) <paramref name="embedder"/> on <c>/v1/embeddings</c> and <c>/v1/multi-vector</c> under <paramref name="name"/>
        /// (default: its own name); its embeddings are one vector per token. To rerank with it as well, also pass it (it is an
        /// <see cref="ITextReranker"/>) to <c>AddSharplightReranker</c>.
        /// </summary>
        /// <param name="embedder">The multi-vector embedding model; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the embedder's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="RetrievalModels"/> (e.g. the default model), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightMultiVectorEmbeddings(IMultiVectorEmbedder embedder, string? name = null, Action<RetrievalModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(embedder);
            var models = services.RetrievalModels();
            models.MultiVectorEmbedders[name ?? embedder.Metadata.ModelName] = embedder;
            models.DefaultEmbedder ??= name ?? embedder.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="reranker"/> on <c>/v1/rerank</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="reranker">The reranker; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the reranker's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="RetrievalModels"/> (e.g. the default model), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightReranker(ITextReranker reranker, string? name = null, Action<RetrievalModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(reranker);
            var models = services.RetrievalModels();
            models.Rerankers[name ?? reranker.Metadata.ModelName] = reranker;
            models.DefaultReranker ??= name ?? reranker.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="classifier"/> on <c>/v1/classify</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="classifier">The sequence classifier; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the classifier's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="ClassificationModels"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightTextClassifier(ITextClassifier classifier, string? name = null, Action<ClassificationModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(classifier);
            var models = services.ClassificationModels();
            models.TextClassifiers[name ?? classifier.Metadata.ModelName] = classifier;
            models.DefaultTextClassifier ??= name ?? classifier.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="classifier"/> on <c>/v1/classify/zero-shot</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="classifier">The zero-shot classifier; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the classifier's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="ClassificationModels"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightZeroShotTextClassifier(IZeroShotTextClassifier classifier, string? name = null, Action<ClassificationModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(classifier);
            var models = services.ClassificationModels();
            models.ZeroShotClassifiers[name ?? classifier.Metadata.ModelName] = classifier;
            models.DefaultZeroShotClassifier ??= name ?? classifier.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="classifier"/> on <c>/v1/classify/tokens</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="classifier">The token classifier; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the classifier's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="ClassificationModels"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightTokenClassifier(ITokenClassifier classifier, string? name = null, Action<ClassificationModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(classifier);
            var models = services.ClassificationModels();
            models.TokenClassifiers[name ?? classifier.Metadata.ModelName] = classifier;
            models.DefaultTokenClassifier ??= name ?? classifier.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="extractor"/> on <c>/v1/classify/entities</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="extractor">The entity extractor; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the extractor's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="ClassificationModels"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightEntityExtractor(IEntityExtractor extractor, string? name = null, Action<ClassificationModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(extractor);
            var models = services.ClassificationModels();
            models.EntityExtractors[name ?? extractor.Metadata.ModelName] = extractor;
            models.DefaultEntityExtractor ??= name ?? extractor.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="recognizer"/> on the audio endpoints under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="recognizer">The recognizer; the caller keeps ownership.</param>
        /// <param name="name">The model name clients pass, or <see langword="null"/> for the recognizer's name.</param>
        /// <param name="configure">Adjusts the <see cref="AudioModels"/> (default models, limits) when they are built, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightSpeechRecognizer(ISpeechRecognizer recognizer, string? name = null, Action<AudioModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(recognizer);
            name ??= recognizer.Metadata.ModelName;
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            var models = services.AudioModels();
            models.Recognizers[name] = recognizer;
            models.DefaultRecognizer ??= name;
            models.Configure(configure);
            return services;
        }

        /// <summary>
        /// Serves the container's <see cref="ISpeechRecognizer"/> (registered e.g. with <c>services.AddSpeechRecognizer(...)</c>; keyed when
        /// <paramref name="serviceKey"/> is given) on the audio endpoints under <paramref name="name"/>. The model loads on the first request.
        /// </summary>
        /// <param name="name">The model name clients pass.</param>
        /// <param name="serviceKey">The recognizer's service key, or <see langword="null"/> for the unkeyed one.</param>
        /// <param name="configure">Adjusts the <see cref="AudioModels"/> (default models, limits) when they are built, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightSpeechRecognizer(string name, object? serviceKey = null, Action<AudioModels>? configure = null)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            var models = services.AudioModels();
            models.Lazy[name] = provider => serviceKey is null
                ? provider.GetRequiredService<ISpeechRecognizer>()
                : provider.GetRequiredKeyedService<ISpeechRecognizer>(serviceKey);
            models.DefaultRecognizer ??= name;
            models.Configure(configure);
            return services;
        }

        /// <summary>Serves <paramref name="synthesizer"/> on <c>/v1/audio/speech</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="synthesizer">The synthesizer; the caller keeps ownership.</param>
        /// <param name="name">The model name clients pass, or <see langword="null"/> for the synthesizer's name.</param>
        /// <param name="configure">Adjusts the <see cref="AudioModels"/> (default models, limits) when they are built, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightSpeechSynthesizer(ISpeechSynthesizer synthesizer, string? name = null, Action<AudioModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(synthesizer);
            name ??= synthesizer.Metadata.ModelName;
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            var models = services.AudioModels();
            models.Synthesizers[name] = synthesizer;
            models.DefaultSynthesizer ??= name;
            models.Configure(configure);
            return services;
        }

        /// <summary>
        /// Serves <paramref name="conversation"/> on <c>/v1/audio/conversation</c> (a recording in, the reply out; or live over a WebSocket) under <paramref name="name"/>
        /// (default: its own name). The client runs one conversation at a time; further requests wait up to <see cref="AudioModels.ConversationQueueTimeout"/>.
        /// </summary>
        /// <param name="conversation">The conversation client (e.g. Moshi's); the caller keeps ownership.</param>
        /// <param name="name">The model name clients pass, or <see langword="null"/> for the client's name.</param>
        /// <param name="configure">Adjusts the <see cref="AudioModels"/> (default models, limits) when they are built, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightSpeechConversation(ISpeechConversation conversation, string? name = null, Action<AudioModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(conversation);
            name ??= conversation.Metadata.ModelName;
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            var models = services.AudioModels();
            models.Conversations[name] = conversation;
            models.DefaultConversation ??= name;
            models.Configure(configure);
            return services;
        }

        /// <summary>
        /// Serves an image generator on <c>/v1/images/generations</c> under <paramref name="name"/>: <paramref name="generator"/>, or the
        /// container's <see cref="IImageGenerator"/> when it is <see langword="null"/> (resolved when the endpoint is mapped).
        /// </summary>
        /// <param name="generator">The generator (the caller keeps ownership), or <see langword="null"/> for the container's.</param>
        /// <param name="name">The model name clients pass.</param>
        /// <param name="configure">Adjusts the registered <see cref="ImageModels"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightImageGeneration(IImageGenerator? generator = null, string name = "default", Action<ImageModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            var models = services.SingletonInstance<ImageModels>();
            if (generator is not null)
            {
                models.Generators[name] = generator;
            }
            else
            {
                services.AddSingleton(new PendingImageGenerator(name));
            }

            models.DefaultGenerator ??= name;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>
        /// Serves a forecaster on <c>/v1/timeseries/forecast</c> under <paramref name="name"/>: <paramref name="forecaster"/>, or the container's
        /// <see cref="ITimeSeriesForecaster"/> when it is <see langword="null"/> (resolved when the endpoint is mapped).
        /// </summary>
        /// <param name="forecaster">The forecaster (the caller keeps ownership), or <see langword="null"/> for the container's.</param>
        /// <param name="name">The model name clients pass.</param>
        /// <param name="configure">Adjusts the registered <see cref="TimeSeriesModels"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightTimeSeriesForecaster(ITimeSeriesForecaster? forecaster = null, string name = "default",
            Action<TimeSeriesModels>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            var models = services.SingletonInstance<TimeSeriesModels>();
            if (forecaster is not null)
            {
                models.Forecasters[name] = forecaster;
            }
            else
            {
                services.AddSingleton(new PendingTimeSeriesForecaster(name));
            }

            models.DefaultForecaster ??= name;
            configure?.Invoke(models);
            return services;
        }

        private AudioModelRegistrations AudioModels()
        {
            if (services.FirstOrDefault(d => d.ServiceType == typeof(AudioModelRegistrations))?.ImplementationInstance is AudioModelRegistrations existing)
            {
                return existing;
            }

            var models = new AudioModelRegistrations();
            services.AddSingleton(models);
            services.AddSingleton(provider => models.Resolve(provider));
            return models;
        }

        private ClassificationModels ClassificationModels() => services.SingletonInstance<ClassificationModels>();

        private RetrievalModels RetrievalModels() => services.SingletonInstance<RetrievalModels>();

        /// <summary>The registered singleton instance of <typeparamref name="T"/>, registered first when there is none.</summary>
        private T SingletonInstance<T>()
            where T : class, new()
        {
            if (services.FirstOrDefault(d => d.ServiceType == typeof(T))?.ImplementationInstance is T existing)
            {
                return existing;
            }

            var models = new T();
            services.AddSingleton(models);
            return models;
        }

        private IServiceCollection AddServerContext(Func<IServiceProvider, SharplightServerOptions, SharplightServerContext> create, Action<SharplightServerOptions>? configure)
        {
            ArgumentNullException.ThrowIfNull(services);
            var options = services.AddOptions<SharplightServerOptions>();
            if (configure is not null)
            {
                options.Configure(configure);
            }

            // The WAV IAudioFileDecoder / IAudioFileEncoder of the audio endpoints (uploads, spoken answers), unless services.AddSharplightAudio() registered the native ones.
            services.AddWavAudioCodecs();
            // Idempotent: the first call's model (or host) is served; later calls only add their configure.
            services.TryAddSingleton(provider => create(provider, provider.GetRequiredService<IOptions<SharplightServerOptions>>().Value));
            services.TryAddSingleton(provider => new SharplightServerMetrics(provider.GetService<IMeterFactory>()));
            services.TryAddEnumerable(ServiceDescriptor.Singleton<IHostedService, EngineLifetime>(
                provider => new EngineLifetime(provider.GetRequiredService<SharplightServerContext>())));
            return services;
        }
    }
}
