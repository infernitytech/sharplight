using System.Diagnostics.Metrics;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Options;
using Sharplight.AspNetCore;
using Sharplight.Classification;
using Sharplight.Embeddings;
using Sharplight.ImageGeneration;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Scoring;
using Sharplight.Speech;
using Sharplight.TimeSeries;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>
/// Registers the models an ASP.NET Core host serves and the <see cref="SharplightServerOptions"/> (Microsoft.Extensions.Options, so
/// they can also be bound from configuration). Pair with <c>app.UseSharplightServer()</c> and <c>app.MapSharplightServer()</c>.
/// </summary>
public static class SharplightServerServiceCollectionExtensions
{
    // The model name of a client resolved from the container when the registration names none.
    private const string DefaultName = "default";

    extension(IServiceCollection services)
    {
        /// <summary>
        /// Registers a model host the application owns (several models, loaded on demand within the device memory budget) and the server options,
        /// e.g. a desktop app's host whose models are also used outside the server. The caller disposes the host after the server stops. A single
        /// model is served by adopting it into a host: <c>host.Adopt(service.ModelName, service)</c>, with
        /// <see cref="SharplightServerOptions.UnknownModelFallsBackToDefault"/> for clients that send arbitrary model names.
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
        /// <param name="configure">Adjusts the registered <see cref="RetrievalApiOptions"/> (e.g. the default model), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightTextEmbedder(ITextEmbedder embedder, string? name = null, Action<RetrievalApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(embedder);
            var models = services.RetrievalOptions();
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
        /// <param name="configure">Adjusts the registered <see cref="RetrievalApiOptions"/> (e.g. the default model), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightSparseEmbedder(ISparseEmbedder embedder, string? name = null, Action<RetrievalApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(embedder);
            var models = services.RetrievalOptions();
            models.SparseEmbedders[name ?? embedder.Metadata.ModelName] = embedder;
            models.DefaultEmbedder ??= name ?? embedder.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>
        /// Serves the multi-vector (ColBERT) <paramref name="embedder"/> on <c>/v1/embeddings</c> and <c>/v1/multi-vector</c> under <paramref name="name"/>
        /// (default: its own name); its embeddings are one vector per token. To rerank with it as well, also pass it (it is an
        /// <see cref="ITextReranker"/>) to <c>AddSharplightTextReranker</c>.
        /// </summary>
        /// <param name="embedder">The multi-vector embedding model; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the embedder's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="RetrievalApiOptions"/> (e.g. the default model), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightMultiVectorEmbedder(IMultiVectorEmbedder embedder, string? name = null, Action<RetrievalApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(embedder);
            var models = services.RetrievalOptions();
            models.MultiVectorEmbedders[name ?? embedder.Metadata.ModelName] = embedder;
            models.DefaultEmbedder ??= name ?? embedder.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="reranker"/> on <c>/v1/rerank</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="reranker">The reranker; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the reranker's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="RetrievalApiOptions"/> (e.g. the default model), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightTextReranker(ITextReranker reranker, string? name = null, Action<RetrievalApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(reranker);
            var models = services.RetrievalOptions();
            models.Rerankers[name ?? reranker.Metadata.ModelName] = reranker;
            models.DefaultReranker ??= name ?? reranker.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="classifier"/> on <c>/v1/classify</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="classifier">The sequence classifier; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the classifier's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="ClassificationApiOptions"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightTextClassifier(ITextClassifier classifier, string? name = null, Action<ClassificationApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(classifier);
            var models = services.ClassificationOptions();
            models.TextClassifiers[name ?? classifier.Metadata.ModelName] = classifier;
            models.DefaultTextClassifier ??= name ?? classifier.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="classifier"/> on <c>/v1/classify/zero-shot</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="classifier">The zero-shot classifier; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the classifier's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="ClassificationApiOptions"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightZeroShotTextClassifier(IZeroShotTextClassifier classifier, string? name = null, Action<ClassificationApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(classifier);
            var models = services.ClassificationOptions();
            models.ZeroShotClassifiers[name ?? classifier.Metadata.ModelName] = classifier;
            models.DefaultZeroShotClassifier ??= name ?? classifier.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="classifier"/> on <c>/v1/classify/tokens</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="classifier">The token classifier; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the classifier's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="ClassificationApiOptions"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightTokenClassifier(ITokenClassifier classifier, string? name = null, Action<ClassificationApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(classifier);
            var models = services.ClassificationOptions();
            models.TokenClassifiers[name ?? classifier.Metadata.ModelName] = classifier;
            models.DefaultTokenClassifier ??= name ?? classifier.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="extractor"/> on <c>/v1/classify/entities</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="extractor">The entity extractor; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the extractor's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="ClassificationApiOptions"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightEntityExtractor(IEntityExtractor extractor, string? name = null, Action<ClassificationApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(extractor);
            var models = services.ClassificationOptions();
            models.EntityExtractors[name ?? extractor.Metadata.ModelName] = extractor;
            models.DefaultEntityExtractor ??= name ?? extractor.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>Serves <paramref name="scorer"/> (a decision model) on <c>/v1/score/spans</c> and <c>/v1/systemone</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="scorer">The span scorer; the caller keeps ownership.</param>
        /// <param name="name">The model name clients request, or <see langword="null"/> for the scorer's name.</param>
        /// <param name="configure">Adjusts the registered <see cref="SpanScoringApiOptions"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightSpanScorer(ISpanScorer scorer, string? name = null, Action<SpanScoringApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(scorer);
            var models = services.SingletonInstance<SpanScoringApiOptions>();
            models.SpanScorers[name ?? scorer.Metadata.ModelName] = scorer;
            models.DefaultSpanScorer ??= name ?? scorer.Metadata.ModelName;
            configure?.Invoke(models);
            return services;
        }

        /// <summary>
        /// Serves a speech recognizer on the audio endpoints under <paramref name="name"/>: <paramref name="recognizer"/>, or the container's
        /// <see cref="ISpeechRecognizer"/> (registered e.g. with <c>services.AddSpeechRecognizer(...)</c>) when it is <see langword="null"/>, resolved on the
        /// first request (the model loads then).
        /// </summary>
        /// <param name="recognizer">The recognizer (the caller keeps ownership), or <see langword="null"/> for the container's.</param>
        /// <param name="name">The model name clients pass, or <see langword="null"/> for the recognizer's name (<c>default</c> for the container's).</param>
        /// <param name="configure">Adjusts the <see cref="AudioApiOptions"/> (default models, limits) when they are built, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightSpeechRecognizer(ISpeechRecognizer? recognizer = null, string? name = null, Action<AudioApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            name ??= recognizer is null ? DefaultName : recognizer.Metadata.ModelName;
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            var models = services.AudioRegistrations();
            if (recognizer is not null)
            {
                models.Recognizers[name] = recognizer;
            }
            else
            {
                models.Lazy[name] = provider => provider.GetRequiredService<ISpeechRecognizer>();
            }

            models.DefaultRecognizer ??= name;
            models.Configure(configure);
            return services;
        }

        /// <summary>Serves <paramref name="synthesizer"/> on <c>/v1/audio/speech</c> under <paramref name="name"/> (default: its own name).</summary>
        /// <param name="synthesizer">The synthesizer; the caller keeps ownership.</param>
        /// <param name="name">The model name clients pass, or <see langword="null"/> for the synthesizer's name.</param>
        /// <param name="configure">Adjusts the <see cref="AudioApiOptions"/> (default models, limits) when they are built, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightSpeechSynthesizer(ISpeechSynthesizer synthesizer, string? name = null, Action<AudioApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(synthesizer);
            name ??= synthesizer.Metadata.ModelName;
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            var models = services.AudioRegistrations();
            models.Synthesizers[name] = synthesizer;
            models.DefaultSynthesizer ??= name;
            models.Configure(configure);
            return services;
        }

        /// <summary>
        /// Serves <paramref name="conversation"/> on <c>/v1/audio/conversation</c> (a recording in, the reply out; or live over a WebSocket) under <paramref name="name"/>
        /// (default: its own name). The client runs one conversation at a time; further requests wait up to <see cref="AudioApiOptions.ConversationQueueTimeout"/>.
        /// </summary>
        /// <param name="conversation">The conversation client (e.g. Moshi's); the caller keeps ownership.</param>
        /// <param name="name">The model name clients pass, or <see langword="null"/> for the client's name.</param>
        /// <param name="configure">Adjusts the <see cref="AudioApiOptions"/> (default models, limits) when they are built, or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightSpeechConversation(ISpeechConversation conversation, string? name = null, Action<AudioApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(conversation);
            name ??= conversation.Metadata.ModelName;
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            var models = services.AudioRegistrations();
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
        /// <param name="name">The model name clients pass, or <see langword="null"/> for the generator's name (<c>default</c> for the container's).</param>
        /// <param name="configure">Adjusts the registered <see cref="ImageApiOptions"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightImageGenerator(IImageGenerator? generator = null, string? name = null, Action<ImageApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            name ??= generator is null ? DefaultName : generator.Metadata.ModelName;
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            var models = services.SingletonInstance<ImageApiOptions>();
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
        /// <param name="name">The model name clients pass, or <see langword="null"/> for the forecaster's name (<c>default</c> for the container's).</param>
        /// <param name="configure">Adjusts the registered <see cref="TimeSeriesApiOptions"/> (default model, limits), or <see langword="null"/>.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightTimeSeriesForecaster(ITimeSeriesForecaster? forecaster = null, string? name = null,
            Action<TimeSeriesApiOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            name ??= forecaster is null ? DefaultName : forecaster.Metadata.ModelName;
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            var models = services.SingletonInstance<TimeSeriesApiOptions>();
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

        private AudioModelRegistrations AudioRegistrations()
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

        private ClassificationApiOptions ClassificationOptions() => services.SingletonInstance<ClassificationApiOptions>();

        private RetrievalApiOptions RetrievalOptions() => services.SingletonInstance<RetrievalApiOptions>();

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
