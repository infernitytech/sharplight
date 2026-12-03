using System.Diagnostics.CodeAnalysis;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Options;
using Sharplight.Audio;
using Sharplight.ImageGeneration;
using Sharplight.VideoEnhancement;
using Sharplight.VideoGeneration;
using Sharplight.Llm;
using Sharplight.Llm.Classification;
using Sharplight.Llm.Embeddings;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;
using Sharplight.ThreeD;
using Sharplight.TimeSeries;
using Sharplight.Vision;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>
/// Registers the task layer with Microsoft.Extensions.DependencyInjection: the <see cref="TaskClientProvider"/>, the client factories,
/// and task clients for configured models. Every task kind is registered the same way: <c>services.AddTaskClient&lt;TClient&gt;(...)</c>
/// (or its named forms such as <c>AddSpeechRecognizer</c>) loads the model as a singleton <see cref="TaskModel"/> on first
/// resolution, with <see cref="TaskLoadOptions"/> from Microsoft.Extensions.Options, and creates the client from it; the container
/// disposes the client before the model.
/// </summary>
public static class TaskServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the <see cref="TaskClientProvider"/>, the <see cref="ModelLoader"/> and the built-in factories: text generation (decoder LLMs
        /// and masked-diffusion LMs), speech recognition with prompted encoder-decoder models (Whisper family, Moonshine, Canary) and frame-aligned decoders (CTC and transducers: Parakeet), and image classification and
        /// embedding with image encoders, object detection, depth estimation and latent-diffusion image generation (models following
        /// <see cref="DiffusionGraphs"/>). Idempotent. <c>services.AddSharplight()</c> of the Sharplight package calls it.
        /// </summary>
        public IServiceCollection AddSharplightTasks()
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddOptions();
            services.AddModelLoader();
            services.AddVideoEncoders();
            services.TryAddSingleton<TaskClientProvider>();
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, TextGeneratorFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, LatentDiffusionGeneratorFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, VideoDiffusionGeneratorFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, EncoderDecoderSpeechRecognizerFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, FrameSpeechRecognizerFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, AudioLanguageSpeechRecognizerFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, CausalAudioSpeechRecognizerFactory>());
            if (!services.Any(d => d.ServiceType == typeof(ITaskClientFactory) && d.ImplementationInstance is ImageEncoderFactory))
            {
                services.AddSingleton<ITaskClientFactory>(new ImageEncoderFactory(ModelKinds.ImageClassification, typeof(IImageClassifier)));
                services.AddSingleton<ITaskClientFactory>(new ImageEncoderFactory(ModelKinds.ImageEmbedding, typeof(IImageEmbedder)));
                services.AddSingleton<ITaskClientFactory>(new ImageEncoderFactory(ModelKinds.ImageClassification, typeof(IImageEmbedder)));
            }

            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, ObjectDetectorFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, DepthEstimatorFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, TriplaneMeshGeneratorFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, ShapeDiffusionMeshGeneratorFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, MultiViewReconstructionFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, SemanticSegmenterFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, UniversalSegmenterFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, AudioCodecFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, VoiceActivityDetectorFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, AudioEmbedderFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, MusicGeneratorFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, AudioGeneratorFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, TimedAudioDiffusionFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, FlowAudioDiffusionFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, AudioSeparatorFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, PatchQuantileForecasterFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, TokenForecasterFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, PatchDecoderForecasterFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, MaskedEncoderForecasterFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, MixtureDecoderForecasterFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, QuantileDecoderForecasterFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, GroupEncoderForecasterFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, ImageSegmenterFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, TextRecognizerFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, LanguageModelTextRecognizerFactory>());
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, ImageUpscalerFactory>());
            if (!services.Any(d => d.ServiceType == typeof(ITaskClientFactory) && d.ImplementationInstance is TextEmbedderFactory))
            {
                services.AddSingleton<ITaskClientFactory>(new TextEmbedderFactory(ModelKinds.TextGeneration));
                services.AddSingleton<ITaskClientFactory>(new TextEmbedderFactory(ModelKinds.TextEmbedding));
                services.AddSingleton<ITaskClientFactory>(new TextRerankerFactory(ModelKinds.TextGeneration));
                services.AddSingleton<ITaskClientFactory>(new TextRerankerFactory(ModelKinds.TextReranking));
            }

            if (!services.Any(d => d.ServiceType == typeof(ITaskClientFactory) && d.ImplementationInstance is MultiVectorEmbedderFactory))
            {
                foreach (var kind in new[] { ModelKinds.TextGeneration, ModelKinds.MultiVectorEmbedding })
                {
                    services.AddSingleton<ITaskClientFactory>(new MultiVectorEmbedderFactory(kind, typeof(IMultiVectorEmbedder)));
                    services.AddSingleton<ITaskClientFactory>(new MultiVectorEmbedderFactory(kind, typeof(IVisualDocumentEmbedder)));
                    services.AddSingleton<ITaskClientFactory>(new MultiVectorEmbedderFactory(kind, typeof(ITextReranker)));
                }

                services.AddSingleton<ITaskClientFactory>(new SparseEmbedderFactory(ModelKinds.TextGeneration));
                services.AddSingleton<ITaskClientFactory>(new SparseEmbedderFactory(ModelKinds.SparseEmbedding));
            }

            if (!services.Any(d => d.ServiceType == typeof(ITaskClientFactory) && d.ImplementationInstance is TextClassifierFactory))
            {
                // Encoders describe themselves as language models; the classification kinds name the task explicitly.
                foreach (var kind in new[] { ModelKinds.TextGeneration, ModelKinds.TextClassification, ModelKinds.ZeroShotClassification })
                {
                    services.AddSingleton<ITaskClientFactory>(new TextClassifierFactory(kind, typeof(ITextClassifier)));
                    services.AddSingleton<ITaskClientFactory>(new TextClassifierFactory(kind, typeof(IZeroShotTextClassifier)));
                }

                services.AddSingleton<ITaskClientFactory>(new TokenClassifierFactory(ModelKinds.TextGeneration));
                services.AddSingleton<ITaskClientFactory>(new TokenClassifierFactory(ModelKinds.TokenClassification));
                services.AddSingleton<ITaskClientFactory>(new EntityExtractorFactory(ModelKinds.TextGeneration));
                services.AddSingleton<ITaskClientFactory>(new EntityExtractorFactory(ModelKinds.EntityExtraction));
            }

            return services;
        }

        /// <summary>Adds a task client factory (an implementation of a task kind, e.g. a Whisper-family speech recognizer).</summary>
        /// <param name="factory">The factory.</param>
        public IServiceCollection AddTaskClientFactory(ITaskClientFactory factory)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(factory);
            services.AddSingleton(factory);
            return services;
        }

        /// <summary>Adds a task client factory created by the container; a second registration of the same type is ignored.</summary>
        /// <typeparam name="TFactory">The factory type.</typeparam>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTaskClientFactory<[DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicConstructors)] TFactory>()
            where TFactory : class, ITaskClientFactory
        {
            ArgumentNullException.ThrowIfNull(services);
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, TFactory>());
            return services;
        }

        /// <summary>Adds a task client factory made of delegates (a factory with a kind and a creation function).</summary>
        /// <typeparam name="TClient">The client interface produced.</typeparam>
        /// <param name="kind">The model kind served (<see cref="ModelKinds"/>; open-ended).</param>
        /// <param name="create">Creates a client for a model of that kind.</param>
        /// <param name="canCreate">Decides whether a model of that kind is served (e.g. by architecture), or <see langword="null"/> for all.</param>
        public IServiceCollection AddTaskClientFactory<TClient>(string kind, Func<TaskModel, TClient> create, Func<TaskModel, bool>? canCreate = null)
            where TClient : class, ITaskClient
            => services.AddTaskClientFactory(new TaskClientFactory<TClient>(kind, create, canCreate));

        /// <summary>
        /// Adds a <typeparamref name="TClient"/> singleton for one model: on first resolution the model is loaded with the
        /// <see cref="TaskLoadOptions"/> named after <paramref name="serviceKey"/> (configured by <paramref name="configure"/> and any other
        /// options configuration), and the client is created by the <see cref="TaskClientProvider"/>. With a <paramref name="serviceKey"/>
        /// the client is a keyed service, so several models of one kind can be registered.
        /// </summary>
        /// <typeparam name="TClient">The client interface (<see cref="ITextGenerator"/>, <see cref="ISpeechRecognizer"/>, ...).</typeparam>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTaskClient<TClient>(Action<TaskLoadOptions> configure, object? serviceKey = null)
            where TClient : class, ITaskClient
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTaskClient<TClient>((options, _) => configure(options), serviceKey);
        }

        /// <summary>
        /// Adds a <typeparamref name="TClient"/> singleton for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>),
        /// configured with access to the container, e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <typeparam name="TClient">The client interface (<see cref="ITextGenerator"/>, <see cref="ISpeechRecognizer"/>, ...).</typeparam>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTaskClient<TClient>(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            where TClient : class, ITaskClient
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);
            services.AddSharplightTasks();
            var modelKey = new TaskModelKey(typeof(TClient), serviceKey);
            services.AddOptions<TaskLoadOptions>(modelKey.OptionsName).Configure<IServiceProvider>(configure);
            services.AddKeyedSingleton(modelKey, static (provider, key) =>
            {
                var options = provider.GetRequiredService<IOptionsMonitor<TaskLoadOptions>>().Get(((TaskModelKey)key!).OptionsName);
                if (options.Devices.Count == 0)
                {
                    // A client runs its model: refuse the load up front (a model that is only inspected is loaded with TaskModel.Load).
                    throw new ArgumentException("TaskLoadOptions.Devices is empty: give at least one device in the registration's configure callback.", nameof(options));
                }

                return TaskModel.Load(provider.GetRequiredService<ModelLoader>(), options);
            });
            if (serviceKey is null)
            {
                services.AddSingleton(provider => CreateClient<TClient>(provider, modelKey));
            }
            else
            {
                services.AddKeyedSingleton(serviceKey, (provider, _) => CreateClient<TClient>(provider, modelKey));
            }

            return services;
        }

        /// <summary>Adds an <see cref="ITextGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextGenerator(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<ITextGenerator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ITextGenerator"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextGenerator(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<ITextGenerator>(configure, serviceKey);

        /// <summary>Adds an <see cref="ISpeechRecognizer"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSpeechRecognizer(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<ISpeechRecognizer>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ISpeechRecognizer"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSpeechRecognizer(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<ISpeechRecognizer>(configure, serviceKey);

        /// <summary>Adds an <see cref="ISpeechSynthesizer"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSpeechSynthesizer(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<ISpeechSynthesizer>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ISpeechSynthesizer"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSpeechSynthesizer(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<ISpeechSynthesizer>(configure, serviceKey);

        /// <summary>Adds an <see cref="IImageClassifier"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageClassifier(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IImageClassifier>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IImageClassifier"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageClassifier(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IImageClassifier>(configure, serviceKey);

        /// <summary>Adds an <see cref="IImageEmbedder"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageEmbedder(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IImageEmbedder>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IImageEmbedder"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageEmbedder(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IImageEmbedder>(configure, serviceKey);

        /// <summary>Adds an <see cref="IObjectDetector"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddObjectDetector(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IObjectDetector>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IObjectDetector"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddObjectDetector(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IObjectDetector>(configure, serviceKey);

        /// <summary>Adds an <see cref="ISemanticSegmenter"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSemanticSegmenter(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<ISemanticSegmenter>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ISemanticSegmenter"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSemanticSegmenter(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<ISemanticSegmenter>(configure, serviceKey);

        /// <summary>Adds an <see cref="IDepthEstimator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddDepthEstimator(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IDepthEstimator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IDepthEstimator"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddDepthEstimator(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IDepthEstimator>(configure, serviceKey);

        /// <summary>Adds an <see cref="IPromptableSegmenter"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddPromptableSegmenter(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IPromptableSegmenter>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IPromptableSegmenter"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddPromptableSegmenter(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IPromptableSegmenter>(configure, serviceKey);

        /// <summary>Adds an <see cref="ITextRecognizer"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextRecognizer(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<ITextRecognizer>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ITextRecognizer"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextRecognizer(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<ITextRecognizer>(configure, serviceKey);

        /// <summary>Adds an <see cref="IImageUpscaler"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageUpscaler(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IImageUpscaler>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IImageUpscaler"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageUpscaler(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IImageUpscaler>(configure, serviceKey);

        /// <summary>Adds an <see cref="IImageGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageGenerator(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IImageGenerator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IImageGenerator"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageGenerator(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IImageGenerator>(configure, serviceKey);

        /// <summary>Adds an <see cref="IVideoGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model to load.</param>
        /// <param name="serviceKey">Registers the client as a keyed service under this key, or <see langword="null"/> for the default service.</param>
        /// <returns>The same service collection.</returns>
        public IServiceCollection AddVideoGenerator(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IVideoGenerator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IVideoGenerator"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).
        /// </summary>
        /// <param name="configure">Configures the model to load.</param>
        /// <param name="serviceKey">Registers the client as a keyed service under this key, or <see langword="null"/> for the default service.</param>
        /// <returns>The same service collection.</returns>
        public IServiceCollection AddVideoGenerator(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IVideoGenerator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IVideoEnhancer"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The model's
        /// architecture package registers the implementation (<c>AddSharplight()</c> includes the shipped ones).
        /// </summary>
        /// <param name="configure">Configures the model to load.</param>
        /// <param name="serviceKey">Registers the client as a keyed service under this key, or <see langword="null"/> for the default service.</param>
        /// <returns>The same service collection.</returns>
        public IServiceCollection AddVideoEnhancer(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IVideoEnhancer>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IVideoEnhancer"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).
        /// </summary>
        /// <param name="configure">Configures the model to load.</param>
        /// <param name="serviceKey">Registers the client as a keyed service under this key, or <see langword="null"/> for the default service.</param>
        /// <returns>The same service collection.</returns>
        public IServiceCollection AddVideoEnhancer(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IVideoEnhancer>(configure, serviceKey);

        /// <summary>Adds an <see cref="IAudioCodec"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioCodec(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IAudioCodec>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IAudioCodec"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioCodec(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IAudioCodec>(configure, serviceKey);

        /// <summary>Adds an <see cref="IVoiceActivityDetector"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddVoiceActivityDetector(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IVoiceActivityDetector>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IVoiceActivityDetector"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddVoiceActivityDetector(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IVoiceActivityDetector>(configure, serviceKey);

        /// <summary>Adds an <see cref="IAudioEmbedder"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioEmbedder(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IAudioEmbedder>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IAudioEmbedder"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioEmbedder(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IAudioEmbedder>(configure, serviceKey);

        /// <summary>Adds an <see cref="IAudioSeparator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioSeparator(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IAudioSeparator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IAudioSeparator"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioSeparator(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IAudioSeparator>(configure, serviceKey);

        /// <summary>Adds an <see cref="ITimeSeriesForecaster"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTimeSeriesForecaster(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<ITimeSeriesForecaster>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ITimeSeriesForecaster"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTimeSeriesForecaster(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<ITimeSeriesForecaster>(configure, serviceKey);

        /// <summary>Adds an <see cref="IMeshGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddMeshGenerator(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IMeshGenerator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IMeshGenerator"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddMeshGenerator(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IMeshGenerator>(configure, serviceKey);

        /// <summary>Adds an <see cref="IAudioGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioGenerator(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IAudioGenerator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IAudioGenerator"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioGenerator(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IAudioGenerator>(configure, serviceKey);

        /// <summary>Adds an <see cref="IMusicGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddMusicGenerator(Action<TaskLoadOptions> configure, object? serviceKey = null)
            => services.AddTaskClient<IMusicGenerator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IMusicGenerator"/> for one model, configured with access to the container (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddMusicGenerator(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
            => services.AddTaskClient<IMusicGenerator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ITextEmbedder"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the text-embedding load defaults (<see cref="TextEmbeddingLoadDefaults"/>: 8192 tokens per batch, F16 matrices on GPUs) before
        /// <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextEmbedder(Action<TaskLoadOptions> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTextEmbedder((options, _) => configure(options), serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="ITextEmbedder"/> for one model, configured with access to the container (see
        /// <c>AddTextEmbedder(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextEmbedder(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTaskClient<ITextEmbedder>((options, provider) =>
            {
                TextEmbeddingLoadDefaults.Apply(options);
                configure(options, provider);
            }, serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="ITextReranker"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the text-embedding load defaults (<see cref="TextEmbeddingLoadDefaults"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextReranker(Action<TaskLoadOptions> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTextReranker((options, _) => configure(options), serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="ITextReranker"/> for one model, configured with access to the container (see
        /// <c>AddTextReranker(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextReranker(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTaskClient<ITextReranker>((options, provider) =>
            {
                TextEmbeddingLoadDefaults.Apply(options);
                configure(options, provider);
            }, serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="IMultiVectorEmbedder"/> (late-interaction (ColBERT)) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the text-embedding load defaults (<see cref="TextEmbeddingLoadDefaults"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddMultiVectorEmbedder(Action<TaskLoadOptions> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddMultiVectorEmbedder((options, _) => configure(options), serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="IMultiVectorEmbedder"/> (late-interaction (ColBERT)) for one model, configured with access to the container (see
        /// <c>AddMultiVectorEmbedder(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddMultiVectorEmbedder(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTaskClient<IMultiVectorEmbedder>((options, provider) =>
            {
                TextEmbeddingLoadDefaults.Apply(options);
                configure(options, provider);
            }, serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="ISparseEmbedder"/> (sparse (SPLADE)) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the text-embedding load defaults (<see cref="TextEmbeddingLoadDefaults"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSparseEmbedder(Action<TaskLoadOptions> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddSparseEmbedder((options, _) => configure(options), serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="ISparseEmbedder"/> (sparse (SPLADE)) for one model, configured with access to the container (see
        /// <c>AddSparseEmbedder(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSparseEmbedder(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTaskClient<ISparseEmbedder>((options, provider) =>
            {
                TextEmbeddingLoadDefaults.Apply(options);
                configure(options, provider);
            }, serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="ITextClassifier"/> (sequence classification) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the text-embedding load defaults (<see cref="TextEmbeddingLoadDefaults"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextClassifier(Action<TaskLoadOptions> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTextClassifier((options, _) => configure(options), serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="ITextClassifier"/> (sequence classification) for one model, configured with access to the container (see
        /// <c>AddTextClassifier(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextClassifier(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTaskClient<ITextClassifier>((options, provider) =>
            {
                TextEmbeddingLoadDefaults.Apply(options);
                configure(options, provider);
            }, serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="IZeroShotTextClassifier"/> (zero-shot classification through NLI) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the text-embedding load defaults (<see cref="TextEmbeddingLoadDefaults"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddZeroShotTextClassifier(Action<TaskLoadOptions> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddZeroShotTextClassifier((options, _) => configure(options), serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="IZeroShotTextClassifier"/> (zero-shot classification through NLI) for one model, configured with access to the container (see
        /// <c>AddZeroShotTextClassifier(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddZeroShotTextClassifier(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTaskClient<IZeroShotTextClassifier>((options, provider) =>
            {
                TextEmbeddingLoadDefaults.Apply(options);
                configure(options, provider);
            }, serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="ITokenClassifier"/> (token classification, NER) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the text-embedding load defaults (<see cref="TextEmbeddingLoadDefaults"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTokenClassifier(Action<TaskLoadOptions> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTokenClassifier((options, _) => configure(options), serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="ITokenClassifier"/> (token classification, NER) for one model, configured with access to the container (see
        /// <c>AddTokenClassifier(configure, serviceKey)</c>), e.g. to open a device from the <see cref="Sharplight.Runtime.ExecutionProviderCatalog"/>.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTokenClassifier(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTaskClient<ITokenClassifier>((options, provider) =>
            {
                TextEmbeddingLoadDefaults.Apply(options);
                configure(options, provider);
            }, serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="IEntityExtractor"/> (zero-shot entity extraction, GLiNER) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).
        /// The options start from the text-embedding load defaults (<see cref="TextEmbeddingLoadDefaults"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddEntityExtractor(Action<TaskLoadOptions> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddEntityExtractor((options, _) => configure(options), serviceKey);
        }

        /// <summary>
        /// Adds an <see cref="IEntityExtractor"/> (zero-shot entity extraction, GLiNER) for one model, configured with access to the container (see
        /// <c>AddEntityExtractor(configure, serviceKey)</c>).
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings from the container's services.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddEntityExtractor(Action<TaskLoadOptions, IServiceProvider> configure, object? serviceKey = null)
        {
            ArgumentNullException.ThrowIfNull(configure);
            return services.AddTaskClient<IEntityExtractor>((options, provider) =>
            {
                TextEmbeddingLoadDefaults.Apply(options);
                configure(options, provider);
            }, serviceKey);
        }
    }

    private static TClient CreateClient<TClient>(IServiceProvider provider, TaskModelKey modelKey)
        where TClient : class, ITaskClient
        => provider.GetRequiredService<TaskClientProvider>().Create<TClient>(provider.GetRequiredKeyedService<TaskModel>(modelKey));
}
