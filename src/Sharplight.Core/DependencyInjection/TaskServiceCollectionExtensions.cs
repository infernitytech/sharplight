using System.Diagnostics.CodeAnalysis;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Options;
using Sharplight.Audio;
using Sharplight.Bio;
using Sharplight.Classification;
using Sharplight.Embeddings;
using Sharplight.ImageGeneration;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Robotics;
using Sharplight.Scoring;
using Sharplight.Speech;
using Sharplight.Tasks;
using Sharplight.ThreeD;
using Sharplight.TimeSeries;
using Sharplight.VideoEnhancement;
using Sharplight.VideoGeneration;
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
        /// <see cref="DiffusionGraphs"/>), plus the codecs the task clients read and write media with: the WAV audio codecs
        /// (<c>AddWavAudioCodecs()</c>; the Sharplight.Audio package replaces them) and the video codec catalogs
        /// (<c>AddVideoCodecCatalogs()</c>). Models still need their formats and architectures: <c>services.AddSharplightImporters()</c> (or
        /// the per-format <c>services.AddGgufImporter()</c>, ...) and <c>services.AddSharplightArchitectures()</c>; loading a model whose
        /// importer or architecture is missing fails with an error that names the registration. Idempotent. <c>services.AddSharplight()</c>
        /// of the Sharplight package calls it.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightTasks()
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddOptions();
            services.AddModelLoader();
            services.AddVideoCodecCatalogs();
            services.AddWavAudioCodecs();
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
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ITaskClientFactory, SpokenLanguageIdentifierFactory>());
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

            if (!services.Any(d => d.ServiceType == typeof(ITaskClientFactory) && d.ImplementationInstance is BioSequenceModelFactory))
            {
                // Protein / DNA language models import as (bidirectional) language models with a masked-LM head.
                services.AddSingleton<ITaskClientFactory>(new BioSequenceModelFactory(ModelKinds.TextGeneration));
                services.AddSingleton<ITaskClientFactory>(new BioSequenceModelFactory(ModelKinds.BioSequence));
                services.AddSingleton<ITaskClientFactory>(new ProteinStructurePredictorFactory(ModelKinds.TextGeneration));
                services.AddSingleton<ITaskClientFactory>(new ProteinStructurePredictorFactory(ModelKinds.ProteinStructure));
            }

            if (!services.Any(d => d.ServiceType == typeof(ITaskClientFactory) && d.ImplementationInstance is SpanScorerFactory))
            {
                // Decision models import as language models with a span scoring head.
                services.AddSingleton<ITaskClientFactory>(new SpanScorerFactory(ModelKinds.TextGeneration));
                services.AddSingleton<ITaskClientFactory>(new SpanScorerFactory(ModelKinds.SpanScoring));
            }

            return services;
        }

        /// <summary>Adds a task client factory (an implementation of a task kind, e.g. a Whisper-family speech recognizer).</summary>
        /// <param name="factory">The factory.</param>
        /// <returns>The service collection.</returns>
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

        /// <summary>
        /// Adds a task client factory made of delegates: <paramref name="create"/> makes a <typeparamref name="TClient"/> for models of
        /// <paramref name="kind"/>, so an implementation can be registered without a factory class.
        /// </summary>
        /// <typeparam name="TClient">The client interface produced.</typeparam>
        /// <param name="kind">The model kind served (<see cref="ModelKinds"/>; open-ended).</param>
        /// <param name="create">Creates a client for a model of that kind.</param>
        /// <param name="canCreate">Decides whether a model of that kind is served (e.g. by architecture), or <see langword="null"/> for all.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTaskClientDelegate<TClient>(string kind, Func<TaskModel, TClient> create, Func<TaskModel, bool>? canCreate = null)
            where TClient : class, ITaskClient
            => services.AddTaskClientFactory(new TaskClientFactory<TClient>(kind, create, canCreate));

        /// <summary>
        /// Adds a <typeparamref name="TClient"/> singleton for one model: on first resolution the model is loaded with the
        /// <see cref="TaskLoadOptions"/> named <see cref="TaskLoadOptions.NameFor{TClient}(object?)"/> (configured by
        /// <paramref name="configure"/> and any other options configuration), and the client is created by the
        /// <see cref="TaskClientProvider"/>. With a <paramref name="serviceKey"/> the client is a keyed service, so several models of one
        /// kind can be registered. Options that need other services go through the options builder,
        /// <c>services.AddOptions&lt;TaskLoadOptions&gt;(TaskLoadOptions.NameFor&lt;TClient&gt;(serviceKey)).Configure&lt;ExecutionProviderCatalog&gt;((o, providers) =&gt; ...)</c>,
        /// and configuration binds with <c>.BindConfiguration(...)</c> on the same builder.
        /// </summary>
        /// <typeparam name="TClient">The client interface (<see cref="ITextGenerator"/>, <see cref="ISpeechRecognizer"/>, ...).</typeparam>
        /// <param name="configure">Configures the model path, devices and compile settings, or <see langword="null"/> when the options are configured elsewhere.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTaskClient<TClient>(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            where TClient : class, ITaskClient
            => AddTaskClientCore<TClient>(services, null, configure, serviceKey);

        /// <summary>Adds an <see cref="ITextGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextGenerator(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<ITextGenerator>(configure, serviceKey);

        /// <summary>Adds an <see cref="ISpeechRecognizer"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSpeechRecognizer(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<ISpeechRecognizer>(configure, serviceKey);

        /// <summary>Adds an <see cref="ISpeechSynthesizer"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSpeechSynthesizer(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<ISpeechSynthesizer>(configure, serviceKey);

        /// <summary>Adds an <see cref="IImageClassifier"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageClassifier(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IImageClassifier>(configure, serviceKey);

        /// <summary>Adds an <see cref="IImageEmbedder"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageEmbedder(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IImageEmbedder>(configure, serviceKey);

        /// <summary>Adds an <see cref="IObjectDetector"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddObjectDetector(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IObjectDetector>(configure, serviceKey);

        /// <summary>Adds an <see cref="ISemanticSegmenter"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSemanticSegmenter(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<ISemanticSegmenter>(configure, serviceKey);

        /// <summary>Adds an <see cref="IDepthEstimator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddDepthEstimator(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IDepthEstimator>(configure, serviceKey);

        /// <summary>Adds an <see cref="IPromptableSegmenter"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddPromptableSegmenter(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IPromptableSegmenter>(configure, serviceKey);

        /// <summary>Adds an <see cref="ITextRecognizer"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextRecognizer(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<ITextRecognizer>(configure, serviceKey);

        /// <summary>Adds an <see cref="IImageUpscaler"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageUpscaler(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IImageUpscaler>(configure, serviceKey);

        /// <summary>Adds an <see cref="IImageGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddImageGenerator(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IImageGenerator>(configure, serviceKey);

        /// <summary>Adds an <see cref="IVideoGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model to load.</param>
        /// <param name="serviceKey">Registers the client as a keyed service under this key, or <see langword="null"/> for the default service.</param>
        /// <returns>The same service collection.</returns>
        public IServiceCollection AddVideoGenerator(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IVideoGenerator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IVideoEnhancer"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The model's
        /// architecture package registers the implementation (<c>AddSharplight()</c> includes the shipped ones).
        /// </summary>
        /// <param name="configure">Configures the model to load.</param>
        /// <param name="serviceKey">Registers the client as a keyed service under this key, or <see langword="null"/> for the default service.</param>
        /// <returns>The same service collection.</returns>
        public IServiceCollection AddVideoEnhancer(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IVideoEnhancer>(configure, serviceKey);

        /// <summary>Adds an <see cref="IAudioCodec"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioCodec(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IAudioCodec>(configure, serviceKey);

        /// <summary>Adds an <see cref="IVoiceActivityDetector"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddVoiceActivityDetector(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IVoiceActivityDetector>(configure, serviceKey);

        /// <summary>Adds an <see cref="ISpokenLanguageIdentifier"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSpokenLanguageIdentifier(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<ISpokenLanguageIdentifier>(configure, serviceKey);

        /// <summary>Adds an <see cref="IAudioEmbedder"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioEmbedder(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IAudioEmbedder>(configure, serviceKey);

        /// <summary>Adds an <see cref="IAudioSeparator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioSeparator(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IAudioSeparator>(configure, serviceKey);

        /// <summary>Adds an <see cref="ITimeSeriesForecaster"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTimeSeriesForecaster(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<ITimeSeriesForecaster>(configure, serviceKey);

        /// <summary>Adds an <see cref="IRobotActionPredictor"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddRobotActionPredictor(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IRobotActionPredictor>(configure, serviceKey);

        /// <summary>Adds an <see cref="IMeshGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddMeshGenerator(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IMeshGenerator>(configure, serviceKey);

        /// <summary>Adds an <see cref="IAudioGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddAudioGenerator(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IAudioGenerator>(configure, serviceKey);

        /// <summary>Adds an <see cref="IMusicGenerator"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).</summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddMusicGenerator(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
            => services.AddTaskClient<IMusicGenerator>(configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ITextEmbedder"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the encoder load defaults (<see cref="TaskLoadOptions.ForKind"/>: 8192 tokens per batch, F16 matrices on GPUs) before
        /// <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextEmbedder(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
        => AddTaskClientCore<ITextEmbedder>(services, EncoderLoadDefaults.Apply, configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ITextReranker"/> for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the encoder load defaults (<see cref="TaskLoadOptions.ForKind"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextReranker(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
        => AddTaskClientCore<ITextReranker>(services, EncoderLoadDefaults.Apply, configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IMultiVectorEmbedder"/> (late-interaction (ColBERT)) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the encoder load defaults (<see cref="TaskLoadOptions.ForKind"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddMultiVectorEmbedder(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
        => AddTaskClientCore<IMultiVectorEmbedder>(services, EncoderLoadDefaults.Apply, configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ISparseEmbedder"/> (sparse (SPLADE)) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the encoder load defaults (<see cref="TaskLoadOptions.ForKind"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSparseEmbedder(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
        => AddTaskClientCore<ISparseEmbedder>(services, EncoderLoadDefaults.Apply, configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ITextClassifier"/> (sequence classification) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the encoder load defaults (<see cref="TaskLoadOptions.ForKind"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTextClassifier(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
        => AddTaskClientCore<ITextClassifier>(services, EncoderLoadDefaults.Apply, configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IZeroShotTextClassifier"/> (zero-shot classification through NLI) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the encoder load defaults (<see cref="TaskLoadOptions.ForKind"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddZeroShotTextClassifier(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
        => AddTaskClientCore<IZeroShotTextClassifier>(services, EncoderLoadDefaults.Apply, configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ITokenClassifier"/> (token classification, NER) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options
        /// start from the encoder load defaults (<see cref="TaskLoadOptions.ForKind"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTokenClassifier(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
        => AddTaskClientCore<ITokenClassifier>(services, EncoderLoadDefaults.Apply, configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IEntityExtractor"/> (zero-shot entity extraction, GLiNER) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).
        /// The options start from the encoder load defaults (<see cref="TaskLoadOptions.ForKind"/>) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddEntityExtractor(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
        => AddTaskClientCore<IEntityExtractor>(services, EncoderLoadDefaults.Apply, configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IBioSequenceModel"/> (protein / DNA language models: ESM-2) for one model (see <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>).
        /// The options start from the encoder load defaults (<see cref="TaskLoadOptions.ForKind"/>; <see cref="TaskLoadOptions.MaxBatchTokens"/> bounds the
        /// sequence length) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddBioSequenceModel(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
        => AddTaskClientCore<IBioSequenceModel>(services, EncoderLoadDefaults.Apply, configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="IProteinStructurePredictor"/> (protein structure prediction: ESMFold) for one model (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options start from the encoder load defaults (<see cref="TaskLoadOptions.ForKind"/>;
        /// <see cref="TaskLoadOptions.MaxBatchTokens"/> bounds the sequence length) before <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddProteinStructurePredictor(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
        => AddTaskClientCore<IProteinStructurePredictor>(services, EncoderLoadDefaults.Apply, configure, serviceKey);

        /// <summary>
        /// Adds an <see cref="ISpanScorer"/> (decision models with a span scoring head: Clef, vLLM Decision 2.0) for one model (see
        /// <c>AddTaskClient&lt;TClient&gt;(configure, serviceKey)</c>). The options start from the encoder load defaults
        /// (<see cref="TaskLoadOptions.ForKind"/>; <see cref="TaskLoadOptions.MaxBatchTokens"/> bounds the prompt length) before
        /// <paramref name="configure"/> runs.
        /// </summary>
        /// <param name="configure">Configures the model path, devices and compile settings.</param>
        /// <param name="serviceKey">The service key, or <see langword="null"/> for an unkeyed client.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSpanScorer(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)
        => AddTaskClientCore<ISpanScorer>(services, EncoderLoadDefaults.Apply, configure, serviceKey);
    }

    private static IServiceCollection AddTaskClientCore<TClient>(IServiceCollection services, Action<TaskLoadOptions>? defaults,
        Action<TaskLoadOptions>? configure, object? serviceKey)
        where TClient : class, ITaskClient
    {
        ArgumentNullException.ThrowIfNull(services);
        services.AddSharplightTasks();
        var modelKey = new TaskModelKey(typeof(TClient), serviceKey);
        var options = services.AddOptions<TaskLoadOptions>(modelKey.OptionsName);
        if (defaults is not null)
        {
            options.Configure(defaults);
        }

        if (configure is not null)
        {
            options.Configure(configure);
        }

        services.AddKeyedSingleton(modelKey, static (provider, key) =>
        {
            var options = provider.GetRequiredService<IOptionsMonitor<TaskLoadOptions>>().Get(((TaskModelKey)key!).OptionsName);
            if (options.Devices.Count == 0)
            {
                // A client runs its model: refuse the load up front (a model that is only inspected is loaded with TaskModel.Load).
                throw new ArgumentException("TaskLoadOptions.Devices is empty: give at least one device in the registration's configure callback "
                    + $"or its options (services.AddOptions<TaskLoadOptions>(\"{((TaskModelKey)key!).OptionsName}\")).", nameof(options));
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

    private static TClient CreateClient<TClient>(IServiceProvider provider, TaskModelKey modelKey)
        where TClient : class, ITaskClient
        => provider.GetRequiredService<TaskClientProvider>().Create<TClient>(provider.GetRequiredKeyedService<TaskModel>(modelKey));
}
