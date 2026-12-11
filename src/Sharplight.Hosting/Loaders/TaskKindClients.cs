using System.Collections.Frozen;
using Sharplight.Audio;
using Sharplight.Bio;
using Sharplight.Classification;
using Sharplight.Embeddings;
using Sharplight.ImageGeneration;
using Sharplight.Llm.Serving.Hosting;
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

namespace Sharplight.Hosting.Loaders;

/// <summary>Which task client the runtime creates for the models of a kind. A new runnable kind is one more entry in <see cref="ClientTypes"/>.</summary>
public static class TaskKindClients
{
    /// <summary>The client interface created for each kind that runs through the task layer (the other kinds are language models).</summary>
    public static IReadOnlyDictionary<string, Type> ClientTypes { get; } = new Dictionary<string, Type>(StringComparer.Ordinal)
    {
        [ModelKinds.SpeechRecognition] = typeof(ISpeechRecognizer),
        [ModelKinds.SpeechSynthesis] = typeof(ISpeechSynthesizer),
        [ModelKinds.ImageGeneration] = typeof(IImageGenerator),
        [ModelKinds.VideoGeneration] = typeof(IVideoGenerator),
        [ModelKinds.VideoEnhancement] = typeof(IVideoEnhancer),
        [ModelKinds.ImageClassification] = typeof(IImageClassifier),
        [ModelKinds.ImageEmbedding] = typeof(IImageEmbedder),
        [ModelKinds.ObjectDetection] = typeof(IObjectDetector),
        [ModelKinds.DepthEstimation] = typeof(IDepthEstimator),
        [ModelKinds.ImageSegmentation] = typeof(IPromptableSegmenter),
        [ModelKinds.SemanticSegmentation] = typeof(ISemanticSegmenter),
        [ModelKinds.Ocr] = typeof(ITextRecognizer),
        [ModelKinds.ImageUpscaling] = typeof(IImageUpscaler),
        [ModelKinds.AudioCodec] = typeof(IAudioCodec),
        [ModelKinds.VoiceActivity] = typeof(IVoiceActivityDetector),
        [ModelKinds.SpokenLanguageIdentification] = typeof(ISpokenLanguageIdentifier),
        [ModelKinds.AudioEmbedding] = typeof(IAudioEmbedder),
        [ModelKinds.MusicGeneration] = typeof(IMusicGenerator),
        [ModelKinds.AudioGeneration] = typeof(IAudioGenerator),
        [ModelKinds.AudioSeparation] = typeof(IAudioSeparator),
        [ModelKinds.SpeechToSpeech] = typeof(ISpeechConversation),
        [ModelKinds.TextEmbedding] = typeof(ITextEmbedder),
        [ModelKinds.TextReranking] = typeof(ITextReranker),
        [ModelKinds.MultiVectorEmbedding] = typeof(IMultiVectorEmbedder),
        [ModelKinds.SparseEmbedding] = typeof(ISparseEmbedder),
        [ModelKinds.TextClassification] = typeof(ITextClassifier),
        [ModelKinds.ZeroShotClassification] = typeof(IZeroShotTextClassifier),
        [ModelKinds.TokenClassification] = typeof(ITokenClassifier),
        [ModelKinds.EntityExtraction] = typeof(IEntityExtractor),
        [ModelKinds.SpanScoring] = typeof(ISpanScorer),
        [ModelKinds.TimeSeriesForecasting] = typeof(ITimeSeriesForecaster),
        [ModelKinds.ThreeDGeneration] = typeof(IMeshGenerator),
        [ModelKinds.BioSequence] = typeof(IBioSequenceModel),
        [ModelKinds.ProteinStructure] = typeof(IProteinStructurePredictor),
        [ModelKinds.RobotAction] = typeof(IRobotActionPredictor),
    }.ToFrozenDictionary(StringComparer.Ordinal);

    /// <summary>
    /// The host kind a model of task kind <paramref name="kind"/> is registered as: <see cref="HostedModelKind.Embedding"/> for text, multi-vector
    /// (ColBERT) and sparse (SPLADE) embedding models and <see cref="HostedModelKind.Reranker"/> for reranking models (the kinds the retrieval
    /// endpoints serve), else <see cref="HostedModelKind.TaskModel"/>.
    /// </summary>
    /// <param name="kind">The task kind (<see cref="ModelKinds"/>).</param>
    public static HostedModelKind HostedKind(string kind) => kind switch
    {
        ModelKinds.TextEmbedding or ModelKinds.MultiVectorEmbedding or ModelKinds.SparseEmbedding => HostedModelKind.Embedding,
        ModelKinds.TextReranking => HostedModelKind.Reranker,
        _ => HostedModelKind.TaskModel,
    };

    /// <summary>
    /// The task kinds a model hosted as <paramref name="hostedKind"/> may name in <see cref="HostedModelSettings.Task"/>: the embedding kinds for
    /// <see cref="HostedModelKind.Embedding"/>, text reranking and multi-vector embedding (a ColBERT model reranks by MaxSim) for
    /// <see cref="HostedModelKind.Reranker"/>; empty for the other kinds.
    /// </summary>
    /// <param name="hostedKind">The host kind.</param>
    public static IReadOnlyList<string> RetrievalTasks(HostedModelKind hostedKind) => hostedKind switch
    {
        HostedModelKind.Embedding => [ModelKinds.TextEmbedding, ModelKinds.MultiVectorEmbedding, ModelKinds.SparseEmbedding],
        HostedModelKind.Reranker => [ModelKinds.TextReranking, ModelKinds.MultiVectorEmbedding],
        _ => [],
    };

    /// <summary>
    /// The embedding task kind of a loaded model whose settings name none: <see cref="ModelKinds.MultiVectorEmbedding"/> for late-interaction
    /// (ColBERT) models, <see cref="ModelKinds.SparseEmbedding"/> for SPLADE models (both also have a dense embedding graph, which is not what
    /// they are trained for), else <see cref="ModelKinds.TextEmbedding"/>.
    /// </summary>
    /// <param name="provider">The registered task client factories.</param>
    /// <param name="model">The loaded model.</param>
    public static string DetectEmbeddingTask(TaskClientProvider provider, TaskModel model)
    {
        ArgumentNullException.ThrowIfNull(provider);
        if (provider.CanCreate<IMultiVectorEmbedder>(model))
        {
            return ModelKinds.MultiVectorEmbedding;
        }

        return provider.CanCreate<ISparseEmbedder>(model) ? ModelKinds.SparseEmbedding : ModelKinds.TextEmbedding;
    }

    /// <summary>
    /// The task kind of a loaded model whose settings name none, where its graphs prove it: <see cref="ModelKinds.EntityExtraction"/> for a model
    /// with the <see cref="WellKnown.ExtractEntitiesGraph"/> (GLiNER), <see cref="ModelKinds.TokenClassification"/> for one with the
    /// <see cref="WellKnown.TokenClassifyGraph"/>, <see cref="ModelKinds.SpanScoring"/> for a decision model (<see cref="WellKnown.ScoreSpansGraph"/>), <see cref="ModelKinds.BioSequence"/> for a protein / DNA
    /// language model (<see cref="WellKnown.PredictMaskedGraph"/>), <see cref="ModelKinds.ProteinStructure"/> for a structure predictor (<see cref="WellKnown.PredictStructureGraph"/>);
    /// else null (the other kinds share their graphs with language models and must be named).
    /// </summary>
    /// <param name="model">The loaded model.</param>
    public static string? DetectTaskKind(TaskModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        var graphs = model.Definition.Graphs;
        return graphs.ContainsKey(WellKnown.ExtractEntitiesGraph) ? ModelKinds.EntityExtraction
            : graphs.ContainsKey(WellKnown.TokenClassifyGraph) ? ModelKinds.TokenClassification
            : graphs.ContainsKey(WellKnown.ScoreSpansGraph) ? ModelKinds.SpanScoring
            : graphs.ContainsKey(WellKnown.PredictMaskedGraph) ? ModelKinds.BioSequence
            : graphs.ContainsKey(WellKnown.PredictStructureGraph) ? ModelKinds.ProteinStructure
            : null;
    }

    /// <summary>Whether models of <paramref name="kind"/> run through the task layer (the others are language models).</summary>
    /// <param name="kind">The model kind.</param>
    public static bool Handles(string kind) => ClientTypes.ContainsKey(kind);

    /// <summary>
    /// The clients a hosted model of task kind <paramref name="kind"/> gets: <see cref="HostedModelSettings.Slots"/> for <see cref="ModelKinds.SpeechToSpeech"/>
    /// (a conversation client runs one conversation at a time) and <see cref="ModelKinds.SpeechRecognition"/> (a recognizer runs one live transcription at a time);
    /// the clients share the weights, each compiles its own graphs and holds its own state and activations. One for the other kinds.
    /// </summary>
    /// <param name="kind">The task kind.</param>
    /// <param name="settings">The model's settings.</param>
    public static int ClientCount(string kind, HostedModelSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        return kind is ModelKinds.SpeechToSpeech or ModelKinds.SpeechRecognition ? Math.Max(1, settings.Slots) : 1;
    }

    /// <summary>The clients of a hosted model (<see cref="ClientCount(string, HostedModelSettings)"/>): one unless it is a <see cref="HostedModelKind.TaskModel"/> model of a kind with several.</summary>
    /// <param name="settings">The model's settings.</param>
    public static int ClientCount(HostedModelSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        return settings.Kind == HostedModelKind.TaskModel && settings.Task is { } task ? ClientCount(task, settings) : 1;
    }

    /// <summary>Creates the client of <paramref name="kind"/> for <paramref name="model"/>.</summary>
    /// <param name="provider">The registered task client factories.</param>
    /// <param name="model">The loaded model.</param>
    /// <param name="kind">The model kind.</param>
    /// <exception cref="NotSupportedException">No client is registered for the model.</exception>
    public static ITaskClient Create(TaskClientProvider provider, TaskModel model, string kind)
    {
        ArgumentNullException.ThrowIfNull(provider);
        return ClientTypes.TryGetValue(kind, out var clientType)
            ? provider.Create(clientType, model)
            : throw new NotSupportedException($"There is no task client for the kind '{kind}'.");
    }
}
