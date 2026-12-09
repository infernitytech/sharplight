using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision;

/// <summary>
/// Creates <see cref="LanguageModelTextRecognizerClient"/>s for decoder-only vision-language models that read text from images: a text-generation model with a
/// vision tower and recognition tasks (<see cref="CanonicalKeys.RecognitionTasks"/>) in its metadata. The model keeps its kind (it is still a chat model); the factory
/// adds the <see cref="ITextRecognizer"/> view of it.
/// </summary>
internal sealed class LanguageModelTextRecognizerFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.TextGeneration;

    public Type ClientType => typeof(ITextRecognizer);

    public bool CanCreate(TaskModel model)
        => model.Definition.Graphs.ContainsKey(WellKnown.DecodeMultimodalGraph)
           && model.Definition.Graphs.ContainsKey(WellKnown.VisionEncodeGraph)
           && model.Definition.SourceMetadata.ContainsKey(CanonicalKeys.RecognitionTasks);

    public ITaskClient Create(TaskModel model) => new LanguageModelTextRecognizerClient(model);

    /// <summary>
    /// The client's session on <see cref="WellKnown.DecodeMultimodalGraph"/> and its vision encoder, both kept from the first request on (#2469). The
    /// compilations go through the <see cref="LlmModel"/> view, so the model's tracked compilations do not see them; sized as the view compiles them.
    /// Added up by <see cref="GraphFootprint"/>, so the pool granule counts once and the vision graphs' split partials in its place (#2658).
    /// </summary>
    public ModelFootprint? EstimateFootprint(TaskModel model)
    {
        var footprint = new GraphFootprint(model).HoldSession(WellKnown.DecodeMultimodalGraph);
        using var llm = new LlmModel(model, leaveOpen: true);
        foreach (var (graph, maxTokens, bounds) in llm.VisionEstimateGraphs())
        {
            footprint.HoldGraph(graph, bounds, maxTokens, contextLength: 1);
        }

        return footprint.Total;
    }
}
