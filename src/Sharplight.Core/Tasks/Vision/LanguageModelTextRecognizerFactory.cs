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
    /// </summary>
    public ModelFootprint? EstimateFootprint(TaskModel model)
    {
        using var llm = new LlmModel(model, leaveOpen: true);
        var session = llm.EstimateSession(WellKnown.DecodeMultimodalGraph);
        var vision = llm.EstimateVisionFootprint();
        return new ModelFootprint(session.WeightBytes + vision.WeightBytes, session.StateBytes + vision.StateBytes, session.ActivationBytes + vision.ActivationBytes);
    }
}
