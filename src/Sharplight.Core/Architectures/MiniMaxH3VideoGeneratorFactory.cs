using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>
/// Gives a MiniMax H3 model (<see cref="MiniMaxH3Adapter"/>) its <see cref="MiniMaxH3VideoGenerator"/> once the whole pipeline is loaded:
/// the transformer with its text encoder, the video VAE and the audio VAE (companion files, <see cref="MiniMaxH3CompanionAdapter"/>).
/// </summary>
internal sealed class MiniMaxH3VideoGeneratorFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.VideoGeneration;

    public Type ClientType => typeof(IVideoGenerator);

    public bool CanCreate(TaskModel model)
    {
        var description = model.Description;
        return model.Definition.Architecture == MiniMaxH3Adapter.Architecture
               && Has(description, ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode)
               && Has(description, ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise)
               && Has(description, ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeClip)
               && Has(description, ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeEncodeFrame)
               && Has(description, ModelComponentRoles.AudioVae, MiniMaxH3AudioVaeGraphBuilder.DecodeGraph)
               && description.TryGetComponent(ModelComponentRoles.Tokenizer, out _)
               && description.TryGetComponent(ModelComponentRoles.Scheduler, out _);
    }

    public ITaskClient Create(TaskModel model) => new MiniMaxH3VideoGenerator(model);

    /// <summary>
    /// The graphs a text-only request at the default size and frame count holds (<see cref="MiniMaxH3VideoGenerator.EstimateFootprint"/>, #2469):
    /// the activations follow frames × width × height, not the weights.
    /// </summary>
    public ModelFootprint? EstimateFootprint(TaskModel model)
    {
        using var generator = new MiniMaxH3VideoGenerator(model);
        return generator.EstimateFootprint();
    }

    private static bool Has(ModelDescription description, string role, string graph)
        => description.TryGetComponent(role, out var component) && component.Graphs.Contains(graph);
}
