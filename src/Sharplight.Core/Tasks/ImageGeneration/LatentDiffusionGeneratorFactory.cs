using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.ImageGeneration;

/// <summary>
/// The built-in image-generation implementation of the task layer: every <see cref="ModelKinds.ImageGeneration"/> model whose
/// description has text-encoder, denoiser, VAE, tokenizer and scheduler components with the <see cref="DiffusionGraphs"/> graphs gets a
/// <see cref="LatentDiffusionGenerator"/>. Model families with other pipelines register their own factory, which wins when it accepts
/// the model.
/// </summary>
internal sealed class LatentDiffusionGeneratorFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.ImageGeneration;

    public Type ClientType => typeof(IImageGenerator);

    public bool CanCreate(TaskModel model)
    {
        var description = model.Description;
        return Has(description, ModelComponentRoles.TextEncoder, DiffusionGraphs.TextEncode)
               && Has(description, ModelComponentRoles.Denoiser, DiffusionGraphs.Denoise)
               && Has(description, ModelComponentRoles.Vae, DiffusionGraphs.VaeDecode)
               && description.TryGetComponent(ModelComponentRoles.Tokenizer, out _)
               && description.TryGetComponent(ModelComponentRoles.Scheduler, out _);
    }

    public ITaskClient Create(TaskModel model) => new LatentDiffusionGenerator(model);

    /// <summary>
    /// The graphs <see cref="LatentDiffusionGenerator.PrepareAsync"/> compiles (text encoders, denoiser, VAE decoder at the native size), each
    /// with its own arena (#2446), added up by <see cref="GraphFootprint"/>: the weights once by name and the pool granule once rather than per
    /// graph (#2552: a 3-4 graph generator carried 768-1024 MiB of granule).
    /// </summary>
    public ModelFootprint? EstimateFootprint(TaskModel model)
    {
        var total = new GraphFootprint(model);
        foreach (var (role, graph) in LatentDiffusionGenerator.PreparedGraphs(model.Description))
        {
            total.Hold(role, graph);
        }

        return total.Total;
    }

    private static bool Has(ModelDescription description, string role, string graph)
        => description.TryGetComponent(role, out var component) && component.Graphs.Contains(graph);
}
