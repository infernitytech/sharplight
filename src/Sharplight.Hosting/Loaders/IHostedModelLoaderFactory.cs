using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Loaders;

/// <summary>
/// Creates the <see cref="IHostedModelLoader"/> of a hosted model. The manager asks the registered factories in registration order
/// (later registrations first, so applications can override the built-in chat, embedding, reranker and task factories) and uses the
/// first that accepts the model.
/// </summary>
public interface IHostedModelLoaderFactory
{
    /// <summary>True when this factory loads <paramref name="model"/> (normally decided by <see cref="HostedModelSettings.Kind"/>).</summary>
    /// <param name="model">The model's settings.</param>
    public bool CanLoad(HostedModelSettings model);

    /// <summary>Creates the loader. It is called once per registration; the loader may be asked to prepare the model many times.</summary>
    /// <param name="context">The model's settings, the placement and the services.</param>
    /// <returns>The loader.</returns>
    public IHostedModelLoader CreateLoader(HostedModelLoadContext context);

    /// <summary>
    /// The footprint of loading the model, read without opening a device (<see cref="IModelHostManager.PlanFit(HostedModelOptions, CancellationToken)"/>).
    /// The starts of the files may be enough (<see cref="Models.IModelImporter.OpenHeader"/>); the default sizes the model from its weights, or its files where no importer reads them.
    /// </summary>
    /// <param name="context">The model's settings and the services; the placement is not asked.</param>
    /// <param name="cancellationToken">Cancels reading the model.</param>
    /// <returns>The footprint.</returns>
    public ModelFootprint EstimateFootprint(HostedModelLoadContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        return FileFootprint.EstimateFootprint(context, cancellationToken);
    }
}
