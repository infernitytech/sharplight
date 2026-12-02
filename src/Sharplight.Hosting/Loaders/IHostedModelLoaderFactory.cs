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

    /// <summary>
    /// Compiles the model the way a load on <paramref name="placement"/> compiles it, recording into <paramref name="artifacts"/>, without serving
    /// it: what <see cref="IModelHostManager.PrecompileAsync"/> runs on a compile-only device. Everything it creates is released before it
    /// returns. The default refuses: the factory's models cannot be precompiled.
    /// </summary>
    /// <param name="context">The model's settings and the services; the placement policy is not asked.</param>
    /// <param name="placement">The devices to compile for.</param>
    /// <param name="artifacts">Where the compilation looks code up and records it.</param>
    /// <param name="progress">Receives the load stages, or null.</param>
    /// <param name="cancellationToken">Cancels the compilation.</param>
    /// <exception cref="NotSupportedException">The factory does not precompile its models.</exception>
    public void Compile(HostedModelLoadContext context, DevicePlacement placement, CompilationArtifacts artifacts, IProgress<LoadProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(context);
        throw new NotSupportedException($"Models of kind {context.Settings.Kind} cannot be precompiled.");
    }
}
