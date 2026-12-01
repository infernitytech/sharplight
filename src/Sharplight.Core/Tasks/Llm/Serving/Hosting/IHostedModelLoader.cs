namespace Sharplight.Llm.Serving.Hosting;

/// <summary>Knows how to load one model. <see cref="Prepare"/> is cheap (reads metadata, maps files); <see cref="IPreparedModel.Load(long?, CancellationToken)"/> allocates device memory.</summary>
public interface IHostedModelLoader
{
    /// <summary>The kind of model this loader produces.</summary>
    public ModelKind Kind { get; }
    /// <summary>
    /// Reads the model's metadata and sizes it without allocating device memory. <paramref name="cancellationToken"/> abandons the load:
    /// the built-in loaders observe it here and through the whole <see cref="IPreparedModel.Load(long?, CancellationToken)"/> of the
    /// prepared model (its compilations and weight uploads), so the host passes the same token to both.
    /// </summary>
    /// <param name="cancellationToken">Abandons the load.</param>
    public IPreparedModel Prepare(CancellationToken cancellationToken = default);
}
