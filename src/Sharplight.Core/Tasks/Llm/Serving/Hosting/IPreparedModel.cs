namespace Sharplight.Llm.Serving.Hosting;

/// <summary>A model whose size is known but that holds no device memory yet. Dispose without <see cref="Load(long?)"/> releases the host-side resources.</summary>
public interface IPreparedModel : IDisposable
{
    /// <summary>Memory needed per pool. The first entry is the primary device.</summary>
    public IReadOnlyList<MemoryRequirement> Requirements { get; }
    /// <summary>True when the model can be loaded into less than <see cref="Requirements"/> by moving layers to a fallback device (CPU).</summary>
    public bool CanOffload { get; }
    /// <summary>
    /// The least the primary device must hold when the model may shrink its caches to fit (a paged KV cache sized by default, not by
    /// the user); null when it cannot. When less than <see cref="Requirements"/>' first entry is free but at least this, the host
    /// loads it with the free memory as <see cref="Load(long?)"/>'s limit instead of refusing or offloading layers.
    /// </summary>
    public long? ShrinkableTo => null;
    /// <summary>
    /// Compiles and uploads the model. <paramref name="primaryLimit"/> caps what the primary device may hold (the rest must be
    /// offloaded or the load fails); null = no cap beyond the device's own budget.
    /// </summary>
    public LoadedModel Load(long? primaryLimit);
    /// <summary>
    /// Compiles and uploads the model like <see cref="Load(long?)"/>, abandoning the load when <paramref name="cancellationToken"/> is cancelled
    /// (between compilations, segments, kernels and weight uploads): it then throws <see cref="OperationCanceledException"/> after releasing
    /// what it allocated. The default checks the token only before it calls <see cref="Load(long?)"/>; loaders whose prepared model holds a
    /// cancellable model (the token given to <see cref="IHostedModelLoader.Prepare"/>) are cancelled during the load as well.
    /// </summary>
    /// <param name="primaryLimit">Caps what the primary device may hold, or null.</param>
    /// <param name="cancellationToken">Abandons the load.</param>
    public LoadedModel Load(long? primaryLimit, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Load(primaryLimit);
    }
}
