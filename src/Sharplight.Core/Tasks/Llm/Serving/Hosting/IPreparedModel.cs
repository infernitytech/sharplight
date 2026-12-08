namespace Sharplight.Llm.Serving.Hosting;

/// <summary>A model whose size is known but that holds no device memory yet. Dispose without <see cref="Load"/> releases the host-side resources.</summary>
public interface IPreparedModel : IDisposable
{
    /// <summary>Memory needed per pool. The first entry is the primary device.</summary>
    public IReadOnlyList<MemoryRequirement> Requirements { get; }
    /// <summary>True when the model can be loaded into less than <see cref="Requirements"/> by moving layers to a fallback device (CPU).</summary>
    public bool CanOffload { get; }
    /// <summary>
    /// The least the primary device must hold when the model may shrink its caches to fit (a paged KV cache sized by default, not by
    /// the user); null when it cannot. When less than <see cref="Requirements"/>' first entry is free but at least this, the host
    /// loads it with the free memory as <see cref="Load"/>'s limit instead of refusing or offloading layers.
    /// </summary>
    public long? ShrinkableTo => null;
    /// <summary>
    /// Device memory every compilation of an unlimited <see cref="Load"/> keeps free on its devices beyond what it places (the load's
    /// <see cref="Runtime.PlacementOptions.DeviceReserveBytes"/>: <see cref="Tasks.TaskLoadOptions.DeviceReserveBytes"/>, else
    /// <see cref="Runtime.PlacementOptions.DefaultReserveFor"/> of its devices), or 0 when it keeps none. <see cref="ModelHost"/> admits a load
    /// without a limit only when its requirement fits with at least this much free in every pool, whatever <see cref="ModelHostOptions.ReserveBytes"/>
    /// says, so a model the placement would refuse midway (a tower compiled after the decoders) is refused or makes room up front (#2414).
    /// Defaults to 0.
    /// </summary>
    public long PlacementReserveBytes => 0;
    /// <summary>
    /// Compiles and uploads the model. <paramref name="primaryLimit"/> caps what the primary device may hold (the rest must be offloaded or the
    /// load fails); null = no cap beyond the device's own budget. <paramref name="cancellationToken"/> abandons the load (between compilations,
    /// segments, kernels and weight uploads): it then throws <see cref="OperationCanceledException"/> after releasing what it allocated. The host
    /// passes the token it gave <see cref="IHostedModelLoader.Prepare"/>.
    /// </summary>
    /// <param name="primaryLimit">Caps what the primary device may hold, or null.</param>
    /// <param name="cancellationToken">Abandons the load.</param>
    /// <returns>The loaded model, which owns its device memory.</returns>
    public LoadedModel Load(long? primaryLimit, CancellationToken cancellationToken = default);
}
