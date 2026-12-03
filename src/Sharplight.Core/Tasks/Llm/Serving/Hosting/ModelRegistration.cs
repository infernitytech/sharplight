namespace Sharplight.Llm.Serving.Hosting;

/// <summary>Registration of a model under an API-visible name.</summary>
public sealed class ModelRegistration
{
    /// <summary>The name clients pass as <c>model</c> (unique per host).</summary>
    public required string Name { get; init; }
    /// <summary>How to load the model.</summary>
    public required IHostedModelLoader Loader { get; init; }
    /// <summary>
    /// Load on the first request instead of when the host starts (<see cref="ModelHost.LoadStartupModelsAsync"/> loads the models that are
    /// not lazy); the same switch as the hosting option <c>Lazy</c>.
    /// </summary>
    public bool Lazy { get; init; }
    /// <summary>Never evicted for memory and never unloaded when idle.</summary>
    public bool Pinned { get; init; }
    /// <summary>Overrides <see cref="ModelHostOptions.IdleTimeout"/> for this model.</summary>
    public TimeSpan? IdleTimeout { get; init; }
    /// <summary>Free text shown in listings.</summary>
    public string? Description { get; init; }
    /// <summary>The loader's model kind.</summary>
    public HostedModelKind Kind => Loader.Kind;
}
