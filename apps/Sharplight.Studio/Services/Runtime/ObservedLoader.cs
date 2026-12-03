using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>Wraps a loader to learn about each instance it loads (the instance itself is passed through unchanged).</summary>
internal sealed class ObservedLoader(IHostedModelLoader inner, Action<LoadedModel> loaded) : IHostedModelLoader
{
    /// <inheritdoc/>
    public HostedModelKind Kind => inner.Kind;

    /// <inheritdoc/>
    public IPreparedModel Prepare(CancellationToken cancellationToken) => new ObservedPreparedModel(inner.Prepare(cancellationToken), loaded);
}
