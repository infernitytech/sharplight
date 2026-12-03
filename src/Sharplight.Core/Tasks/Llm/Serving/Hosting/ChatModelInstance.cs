using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>A loaded chat model: weights on the devices, a batch decoder, its own scheduler thread (<see cref="Engine"/>) and chat layer.</summary>
internal sealed class ChatModelInstance : LoadedModel, IChatModel
{
    private readonly LlmModel? _model;
    private readonly bool _ownsEngine;
    /// <inheritdoc/>
    public InferenceEngine Engine { get; }
    /// <inheritdoc/>
    public ModelService Service { get; }
    private readonly long _resident;
    private int _disposed;

    internal ChatModelInstance(LlmModel? model, InferenceEngine engine, ModelService service, long resident, bool ownsEngine = true)
    {
        _model = model;
        Engine = engine;
        Service = service;
        _resident = resident;
        _ownsEngine = ownsEngine;
    }

    /// <summary>Wraps a service built elsewhere (the caller keeps ownership of its engine and model).</summary>
    internal static ChatModelInstance Wrap(ModelService service) => new(null, service.Engine, service, 0, ownsEngine: false);

    /// <inheritdoc/>
    public override HostedModelKind Kind => HostedModelKind.Chat;
    /// <inheritdoc/>
    public override long ResidentBytes => _resident;
    /// <inheritdoc/>
    public override bool IsIdle
    {
        get
        {
            var metrics = Engine.GetMetrics();
            return metrics.ActiveSequences == 0 && metrics.QueueDepth == 0;
        }
    }

    /// <inheritdoc/>
    public override Task<bool> DrainAsync(TimeSpan timeout, CancellationToken cancellationToken = default) => Engine.DrainAsync(timeout, cancellationToken);
    /// <inheritdoc/>
    public LlmModel? Model => _model;

    /// <inheritdoc/>
    public override Runtime.DeviceLostException? DeviceLost => Engine.DeviceLost;

    /// <inheritdoc/>
    public override Runtime.Experts.ExpertStore? DiskExperts => _model?.DiskExperts is { IsActive: true } store ? store : null;

    /// <inheritdoc/>
    public override Runtime.ModelLoadStatistics? LoadStatistics => _model?.LoadStatistics;

    /// <summary>The model's own voice the instance owns (<see cref="ModelServiceOptions.SpeechOutput"/>), or null.</summary>
    internal IDisposable? Speech { get; init; }

    /// <summary>Disposes the engine (and with it the decoder) and the model when this instance owns them; only the first call does.</summary>
    public override void Dispose()
    {
        if (!_ownsEngine || Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        Speech?.Dispose();
        Engine.Dispose();   // stops the scheduler thread and disposes the decoder (device memory) and the image / audio prompts
        _model?.Dispose();
    }
}
