using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Threading;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>
/// The load status of one hosted model (<see cref="EngineLoadedModel"/>, <see cref="EngineTaskModel"/>): folds the engine's log lines and
/// progress reports into a <see cref="LoadStatus"/> and tells the listener and the runtime about it. The engine reports per kernel and per
/// uploaded tensor, so they hear about it at most about 15 times a second (the latest status), and at once when the load is done.
/// </summary>
internal sealed class LoadStatusPublisher : IDisposable
{
    private readonly Action _changed;
    private readonly UpdateThrottle _publish;
    private LoadProgressTracker _tracker = new();

    /// <param name="changed">Raises the runtime's models-changed notification.</param>
    public LoadStatusPublisher(Action changed)
    {
        _changed = changed;
        _publish = new UpdateThrottle(PublishNow);
    }

    /// <summary>The latest status; null when no load is shown.</summary>
    public LoadStatus? Status { get; private set; }

    /// <summary>Receives load progress while a load waits for the model.</summary>
    public IProgress<LoadStatus>? Listener { get; set; }

    /// <summary>Structured progress arrived since the last <see cref="Clear"/>, so log lines are no longer shown.</summary>
    public bool HasProgress { get; private set; }

    /// <summary>Shows a load log line.</summary>
    public void Message(string message) => Publish(LoadStatus.Message(message));

    /// <summary>Shows a structured progress report of the engine.</summary>
    public void Progress(Sharplight.Runtime.LoadProgress progress)
    {
        HasProgress = true;
        Publish(_tracker.Report(progress));
    }

    /// <summary>Forgets the status and the progress of the last load.</summary>
    public void Clear()
    {
        Status = null;
        _tracker = new LoadProgressTracker();
        HasProgress = false;
    }

    /// <summary>Clears the status when the instance is gone (the model is not ready, busy or loading).</summary>
    public void OnHostChanged(ResidentState state)
    {
        if (state is ResidentState.Ready or ResidentState.Busy or ResidentState.Loading)
        {
            return;
        }

        Clear();
    }

    /// <inheritdoc/>
    public void Dispose() => _publish.Dispose();

    private void Publish(LoadStatus status)
    {
        Status = status;
        _publish.Request();
        if (status.IsDone)
        {
            _publish.Flush();
        }
    }

    private void PublishNow()
    {
        if (Status is { } status)
        {
            Listener?.Report(status);
        }

        _changed();
    }
}
