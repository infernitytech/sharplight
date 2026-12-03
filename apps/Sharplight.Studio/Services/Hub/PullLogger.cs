using Microsoft.Extensions.Logging;

namespace Sharplight.Studio.Services.Hub;

/// <summary>An <see cref="ILogger"/> that hands each formatted message of the puller to <see cref="PullProgressTracker.Log"/>.</summary>
/// <param name="tracker">Turns the messages into pull updates.</param>
internal sealed class PullLogger(PullProgressTracker tracker) : ILogger
{
    /// <inheritdoc/>
    public IDisposable? BeginScope<TState>(TState state)
        where TState : notnull => null;

    /// <inheritdoc/>
    public bool IsEnabled(LogLevel logLevel) => logLevel is not LogLevel.None;

    /// <inheritdoc/>
    public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
    {
        ArgumentNullException.ThrowIfNull(formatter);
        if (IsEnabled(logLevel))
        {
            tracker.Log(formatter(state, exception));
        }
    }
}
