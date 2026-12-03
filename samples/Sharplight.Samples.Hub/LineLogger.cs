using Microsoft.Extensions.Logging;

namespace Sharplight.Samples.Hub;

/// <summary>An <see cref="ILogger"/> that passes each formatted message to a line writer (the console, or the pull progress printer).</summary>
/// <param name="write">Receives one line per log entry.</param>
internal sealed class LineLogger(Action<string> write) : ILogger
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
            write(formatter(state, exception));
        }
    }
}
