using Microsoft.Extensions.Logging;

namespace Sharplight.FeedTool;

/// <summary>An <see cref="ILogger"/> that passes each formatted message (and the exception's message) to a line writer: the tool's console output.</summary>
/// <param name="write">Receives one line per log entry.</param>
internal sealed class LineLogger(Action<string> write) : ILogger
{
    /// <summary>Writes to standard output.</summary>
    public static LineLogger Console { get; } = new(System.Console.WriteLine);

    /// <inheritdoc />
    public IDisposable? BeginScope<TState>(TState state)
        where TState : notnull => null;

    /// <inheritdoc />
    public bool IsEnabled(LogLevel logLevel) => logLevel != LogLevel.None;

    /// <inheritdoc />
    public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
    {
        ArgumentNullException.ThrowIfNull(formatter);
        if (!IsEnabled(logLevel))
        {
            return;
        }

        var message = formatter(state, exception);
        write(exception is null ? message : $"{message}: {exception.Message}");
    }
}
