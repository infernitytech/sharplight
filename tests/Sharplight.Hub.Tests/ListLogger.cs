using Microsoft.Extensions.Logging;

namespace Sharplight.Hub.Tests;

/// <summary>An <see cref="ILogger"/> that records the formatted messages and their levels.</summary>
internal sealed class ListLogger : ILogger
{
    /// <summary>The formatted messages, in order.</summary>
    public List<string> Lines { get; } = [];

    /// <summary>The levels of the messages, in order.</summary>
    public List<LogLevel> Levels { get; } = [];

    /// <inheritdoc/>
    public IDisposable? BeginScope<TState>(TState state)
        where TState : notnull => null;

    /// <inheritdoc/>
    public bool IsEnabled(LogLevel logLevel) => true;

    /// <inheritdoc/>
    public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
    {
        Lines.Add(formatter(state, exception));
        Levels.Add(logLevel);
    }
}
