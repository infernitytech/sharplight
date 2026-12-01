using Microsoft.Extensions.Logging;

namespace Sharplight.Native;

/// <summary>A logger of one category that writes to a <see cref="LogSink"/>.</summary>
internal sealed class CallbackLogger(LogSink sink, string category) : ILogger
{
    public IDisposable? BeginScope<TState>(TState state)
        where TState : notnull
        => null;

    public bool IsEnabled(LogLevel logLevel) => sink.IsEnabled(logLevel);

    public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
    {
        if (!IsEnabled(logLevel))
        {
            return;
        }

        var message = formatter(state, exception);
        sink.Write(logLevel, category, exception is null ? message : $"{message}{(message.Length > 0 ? ": " : "")}{exception}");
    }
}
