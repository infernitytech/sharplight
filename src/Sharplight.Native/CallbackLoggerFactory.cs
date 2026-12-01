using Microsoft.Extensions.Logging;

namespace Sharplight.Native;

/// <summary>The engine container's logging: every logger writes to the engine's <see cref="LogSink"/>.</summary>
internal sealed class CallbackLoggerFactory(LogSink sink) : ILoggerFactory
{
    public ILogger CreateLogger(string categoryName) => new CallbackLogger(sink, categoryName);

    public void AddProvider(ILoggerProvider provider) => throw new NotSupportedException();

    public void Dispose()
    {
    }
}
