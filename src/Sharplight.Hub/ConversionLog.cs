using Microsoft.Extensions.Logging;

namespace Sharplight.Hub;

/// <summary>Adapts an <see cref="ILogger"/> to the message callback of the model converter.</summary>
internal static class ConversionLog
{
    /// <summary>A callback that logs each message at <c>Information</c> level, or <see langword="null"/> when there is no logger.</summary>
    /// <param name="logger">The logger, or <see langword="null"/>.</param>
    public static Action<string>? For(ILogger? logger) =>
        logger is null ? null : message => logger.LogInformation("{Message}", message);
}
