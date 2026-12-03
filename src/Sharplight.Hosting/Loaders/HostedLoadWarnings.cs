using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Loaders;

/// <summary>
/// The load log of a hosted model whose host set none (<see cref="SharplightHostingOptions.ConfigureLoad"/> may set one): the engine's load messages
/// are dropped as before, except warnings the operator must see, such as a fragmented model file (#938), which go to the host's logger.
/// </summary>
internal static class HostedLoadWarnings
{
    /// <summary>A log for the load options of <paramref name="context"/>'s model, or null without a logger.</summary>
    public static Action<string>? For(HostedModelLoadContext context)
    {
        var logger = context.Services.GetService<ILoggerFactory>()?.CreateLogger<ModelHostManager>();
        if (logger is null)
        {
            return null;
        }

        string model = context.Settings.Name;
        return message =>
        {
            if (message.StartsWith(ModelFileFragmentation.WarningPrefix, StringComparison.Ordinal))
            {
                logger.LogWarning("{Model}: {Message}", model, message);
            }
        };
    }
}
