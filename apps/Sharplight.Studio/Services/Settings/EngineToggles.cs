using Microsoft.Extensions.Logging;
using Sharplight.Runtime;
using Sharplight.Studio.Models;

namespace Sharplight.Studio.Services.Settings;

/// <summary>Sets the engine feature toggles of the settings at startup.</summary>
internal static class EngineToggles
{
    /// <summary>
    /// Sets every toggle of <see cref="AppSettings.FeatureToggles"/> for the process; call it before the engine's services exist. An entry
    /// that cannot be set is logged and left out, so a bad settings file never keeps Studio from starting.
    /// </summary>
    /// <param name="settings">The settings.</param>
    /// <param name="log">Receives one line per toggle.</param>
    public static void Apply(AppSettings settings, ILogger log)
    {
        foreach (var (name, value) in settings.FeatureToggles ?? new Dictionary<string, string>())
        {
            if (!FeatureToggles.IsValidName(name) || value is null)
            {
                log.LogWarning("Engine toggle '{Name}' of the settings is not valid; ignored", name);
                continue;
            }

            try
            {
                FeatureToggles.Set(name, value);
                log.LogInformation("Engine toggle {Name}={Value} (settings)", FeatureToggles.ParseAssignment(name + "=").Key, value);
            }
            catch (InvalidOperationException error)
            {
                log.LogWarning("Engine toggle {Name} of the settings was not set: {Reason}", name, error.Message);
            }
        }
    }
}
