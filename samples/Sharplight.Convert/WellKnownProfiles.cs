using System.Reflection;
using Sharplight.Runtime;
using Sharplight.Samples;

namespace Sharplight.Convert;

/// <summary>
/// Device profiles that ship with the tool (embedded <c>Profiles/&lt;name&gt;.json</c>), so <c>precompile --profile &lt;name&gt;</c>
/// works without exporting a profile first. Each was exported from a real device with <c>profile</c> (see the README). Profiles of
/// known device models (<see cref="IKnownDeviceCatalog"/>, e.g. <c>cuda:rtx-4090</c>) are built by their provider instead.
/// </summary>
internal static class WellKnownProfiles
{
    private const string ResourcePrefix = "Profiles.";
    private const string ResourceSuffix = ".json";

    private static readonly Assembly s_assembly = typeof(WellKnownProfiles).Assembly;

    /// <summary>Names of the shipped profiles, sorted.</summary>
    public static IReadOnlyList<string> Names { get; } = [.. s_assembly.GetManifestResourceNames()
        .Where(n => n.StartsWith(ResourcePrefix, StringComparison.Ordinal) && n.EndsWith(ResourceSuffix, StringComparison.Ordinal))
        .Select(n => n[ResourcePrefix.Length..^ResourceSuffix.Length])
        .Order(StringComparer.Ordinal)];

    /// <summary>The shipped profile <paramref name="name"/>.</summary>
    public static DeviceProfile Get(string name)
    {
        using var stream = s_assembly.GetManifestResourceStream(ResourcePrefix + name + ResourceSuffix)
            ?? throw new SampleException($"Unknown device profile '{name}'; well-known profiles: {string.Join(", ", Names)}.", ExitCodes.InvalidInput);
        using var reader = new StreamReader(stream);
        return DeviceProfile.FromJson(reader.ReadToEnd());
    }

    /// <summary>
    /// Reads <paramref name="fileOrName"/> as a profile file when it exists, else as a known device model <c>provider:model</c> (e.g.
    /// <c>cuda:rtx-4090</c>, built by the provider with the default target machine, <see cref="CreateKnown"/>), else as a well-known
    /// profile name.
    /// </summary>
    /// <exception cref="SampleException">None of these.</exception>
    public static DeviceProfile Resolve(string fileOrName, ExecutionProviderCatalog providers)
    {
        if (!File.Exists(fileOrName))
        {
            return fileOrName.Contains(':', StringComparison.Ordinal) ? CreateKnown(fileOrName, new KnownDeviceOptions(), providers) : Get(fileOrName);
        }

        try
        {
            return DeviceProfile.Load(fileOrName);
        }
        catch (InvalidDataException error)
        {
            throw new SampleException($"{fileOrName}: {error.Message}", ExitCodes.InvalidInput);
        }
    }

    /// <summary>The profile of the known device model <paramref name="qualifiedId"/> (<c>provider:model</c>) on the target machine <paramref name="options"/>.</summary>
    /// <exception cref="SampleException">Not a known model, or the provider rejects the options.</exception>
    public static DeviceProfile CreateKnown(string qualifiedId, KnownDeviceOptions options, ExecutionProviderCatalog providers)
    {
        int separator = qualifiedId.IndexOf(':', StringComparison.Ordinal);
        string provider = separator > 0 ? qualifiedId[..separator] : "";
        string id = qualifiedId[(separator + 1)..];
        try
        {
            if (providers.TryCreateKnownProfile(provider, id, options, out var profile))
            {
                return profile;
            }
        }
        catch (ArgumentException error)
        {
            string message = error.ParamName is null ? error.Message : error.Message.Replace($" (Parameter '{error.ParamName}')", "", StringComparison.Ordinal);
            throw new SampleException($"{qualifiedId}: {message}", ExitCodes.InvalidInput);
        }

        var known = providers.KnownDevices();
        throw new SampleException($"Unknown device model '{qualifiedId}'; known models (profile --list): "
            + (known.Count == 0 ? "none" : string.Join(", ", known.Select(d => d.QualifiedId))) + ".", ExitCodes.InvalidInput);
    }
}
