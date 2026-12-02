using Sharplight.Vision;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>Finds and replaces the ControlNet among a model's auxiliary sources (role <see cref="AuxiliaryRoles.ControlNet"/>, one per model).</summary>
internal static class ControlNetRoles
{
    /// <summary>The ControlNet file or folder among the auxiliary sources, or null.</summary>
    /// <param name="auxiliary">Auxiliary sources by role.</param>
    public static string? Of(IEnumerable<(string Role, string Path)> auxiliary)
        => auxiliary.Where(entry => entry.Role == AuxiliaryRoles.ControlNet).Select(entry => entry.Path).FirstOrDefault();

    /// <summary>The auxiliary sources other than the ControlNet.</summary>
    /// <param name="auxiliary">Auxiliary sources by role.</param>
    public static IReadOnlyList<(string Role, string Path)> Without(IEnumerable<(string Role, string Path)> auxiliary)
        => [.. auxiliary.Where(entry => entry.Role != AuxiliaryRoles.ControlNet)];

    /// <summary>The auxiliary entry of a ControlNet: none for an empty path.</summary>
    /// <param name="path">The ControlNet file or folder, or empty / null for none.</param>
    public static IReadOnlyList<(string Role, string Path)> ToAuxiliary(string? path)
        => string.IsNullOrWhiteSpace(path) ? [] : [(AuxiliaryRoles.ControlNet, path.Trim())];
}
