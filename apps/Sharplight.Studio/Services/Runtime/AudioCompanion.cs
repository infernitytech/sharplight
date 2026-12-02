using Sharplight.Vision;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>
/// The chat audio tower of a GGUF language model (MiniCPM-o's audio GGUF in an <c>audio/</c> folder or as <c>*audio*.gguf</c> beside the text GGUF):
/// found by the engine's importer (<see cref="IModelRuntime.FindCompanions"/>) and loaded as the <see cref="AuxiliaryRoles.Audio"/> auxiliary file.
/// </summary>
internal static class AudioCompanion
{
    /// <summary>The audio tower beside a text-generation GGUF file, or null (other files and kinds, no tower, unreadable folder).</summary>
    /// <param name="findCompanions">The importer's companion search (<see cref="IModelRuntime.FindCompanions"/>).</param>
    /// <param name="path">The model file.</param>
    /// <param name="kind">The model kind (<see cref="Sharplight.Models.ModelKinds"/>).</param>
    public static string? Find(Func<string, IReadOnlyDictionary<string, string>> findCompanions, string path, string kind)
    {
        if (kind != Sharplight.Models.ModelKinds.TextGeneration || !path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || !File.Exists(path))
        {
            return null;
        }

        return findCompanions(path).TryGetValue(AuxiliaryRoles.Audio, out var audio) ? audio : null;
    }

    /// <summary>
    /// <paramref name="auxiliary"/> with the audio tower added under <see cref="AuxiliaryRoles.Audio"/> (unless it names one already); unchanged
    /// when <paramref name="audio"/> is null.
    /// </summary>
    public static IReadOnlyList<(string Role, string Path)>? Add(IReadOnlyList<(string Role, string Path)>? auxiliary, string? audio)
    {
        if (audio is null || auxiliary?.Any(entry => entry.Role == AuxiliaryRoles.Audio) == true)
        {
            return auxiliary;
        }

        return [.. auxiliary ?? [], (AuxiliaryRoles.Audio, audio)];
    }
}
