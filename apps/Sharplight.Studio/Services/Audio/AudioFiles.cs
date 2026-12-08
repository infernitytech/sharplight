using Sharplight.Studio.Services.Platform;

namespace Sharplight.Studio.Services.Audio;

/// <summary>The audio file types the audio, speech and video pages read.</summary>
internal static class AudioFiles
{
    /// <summary>The file extensions the pages accept.</summary>
    public static IReadOnlyList<string> Extensions { get; } = [".wav", ".flac", ".mp3", ".ogg", ".oga", ".opus"];

    /// <summary>The filter of the file picker.</summary>
    public static FileFilter Filter { get; } = new("Audio files", [.. Extensions.Select(extension => "*" + extension)]);
}
