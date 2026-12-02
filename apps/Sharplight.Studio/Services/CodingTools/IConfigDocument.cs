namespace Sharplight.Studio.Services.CodingTools;

/// <summary>
/// A tool's configuration file opened for edits by key. Values are raw text in the file's own syntax (JSON or TOML), so the service can
/// record and compare them without knowing the format; null means the key is absent.
/// </summary>
internal interface IConfigDocument
{
    /// <summary>The raw value of <paramref name="key"/>, or null when the file does not have it.</summary>
    public string? Get(string key);

    /// <summary>Sets <paramref name="key"/> to <paramref name="raw"/>, or removes it when null.</summary>
    public void Set(string key, string? raw);

    /// <summary>Nothing but whitespace and comments is left.</summary>
    public bool IsEmpty { get; }

    /// <summary>The file's text.</summary>
    public string Text { get; }
}
