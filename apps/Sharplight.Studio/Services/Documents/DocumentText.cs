namespace Sharplight.Studio.Services.Documents;

/// <summary>Reads text files for the text-based <see cref="IDocumentFormat"/>s.</summary>
internal static class DocumentText
{
    /// <summary>Largest text file read (bigger files would not fit any context anyway).</summary>
    public const long MaxBytes = 16L << 20;

    /// <summary>The file's text.</summary>
    /// <exception cref="NotSupportedException">The file is larger than <see cref="MaxBytes"/>.</exception>
    public static string Read(string path)
    {
        if (new FileInfo(path).Length > MaxBytes)
        {
            throw new NotSupportedException($"'{Path.GetFileName(path)}' is larger than {MaxBytes >> 20} MB.");
        }

        return File.ReadAllText(path);
    }
}
