namespace Sharplight.Studio.Services.Storage;

/// <summary>File operations whose failure is harmless (a leftover temporary file or recording).</summary>
internal static class BestEffortFile
{
    /// <summary>Deletes <paramref name="path"/>; an I/O or access error leaves the file where it is.</summary>
    /// <param name="path">The file.</param>
    public static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            // Left behind: the callers treat a leftover file as harmless.
        }
    }
}
