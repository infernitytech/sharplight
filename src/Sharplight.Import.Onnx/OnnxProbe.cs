using Sharplight.Models;

namespace Sharplight.Import.Onnx;

/// <summary>
/// The <c>CanOpen</c> test of importers that claim particular ONNX exports (Silero VAD, Ultralytics) above the generic ONNX importer (#1533):
/// open the file's weights and ask whether they are the export's.
/// </summary>
internal static class OnnxProbe
{
    /// <summary>
    /// Whether <paramref name="path"/> is an existing <c>.onnx</c> file of at most <paramref name="maxBytes"/> bytes whose opened source
    /// <paramref name="accept"/> accepts; a file that fails to open (malformed, unsupported, unreadable) is not accepted. The source is disposed.
    /// </summary>
    /// <param name="path">The file.</param>
    /// <param name="maxBytes">The largest file worth opening for this check.</param>
    /// <param name="accept">Tests the opened source (usually its weight names).</param>
    public static bool TryProbe(string path, long maxBytes, Func<ModelSource, bool> accept)
    {
        ArgumentNullException.ThrowIfNull(accept);
        if (!File.Exists(path) || !path.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase) || new FileInfo(path).Length > maxBytes)
        {
            return false;
        }

        try
        {
            var source = OnnxImporter.Open(path);
            try
            {
                return accept(source);
            }
            finally
            {
                source.DisposeResources();
            }
        }
        catch (Exception ex) when (ex is InvalidDataException or NotSupportedException or IOException)
        {
            return false;
        }
    }
}
