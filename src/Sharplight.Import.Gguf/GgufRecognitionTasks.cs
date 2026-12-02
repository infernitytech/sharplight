using Sharplight.Models;

namespace Sharplight.Import.Gguf;

/// <summary>
/// Decoder-only OCR models among GGUF files (#969): GLM-OCR (ggml-org/GLM-OCR-GGUF) is a <c>glm4</c> text file with M-RoPE sections
/// (<c>glm4.rope.dimension_sections</c>, as GLM-4.1V's) whose <c>general.name</c> / <c>general.basename</c> / <c>general.finetune</c> or file name says "OCR"
/// (ggml-org's files carry no name, only the file name), and an <c>mmproj</c> of projector type <c>glm4v</c> beside it (GLM-OCR's tower: no position table,
/// query / key norms). The importer writes <see cref="OcrRecognitionTasks.GlmOcr"/> as <see cref="CanonicalKeys.RecognitionTasks"/> for such text files and
/// pairs them with that projector (<see cref="GgufImporter.FindCompanions"/>); hosts read <see cref="ForFile"/> before loading.
/// </summary>
public static class GgufRecognitionTasks
{
    /// <summary>The <c>clip.projector_type</c> of GLM-OCR's mmproj (shared with GLM-4.1V's).</summary>
    public const string GlmOcrProjectorType = "glm4v";

    /// <summary>
    /// The recognition tasks of the GGUF file <paramref name="path"/> as a loaded model would have them: GLM-OCR's when it is a GLM-OCR text file with its
    /// <c>glm4v</c> mmproj beside it (without the tower it reads no images), else empty (also for unreadable files).
    /// </summary>
    /// <param name="path">A <c>.gguf</c> file.</param>
    public static IReadOnlyList<string> ForFile(string path)
    {
        try
        {
            return File.Exists(path) && IsGlmOcr(path, GgufImporter.ReadMetadataPrefix(path)) && FindGlmOcrProjector(path) is not null
                ? [.. OcrRecognitionTasks.GlmOcr]
                : [];
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return [];
        }
    }

    /// <summary>The tasks the importer writes for a text file with metadata <paramref name="gguf"/>, empty for files that are no GLM-OCR text model.</summary>
    /// <param name="path">The file (its name is one of the signals).</param>
    /// <param name="gguf">The file's GGUF metadata (the start of it is enough: the general and architecture keys come before the tokenizer's).</param>
    internal static IReadOnlyList<string> ForMetadata(string path, IReadOnlyDictionary<string, object> gguf)
        => IsGlmOcr(path, gguf) ? [.. OcrRecognitionTasks.GlmOcr] : [];

    /// <summary>Whether the GGUF metadata <paramref name="gguf"/> of the file <paramref name="path"/> is GLM-OCR's text model (see the type's remarks).</summary>
    /// <param name="path">The file.</param>
    /// <param name="gguf">Its GGUF metadata.</param>
    internal static bool IsGlmOcr(string path, IReadOnlyDictionary<string, object> gguf)
    {
        if (gguf.GetValueOrDefault("general.architecture") as string != "glm4" || !gguf.ContainsKey("glm4.rope.dimension_sections"))
        {
            return false;
        }

        static bool SaysOcr(object? value) => value is string text && text.Contains("ocr", StringComparison.OrdinalIgnoreCase);
        return SaysOcr(gguf.GetValueOrDefault("general.name")) || SaysOcr(gguf.GetValueOrDefault("general.basename"))
               || SaysOcr(gguf.GetValueOrDefault("general.finetune")) || SaysOcr(Path.GetFileName(path));
    }

    /// <summary>The <c>glm4v</c> mmproj beside the text file <paramref name="path"/> (of several, the one whose name shares the longest prefix with it), or null.</summary>
    /// <param name="path">A GLM-OCR text GGUF.</param>
    internal static string? FindGlmOcrProjector(string path)
        => Path.GetDirectoryName(Path.GetFullPath(path)) is { } folder
            ? GgufImporter.FindProjector(folder, path, metadata => metadata.GetValueOrDefault("clip.projector_type") as string == GlmOcrProjectorType)
            : null;
}
