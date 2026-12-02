using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The recognition tasks (<see cref="CanonicalKeys.RecognitionTasks"/>: <c>name=prompt</c> entries, the default first) the importer writes for the
/// decoder-only OCR checkpoints: GLM-OCR (<c>glm_ocr</c>) and GOT-OCR 2.0 (<c>got_ocr2</c>). Hosts read them from a checkpoint folder before loading it.
/// </summary>
public static class HfRecognitionTasks
{
    /// <summary>GLM-OCR's model card prompts (the image comes first in the user turn).</summary>
    internal static readonly string[] GlmOcr = ["text=Text Recognition:", "formula=Formula Recognition:", "table=Table Recognition:"];

    /// <summary>GotOcr2Processor's queries: an empty box string, then " OCR", " with format" for format=True, ": ".</summary>
    internal static readonly string[] GotOcr2 = ["text= OCR: ", "format= OCR with format: "];

    /// <summary>
    /// The tasks of a config.json <c>model_type</c>; empty for models that are no decoder-only OCR models and for the text-only <c>glm_ocr_text</c>
    /// (the importer writes its tasks too, but without a vision tower it reads no images).
    /// </summary>
    /// <param name="modelType">The Hugging Face model type.</param>
    public static IReadOnlyList<string> ForModelType(string? modelType) => modelType switch
    {
        "glm_ocr" => [.. GlmOcr],
        "got_ocr2" => [.. GotOcr2],
        _ => [],
    };

    /// <summary>The tasks of the checkpoint folder <paramref name="directory"/> (by its config.json); empty when it has none or the config is unreadable.</summary>
    /// <param name="directory">A Hugging Face checkpoint folder.</param>
    public static IReadOnlyList<string> ForFolder(string directory)
    {
        string config = Path.Combine(directory, "config.json");
        if (!File.Exists(config))
        {
            return [];
        }

        try
        {
            using var document = JsonDocument.Parse(File.ReadAllBytes(config));
            return document.RootElement.ValueKind == JsonValueKind.Object && document.RootElement.TryGetProperty("model_type", out var type)
                   && type.ValueKind == JsonValueKind.String
                ? ForModelType(type.GetString())
                : [];
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException)
        {
            return [];
        }
    }
}
