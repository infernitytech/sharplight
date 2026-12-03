namespace Sharplight.Models;

/// <summary>
/// The recognition tasks (<see cref="CanonicalKeys.RecognitionTasks"/>: <c>name=prompt</c> entries, the default first) of the decoder-only OCR models, shared by the
/// importers of every format that carries them: GLM-OCR (HF <c>glm_ocr</c>, GGUF <c>glm4</c> files of GLM-OCR) and GOT-OCR 2.0 (<c>got_ocr2</c>).
/// </summary>
internal static class OcrRecognitionTasks
{
    /// <summary>GLM-OCR's model card prompts (the image comes first in the user turn).</summary>
    public static IReadOnlyList<string> GlmOcr { get; } = ["text=Text Recognition:", "formula=Formula Recognition:", "table=Table Recognition:"];

    /// <summary>GotOcr2Processor's queries: an empty box string, then " OCR", " with format" for format=True, ": ".</summary>
    public static IReadOnlyList<string> GotOcr2 { get; } = ["text= OCR: ", "format= OCR with format: "];
}
