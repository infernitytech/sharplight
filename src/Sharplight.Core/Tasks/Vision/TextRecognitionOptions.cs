namespace Sharplight.Vision;

/// <summary>Per-request settings of <see cref="ITextRecognizer"/>.</summary>
public sealed record TextRecognitionOptions
{
    /// <summary>The most tokens the decoder generates (the text of one image). <see langword="null"/> for the default (128).</summary>
    public int? MaxTokens { get; init; }

    /// <summary>The value a <see langword="null"/> <see cref="MaxTokens"/> resolves to.</summary>
    internal const int DefaultMaxTokens = 128;

    /// <summary>
    /// The mode (task prompt) of a model that is prompted (Florence-2: <c>&lt;OCR&gt;</c>, <c>&lt;CAPTION&gt;</c>, <c>&lt;DETAILED_CAPTION&gt;</c>, <c>&lt;OD&gt;</c>, ... the names
    /// <see cref="ITextRecognizer.Modes"/> lists); <see langword="null"/> selects the first mode. Models without prompts ignore it.
    /// </summary>
    public string? Mode { get; init; }

    /// <summary>The text a mode refers to (the caption to ground, the phrase to locate); <see langword="null"/> for modes without input.</summary>
    public string? Input { get; init; }
}
