namespace Sharplight.Speech.Normalization;

/// <summary>
/// The <see cref="TextNormalizers.Default"/> sentinel: synthesizers replace it by the built-in normalizer of the request's language; called directly it
/// normalizes with the built-in normalizer of the text's script (English for alphabetic text).
/// </summary>
internal sealed class ScriptTextNormalizer : ITextNormalizer
{
    /// <inheritdoc />
    public string Language => "";

    /// <inheritdoc />
    public string Normalize(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return TextNormalizers.For(TextNormalizers.Detect(text)).Normalize(text);
    }
}
