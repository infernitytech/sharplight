namespace Sharplight.Speech.Normalization;

/// <summary>The <see cref="TextNormalizers.None"/> sentinel: returns the text unchanged.</summary>
internal sealed class PassThroughTextNormalizer : ITextNormalizer
{
    /// <inheritdoc />
    public string Language => "";

    /// <inheritdoc />
    public string Normalize(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return text;
    }
}
