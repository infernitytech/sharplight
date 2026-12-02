namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// A recording attached to a message: encoded file bytes (OpenAI's <c>input_audio</c>: base64 data with a <c>format</c>) or already decoded samples.
/// <see cref="ModelService"/> decodes WAV itself; other formats need <see cref="ModelServiceOptions.AudioDecoder"/>.
/// </summary>
/// <param name="Bytes">Encoded audio file contents (WAV, ...); empty when <see cref="Samples"/> is given.</param>
/// <param name="Format">The file format, for example <c>wav</c> or <c>mp3</c> (OpenAI's names), or a MIME type such as <c>audio/wav</c>.</param>
public sealed record AudioData(ReadOnlyMemory<byte> Bytes, string? Format)
{
    /// <summary>Decoded samples (any rate and channel count); they win over <see cref="Bytes"/>.</summary>
    public Audio.AudioBuffer? Samples { get; init; }

    /// <summary>A recording given as decoded samples.</summary>
    /// <param name="samples">The samples.</param>
    public static AudioData FromSamples(Audio.AudioBuffer samples)
    {
        ArgumentNullException.ThrowIfNull(samples);
        return new AudioData(ReadOnlyMemory<byte>.Empty, null) { Samples = samples };
    }
}
