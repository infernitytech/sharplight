namespace Sharplight.Audio;

/// <summary>The built-in <see cref="IAudioFileEncoder"/>: WAV only (<see cref="WavFile"/>). Used when no native encoder is registered.</summary>
internal sealed class WavAudioFileEncoder : IAudioFileEncoder
{
    /// <inheritdoc />
    public bool SupportsFormat(AudioEncodingFormat format) => WavFile.Supports(format);

    /// <inheritdoc />
    public byte[] Encode(AudioBuffer audio, AudioEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(audio);
        using var stream = new MemoryStream();
        WavFile.Write(stream, audio, WavFormat(options));
        return stream.ToArray();
    }

    /// <inheritdoc />
    public void Save(AudioBuffer audio, string path, AudioEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(audio);
        WavFile.Write(path, audio, WavFormat(options));
    }

    private static AudioEncodingFormat WavFormat(AudioEncodeOptions? options)
    {
        var format = options?.Format ?? AudioEncodingFormat.WavPcm16;
        return WavFile.Supports(format)
            ? format
            : throw new NotSupportedException($"The built-in encoder cannot write {format}; register Sharplight.Audio (services.AddSharplightAudio()).");
    }
}
