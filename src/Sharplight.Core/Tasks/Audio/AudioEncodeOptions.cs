namespace Sharplight.Audio;

/// <summary>Settings for <see cref="IAudioFileEncoder"/>.</summary>
public sealed record AudioEncodeOptions
{
    /// <summary>The output format. Default: 16-bit WAV.</summary>
    public AudioEncodingFormat Format { get; init; } = AudioEncodingFormat.WavPcm16;

    /// <summary>
    /// Target bit rate in kbit/s for lossy formats (as <c>VideoEncodeOptions.BitrateKilobitsPerSecond</c>), or <see langword="null"/> for the encoder's
    /// default (64 kbit/s per channel for Opus). Ignored by lossless formats.
    /// </summary>
    public int? BitrateKilobitsPerSecond { get; init; }
}
