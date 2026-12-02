namespace Sharplight.Audio;

/// <summary>The settings of the chroma feature extractor of the MusicGen melody models (<see cref="MelodyChroma"/>).</summary>
/// <param name="SampleRate">The sample rate the melody is resampled to.</param>
/// <param name="FftSize">The STFT size (and window length).</param>
/// <param name="HopLength">The STFT hop.</param>
/// <param name="Bins">Chroma bins (pitch classes).</param>
/// <param name="MaxSamples">The melody is cut to this many samples (30 s).</param>
internal sealed record MelodyChromaSettings(int SampleRate, int FftSize, int HopLength, int Bins, int MaxSamples);
