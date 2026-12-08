using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>
/// The log-mel front end of Gemma 4 E2B / E4B's audio conformer (llama.cpp's <c>mtmd_audio_preprocessor_gemma4a</c>, transformers'
/// <c>Gemma4AudioFeatureExtractor</c>): 16 kHz mono in frames of <see cref="FftSize"/> samples every <see cref="HopLength"/> samples, a periodic Hann window of
/// <see cref="WindowLength"/> samples (20 ms) at the start of each frame (the rest zero), the magnitude spectrum, an HTK mel filter bank (0 … 8 kHz, no area
/// normalization) and ln(mel + 0.001) as transformers computes it (llama.cpp's ln(max(mel, 0.001)) differs by up to 0.69 in quiet frames, 2.6e-2 relative
/// rms in the tower's rows on jfk.wav, #2379), no normalization. A segment is padded semicausally: <see cref="WindowLength"/> / 2 zeros before the samples,
/// zeros after, and has <c>(samples + 160 − 321) / 160 + 1</c> frames (torch's <c>unfold</c> of the padded waveform). Thread-safe.
/// </summary>
internal sealed class Gemma4AudioFeatures
{
    /// <summary>The FFT size.</summary>
    public const int FftSize = 512;

    /// <summary>The window length (20 ms at 16 kHz).</summary>
    public const int WindowLength = 320;

    /// <summary>The hop between frames (10 ms).</summary>
    public const int HopLength = 160;

    private const float MelFloor = 0.001f;

    private readonly float[] _filters;
    private readonly double[] _window;
    private readonly FourierTransform _transform = new(FftSize);

    /// <summary>Creates the front end.</summary>
    /// <param name="melBins">The mel channels (128).</param>
    /// <param name="sampleRate">The sample rate (16000).</param>
    public Gemma4AudioFeatures(int melBins, int sampleRate)
    {
        MelBins = melBins;
        _filters = HtkMelFilterBank.Create(melBins, FftSize, sampleRate);
        _window = new double[FftSize];
        for (int i = 0; i < WindowLength; i++)
        {
            _window[i] = 0.5f - (0.5f * MathF.Cos(2f * MathF.PI * i / WindowLength));
        }
    }

    /// <summary>The mel channels.</summary>
    public int MelBins { get; }

    /// <summary>The log-mel frames of a segment of <paramref name="samples"/> samples (0 when it is too short for one).</summary>
    /// <param name="samples">The segment's samples.</param>
    public static int FrameCount(int samples) => samples <= 0 ? 0 : Math.Max(0, ((samples + (WindowLength / 2) - (WindowLength + 1)) / HopLength) + 1);

    /// <summary>The features of a segment, [<see cref="FrameCount"/>, <see cref="MelBins"/>] time-major.</summary>
    /// <param name="samples">The segment's mono samples.</param>
    public float[] Extract(ReadOnlySpan<float> samples)
    {
        int frames = FrameCount(samples.Length);
        int bins = (FftSize / 2) + 1;
        var result = new float[(long)frames * MelBins];
        if (frames == 0)
        {
            return result;
        }

        int padLeft = WindowLength / 2;
        int needed = ((frames - 1) * HopLength) + FftSize;
        var padded = new float[Math.Max(needed, samples.Length + padLeft)];
        samples.CopyTo(padded.AsSpan(padLeft));
        var frame = new double[FftSize];
        var real = new double[FftSize];
        var imaginary = new double[FftSize];
        var scratch = new double[2 * FftSize];
        var magnitude = new double[bins];
        for (int t = 0; t < frames; t++)
        {
            for (int j = 0; j < FftSize; j++)
            {
                frame[j] = _window[j] * padded[(t * HopLength) + j];
            }

            _transform.Forward(frame, real, imaginary, scratch);
            for (int k = 0; k < bins; k++)
            {
                magnitude[k] = Math.Sqrt((real[k] * real[k]) + (imaginary[k] * imaginary[k]));
            }

            for (int m = 0; m < MelBins; m++)
            {
                double sum = 0;
                var filter = _filters.AsSpan(m * bins, bins);
                for (int k = 0; k < bins; k++)
                {
                    sum += magnitude[k] * filter[k];
                }

                result[((long)t * MelBins) + m] = (float)Math.Log(sum + MelFloor);
            }
        }

        return result;
    }
}
