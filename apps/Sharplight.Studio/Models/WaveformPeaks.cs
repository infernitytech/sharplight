using Sharplight.Audio;

namespace Sharplight.Studio.Models;

/// <summary>The outline a player draws as its timeline: the loudest sample of each stretch of the audio.</summary>
internal static class WaveformPeaks
{
    /// <summary>
    /// The absolute peak of each of <paramref name="count"/> equal stretches of <paramref name="audio"/> (all channels), scaled so the
    /// loudest is 1 (quiet clips still show their shape); fewer values when the audio has fewer frames, empty when it has none.
    /// </summary>
    /// <param name="audio">The audio.</param>
    /// <param name="count">The number of stretches.</param>
    public static float[] Of(AudioBuffer audio, int count)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        int frames = audio.FrameCount;
        count = Math.Min(count, frames);
        var peaks = new float[count];
        if (count == 0)
        {
            return peaks;
        }

        ReadOnlySpan<float> samples = audio.Samples.Span;
        int channels = audio.Channels;
        float loudest = 0;
        for (int i = 0; i < count; i++)
        {
            int first = (int)((long)frames * i / count) * channels;
            int end = (int)((long)frames * (i + 1) / count) * channels;
            float peak = 0;
            for (int s = first; s < end; s++)
            {
                float value = Math.Abs(samples[s]);
                if (value > peak && float.IsFinite(value))
                {
                    peak = value;
                }
            }

            peaks[i] = peak;
            loudest = Math.Max(loudest, peak);
        }

        if (loudest > 0)
        {
            for (int i = 0; i < count; i++)
            {
                peaks[i] /= loudest;
            }
        }

        return peaks;
    }
}
