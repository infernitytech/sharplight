namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// How <see cref="ChatVideoDecoder"/> samples a video file for a chat model, as qwen-omni-utils / qwen-vl-utils do for Qwen2.5-Omni and Qwen2.5-VL
/// (<c>smart_nframes</c>, <c>fetch_video</c>): <see cref="FramesPerSecond"/> frames per second of video, the count bounded by <see cref="MinFrames"/> /
/// <see cref="MaxFrames"/> and the video's own frame count and rounded down to a multiple of <see cref="FrameFactor"/>, taken evenly from first to last
/// frame (<c>torch.linspace(0, total - 1, n).round()</c>); the frames are resized to multiples of <see cref="SizeFactor"/> with an area between
/// <see cref="MinPixels"/> and the smaller of <see cref="MaxPixels"/> and <see cref="TotalPixels"/> · <see cref="FrameFactor"/> / frames. The defaults are
/// qwen-omni-utils'.
/// </summary>
public sealed record ChatVideoSampling
{
    /// <summary>Sampled frames per second of video (qwen-vl-utils' <c>FPS</c>, 2).</summary>
    public double FramesPerSecond { get; init; } = 2.0;

    /// <summary>Fewest frames (<c>FPS_MIN_FRAMES</c>, 4), rounded up to a multiple of <see cref="FrameFactor"/>; a shorter video gives all its frames.</summary>
    public int MinFrames { get; init; } = 4;

    /// <summary>Most frames (<c>FPS_MAX_FRAMES</c>, 768), rounded down to a multiple of <see cref="FrameFactor"/>; longer videos are sampled more sparsely.</summary>
    public int MaxFrames { get; init; } = 768;

    /// <summary>The frame count is a multiple of this (<c>FRAME_FACTOR</c>, 2: Qwen's temporal patch size).</summary>
    public int FrameFactor { get; init; } = 2;

    /// <summary>Resized frame sides are multiples of this (28: Qwen's 14-pixel patches merged 2 x 2); 0 keeps the decoded size.</summary>
    public int SizeFactor { get; init; } = 28;

    /// <summary>Smallest resized frame area in pixels (<c>VIDEO_MIN_TOKEN_NUM</c> · 28², 128 · 28²).</summary>
    public long MinPixels { get; init; } = 128 * 28 * 28;

    /// <summary>Largest resized frame area in pixels (<c>VIDEO_MAX_TOKEN_NUM</c> · 28², 768 · 28²).</summary>
    public long MaxPixels { get; init; } = 768 * 28 * 28;

    /// <summary>
    /// Pixel budget of the whole video (qwen-omni-utils' <c>MODEL_SEQ_LEN</c> · 28² · 0.9 with a 128,000-token sequence): a frame gets at most
    /// <c>TotalPixels · FrameFactor / frames</c> pixels (but at least <see cref="MinPixels"/> · 1.05).
    /// </summary>
    public long TotalPixels { get; init; } = (long)(128000 * 28 * 28 * 0.9);

    /// <summary>The number of frames to sample from a video of <paramref name="totalFrames"/> frames at <paramref name="videoFps"/> (<c>smart_nframes</c>).</summary>
    /// <param name="totalFrames">The video's frame count (positive).</param>
    /// <param name="videoFps">Its frame rate (positive).</param>
    /// <returns>
    /// A multiple of <see cref="FrameFactor"/>; a video with fewer frames than that gives <see cref="FrameFactor"/> (its frames repeat), where
    /// qwen-vl-utils refuses it.
    /// </returns>
    public int FrameCount(long totalFrames, double videoFps)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(totalFrames);
        if (!double.IsFinite(videoFps) || videoFps <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(videoFps), videoFps, "The frame rate must be positive and finite.");
        }

        int factor = Math.Max(1, FrameFactor);
        double minFrames = Math.Ceiling(MinFrames / (double)factor) * factor;
        double maxFrames = Math.Floor(Math.Min(MaxFrames, totalFrames) / (double)factor) * factor;
        double n = totalFrames / videoFps * FramesPerSecond;
        n = Math.Min(Math.Min(Math.Max(n, minFrames), maxFrames), totalFrames);
        int frames = (int)(Math.Floor(n / factor) * factor);
        return Math.Max(frames, factor);
    }

    /// <summary>The indices of the sampled frames: <paramref name="count"/> values spread evenly over 0 … <paramref name="totalFrames"/> - 1 (<c>torch.linspace(...).round()</c>).</summary>
    /// <param name="totalFrames">The video's frame count (positive).</param>
    /// <param name="count">How many frames to take (<see cref="FrameCount"/>).</param>
    public static int[] FrameIndices(long totalFrames, int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(totalFrames);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        var indices = new int[count];
        if (count == 1)
        {
            return indices;
        }

        // torch.linspace in float32: start + i · step for the first half, end - (count - 1 - i) · step for the rest; round half to even.
        float end = totalFrames - 1;
        float step = end / (count - 1);
        int half = count / 2;
        for (int i = 0; i < count; i++)
        {
            float value = i < half ? i * step : end - ((count - 1 - i) * step);
            indices[i] = (int)MathF.Round(value, MidpointRounding.ToEven);
        }

        return indices;
    }

    /// <summary>The frame rate of the sampled frames: <c>count / totalFrames · videoFps</c> (gives the frames' time positions, TMRoPE).</summary>
    /// <param name="totalFrames">The video's frame count.</param>
    /// <param name="videoFps">Its frame rate.</param>
    /// <param name="count">How many frames were taken.</param>
    public static double SampledFramesPerSecond(long totalFrames, double videoFps, int count) => count / Math.Max(totalFrames, 1e-6) * videoFps;

    /// <summary>The resized frame size for a video of <paramref name="frames"/> sampled frames (<c>fetch_video</c>'s <c>smart_resize</c>).</summary>
    /// <param name="width">Decoded frame width.</param>
    /// <param name="height">Decoded frame height.</param>
    /// <param name="frames">The number of sampled frames.</param>
    /// <returns>The size; the decoded one when <see cref="SizeFactor"/> is 0.</returns>
    public (int Width, int Height) FrameSize(int width, int height, int frames)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frames);
        int f = SizeFactor;
        if (f <= 0)
        {
            return (width, height);
        }

        double maxPixels = Math.Max(Math.Min(MaxPixels, TotalPixels / (double)frames * Math.Max(1, FrameFactor)), (long)(MinPixels * 1.05));
        int h = Math.Max(f, (int)Math.Round(height / (double)f, MidpointRounding.ToEven) * f);
        int w = Math.Max(f, (int)Math.Round(width / (double)f, MidpointRounding.ToEven) * f);
        if ((double)h * w > maxPixels)
        {
            double beta = Math.Sqrt((double)height * width / maxPixels);
            h = Math.Max(f, (int)Math.Floor(height / beta / f) * f);
            w = Math.Max(f, (int)Math.Floor(width / beta / f) * f);
        }
        else if ((double)h * w < MinPixels)
        {
            double beta = Math.Sqrt(MinPixels / ((double)height * width));
            h = (int)Math.Ceiling(height * beta / f) * f;
            w = (int)Math.Ceiling(width * beta / f) * f;
        }

        return (w, h);
    }
}
