using Sharplight.Audio;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// How MiniMax H3 prepares the media of a request before the VAEs see it, as the reference pipeline does (diffusers'
/// <c>modular_pipelines/minimax_h3/before_encoder.py</c>): keyframes go onto the generated video's canvas (the first one stretched, a
/// second one cover-cropped), reference pictures to a short edge of their own, reference videos onto the model's frame rate and the
/// canvas of their own aspect ratio, reference sound to stereo at the audio VAE's rate. Every resize is Pillow's LANCZOS on 8-bit RGB.
/// </summary>
internal static class MiniMaxH3Media
{
    /// <summary>The widest and the tallest aspect ratio the model takes (4:1 and 1:4).</summary>
    public const double MaxAspectRatio = 4.0;

    /// <summary>
    /// The canvas of an aspect ratio: the short edge at <paramref name="shortEdge"/>, scaled down to at most <paramref name="maxPixels"/>,
    /// both axes rounded to <paramref name="multiple"/> (the reference's <c>resolve_canvas_size</c>).
    /// </summary>
    /// <param name="aspectWidth">Width of the aspect ratio.</param>
    /// <param name="aspectHeight">Height of the aspect ratio.</param>
    /// <param name="multiple">What both axes round to.</param>
    /// <param name="shortEdge">The short edge to aim for.</param>
    /// <param name="maxPixels">The area budget.</param>
    public static (int Height, int Width) CanvasSize(double aspectWidth, double aspectHeight, int multiple, int shortEdge, long maxPixels)
    {
        double ratio = CheckAspect(aspectWidth, aspectHeight);
        double width = ratio >= 1.0 ? shortEdge * ratio : shortEdge;
        double height = ratio >= 1.0 ? shortEdge : shortEdge / ratio;
        double area = width * height;
        if (area > maxPixels)
        {
            double scale = Math.Sqrt(maxPixels / area);
            width *= scale;
            height *= scale;
        }

        return (Snap(height, multiple), Snap(width, multiple));
    }

    /// <summary>
    /// The size a reference picture is encoded at: its short edge at <paramref name="shortEdge"/> (enlarged when smaller, no area cap),
    /// both axes rounded to <paramref name="multiple"/>.
    /// </summary>
    /// <param name="width">The picture's width.</param>
    /// <param name="height">The picture's height.</param>
    /// <param name="multiple">What both axes round to.</param>
    /// <param name="shortEdge">The short edge to aim for.</param>
    public static (int Height, int Width) ReferenceImageSize(int width, int height, int multiple, int shortEdge)
    {
        CheckAspect(width, height);
        double scale = (double)shortEdge / Math.Min(width, height);
        return (Snap(height * scale, multiple), Snap(width * scale, multiple));
    }

    /// <summary>The picture stretched to <paramref name="width"/> × <paramref name="height"/> (packed 8-bit RGB).</summary>
    /// <param name="image">The picture.</param>
    /// <param name="width">Target width.</param>
    /// <param name="height">Target height.</param>
    public static byte[] Stretch(RgbImage image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        image.Validate();
        byte[] rgb = image.Rgb.ToArray();
        return image.Width == width && image.Height == height
            ? rgb
            : VisionPreprocessor.Resize(rgb, image.Width, image.Height, width, height, ImageResampleFilter.Lanczos, ImageResizeReference.Pillow);
    }

    /// <summary>
    /// The picture scaled to cover <paramref name="width"/> × <paramref name="height"/> and cropped around its centre (packed 8-bit RGB),
    /// with the reference's arithmetic: the scaled size is rounded (half to even), the crop starts at (scaled − target) / 2 rounded down.
    /// </summary>
    /// <param name="image">The picture.</param>
    /// <param name="width">Target width.</param>
    /// <param name="height">Target height.</param>
    public static byte[] CoverCrop(RgbImage image, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (image.Width == width && image.Height == height)
        {
            return Stretch(image, width, height);
        }

        double scale = Math.Max((double)width / image.Width, (double)height / image.Height);
        int scaledWidth = Math.Max(width, (int)Math.Round(image.Width * scale, MidpointRounding.ToEven));
        int scaledHeight = Math.Max(height, (int)Math.Round(image.Height * scale, MidpointRounding.ToEven));
        byte[] scaled = Stretch(image, scaledWidth, scaledHeight);
        int left = (scaledWidth - width) / 2;
        int top = (scaledHeight - height) / 2;
        var cropped = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            scaled.AsSpan((((top + y) * scaledWidth) + left) * 3, width * 3).CopyTo(cropped.AsSpan(y * width * 3));
        }

        return cropped;
    }

    /// <summary>Writes packed 8-bit RGB as frame <paramref name="frame"/> of pixels [3, frames, height, width] in [0, 1].</summary>
    /// <param name="rgb">The packed pixels of one frame.</param>
    /// <param name="pixels">The planar video.</param>
    /// <param name="frame">The frame to write.</param>
    /// <param name="frames">Frames of the video.</param>
    /// <param name="plane">Pixels of one frame (height · width).</param>
    public static void WriteFrame(ReadOnlySpan<byte> rgb, Span<float> pixels, int frame, int frames, int plane)
    {
        for (int channel = 0; channel < 3; channel++)
        {
            var target = pixels.Slice((((channel * frames) + frame) * plane), plane);
            for (int i = 0; i < plane; i++)
            {
                target[i] = rgb[(i * 3) + channel] / 255f;
            }
        }
    }

    /// <summary>
    /// The source frame of every frame of a video resampled from <paramref name="framesPerSecond"/> to <paramref name="target"/> frames
    /// per second, as a constant-rate filter drops and repeats whole frames: source frame i is held from slot ⌊i · r + ½⌋ to the slot of
    /// the next one, the last one to the slot the stream's end rounds to (r = target / source rate). At most <paramref name="limit"/> frames.
    /// </summary>
    /// <param name="count">Frames of the source.</param>
    /// <param name="framesPerSecond">The source's frame rate.</param>
    /// <param name="target">The model's frame rate.</param>
    /// <param name="limit">The most frames to return.</param>
    public static int[] ResampleFrames(int count, double framesPerSecond, double target, int limit)
    {
        if (!(framesPerSecond > 0))
        {
            throw new ArgumentException($"A reference video needs a positive frame rate, not {framesPerSecond}.", nameof(framesPerSecond));
        }

        var frames = new List<int>(Math.Min(limit, count));
        double scale = target / framesPerSecond;
        for (int i = 0; i < count && frames.Count < limit; i++)
        {
            long slot = framesPerSecond == target ? i : (long)Math.Floor((i * scale) + 0.5);
            long next = framesPerSecond == target ? i + 1 : (long)Math.Floor(((i + 1) * scale) + 0.5);
            for (long s = slot; s < next && frames.Count < limit; s++)
            {
                frames.Add(i);
            }
        }

        return [.. frames];
    }

    /// <summary>
    /// Reference sound as the audio VAE takes it: cut to <paramref name="seconds"/> at its own rate, stereo (a mono clip on both
    /// channels), resampled to <paramref name="sampleRate"/>, each channel on its own and zero-padded to whole latents.
    /// </summary>
    /// <param name="audio">The sound.</param>
    /// <param name="sampleRate">The audio VAE's sample rate.</param>
    /// <param name="seconds">The most seconds to keep (the generated video's length).</param>
    /// <param name="hop">Samples per audio latent.</param>
    /// <returns>The two channels, each <c>Latents · hop</c> samples, and the latents per channel.</returns>
    public static (float[][] Channels, int Latents) StereoChannels(AudioBuffer audio, int sampleRate, double seconds, int hop)
    {
        ArgumentNullException.ThrowIfNull(audio);
        if (audio.Channels > 2)
        {
            throw new ArgumentException($"Reference sound must be mono or stereo, not {audio.Channels} channels.", nameof(audio));
        }

        int keep = Math.Min(audio.FrameCount, (int)(seconds * audio.SampleRate));
        if (keep <= 0)
        {
            throw new ArgumentException("Reference sound is empty.", nameof(audio));
        }

        using var cut = new AudioBuffer(audio.Samples[..(keep * audio.Channels)], audio.SampleRate, audio.Channels);
        using var stereo = cut.ConvertTo(sampleRate, 2);
        int frames = stereo.FrameCount;
        int latents = (frames + hop - 1) / hop;
        var samples = stereo.Samples.Span;
        float[][] channels = [new float[latents * hop], new float[latents * hop]];
        for (int i = 0; i < frames; i++)
        {
            channels[0][i] = samples[i * 2];
            channels[1][i] = samples[(i * 2) + 1];
        }

        return (channels, latents);
    }

    private static double CheckAspect(double width, double height)
    {
        if (!(width > 0) || !(height > 0))
        {
            throw new ArgumentException($"A picture or video needs a positive size, not {width}x{height}.");
        }

        double ratio = width / height;
        if (ratio > MaxAspectRatio || ratio < 1.0 / MaxAspectRatio)
        {
            throw new ArgumentException($"MiniMax H3 takes aspect ratios from 1:{MaxAspectRatio:0} to {MaxAspectRatio:0}:1, not {width}x{height}.");
        }

        return ratio;
    }

    // Python's round: half to even.
    private static int Snap(double length, int multiple) => Math.Max(multiple, (int)Math.Round(length / multiple, MidpointRounding.ToEven) * multiple);
}
