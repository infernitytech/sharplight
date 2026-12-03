namespace Sharplight.Video;

/// <summary>What part of a video to decode and in which form.</summary>
public sealed record VideoDecodeOptions
{
    /// <summary>The pixel layout of the returned frames.</summary>
    public VideoFrameFormat Format { get; init; } = VideoFrameFormat.Rgb24;

    /// <summary>Where to start; frames before this time are skipped (the decoder seeks to the key frame before it).</summary>
    public TimeSpan Start { get; init; }

    /// <summary>How much to decode from <see cref="Start"/>; <see langword="null"/> reads to the end.</summary>
    public TimeSpan? Duration { get; init; }

    /// <summary>The most frames to return; <see langword="null"/> for no limit.</summary>
    public int? MaxFrames { get; init; }

    /// <summary>
    /// Resample to this frame rate (positive) by dropping or repeating frames; <see langword="null"/> returns every decoded frame at the
    /// source's timing.
    /// </summary>
    public double? FramesPerSecond { get; init; }

    /// <summary>
    /// Return only these frames: indices into the decoded frames from <see cref="Start"/> on (0 = the first), in any order and with repeats
    /// (a repeated index returns the frame again); the frames come in ascending index order, numbered from 0. Indices past the last frame are
    /// skipped, so fewer frames can come back. Not combinable with <see cref="FramesPerSecond"/>; <see langword="null"/> returns every frame.
    /// Frames that are not picked are decoded but not converted (how a model samples a few frames from a long video, <c>ChatVideoDecoder</c>).
    /// </summary>
    public IReadOnlyList<int>? FrameIndices { get; init; }

    /// <summary>Scale the frames to this width in pixels; with only one of <see cref="Width"/> / <see cref="Height"/> the aspect ratio is kept.</summary>
    public int? Width { get; init; }

    /// <summary>Scale the frames to this height in pixels; with only one of <see cref="Width"/> / <see cref="Height"/> the aspect ratio is kept.</summary>
    public int? Height { get; init; }
}
