using Sharplight.Vision;

namespace Sharplight.Video;

/// <summary>
/// One decoded picture of a video with its presentation time. Decoders rent the pixels from a pool (docs/api/buffers.md, #1514): dispose every frame
/// you read (<c>await foreach (var f in …) { using (f) { … } }</c>) so the decoder reuses the buffer for a later frame; <see cref="Data"/> is valid until
/// then. A frame built with an object initializer over the caller's memory owns nothing. A <c>with</c> copy shares the pixels (and their owner).
/// </summary>
public sealed record VideoFrame : IDisposable
{
    private readonly ReadOnlyMemory<byte> _data;
    private ResultBuffers? _buffers;

    /// <summary>Zero-based position of the frame among the frames returned by the read.</summary>
    public required int Index { get; init; }

    /// <summary>The presentation time from the start of the video.</summary>
    public required TimeSpan Timestamp { get; init; }

    /// <summary>Width in pixels.</summary>
    public required int Width { get; init; }

    /// <summary>Height in pixels.</summary>
    public required int Height { get; init; }

    /// <summary>The layout of <see cref="Data"/>.</summary>
    public required VideoFrameFormat Format { get; init; }

    /// <summary>
    /// The pixels in <see cref="Format"/>. Not copied: the frame shares the buffer it was created with (borrowed: valid until the frame is disposed).
    /// </summary>
    /// <exception cref="ObjectDisposedException">The frame owns pooled pixels and was disposed.</exception>
    public required ReadOnlyMemory<byte> Data
    {
        get
        {
            ResultBuffers.ThrowIfDisposed(_buffers, this);
            return _data;
        }

        init => _data = value;
    }

    /// <summary>Creates a frame that owns pooled pixels: <see cref="Dispose"/> returns them.</summary>
    /// <param name="index">Zero-based position of the frame among the frames returned by the read.</param>
    /// <param name="timestamp">The presentation time from the start of the video.</param>
    /// <param name="width">Width in pixels.</param>
    /// <param name="height">Height in pixels.</param>
    /// <param name="format">The layout of <paramref name="data"/>.</param>
    /// <param name="data">The pixels; the frame takes them over.</param>
    /// <returns>The frame.</returns>
    public static VideoFrame Create(int index, TimeSpan timestamp, int width, int height, VideoFrameFormat format, PooledBuffer<byte> data)
    {
        ArgumentNullException.ThrowIfNull(data);
        return new VideoFrame
        {
            Index = index,
            Timestamp = timestamp,
            Width = width,
            Height = height,
            Format = format,
            Data = data.Memory,
            _buffers = ResultBuffers.Of(data),
        };
    }

    /// <summary>Returns the pooled pixels, if the frame owns any. Idempotent.</summary>
    public void Dispose() => _buffers?.Dispose();

    /// <summary>
    /// The frame as an RGB image that shares <see cref="Data"/> (borrowed: valid while the frame is not disposed; the image owns nothing, so disposing it
    /// does not return the frame's pixels).
    /// </summary>
    /// <returns>The image.</returns>
    /// <exception cref="InvalidOperationException">The frame is not <see cref="VideoFrameFormat.Rgb24"/>.</exception>
    public RgbImage ToImage()
    {
        if (Format != VideoFrameFormat.Rgb24)
        {
            throw new InvalidOperationException($"Only {nameof(VideoFrameFormat.Rgb24)} frames convert to an image; decode with that format.");
        }

        return new RgbImage(Width, Height, Data);
    }

    /// <summary>
    /// Hands the pixels over to an RGB image without a copy: the image owns them (dispose it) and this frame counts as disposed. A frame over the
    /// caller's memory gives an image over the same memory that owns nothing.
    /// </summary>
    /// <returns>The image.</returns>
    /// <exception cref="InvalidOperationException">The frame is not <see cref="VideoFrameFormat.Rgb24"/>.</exception>
    /// <exception cref="ObjectDisposedException">The frame was disposed.</exception>
    public RgbImage DetachImage()
    {
        if (Format != VideoFrameFormat.Rgb24)
        {
            throw new InvalidOperationException($"Only {nameof(VideoFrameFormat.Rgb24)} frames convert to an image; decode with that format.");
        }

        ResultBuffers.ThrowIfDisposed(_buffers, this);
        return _buffers?.Detach<PooledBuffer<byte>>() is { } pixels ? new RgbImage(Width, Height, pixels) : new RgbImage(Width, Height, _data);
    }
}
