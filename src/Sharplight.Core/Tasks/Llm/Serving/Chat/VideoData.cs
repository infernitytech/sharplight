using Sharplight.Video;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// A video attached to a message: encoded file bytes (MP4, ...) or already decoded frames (<see cref="Frames"/>, with the audio track when the model
/// should hear it). <see cref="ModelService"/> decodes files only through <see cref="ModelServiceOptions.VideoDecoder"/>.
/// </summary>
/// <param name="Bytes">Encoded video file contents; empty when <see cref="Frames"/> is given.</param>
/// <param name="MediaType">MIME type, for example <c>video/mp4</c>.</param>
public sealed record VideoData(ReadOnlyMemory<byte> Bytes, string? MediaType)
{
    /// <summary>Decoded frames (sampled for the model, with their rate and optional audio track); they win over <see cref="Bytes"/>.</summary>
    public VideoClip? Frames { get; init; }

    /// <summary>A video given as decoded frames.</summary>
    /// <param name="frames">The frames, their rate and optional audio track.</param>
    public static VideoData FromFrames(VideoClip frames)
    {
        ArgumentNullException.ThrowIfNull(frames);
        return new VideoData(ReadOnlyMemory<byte>.Empty, null) { Frames = frames };
    }
}
