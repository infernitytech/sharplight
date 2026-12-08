using Sharplight.Video;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// One item MiniMax H3 presents to its text encoder before the prompt (<see cref="MiniMaxH3Presentation"/>): a keyframe of the first / last
/// frame checkpoint or a reference of the reference checkpoint, in request order.
/// </summary>
internal sealed record MiniMaxH3PresentedReference
{
    /// <summary>The picture (a keyframe or a reference picture), or null for a reference without one (an audio clip, a video).</summary>
    public RgbImage? Picture { get; init; }

    /// <summary>
    /// The reference video (the reference checkpoint), already normalized as diffusers' <c>before_encoder.py</c> does (24 fps, its frames
    /// sized like a reference picture), or null. Presented as <c>"&lt;Video k&gt;: "</c> and one timestamped vision block per pair of the
    /// frames sampled at 2 per second (<see cref="MiniMaxH3Presentation"/>).
    /// </summary>
    public VideoClip? Video { get; init; }

    /// <summary>
    /// Whether the reference carries sound (an audio clip): labelled <c>"&lt;Audio j&gt;: "</c> before its picture's label. The waveform
    /// never reaches the text encoder.
    /// </summary>
    public bool HasAudio { get; init; }

    /// <summary>A keyframe or reference picture.</summary>
    /// <param name="picture">The picture.</param>
    public static MiniMaxH3PresentedReference OfPicture(RgbImage picture) => new() { Picture = picture };

    /// <summary>A reference video.</summary>
    /// <param name="video">The normalized video (see <see cref="Video"/>); not owned.</param>
    /// <param name="hasAudio">Whether the video has a soundtrack (labelled <c>"&lt;Audio j&gt;: "</c> before <c>"&lt;Video k&gt;: "</c>).</param>
    public static MiniMaxH3PresentedReference OfVideo(VideoClip video, bool hasAudio)
    {
        ArgumentNullException.ThrowIfNull(video);
        return new() { Video = video, HasAudio = hasAudio };
    }

    /// <summary>An audio reference (its label only).</summary>
    public static MiniMaxH3PresentedReference OfAudio() => new() { HasAudio = true };
}
