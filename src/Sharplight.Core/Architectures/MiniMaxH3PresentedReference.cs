using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// One item MiniMax H3 presents to its text encoder before the prompt (<see cref="MiniMaxH3Presentation"/>): a keyframe of the first / last
/// frame checkpoint or a reference of the reference checkpoint, in request order.
/// </summary>
internal sealed record MiniMaxH3PresentedReference
{
    /// <summary>The picture (a keyframe or a reference picture), or null for a reference without one (an audio clip).</summary>
    public RgbImage? Picture { get; init; }

    /// <summary>
    /// Whether the reference carries sound (an audio clip): labelled <c>"&lt;Audio j&gt;: "</c> before its picture's label. The waveform
    /// never reaches the text encoder.
    /// </summary>
    public bool HasAudio { get; init; }

    /// <summary>A keyframe or reference picture.</summary>
    /// <param name="picture">The picture.</param>
    public static MiniMaxH3PresentedReference OfPicture(RgbImage picture) => new() { Picture = picture };

    /// <summary>An audio reference (its label only).</summary>
    public static MiniMaxH3PresentedReference OfAudio() => new() { HasAudio = true };
}
