using Sharplight.Audio;

namespace Sharplight.Vision;

/// <summary>
/// A decoded video for a chat prompt: its frames as sampled for the model (all the same size; the processor's frame sampling, e.g. 2 per second, is the
/// host's job, as file decoding is) and the rate they were sampled at, which gives the frames' times (M-RoPE time positions). Optionally its audio track,
/// which models that take audio in video (Qwen2.5-Omni's <c>use_audio_in_video</c>) interleave with the frames' rows.
/// </summary>
public sealed class VideoInput
{
    /// <summary>Creates a video from its frames.</summary>
    /// <param name="frames">The frames in order (at least one, all of one size).</param>
    /// <param name="framesPerSecond">The rate the frames were sampled at (positive; the Qwen2-VL processors assume 2).</param>
    /// <exception cref="ArgumentException">No frames, frames of different sizes, or a rate that is not positive.</exception>
    public VideoInput(IReadOnlyList<ImageInput> frames, double framesPerSecond = DefaultFramesPerSecond)
    {
        ArgumentNullException.ThrowIfNull(frames);
        if (frames.Count == 0)
        {
            throw new ArgumentException("A video needs at least one frame.", nameof(frames));
        }

        if (frames.Any(f => f is null || f.Width != frames[0].Width || f.Height != frames[0].Height))
        {
            throw new ArgumentException("All frames of a video must have the same size.", nameof(frames));
        }

        if (!(framesPerSecond > 0) || double.IsInfinity(framesPerSecond))
        {
            throw new ArgumentException($"The frame rate must be positive, got {framesPerSecond}.", nameof(framesPerSecond));
        }

        Frames = frames;
        FramesPerSecond = framesPerSecond;
    }

    /// <summary>The frame rate the Qwen2-VL family's processors assume when none is given (2 frames per second).</summary>
    public const double DefaultFramesPerSecond = 2.0;

    /// <summary>The frames in order.</summary>
    public IReadOnlyList<ImageInput> Frames { get; }

    /// <summary>The rate the frames were sampled at, in frames per second.</summary>
    public double FramesPerSecond { get; }

    /// <summary>
    /// The video's audio track (any rate and channel count), or null. A model that takes audio in video interleaves its rows with the frames' rows
    /// (<see cref="VisionParameters.TakesAudioInVideo"/>); the chat layer ignores the track for other models.
    /// </summary>
    public AudioBuffer? Audio { get; init; }
}
