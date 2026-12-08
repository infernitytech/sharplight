using Sharplight.Audio;
using Sharplight.Video;
using Sharplight.Vision;

namespace Sharplight.VideoGeneration;

/// <summary>
/// One piece of reference media of a reference-to-video request (<see cref="VideoGenerationRequest.References"/>): a picture, a video
/// (with its sound track when the clip has one) or an audio clip — exactly one of <see cref="Image"/>, <see cref="Video"/> and
/// <see cref="Audio"/> is set. The prompt refers to the references in request order. The generator reads the media during the request
/// and takes no ownership: the caller disposes it afterwards.
/// </summary>
public sealed record VideoReference
{
    private VideoReference()
    {
    }

    /// <summary>The kind of media.</summary>
    public VideoReferenceKind Kind { get; private init; }

    /// <summary>The picture of an <see cref="VideoReferenceKind.Image"/> reference, otherwise <see langword="null"/>.</summary>
    public RgbImage? Image { get; private init; }

    /// <summary>
    /// The clip of a <see cref="VideoReferenceKind.Video"/> reference, otherwise <see langword="null"/>. Its <see cref="VideoClip.Audio"/>, when
    /// set, is the reference's sound track.
    /// </summary>
    public VideoClip? Video { get; private init; }

    /// <summary>The sound of an <see cref="VideoReferenceKind.Audio"/> reference (mono or stereo, any sample rate), otherwise <see langword="null"/>.</summary>
    public AudioBuffer? Audio { get; private init; }

    /// <summary>A reference picture (a character, an object, a style).</summary>
    /// <param name="image">The picture, at any size; the generator resizes it to what the model takes.</param>
    public static VideoReference FromImage(RgbImage image)
    {
        ArgumentNullException.ThrowIfNull(image);
        return new VideoReference { Kind = VideoReferenceKind.Image, Image = image };
    }

    /// <summary>A reference video, with its sound track when <paramref name="video"/> has one.</summary>
    /// <param name="video">The clip, at any size and frame rate; the generator resamples it to the model's frame rate and cuts it to the generated length.</param>
    public static VideoReference FromVideo(VideoClip video)
    {
        ArgumentNullException.ThrowIfNull(video);
        return new VideoReference { Kind = VideoReferenceKind.Video, Video = video };
    }

    /// <summary>A reference sound (a voice, music, an ambience).</summary>
    /// <param name="audio">The sound, mono or stereo at any sample rate; the generator resamples it and cuts it to the generated length.</param>
    public static VideoReference FromAudio(AudioBuffer audio)
    {
        ArgumentNullException.ThrowIfNull(audio);
        return new VideoReference { Kind = VideoReferenceKind.Audio, Audio = audio };
    }
}
