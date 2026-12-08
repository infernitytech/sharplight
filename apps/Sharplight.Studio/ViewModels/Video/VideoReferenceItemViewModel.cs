using CommunityToolkit.Mvvm.ComponentModel;
using Sharplight.Audio;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.Studio.ViewModels.Video;

/// <summary>
/// One reference of a reference-to-video request in the Video page's list (<see cref="VideoReferenceListViewModel"/>): a picture, a video or
/// an audio clip with its thumbnail and the tag the prompt names it by. A picture and an audio clip are held decoded; a video is read from
/// its file when the run starts (only as much of it as the generated clip is long).
/// </summary>
internal sealed partial class VideoReferenceItemViewModel : ObservableObject
{
    /// <param name="kind">Picture, video or audio.</param>
    /// <param name="path">The file it came from.</param>
    /// <param name="summary">Size, duration and the like.</param>
    /// <param name="thumbnail">A small PNG: the picture, the video's first frame or the sound's waveform.</param>
    /// <param name="image">The picture of an image reference.</param>
    /// <param name="audio">The sound of an audio reference.</param>
    /// <param name="hasSound">A video reference has a sound track (it is announced to the model as an audio reference too).</param>
    public VideoReferenceItemViewModel(VideoReferenceKind kind, string path, string summary, byte[] thumbnail, RgbImage? image = null, AudioBuffer? audio = null,
        bool hasSound = false)
    {
        Kind = kind;
        Path = path;
        Summary = summary;
        Thumbnail = thumbnail;
        Image = image;
        Audio = audio;
        HasSound = hasSound || kind == VideoReferenceKind.Audio;
    }

    /// <summary>Picture, video or audio.</summary>
    public VideoReferenceKind Kind { get; }

    /// <summary>The file the reference came from.</summary>
    public string Path { get; }

    /// <summary>The file's name.</summary>
    public string Name => System.IO.Path.GetFileName(Path);

    /// <summary>Size, duration and the like.</summary>
    public string Summary { get; }

    /// <summary>A small PNG: the picture, the video's first frame or the sound's waveform.</summary>
    public byte[] Thumbnail { get; }

    /// <summary>The picture of an image reference, otherwise null.</summary>
    public RgbImage? Image { get; }

    /// <summary>The sound of an audio reference, otherwise null.</summary>
    public AudioBuffer? Audio { get; }

    /// <summary>The reference carries sound: an audio clip, or a video with a sound track.</summary>
    public bool HasSound { get; }

    /// <summary>
    /// How the prompt names the reference: <c>&lt;Picture 1&gt;</c>, <c>&lt;Video 1&gt;</c>, <c>&lt;Audio 1&gt;</c> (numbered per kind in list order; a
    /// video with sound has both its video and its audio tag).
    /// </summary>
    [ObservableProperty]
    public partial string Tag { get; set; } = "";

    /// <summary>The reference is the first of the list (it cannot move further up).</summary>
    [ObservableProperty]
    public partial bool IsFirst { get; set; }

    /// <summary>The reference is the last of the list (it cannot move further down).</summary>
    [ObservableProperty]
    public partial bool IsLast { get; set; }
}
