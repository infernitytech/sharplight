namespace Sharplight.Llm.Serving.Chat;

/// <summary>A content part of a message: <c>text</c>, <c>image</c>, <c>audio</c> or <c>video</c>.</summary>
/// <param name="Type"><c>text</c>, <c>image</c>, <c>audio</c> or <c>video</c>.</param>
/// <param name="Text">The text of a <c>text</c> part.</param>
/// <param name="Image">The picture of an <c>image</c> part.</param>
public sealed record ChatPart(string Type, string? Text = null, ImageData? Image = null)
{
    /// <summary>The recording of an <c>audio</c> part.</summary>
    public AudioData? Audio { get; init; }

    /// <summary>The video of a <c>video</c> part.</summary>
    public VideoData? Video { get; init; }

    /// <summary>Creates a text part.</summary>
    public static ChatPart FromText(string text) => new("text", text);
    /// <summary>Creates an image part.</summary>
    public static ChatPart FromImage(ImageData image) => new("image", null, image);
    /// <summary>Creates an audio part.</summary>
    public static ChatPart FromAudio(AudioData audio) => new("audio") { Audio = audio };
    /// <summary>Creates a video part.</summary>
    public static ChatPart FromVideo(VideoData video) => new("video") { Video = video };
}
