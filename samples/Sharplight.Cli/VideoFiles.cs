using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Samples;
using Sharplight.Video;

namespace Sharplight.Cli;

/// <summary>
/// Video files for the chat (<c>--video</c>, <c>/video FILE</c>): decoded with the bundled FFmpeg and sampled as Qwen does (<see cref="ChatVideoDecoder"/>:
/// 2 frames per second, the audio track as mono), before the model load so a bad file fails fast.
/// </summary>
internal static class VideoFiles
{
    private static readonly Lazy<VideoDecoderCatalog> s_catalog =
        new(() => new ServiceCollection().AddSharplightVideo().BuildServiceProvider().GetRequiredService<VideoDecoderCatalog>());

    /// <summary>Decodes the videos.</summary>
    /// <exception cref="SampleException">A file does not exist, FFmpeg is unavailable or a file cannot be decoded.</exception>
    public static List<VideoClip> Load(IEnumerable<string> paths, CancellationToken cancellationToken = default)
    {
        var videos = new List<VideoClip>();
        foreach (var path in paths)
        {
            if (!File.Exists(path))
            {
                throw new SampleException($"Video '{path}' does not exist.");
            }

            if (!s_catalog.Value.TryFind(out IVideoDecoder? decoder))
            {
                throw new SampleException($"Cannot read video '{path}': {BundledFfmpeg.UnavailableReason ?? "no video decoder is available"}.");
            }

            try
            {
                videos.Add(new ChatVideoDecoder(decoder).DecodeAsync(path, cancellationToken: cancellationToken).GetAwaiter().GetResult());
            }
            catch (Exception error) when (error is InvalidDataException or NotSupportedException or IOException or ArgumentException)
            {
                throw new SampleException($"Cannot read video '{path}': {error.Message}", error);
            }
        }

        return videos;
    }

    /// <summary>A one-line description of a decoded video for the terminal.</summary>
    public static string Describe(VideoClip video) =>
        $"{video.Frames.Count} frames {video.Width}x{video.Height} at {video.FramesPerSecond:0.##} fps ({video.Duration.TotalSeconds:F1} s)"
        + (video.Audio is { } audio ? $", audio {audio.Duration.TotalSeconds:F1} s" : ", no audio");
}
