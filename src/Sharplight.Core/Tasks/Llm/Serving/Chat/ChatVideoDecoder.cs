using Sharplight.Audio;
using Sharplight.Storage;
using Sharplight.Video;
using Sharplight.Vision;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// Turns video files into the <see cref="VideoClip"/> a chat model takes (<see cref="ModelServiceOptions.VideoDecoder"/>): frames sampled and resized by
/// <see cref="ChatVideoSampling"/> (Qwen's 2 frames per second), <see cref="VideoClip.FramesPerSecond"/> the sampled rate (the frames' time positions),
/// and the audio track as mono at the file's rate (<see cref="VideoClip.Audio"/>; the chat layer resamples it for models that hear audio in video).
/// Decoding goes through an <see cref="IVideoDecoder"/> (the bundled FFmpeg of <c>Sharplight.Video</c>, <c>services.AddSharplightVideo()</c>).
/// </summary>
public sealed class ChatVideoDecoder
{
    private readonly IVideoDecoder _decoder;
    private readonly StorageLayout? _storage;

    /// <summary>Creates the decoder.</summary>
    /// <param name="decoder">The file decoder.</param>
    /// <param name="sampling">How frames are sampled; null: qwen-omni-utils' defaults.</param>
    /// <param name="storage">
    /// The layout whose cache folder holds the scratch files of <see cref="Decode"/> (<c>video</c> under <see cref="StorageLayout.CacheDirectory"/>);
    /// null: the process's (<see cref="StorageLayout.Resolve"/>).
    /// </param>
    public ChatVideoDecoder(IVideoDecoder decoder, ChatVideoSampling? sampling = null, StorageLayout? storage = null)
    {
        ArgumentNullException.ThrowIfNull(decoder);
        _decoder = decoder;
        _storage = storage;
        Sampling = sampling ?? new ChatVideoSampling();
    }

    /// <summary>How frames are sampled.</summary>
    public ChatVideoSampling Sampling { get; }

    /// <summary>Decodes a video file.</summary>
    /// <param name="path">The file.</param>
    /// <param name="includeAudio">Whether to decode the audio track (false leaves <see cref="VideoClip.Audio"/> null).</param>
    /// <param name="cancellationToken">Cancels decoding.</param>
    /// <returns>The sampled frames with their rate, and the track (null without one).</returns>
    /// <exception cref="InvalidDataException">The file has no decodable video frames.</exception>
    public async Task<VideoClip> DecodeAsync(string path, bool includeAudio = true, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        VideoInfo info = await _decoder.ProbeAsync(path, cancellationToken).ConfigureAwait(false);
        double fps = double.IsFinite(info.FramesPerSecond) && info.FramesPerSecond > 0 ? info.FramesPerSecond : 25;
        long total = info.FrameCount > 0 ? info.FrameCount : Math.Max(1, (long)Math.Round(info.Duration.TotalSeconds * fps));
        int count = Sampling.FrameCount(total, fps);
        int[] indices = ChatVideoSampling.FrameIndices(total, count);
        var (width, height) = Sampling.FrameSize(info.Width, info.Height, count);
        var frames = new List<RgbImage>(count);
        VideoFrame? previous = null;
        try
        {
            await foreach (VideoFrame frame in _decoder.ReadFramesAsync(path, new VideoDecodeOptions { FrameIndices = indices }, cancellationToken).ConfigureAwait(false))
            {
                // A repeated pick (a video shorter than the frame count) comes as the same pixels (a copy of the decoded frame): reuse the resized image.
                bool repeated = previous is not null && frame.Data.Span.SequenceEqual(previous.Data.Span);
                frames.Add(repeated ? frames[^1] : Resized(frame, width, height));
                // The decoder's pooled frames go back once resized, except the last one, which the next comparison needs (#1514).
                previous?.Dispose();
                previous = frame;
            }
        }
        finally
        {
            previous?.Dispose();
        }

        if (frames.Count == 0)
        {
            throw new InvalidDataException("The video has no decodable frames.");
        }

        // The container's frame count can exceed the decodable frames: the missing picks at the end repeat the last frame.
        while (frames.Count < count)
        {
            frames.Add(frames[^1]);
        }

        AudioBuffer? audio = null;
        if (includeAudio && info.AudioCodec is not null
            && await _decoder.ReadAudioAsync(path, cancellationToken: cancellationToken).ConfigureAwait(false) is { FrameCount: > 0 } track)
        {
            // The clip owns the mono track: the decoded one when it already is mono, else the mix (the decoded track goes back to its pool).
            if (track.Channels == 1)
            {
                audio = track;
            }
            else
            {
                using (track)
                {
                    audio = track.ConvertTo(track.SampleRate, 1);
                }
            }
        }

        return new VideoClip(frames, ChatVideoSampling.SampledFramesPerSecond(total, fps, count)) { Audio = audio };
    }

    /// <summary>
    /// Decodes a video part's file bytes (the <see cref="ModelServiceOptions.VideoDecoder"/> callback): written to a scratch file in the
    /// layout's cache folder (<c>video</c> under <see cref="StorageLayout.CacheDirectory"/>), decoded with
    /// <see cref="DecodeAsync"/> (the track only when <see cref="VideoData.UseAudio"/>) and deleted.
    /// </summary>
    /// <param name="video">The part; its <see cref="VideoData.Frames"/>, when given, are returned as they are.</param>
    public VideoClip Decode(VideoData video)
    {
        ArgumentNullException.ThrowIfNull(video);
        if (video.Frames is { } frames)
        {
            return video.UseAudio || frames.Audio is null ? frames : frames with { Audio = null };
        }

        if (video.Bytes.IsEmpty)
        {
            throw new ArgumentException("The video part has no file bytes.", nameof(video));
        }

        string folder = Path.Combine((_storage ?? StorageLayout.Resolve(StorageEnvironment.Process)).CacheDirectory, "video");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"sharplight-video-{Guid.NewGuid():N}{Extension(video.MediaType)}");
        try
        {
            using (var file = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                file.Write(video.Bytes.Span);
            }

            return DecodeAsync(path, video.UseAudio).GetAwaiter().GetResult();
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>A file extension for a video MIME type (FFmpeg probes the contents; the extension only helps raw formats).</summary>
    private static string Extension(string? mediaType) => mediaType?.ToLowerInvariant() switch
    {
        "video/mp4" => ".mp4",
        "video/webm" => ".webm",
        "video/quicktime" => ".mov",
        "video/x-matroska" or "video/matroska" => ".mkv",
        "video/x-msvideo" or "video/avi" => ".avi",
        "video/mpeg" => ".mpg",
        "video/mp2t" => ".ts",
        "video/ogg" => ".ogv",
        "image/gif" => ".gif",
        "image/apng" => ".apng",
        _ => ".bin",
    };

    /// <summary>A decoded frame resized with torchvision's antialiased bicubic on uint8 (what qwen-vl-utils applies), bit for bit.</summary>
    private static RgbImage Resized(VideoFrame frame, int width, int height)
    {
        RgbImage image = frame.ToImage();
        if (image.Width == width && image.Height == height)
        {
            // The frame goes back to the decoder's pool after this, so the prompt keeps a copy.
            return new RgbImage(width, height, image.Rgb.ToArray());
        }

        byte[] resized = VisionPreprocessor.Resize(MemoryArrays.Indexable(image.Rgb), image.Width, image.Height, width, height, ImageResampleFilter.Bicubic,
            ImageResizeReference.Torchvision);
        return new RgbImage(width, height, resized);
    }
}
