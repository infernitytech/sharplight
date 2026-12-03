using System.Text.Json;
using Sharplight.Audio;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Video.Tests;

/// <summary>
/// Video files for chat models (#1067): <see cref="ChatVideoSampling"/> against qwen-omni-utils' <c>smart_nframes</c> / <c>linspace</c> / <c>smart_resize</c>
/// (<c>Fixtures/qwen-video-sampling.json</c>, written by <c>tools/qwen_video_sampling_reference.py</c> with qwen-omni-utils 0.0.x and its torchcodec
/// reader on a 3.5-s 320x240 30-fps clip with sound), and <see cref="ChatVideoDecoder"/> on files the bundled FFmpeg wrote.
/// </summary>
public sealed class ChatVideoDecoderTests
{
    private static readonly JsonElement Reference =
        JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "qwen-video-sampling.json"))).RootElement;

    [Fact]
    public void SamplingMatchesQwenOmniUtils()
    {
        var sampling = new ChatVideoSampling();
        foreach (JsonElement c in Reference.GetProperty("cases").EnumerateArray())
        {
            long total = c.GetProperty("total").GetInt64();
            double fps = c.GetProperty("fps").GetDouble();
            string name = $"{total} frames at {fps} fps";
            int count = sampling.FrameCount(total, fps);
            Assert.True(c.GetProperty("n").GetInt32() == count, name);
            Assert.Equal(c.GetProperty("idx").EnumerateArray().Select(i => i.GetInt32()), ChatVideoSampling.FrameIndices(total, count));
            Assert.Equal(c.GetProperty("sample_fps").GetDouble(), ChatVideoSampling.SampledFramesPerSecond(total, fps, count), 9);
            var size = sampling.FrameSize(c.GetProperty("w").GetInt32(), c.GetProperty("h").GetInt32(), count);
            Assert.True((c.GetProperty("rw").GetInt32(), c.GetProperty("rh").GetInt32()) == size, $"{name}: size {size}");
        }
    }

    [Fact]
    public async Task DecodesAClipWithSoundAsQwenOmniUtilsSamplesIt()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        // The reference clip's layout: 105 frames of 320x240 at 30 fps with a stereo 44.1-kHz track.
        JsonElement expected = Reference.GetProperty("clip");
        string path = await EncodeAsync(TestClips.MovingGradient(320, 240, 105, 30) with { Audio = Sine(3.5, 44_100, 2) }, VideoFormats.Mp4);
        try
        {
            VideoClip video = await new ChatVideoDecoder(new FfmpegVideoDecoder()).DecodeAsync(path, cancellationToken: TestContext.Current.CancellationToken);

            int[] shape = [.. expected.GetProperty("shape").EnumerateArray().Select(i => i.GetInt32())];
            Assert.Equal((shape[0], shape[3], shape[2]), (video.Frames.Count, video.Width, video.Height));
            Assert.Equal(expected.GetProperty("sample_fps").GetDouble(), video.FramesPerSecond, 9);
            Assert.NotNull(video.Audio);
            Assert.Equal(1, video.Audio.Channels);
            Assert.Equal(44_100, video.Audio.SampleRate);
            Assert.InRange(video.Audio.Duration.TotalSeconds, 3.4, 3.6);

            VideoClip silent = await new ChatVideoDecoder(new FfmpegVideoDecoder()).DecodeAsync(path, includeAudio: false, TestContext.Current.CancellationToken);
            Assert.Null(silent.Audio);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task PicksTheReferenceFramesOfALosslessFile()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        VideoClip clip = TestClips.MovingGradient(64, 48, 105, 30);
        string path = await EncodeAsync(clip, VideoFormats.Matroska, VideoCodecs.Ffv1);
        try
        {
            // SizeFactor 0 keeps the decoded size, so the picked frames compare byte for byte.
            var decoder = new ChatVideoDecoder(new FfmpegVideoDecoder(), new ChatVideoSampling { SizeFactor = 0 });
            VideoClip video = await decoder.DecodeAsync(path, cancellationToken: TestContext.Current.CancellationToken);

            int[] picks = [.. Reference.GetProperty("clip").GetProperty("idx").EnumerateArray().Select(i => i.GetInt32())];
            Assert.Equal(picks.Length, video.Frames.Count);
            for (int k = 0; k < picks.Length; k++)
            {
                Assert.True(video.Frames[k].Rgb.Span.SequenceEqual(clip.Frames[picks[k]].Rgb.Span), $"frame {k} is not source frame {picks[k]}");
            }

            Assert.Null(video.Audio);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task ShortVideosRepeatFramesUpToTheFrameFactor()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        VideoClip clip = TestClips.MovingGradient(64, 48, 1, 10);
        string path = await EncodeAsync(clip, VideoFormats.Matroska, VideoCodecs.Ffv1);
        try
        {
            var decoder = new ChatVideoDecoder(new FfmpegVideoDecoder(), new ChatVideoSampling { SizeFactor = 0 });
            VideoClip video = await decoder.DecodeAsync(path, cancellationToken: TestContext.Current.CancellationToken);

            Assert.Equal(2, video.Frames.Count);
            Assert.Same(video.Frames[0], video.Frames[1]);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task DecodesFileBytesOfAVideoPart()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        string path = await EncodeAsync(TestClips.MovingGradient(64, 48, 20, 10) with { Audio = Sine(2, 16_000, 1) }, VideoFormats.WebM);
        try
        {
            byte[] bytes = await File.ReadAllBytesAsync(path, TestContext.Current.CancellationToken);
            var decoder = new ChatVideoDecoder(new FfmpegVideoDecoder());

            VideoClip heard = await Task.Run(() => decoder.Decode(new VideoData(bytes, "video/webm")), TestContext.Current.CancellationToken);
            VideoClip muted = await Task.Run(() => decoder.Decode(new VideoData(bytes, "video/webm") { UseAudio = false }), TestContext.Current.CancellationToken);

            // 2 s at 2 fps = 4 frames (also the minimum), upscaled to the 128 · 28² minimum area.
            Assert.Equal(4, heard.Frames.Count);
            Assert.Equal(2.0, heard.FramesPerSecond, 9);
            Assert.Equal((392, 280), (heard.Width, heard.Height));
            Assert.NotNull(heard.Audio);
            Assert.Null(muted.Audio);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static AudioBuffer Sine(double seconds, int rate, int channels)
    {
        int frames = (int)(seconds * rate);
        var samples = new float[frames * channels];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = 0.3f * MathF.Sin(2 * MathF.PI * 440 * (i / channels) / rate);
        }

        return new AudioBuffer(samples, rate, channels);
    }

    private static async Task<string> EncodeAsync(VideoClip clip, string format, string? codec = null)
    {
        var encoder = new FfmpegVideoEncoder(format);
        string path = TestClips.TempPath(encoder.FileExtensions[0]);
        await using (FileStream file = File.Create(path))
        {
            await encoder.EncodeAsync(clip, file, codec is null ? null : new VideoEncodeOptions { Codec = codec, Quality = 95 }, TestContext.Current.CancellationToken);
        }

        return path;
    }
}
