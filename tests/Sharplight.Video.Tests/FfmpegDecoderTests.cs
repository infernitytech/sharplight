namespace Sharplight.Video.Tests;

public sealed class FfmpegDecoderTests
{
    [Fact]
    public async Task ProbeReportsTheStreams()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        string path = await EncodeAsync(TestClips.MovingGradient(64, 48, 20, 10), ".mkv", VideoCodecs.Ffv1);
        try
        {
            VideoInfo info = await new FfmpegVideoDecoder().ProbeAsync(path, TestContext.Current.CancellationToken);

            Assert.Equal(("matroska,webm", "ffv1", 64, 48), (info.Container, info.VideoCodec, info.Width, info.Height));
            Assert.Equal(10, info.FramesPerSecond, 3);
            Assert.Equal(2, info.Duration.TotalSeconds, 1);
            Assert.Null(info.AudioCodec);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task FramesCarryTimestampsAndExactPixelsOfALosslessFile()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        VideoClip clip = TestClips.MovingGradient(64, 48, 20, 10);
        string path = await EncodeAsync(clip, ".mkv", VideoCodecs.Ffv1);
        try
        {
            List<VideoFrame> frames = await ReadAsync(path, null);

            Assert.Equal(20, frames.Count);
            Assert.Equal(Enumerable.Range(0, 20), frames.Select(f => f.Index));
            Assert.Equal(1.5, frames[15].Timestamp.TotalSeconds, 3);
            Assert.True(frames[15].ToImage().Rgb.Span.SequenceEqual(clip.Frames[15].Rgb.Span));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task RangeLimitRateAndSizeOptionsApply()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        VideoClip clip = TestClips.MovingGradient(64, 48, 20, 10);
        string path = await EncodeAsync(clip, ".mkv", VideoCodecs.Ffv1);
        try
        {
            List<VideoFrame> range = await ReadAsync(path, new VideoDecodeOptions { Start = TimeSpan.FromSeconds(0.5), Duration = TimeSpan.FromSeconds(0.5) });
            List<VideoFrame> limited = await ReadAsync(path, new VideoDecodeOptions { MaxFrames = 3 });
            List<VideoFrame> doubled = await ReadAsync(path, new VideoDecodeOptions { FramesPerSecond = 20 });
            List<VideoFrame> halved = await ReadAsync(path, new VideoDecodeOptions { FramesPerSecond = 5 });
            List<VideoFrame> scaled = await ReadAsync(path, new VideoDecodeOptions { Width = 32, MaxFrames = 1 });

            Assert.Equal(5, range.Count);
            Assert.True(range[0].Data.Span.SequenceEqual(clip.Frames[5].Rgb.Span));
            Assert.Equal(0.5, range[0].Timestamp.TotalSeconds, 3);
            Assert.Equal(3, limited.Count);
            Assert.Equal(40, doubled.Count);
            Assert.True(doubled[7].Data.Span.SequenceEqual(clip.Frames[3].Rgb.Span));
            Assert.Equal(10, halved.Count);
            Assert.True(halved[3].Data.Span.SequenceEqual(clip.Frames[6].Rgb.Span));
            Assert.Equal((32, 24), (scaled[0].Width, scaled[0].Height));
            Assert.Equal(32 * 24 * 3, scaled[0].Data.Length);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task Yuv420FramesHaveThreePlanes()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        string path = await EncodeAsync(TestClips.MovingGradient(33, 17, 3), ".webm", VideoCodecs.Vp9);
        try
        {
            List<VideoFrame> frames = await ReadAsync(path, new VideoDecodeOptions { Format = VideoFrameFormat.Yuv420 });

            Assert.Equal(3, frames.Count);
            Assert.Equal(33 * 17 + 2 * 17 * 9, frames[0].Data.Length);
            Assert.Throws<InvalidOperationException>(() => frames[0].ToImage());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task FrameIndicesPickFramesWithRepeatsAndSkipThosePastTheEnd()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        VideoClip clip = TestClips.MovingGradient(64, 48, 20, 10);
        string path = await EncodeAsync(clip, ".mkv", VideoCodecs.Ffv1);
        try
        {
            List<VideoFrame> picked = await ReadAsync(path, new VideoDecodeOptions { FrameIndices = [7, 2, 2, 19, 25] });
            List<VideoFrame> fromStart = await ReadAsync(path, new VideoDecodeOptions { Start = TimeSpan.FromSeconds(1), FrameIndices = [0, 3] });

            Assert.Equal(4, picked.Count);
            Assert.Equal([0, 1, 2, 3], picked.Select(f => f.Index));
            int[] sources = [2, 2, 7, 19];
            for (int k = 0; k < sources.Length; k++)
            {
                Assert.True(picked[k].Data.Span.SequenceEqual(clip.Frames[sources[k]].Rgb.Span), $"pick {k}");
            }

            Assert.Equal(0.7, picked[2].Timestamp.TotalSeconds, 3);
            Assert.True(fromStart[1].Data.Span.SequenceEqual(clip.Frames[13].Rgb.Span));
            await Assert.ThrowsAsync<ArgumentException>(() => ReadAsync(path, new VideoDecodeOptions { FrameIndices = [0], FramesPerSecond = 2 }));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task CatalogReadsAClipWithItsAudio()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        var audio = new Audio.AudioBuffer(new float[48_000], 48_000, 1);
        VideoClip clip = TestClips.MovingGradient(32, 32, 10) with { Audio = audio };
        string path = TestClips.TempPath(".webm");
        try
        {
            await using (FileStream file = File.Create(path))
            {
                await new FfmpegVideoEncoder(VideoFormats.WebM).EncodeAsync(clip, file, null, TestContext.Current.CancellationToken);
            }

            var catalog = new VideoDecoderCatalog([new FfmpegVideoDecoder()]);

            VideoClip read = await catalog.ReadClipAsync(path, cancellationToken: TestContext.Current.CancellationToken);

            Assert.Equal(10, read.Frames.Count);
            Assert.Equal(10, read.FramesPerSecond, 3);
            Assert.NotNull(read.Audio);
            Assert.InRange(read.Audio.Duration.TotalSeconds, 0.95, 1.05);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task UnreadableFilesThrowInvalidData()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        string path = TestClips.TempPath(".mp4");
        try
        {
            await File.WriteAllBytesAsync(path, "not a video at all"u8.ToArray(), TestContext.Current.CancellationToken);

            await Assert.ThrowsAsync<InvalidDataException>(() => new FfmpegVideoDecoder().ProbeAsync(path, TestContext.Current.CancellationToken));
            await Assert.ThrowsAsync<InvalidDataException>(() => ReadAsync(path, null));
            await Assert.ThrowsAsync<FileNotFoundException>(() => new FfmpegVideoDecoder().ProbeAsync(path + ".missing", TestContext.Current.CancellationToken));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task LeavingTheEnumerationEarlyStopsTheDecoder()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        string path = await EncodeAsync(TestClips.MovingGradient(64, 48, 40), ".mkv", VideoCodecs.Ffv1);
        try
        {
            int count = 0;
            await foreach (VideoFrame frame in new FfmpegVideoDecoder().ReadFramesAsync(path, null, TestContext.Current.CancellationToken))
            {
                count++;
                if (frame.Index == 2)
                {
                    break;
                }
            }

            Assert.Equal(3, count);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task AudioChunksJoinToTheWholeTrack()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        // 10 s of a stereo 48 kHz tone in Opus, read at 16 kHz: chunks of 65,536 frames (#2163), the last one shorter, joined equal ReadAudioAsync.
        int rate = 48_000;
        float[] tone = new float[10 * rate * 2];
        for (int i = 0; i < tone.Length / 2; i++)
        {
            tone[2 * i] = tone[(2 * i) + 1] = (float)(0.5 * Math.Sin(2 * Math.PI * 440 * i / rate));
        }

        VideoClip clip = TestClips.MovingGradient(32, 32, 20, fps: 2) with { Audio = new Audio.AudioBuffer(tone, rate, 2) };
        string path = TestClips.TempPath(".webm");
        try
        {
            await new VideoEncoderCatalog([new FfmpegVideoEncoder(VideoFormats.WebM)]).SaveAsync(clip, path, new VideoEncodeOptions { AudioCodec = VideoCodecs.Opus }, TestContext.Current.CancellationToken);
            var decoder = new FfmpegVideoDecoder();

            var joined = new List<float>();
            var frames = new List<int>();
            await foreach (Audio.AudioBuffer chunk in decoder.ReadAudioChunksAsync(path, 16_000, TestContext.Current.CancellationToken))
            {
                using (chunk)
                {
                    Assert.Equal((16_000, 2), (chunk.SampleRate, chunk.Channels));
                    Assert.True(chunk.IsPooled);
                    frames.Add(chunk.FrameCount);
                    joined.AddRange(chunk.Samples.Span);
                }
            }

            using Audio.AudioBuffer whole = (await decoder.ReadAudioAsync(path, 16_000, TestContext.Current.CancellationToken))!;

            Assert.Equal(3, frames.Count);
            Assert.All(frames[..^1], count => Assert.Equal(65_536, count));
            Assert.InRange(frames[^1], 1, 65_536);
            Assert.InRange(whole.Duration.TotalSeconds, 9.95, 10.1);
            Assert.Equal(whole.Samples.ToArray(), joined);

            // Leaving early stops the decoder; the chunks it had queued go back to the pool.
            await foreach (Audio.AudioBuffer chunk in decoder.ReadAudioChunksAsync(path, 16_000, TestContext.Current.CancellationToken))
            {
                chunk.Dispose();
                break;
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task AFileWithoutAudioYieldsNoChunks()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        string path = await EncodeAsync(TestClips.MovingGradient(32, 32, 4), ".mkv", VideoCodecs.Ffv1);
        try
        {
            int count = 0;
            await foreach (Audio.AudioBuffer chunk in new FfmpegVideoDecoder().ReadAudioChunksAsync(path, 16_000, TestContext.Current.CancellationToken))
            {
                chunk.Dispose();
                count++;
            }

            Assert.Equal(0, count);
            Assert.Null(await new FfmpegVideoDecoder().ReadAudioAsync(path, 16_000, TestContext.Current.CancellationToken));
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static async Task<string> EncodeAsync(VideoClip clip, string extension, string codec)
    {
        string path = TestClips.TempPath(extension);
        var catalog = new VideoEncoderCatalog([.. FfmpegVideoEncoder.Formats.Select(f => new FfmpegVideoEncoder(f))]);
        await catalog.SaveAsync(clip, path, new VideoEncodeOptions { Codec = codec, Quality = 95 }, TestContext.Current.CancellationToken);
        return path;
    }

    private static async Task<List<VideoFrame>> ReadAsync(string path, VideoDecodeOptions? options)
    {
        var frames = new List<VideoFrame>();
        await foreach (VideoFrame frame in new FfmpegVideoDecoder().ReadFramesAsync(path, options, TestContext.Current.CancellationToken))
        {
            frames.Add(frame);
        }

        return frames;
    }
}
