using Sharplight.Tests;
using Sharplight.Video.Ffmpeg;

namespace Sharplight.Video.Tests;

/// <summary>
/// Decoded frames own pooled pixels (#1514, docs/api/buffers/vision-image.md): a consumer that disposes its frames hands every buffer back, repeated
/// frames (a higher output rate) are copies the consumer disposes on its own, dropped frames are returned by the decoder, and one decoded frame
/// allocates no frame-sized array in steady state.
/// </summary>
public sealed class FramePoolingTests
{
    [Theory]
    [InlineData(null)]
    [InlineData(20.0)]
    [InlineData(5.0)]
    public async Task Disposed_frames_go_back_to_the_registered_pool(double? rate)
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        string path = await EncodeAsync(TestClips.MovingGradient(64, 48, 10));
        try
        {
            var pool = new CountingBufferPool();
            var decoder = new FfmpegVideoDecoder(pool: pool);
            var frames = new List<VideoFrame>();
            await foreach (VideoFrame frame in decoder.ReadFramesAsync(path, new VideoDecodeOptions { FramesPerSecond = rate }, TestContext.Current.CancellationToken))
            {
                frames.Add(frame);
            }

            int expected = rate switch { 20.0 => 20, 5.0 => 5, _ => 10 };
            Assert.Equal(expected, frames.Count);
            Assert.Equal(expected, pool.Outstanding);
            var pixels = frames.Select(f => f.Data.ToArray()).ToList();
            if (rate == 20.0)
            {
                // A doubled frame is the same picture in its own buffer.
                Assert.Equal(pixels[0], pixels[1]);
                Assert.NotEqual(pixels[1], pixels[2]);
            }

            foreach (var frame in frames)
            {
                frame.Dispose();
            }

            Assert.Equal(0, pool.Outstanding);
            Assert.Throws<ObjectDisposedException>(() => frames[0].Data);
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    /// A consumer that disposes each frame inside the loop (the documented pattern) while the decoder runs ahead on its own thread: repeated
    /// frames must be copied before the original buffer is handed on (review of #1514: the copy used to read a frame the consumer had
    /// already disposed). Covers a raised frame rate and repeated <see cref="VideoDecodeOptions.FrameIndices"/> picks.
    /// </summary>
    [Theory]
    [InlineData("rate")]
    [InlineData("picks")]
    public async Task Frames_disposed_at_once_keep_repeats_intact(string mode)
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        string path = await EncodeAsync(TestClips.MovingGradient(64, 48, 10));
        try
        {
            var options = mode == "rate"
                ? new VideoDecodeOptions { FramesPerSecond = 40 }
                : new VideoDecodeOptions { FrameIndices = [0, 0, 0, 1, 1] };
            int expected = mode == "rate" ? 40 : 5;
            for (int run = 0; run < 5; run++)
            {
                var pool = new CountingBufferPool();
                var decoder = new FfmpegVideoDecoder(pool: pool);
                var pixels = new List<byte[]>();
                await foreach (VideoFrame frame in decoder.ReadFramesAsync(path, options, TestContext.Current.CancellationToken))
                {
                    using (frame)
                    {
                        Assert.Equal(pixels.Count, frame.Index);
                        pixels.Add(frame.Data.ToArray());
                    }
                }

                Assert.Equal(expected, pixels.Count);
                if (mode == "rate")
                {
                    // The source runs at 10 fps: each frame fills four slots.
                    for (int i = 0; i < pixels.Count; i++)
                    {
                        Assert.Equal(pixels[i - (i % 4)], pixels[i]);
                    }

                    Assert.NotEqual(pixels[3], pixels[4]);
                }
                else
                {
                    Assert.Equal(pixels[0], pixels[1]);
                    Assert.Equal(pixels[0], pixels[2]);
                    Assert.Equal(pixels[3], pixels[4]);
                    Assert.NotEqual(pixels[2], pixels[3]);
                }

                Assert.Equal(0, pool.Outstanding);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task A_clip_read_from_a_file_owns_the_decoded_pixels()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        string path = await EncodeAsync(TestClips.MovingGradient(64, 48, 6));
        try
        {
            var pool = new CountingBufferPool();
            var catalog = new VideoDecoderCatalog([new FfmpegVideoDecoder(pool: pool)]);
            var clip = await catalog.ReadClipAsync(path, null, TestContext.Current.CancellationToken);
            Assert.Equal(6, clip.Frames.Count);
            Assert.Equal(6, pool.Outstanding);
            clip.Dispose();
            Assert.Equal(0, pool.Outstanding);
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    /// Allocation check of one decoded frame (#1514): 320x240 RGB frames (230 KB each) read by a consumer that disposes them. With the pool the
    /// buffer of the previous frame is reused, so the steady-state cost per frame is the frame objects and FFmpeg's plane arrays, not the pixels.
    /// </summary>
    [Fact]
    public async Task One_decoded_frame_allocates_no_frame_sized_array()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        const int Frames = 40;
        string path = await EncodeAsync(TestClips.MovingGradient(320, 240, Frames));
        try
        {
            long pooled = Measure(path, BufferPool.Shared);
            long unpooled = Measure(path, new CountingBufferPool());
            TestContext.Current.SendDiagnosticMessage($"one decoded 320x240 RGB frame: pooled {pooled} B, without reuse {unpooled} B");
            Assert.True(pooled < 16 * 1024, $"a pooled frame allocated {pooled} B");
            // A frame is emitted when the next one is decoded, so the window holds one decode fewer than emissions (34 / 35).
            Assert.True(unpooled >= 320 * 240 * 3 * 9 / 10, $"a frame without reuse allocated {unpooled} B");
        }
        finally
        {
            File.Delete(path);
        }
    }

    // The bytes allocated on this thread per frame by the reader (the decoder's own loop, without the channel to the consumer).
    private static long Measure(string path, BufferPool pool)
    {
        using var reader = new FfmpegVideoReader(path, pool);
        int count = 0;
        long first = 0;
        reader.ReadFrames(new VideoDecodeOptions(), frame =>
        {
            frame.Dispose();
            if (++count == 5)
            {
                first = GC.GetAllocatedBytesForCurrentThread();
            }
        }, TestContext.Current.CancellationToken);
        return (GC.GetAllocatedBytesForCurrentThread() - first) / (count - 5);
    }

    private static async Task<string> EncodeAsync(VideoClip clip)
    {
        string path = TestClips.TempPath(".mkv");
        var catalog = new VideoEncoderCatalog([.. FfmpegVideoEncoder.Formats.Select(f => new FfmpegVideoEncoder(f))]);
        await catalog.SaveAsync(clip, path, new VideoEncodeOptions { Codec = VideoCodecs.Ffv1, Quality = 95 }, TestContext.Current.CancellationToken);
        return path;
    }
}
