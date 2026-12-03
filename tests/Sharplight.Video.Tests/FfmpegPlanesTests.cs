using FFmpeg.AutoGen;
using Sharplight.Video.Ffmpeg;

namespace Sharplight.Video.Tests;

/// <summary>
/// <c>sws_scale</c> is called through a function pointer with four planes read through the frame's address (#1185): FFmpeg.AutoGen's
/// <c>byte*[]</c> delegate is marshalled wrongly on .NET 11 rc.3 ("bad src/dst image pointers", black frames, segfaults).
/// </summary>
public sealed unsafe class FfmpegPlanesTests
{
    [Fact]
    public void FramePlanesAndStridesAreReadInPlace()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        AVFrame* frame = ffmpeg.av_frame_alloc();
        try
        {
            frame->format = (int)AVPixelFormat.AV_PIX_FMT_YUV420P;
            frame->width = 34;
            frame->height = 20;
            Assert.True(ffmpeg.av_frame_get_buffer(frame, 0) >= 0);

            byte*[] data = FfmpegPlanes.Data(frame);
            int[] strides = FfmpegPlanes.Strides(frame);

            Assert.Equal(FfmpegPlanes.Count, data.Length);
            Assert.Equal(FfmpegPlanes.Count, strides.Length);
            for (uint i = 0; i < FfmpegPlanes.Count; i++)
            {
                Assert.True(data[i] == frame->data[i], $"plane {i}");
                Assert.Equal(frame->linesize[i], strides[i]);
            }

            Assert.True(data[1] != null && data[2] != null && data[3] == null);
            Assert.True(strides[1] >= 17 && strides[2] >= 17);
        }
        finally
        {
            ffmpeg.av_frame_free(&frame);
        }
    }

    [Fact]
    public void PackedImagesArePaddedToFourPlanes()
    {
        byte* pixels = stackalloc byte[12];

        Assert.True(FfmpegPlanes.Packed(pixels) is [var first, null, null, null] && first == pixels);
        Assert.Equal([12, 0, 0, 0], FfmpegPlanes.Packed(12));
    }

    [Fact]
    public void ScaleConvertsAYuvFrameToRgb()
    {
        if (!BundledFfmpeg.IsAvailable)
        {
            return;
        }

        AVFrame* frame = ffmpeg.av_frame_alloc();
        SwsContext* scale = null;
        try
        {
            frame->format = (int)AVPixelFormat.AV_PIX_FMT_YUV420P;
            frame->width = 34;
            frame->height = 20;
            Assert.True(ffmpeg.av_frame_get_buffer(frame, 0) >= 0);
            new Span<byte>(frame->data[0], frame->linesize[0] * 20).Fill(180);
            new Span<byte>(frame->data[1], frame->linesize[1] * 10).Fill(128);
            new Span<byte>(frame->data[2], frame->linesize[2] * 10).Fill(128);
            scale = ffmpeg.sws_getContext(34, 20, AVPixelFormat.AV_PIX_FMT_YUV420P, 34, 20, AVPixelFormat.AV_PIX_FMT_RGB24, (int)(SwsFlags.SWS_BICUBIC | SwsFlags.SWS_ACCURATE_RND | SwsFlags.SWS_FULL_CHR_H_INT), null, null, null);
            Assert.True(scale != null);
            var rgb = new byte[34 * 20 * 3];

            int rows;
            fixed (byte* pixels = rgb)
            {
                rows = FfmpegPlanes.Scale(scale, FfmpegPlanes.Data(frame), FfmpegPlanes.Strides(frame), 0, 20, FfmpegPlanes.Packed(pixels), FfmpegPlanes.Packed(34 * 3));
            }

            Assert.Equal(20, rows);
            Assert.All(rgb, value => Assert.InRange(value, 180, 200));
        }
        finally
        {
            ffmpeg.sws_freeContext(scale);
            ffmpeg.av_frame_free(&frame);
        }
    }

    [Fact]
    public void ScaleRejectsArraysShorterThanFourPlanes()
    {
        byte* pixels = stackalloc byte[12];

        Assert.Throws<ArgumentException>(() => FfmpegPlanes.Scale(null, [pixels], [12], 0, 1, FfmpegPlanes.Packed(pixels), FfmpegPlanes.Packed(12)));
    }
}
