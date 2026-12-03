using FFmpeg.AutoGen;
using Sharplight.Video.Ffmpeg;

namespace Sharplight.Video.Tests;

/// <summary>
/// <c>sws_scale</c> gets four planes read through the frame's address (#1185): FFmpeg.AutoGen's implicit
/// <c>byte_ptrArray8</c> conversion copied only plane 0 on .NET 11 rc.3, so YUV frames failed FFmpeg's pointer check.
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
}
