using Sharplight.Architectures;
using Sharplight.Video;

namespace Sharplight.Vision.Tests;

/// <summary>Video slices (#964) and transformers' audio-in-video chunking, without model assets.</summary>
public class VideoPreprocessingTests
{
    private static VisionParameters Tower() => VisionParameters.FromMetadata(new Dictionary<string, object>
    {
        ["v.layer_count"] = 1, ["v.hidden_size"] = 32, ["v.ffn_hidden_size"] = 64, ["v.head_count"] = 2, ["v.patch_size"] = 14,
        ["v.temporal_patch_size"] = 2, ["v.spatial_merge_size"] = 2, ["v.out_hidden_size"] = 64, ["v.video.token"] = "<|video_pad|>",
    }, "v.")!;

    private static ImageInput Frame(int width, int height, byte value)
    {
        var rgb = new byte[width * height * 3];
        Array.Fill(rgb, value);
        return new ImageInput(width, height, rgb);
    }

    [Fact]
    public void Frames_go_into_slices_of_the_temporal_patch_size_with_the_last_frame_repeated()
    {
        var p = Tower();
        Assert.True(p.TakesVideo);
        Assert.False(p.TakesAudioInVideo);
        // Five 56 x 56 frames at 1 fps: three slices of 2 s, the last one frame 4 twice; the frames grow to the video minimum (128 merged tokens).
        var video = new VisionPreprocessor(p).ProcessVideo(new VideoClip([.. Enumerable.Range(0, 5).Select(f => Frame(56, 56, (byte)(40 * f)))], 1.0));
        Assert.Equal(3, video.Slices.Count);
        Assert.Equal(2f, video.SecondsPerSlice);
        var slice = video.Slices[0];
        Assert.True((long)slice.Width * slice.Height >= VisionParameters.DefaultVideoMinPixels);
        Assert.Equal(slice.MergedWidth * slice.MergedHeight * video.Slices.Count, video.Rows);
        int area = 14 * 14;
        // A patch is (channel, frame, row, col): its two frames differ in slices 0 and 1, not in the padded slice 2.
        Assert.NotEqual(video.Slices[0].Patches[0], video.Slices[0].Patches[area]);
        Assert.Equal(video.Slices[2].Patches[0], video.Slices[2].Patches[area]);
        Assert.NotEqual(video.Slices[1].Patches[area], video.Slices[2].Patches[area]);
    }

    [Fact]
    public void A_tower_without_a_video_token_takes_no_video()
    {
        var p = VisionParameters.FromMetadata(new Dictionary<string, object>
        {
            ["v.layer_count"] = 1, ["v.hidden_size"] = 32, ["v.head_count"] = 2, ["v.patch_size"] = 14, ["v.spatial_merge_size"] = 2, ["v.out_hidden_size"] = 64,
        }, "v.")!;
        Assert.Throws<NotSupportedException>(() => new VisionPreprocessor(p).ProcessVideo(new VideoClip([Frame(56, 56, 1)], 2.0)));
    }

    [Fact]
    public void Video_frames_must_share_one_size()
        => Assert.Throws<ArgumentException>(() => new VideoClip([Frame(56, 56, 1), Frame(28, 56, 1)], 2.0));

    [Fact]
    public void Chunks_advance_by_one_at_most_per_row_as_in_transformers()
    {
        // transformers' get_chunked_index: a jump over several chunks only opens the next one, so a slice's rows can be split.
        Assert.Equal([(0, 2), (2, 3), (3, 4), (4, 5)], Qwen35Multimodal.ChunkedIndex([0, 0, 100, 100, 200], 50));
        Assert.Equal([(0, 50), (50, 100), (100, 125)], Qwen35Multimodal.ChunkedIndex([.. Enumerable.Range(0, 125)], 50));
        Assert.Equal([(0, 3)], Qwen35Multimodal.ChunkedIndex([0, 10, 49], 50));
    }
}
