using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary>
/// Video input of Qwen2-VL / Qwen2.5-VL mmproj files (#1068): <c>qwen2vl_merger</c> and <c>qwen2.5vl_merger</c> take <c>&lt;|video_pad|&gt;</c> with the
/// slice index (Qwen2-VL) or 2 positions per second (Qwen2.5-VL's tokens_per_second in every release; the file does not store it) as M-RoPE time;
/// Qwen3-VL's merger takes no video here (its prompt writes timestamps as text).
/// </summary>
public class ClipVideoKeysTests
{
    [Theory]
    [InlineData("qwen2vl_merger", 0f)]
    [InlineData("qwen2.5vl_merger", 2f)]
    [InlineData("qwen3vl_merger", -1f)]
    public void Qwen_mergers_take_video(string projector, float positionsPerSecond)
    {
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            ["general.architecture"] = "clip",
            ["clip.projector_type"] = projector,
            ["clip.vision.block_count"] = 2u,
            ["clip.vision.embedding_length"] = 32u,
            ["clip.vision.feed_forward_length"] = 64u,
            ["clip.vision.attention.head_count"] = 2u,
            ["clip.vision.patch_size"] = 14u,
            ["clip.vision.projection_dim"] = 64u,
            ["clip.vision.image_size"] = 560u,
        };
        var md = new ClipGgufMapping().MapHyperParameters(new GgufMetadataView(metadata, "clip"));
        string a = (projector == "qwen3vl_merger" ? "qwen3_5" : "decoder") + ".vision.";
        if (positionsPerSecond < 0)
        {
            Assert.DoesNotContain(a + "video.token", md.Keys);
            return;
        }

        Assert.Equal("<|video_pad|>", md[a + "video.token"]);
        Assert.Equal(positionsPerSecond, md[a + "video.positions_per_second"]);
    }
}
