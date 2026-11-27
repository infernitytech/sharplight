using Sharplight.Llm.Serving;
using Sharplight.Models;

namespace Sharplight.Families.Tests;

public partial class SpeculativeDecodingTests
{
    private static readonly string Raon1NanoModelPath = Path.Combine(Path.GetDirectoryName(ModelPath)!, "tiny-random-raon1-nano");

    /// <summary>The tiny Raon-1 nano as a variant: "hf" (the checkpoint with KRAFTON's mtp/model.safetensors) or "gguf" (the fork's conversion with the MTP block).</summary>
    private static string Raon1NanoVariant(string variant) => variant switch
    {
        "hf" => Raon1NanoModelPath,
        "gguf" => Path.Combine(Path.GetDirectoryName(Path.GetDirectoryName(ModelPath))!, "gguf", "tiny-random-raon1-nano-f32.gguf"),
        _ => throw new ArgumentOutOfRangeException(nameof(variant)),
    };

    /// <summary>
    /// Raon-1 nano's MTP block (one NoPE MLA layer on fresh Raon_mHC streams of its input, no per-layer input; tied head) proposes the drafts of
    /// KRAFTON's Raon1NanoMTP (<c>tools/raon1_nano_mtp_reference.py</c>): the first from the prompt rows, two more chained on the head's own
    /// normed output.
    /// </summary>
    [Theory]
    [InlineData("hf", false)]
    [InlineData("hf", true)]
    [InlineData("gguf", false)]
    [InlineData("gguf", true)]
    public async Task Raon1NanoMtpHead_Proposes_ReferenceDrafts(string variant, bool vulkan)
    {
        await Proposes_ReferenceDrafts(Raon1NanoVariant(variant), [], Path.Combine(Raon1NanoModelPath, "raon1_nano_mtp_reference.json"), vulkan,
            cpuFallback: false);
    }

    /// <summary>
    /// The real KRAFTON/Raon-1-nano (BF16 with mtp/model.safetensors, and the F16 / Q8_0 GGUFs with the MTP block; on the GPU, opt-in with
    /// <c>SHARPLIGHT_TEST_LARGE=1</c>) proposes the drafts of KRAFTON's Raon1NanoMTP on the BF16 weights in float32 for three chat prompts
    /// (<c>tools/raon1_nano_mtp_reference.py ~/models/hf/Raon-1-nano prompts.json</c>; smallest top-2 gap 0.115).
    /// </summary>
    [Theory]
    [InlineData("hf/Raon-1-nano")]
    [InlineData("gguf/Raon-1-nano/raon-1-nano-F16_MTP.gguf")]
    [InlineData("gguf/Raon-1-nano/raon-1-nano-Q8_0_MTP.gguf")]
    public async Task Raon1NanoRealMtpHead_Proposes_ReferenceDrafts(string model)
    {
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_LARGE") is null, "large model: set SHARPLIGHT_TEST_LARGE=1 to run it");
        string models = Path.GetDirectoryName(Path.GetDirectoryName(ModelPath))!;
        await Proposes_ReferenceDrafts(Path.Combine(models, model), [], Path.Combine(models, "hf", "Raon-1-nano", "raon1_nano_mtp_reference.json"), vulkan: true,
            cpuFallback: false);
    }

    /// <summary>Greedy output with Raon-1 nano's MTP block drafting is token-identical to plain decoding.</summary>
    [Theory]
    [InlineData("hf", false)]
    [InlineData("hf", true)]
    [InlineData("gguf", true)]
    public async Task Raon1NanoMtpHead_GreedyOutput_Matches_NonSpeculativeDecoding(string variant, bool vulkan)
    {
        await Matches_NonSpeculativeDecoding(Raon1NanoVariant(variant), vulkan, "mtp", vulkan, SamplingParams.GreedyDefault,
            m => Assert.Equal(1, m.Definition.Properties[WellKnown.DraftLayers]));
    }
}
