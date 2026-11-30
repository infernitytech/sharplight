using Sharplight.Llm.Serving;
using Sharplight.Models;

namespace Sharplight.Families.Tests;

public partial class SpeculativeDecodingTests
{
    private static readonly string GigaChat4MtpModelPath = Path.Combine(Path.GetDirectoryName(ModelPath)!, "tiny-random-gigachat4-mtp");

    /// <summary>
    /// The tiny GigaChat4 with its NextN layer (<c>tools/mk_tiny_gigachat4_mtp.py</c> on tiny-random-gigachat4): "hf" (the checkpoint) or "gguf"
    /// (<c>tools/mk_tiny_gigachat4_gguf.py</c>, ai-sage's layout with the <c>blk.8.nextn.*</c> tensors).
    /// </summary>
    private static string GigaChat4MtpVariant(string variant) => variant switch
    {
        "hf" => GigaChat4MtpModelPath,
        "gguf" => Path.Combine(Path.GetDirectoryName(Path.GetDirectoryName(ModelPath))!, "gguf", "tiny-random-gigachat4-mtp-f32.gguf"),
        _ => throw new ArgumentOutOfRangeException(nameof(variant)),
    };

    /// <summary>
    /// GigaChat4's NextN layer (#201: latent attention with a dense clamped-SwiGLU MLP after the Gated DeltaNet / latent-attention trunk, every
    /// norm gated, the head's enorm / hnorm / shared_head.norm included) drafts through the latent decoder's head: one draft layer, and greedy
    /// output with it is token-identical to plain decoding. GPUs decode one sequence at a time (#284): then verification
    /// rows are row-invariant, so both runs compute the same bits. Steps of several sequences round differently on tensor-core GEMMs, and the
    /// prompts' repeated tokens give the sparse indexer near-ties that this rounding flips (layer 3, first row after the first prompt: the
    /// fourth and fifth scores are 0.03040 and 0.03017 in transformers' f32, and taking the fifth turns the next token from 79708 into 43125).
    /// </summary>
    [Theory]
    [InlineData("hf", false)]
    [InlineData("hf", true)]
    [InlineData("gguf", false)]
    [InlineData("gguf", true)]
    public async Task GigaChat4MtpHead_GreedyOutput_Matches_NonSpeculativeDecoding(string variant, bool vulkan)
        => await Matches_NonSpeculativeDecoding(GigaChat4MtpVariant(variant), vulkan, "mtp", vulkan, SamplingParams.GreedyDefault,
            m => Assert.Equal(1, m.Definition.Properties[WellKnown.DraftLayers]), slots: vulkan ? 1 : Slots);

    /// <summary>
    /// The GigaChat4 head proposes the reference drafts: the remote code's trunk (final-norm hidden states) and its own GigaChat4DecoderLayer and
    /// GatedNorm modules loaded with the NextN layer (<c>tools/mk_tiny_gigachat4_mtp.py</c>; smallest top-2 gap 0.096); the first draft from the
    /// prompt rows, two more chained on the head's normed output.
    /// </summary>
    [Theory]
    [InlineData("hf", false)]
    [InlineData("hf", true)]
    [InlineData("gguf", false)]
    [InlineData("gguf", true)]
    public async Task GigaChat4MtpHead_Proposes_ReferenceDrafts(string variant, bool vulkan)
        => await Proposes_ReferenceDrafts(GigaChat4MtpVariant(variant), [], Path.Combine(GigaChat4MtpModelPath, "gigachat4_mtp_reference.json"), vulkan,
            cpuFallback: false);
}
