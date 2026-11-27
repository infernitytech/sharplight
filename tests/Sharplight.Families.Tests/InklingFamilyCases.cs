using static Sharplight.Families.Tests.FamilyGenerationTests;

namespace Sharplight.Families.Tests;

/// <summary>
/// Inkling (Thinking Machines, bring-up round 11 of docs/model-support.md). The tiny checkpoint and its reference come from
/// <c>tools/mk_tiny_inkling.py</c> (transformers' InklingForCausalLM), the GGUF from the unsloth fork's converter; every case skips when its
/// files are missing.
/// </summary>
internal static class InklingFamilyCases
{
    private const string Prompt = "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art";

    private static readonly int[] InklingIds = [280, 418, 444, 878, 468, 564, 875, 107, 437, 214, 864, 19, 376, 858, 780, 947, 712, 33, 368, 712, 511, 515, 442, 373];

    private static readonly int[] Inkling2Ids = [210, 206, 393, 715, 832, 234, 565, 427, 490, 481, 796, 274, 35, 553, 306, 126, 934, 749, 562, 987, 735, 36, 164, 201];

    private static readonly int[] Inkling2SmallIds = [879, 681, 526, 586, 988, 412, 376, 730, 945, 479, 779, 725, 738, 547, 262, 546, 523, 45, 652, 174, 732, 845, 310, 604];

    /// <summary>The cases, appended to the case list of <see cref="FamilyGenerationTests"/>.</summary>
    public static readonly Case[] All =
    [
        // Sliding-window layers with one kv head and full layers with two, residual short convolutions of k / v / attention / MLP outputs, the
        // query-conditioned relative bias, the log-floor temperature (floor 8), router-scored shared experts, embedding norm, logits divided by
        // the width multiplier and cut to the unpadded vocabulary (published model.llm.* layout with interleaved w13 projections).
        new("tiny-random-inkling HF (inkling_mm_model)", "hf/tiny-random-inkling", Prompt, "ids", InklingIds, ""),
        // The same checkpoint through the fork's converter (tools/convert_tiny_gguf.py, GPT-2 pre-tokenizer); the fork's llama.cpp gives the
        // reference ids.
        new("tiny-random-inkling f32 GGUF (inkling, unsloth llama.cpp)", "gguf/tiny-random-inkling-f32.gguf", Prompt, "ids", InklingIds, ""),
        // Inkling 2 Mini (inkling2_loop, tools/mk_tiny_inkling2.py): block attention residuals over normalized rows, per-token sinks, output gates,
        // L2 clips, static and per-token key / value convolutions, softcapped SwiGLU experts, the loop over layers 2-5 run 3 times with message
        // gates, the final logit soft cap and the unpadded vocabulary, in the release's layout (transformers 5.24 reference). f32 KV caches: the
        // tiny random router has near-tied expert scores, and f16 key / value rounding switches experts in some of the 20 layer passes.
        new("tiny-random-inkling2 HF (inkling2_loop)", "hf/tiny-random-inkling2", Prompt, "ids", Inkling2Ids, "", F32KvCache: true),
        // The same checkpoint through llama.cpp HEAD's converter (tools/convert_tiny_gguf.py; per-layer message queries loop_msg_query). The
        // reference is transformers': llama.cpp HEAD's inkling2_loop (a07831a) gives other ids on this checkpoint from step 5 (prompt logits
        // 2.7 off; docs/model-support.md section 25), so the case checks that the GGUF import runs the HF import's model.
        new("tiny-random-inkling2 f32 GGUF (inkling2_loop, llama.cpp HEAD converter)", "gguf/tiny-random-inkling2-f32.gguf", Prompt, "ids", Inkling2Ids, "",
            F32KvCache: true),
        // Inkling-2-Small (inkling2: the blocks without the loop; mk_tiny_inkling2.py ... small): transformers 5.24's Inkling2ForCausalLM and
        // llama.cpp HEAD (tools/llamacpp_greedy.c on the GGUF below) give the same 24 ids.
        new("tiny-random-inkling2-small HF (inkling2)", "hf/tiny-random-inkling2-small", Prompt, "ids", Inkling2SmallIds, ""),
        new("tiny-random-inkling2-small f32 GGUF (inkling2, llama.cpp HEAD)", "gguf/tiny-random-inkling2-small-f32.gguf", Prompt, "ids", Inkling2SmallIds, ""),
    ];
}
