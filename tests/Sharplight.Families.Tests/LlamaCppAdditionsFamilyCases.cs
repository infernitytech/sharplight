using static Sharplight.Families.Tests.FamilyGenerationTests;

namespace Sharplight.Families.Tests;

/// <summary>
/// Architectures llama.cpp added after the pinned parity commit 8ca5a80 (docs/model-support.md section 26). The tiny checkpoints come from
/// <c>tools/mk_tiny_remote_code.py</c>; their references are greedy ids from transformers running the shipped modeling code
/// (<c>tools/hf_greedy_reference.py</c>), and the GGUF files llama.cpp's converter writes from them give the same text on llama.cpp b12798
/// (9fa7a33) unless a case says otherwise. Every case skips when its files are missing.
/// </summary>
internal static class LlamaCppAdditionsFamilyCases
{
    private const string Prompt = "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art";

    // Reference ids shared by a Hugging Face case and the GGUF converted from it. Declared before All, which reads them.
    private static readonly int[] DomynEdgeIds = [61641, 61641, 61641, 61641, 61641, 61641, 26466, 44786, 17650, 7904, 8735, 47416, 47416, 47416, 23678, 101963,
        101963, 64974, 103280, 15925, 105556, 9700, 9700, 9700];

    // Hunyuan v4 Flash (tools/mk_tiny_hy_v4_flash.py, no transformers class): greedy ids of llama.cpp HEAD a07831a (tools/llamacpp_greedy.c) on the
    // f32 GGUF its converter writes from the checkpoint, up to the tiny tokenizer's end of text (id 0, the 20th); smallest top-2 margin 0.062.
    // 8 indexer heads: with fewer, pools often score exactly 0 (every head's dot negative), and llama.cpp's top-k breaks such ties in no
    // defined order (the smallest pick margin is now 1.4%).
    private static readonly int[] HyV4FlashIds = [793, 48, 335, 991, 340, 772, 162, 899, 51, 988, 131, 773, 523, 262, 177, 831, 513, 756, 899];

    private static readonly int[] Zaya1Ids = [125430, 125430, 112308, 138022, 154165, 97758, 60857, 19136, 111506, 128030, 180860, 106083, 171838, 186001,
        126831, 193772, 33430, 112308, 247982, 243323, 176748, 116330, 94579, 112308];

    private static readonly int[] Raon1Ids = [14698, 125645, 130317, 114135, 209626, 205830, 216895, 106556, 244185, 52926, 120701, 31644, 40155, 124286,
        181149, 60923, 220082, 257274, 244670, 113180, 255343, 91987, 75400, 7044];

    private static readonly int[] Raon1SteerIds = [210247, 144167, 207765, 249624, 225638, 6841, 135515, 88719, 250411, 141806, 206684, 151994, 171587, 92449,
        216070, 143576, 161894, 19857, 52833, 117613, 148731, 125715, 39600, 97346];

    private static readonly int[] Raon1NanoIds = [139396, 252896, 51363, 256282, 161551, 95063, 20468, 57199, 52913, 81765, 43087, 6557, 172594, 205741,
        14183, 10056, 49679, 246797, 217293, 22891, 113898, 147019, 172209, 167328];

    // Raon-1 nano's chat prompt with thinking on (the template's default) and KRAFTON/Raon-1-nano's greedy answer from the remote code in float32 on the
    // BF16 weights (transformers 5.24), up to its <|im_end|>; smallest margin 0.051 (token 12).
    private const string Raon1NanoChatPrompt = "<|im_start|>user\nExplain in a short paragraph why the sky is blue.<|im_end|>\n<|im_start|>assistant\n<think>\n";

    // The same with thinking off (<think></think>, enable_thinking false).
    private const string Raon1NanoChatPromptNoThinking = "<|im_start|>user\nExplain in a short paragraph why the sky is blue.<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n";

    private static readonly int[] Raon1NanoChatIds = [171038, 3502, 394, 259214, 269, 682, 12420, 6006, 7102, 1540, 21083, 154077, 166491, 172226, 5621, 39,
        176847, 59, 16973, 7102, 37229, 459, 30963, 920, 9391, 189003, 44, 167616, 12420, 1928, 7102, 293, 45059, 46];

    /// <summary>The cases, appended to the case list of <see cref="FamilyGenerationTests"/>.</summary>
    // Kolibri 1.1 (tools/mk_tiny_kolibri11.py, transformers' native kolibri1_1): sliding layers and sparse NoPE layers with NVFP4 keys and values,
    // two pool layers, reindexers and layers reading another layer's keys and values, a dense first layer. The small budgets of tiny-random-kolibri1_1
    // (top 4 plus 2 sink and 4 latest positions, pools of 4 blocks of 4) make every row past the 10th sparse and past the 16th pooled; smallest
    // margin 0.023 (step 16). Its GGUF (tools/convert_tiny_kolibri11_gguf.py: llama.cpp PR 32891's converter plus the sink / local keys llama.cpp
    // fixes at 8 / 128) is checked against the same transformers ids.
    private static readonly int[] Kolibri11Ids = [176, 502, 1023, 906, 162, 1018, 806, 742, 798, 141, 909, 67, 620, 802, 282, 905, 546, 335, 622, 616, 339, 871, 988, 223];

    // tiny-random-kolibri1_1-llamacpp: llama.cpp's constants (8 sink and 128 latest positions, the query heads of key head 0), top 8, so the rows of
    // this 237-token prompt past the 144th are sparse (no pools below 16K). transformers and llama.cpp PR 32891 (tools/llamacpp_greedy.c with
    // LLAMA_GREEDY_FA=0: CPU flash attention rounds the queries to f16, which the NVFP4 rounding amplifies) give the same ids; cut before step 22,
    // whose top two differ by 0.0056.
    private const string Kolibri11Prompt = "The old harbor town woke slowly each morning, as the fishing boats creaked against their ropes and the gulls argued over scraps on the stone quay. Marta walked down the hill with a basket on her arm, past the baker who was already sliding trays of bread from the oven, past the school with its faded blue shutters, and past the little square where the men sat playing cards in the shade. She had lived here all her life, and yet every day the light on the water seemed new to her. At the market she bought apples, salted fish, and a bundle of herbs from a woman who told her that rain was coming before the weekend.";

    private static readonly int[] Kolibri11LlamaCppIds = [285, 593, 343, 335, 417, 852, 411, 803, 489, 431, 74, 462, 443, 51, 593, 444, 339, 852, 486, 411, 717, 440];

    public static readonly Case[] All =
    [
        new("tiny-random-kolibri1_1 HF (kolibri1_1 sparse attention, pools, shared KV, transformers)", "hf/tiny-random-kolibri1_1", Prompt, "ids", Kolibri11Ids, "",
            Tokens: 24, F32KvCache: true),
        new("tiny-random-kolibri1_1 f32 GGUF (kolibri1 1.1, transformers ids)", "gguf/tiny-random-kolibri1_1-f32.gguf", Prompt, "ids", Kolibri11Ids, "",
            Tokens: 24, F32KvCache: true),
        new("tiny-random-kolibri1_1-llamacpp HF (kolibri1_1, llama.cpp constants, transformers)", "hf/tiny-random-kolibri1_1-llamacpp", Kolibri11Prompt, "ids",
            Kolibri11LlamaCppIds, "", Tokens: 22, F32KvCache: true, Context: 512),
        new("tiny-random-kolibri1_1-llamacpp f32 GGUF (kolibri1 1.1, llama.cpp PR 32891)", "gguf/tiny-random-kolibri1_1-llamacpp-f32.gguf", Kolibri11Prompt, "ids",
            Kolibri11LlamaCppIds, "", Tokens: 22, F32KvCache: true, Context: 512),
        // Domyn Edge (domynedge, remote code): sandwich norms, unweighted q norm and weighted k norm, rope only on the sliding-window layers, whose
        // heads are half the size of the full layers' (per-layer head sizes and attention scales). Smallest margin 0.21 (seed 1, weight std 0.08).
        new("tiny-random-domynedge HF (domynedge, remote code)", "hf/tiny-random-domynedge", Prompt, "ids", DomynEdgeIds, ""),
        new("tiny-random-domynedge f32 GGUF (domynedge, llama.cpp)", "gguf/tiny-random-domynedge-hf-f32.gguf", Prompt, "ids", DomynEdgeIds, ""),

        // Hunyuan v4 Flash (hy_v4_flash): sparse layers with the pooled indexer (pools of 4, index_topk 8: the best earlier pool plus the query's
        // own) and sliding-window layers (window 8, twice the heads), sandwich norms, latent MoE, hyper-connections and two Engram modules.
        // F32 KV cache: the pooled keys come from f16 cache rows otherwise, which can swap the indexer's picks.
        // The checkpoint itself (no transformers class: its reference_logits.json holds llama.cpp's prompt logits of the GGUF).
        new("tiny-random-hy-v4-flash HF (hy_v4_flash, llama.cpp reference)", "hf/tiny-random-hy-v4-flash", Prompt, "ids", HyV4FlashIds, "", F32KvCache: true),
        new("tiny-random-hy-v4-flash f32 GGUF (hy_v4_flash, llama.cpp)", "gguf/tiny-random-hy-v4-flash-f32.gguf", Prompt, "ids", HyV4FlashIds, "", F32KvCache: true),

        // ZAYA1 (zaya, transformers): CCA attention (depthwise + grouped q/k convolutions, residual mean-of-heads paths, L2-normalized q/k with a
        // key temperature, delayed values), the MLP router with a router state carried across layers and a skip expert, per-channel residual
        // scales and an input scale (tools/mk_tiny_zaya1.py).
        // Smallest greedy margin 0.087; the router's top-1 has near-ties that f16 KV rounding flips on the CPU, so the caches stay f32.
        // transformers resets the skip expert's class bias to -1 on load (as stored in ZAYA1-8B), so the skip expert never wins here.
        new("tiny-random-zaya1 HF (zaya, transformers)", "hf/tiny-random-zaya1", Prompt, "ids", Zaya1Ids, "", F32KvCache: true),
        new("tiny-random-zaya1 f32 GGUF (zaya1, llama.cpp)", "gguf/tiny-random-zaya1-f32.gguf", Prompt, "ids", Zaya1Ids, "", F32KvCache: true),
        // The same with the skip expert's class bias 0 (TINY_SKIP_BIAS=0): it wins for part of the tokens and zeroes their MoE output. Only
        // llama.cpp honours the stored bias, so the reference is the text of llama.cpp b12798's llama-simple (which, unlike llama-completion,
        // accepts the trailing <|im_end|> the tokenizer adds); it leaves the plain model's text after 12 tokens.
        new("tiny-random-zaya1-skip f32 GGUF (zaya1 skip expert, llama.cpp)", "gguf/tiny-random-zaya1-skip-f32.gguf", Prompt, "text", [],
            " Herzog Herzogक्रमा सलाहकारстинreservedutzer اللہ Recommendation GLC看一下migration unt ব্যবসার fearedotusの関係 ร่วมSheikhSheikh coloridoக்குற прикла<unused5720>", Tokens: 24, F32KvCache: true),
        // Both rewritten in the layout of the pre-mainline fork (arch zaya, 2 x layers blocks, unfolded residual scalings; #120) by
        // tools/zaya1-gguf-to-zaya-fork.py: ZayaGgufMapping maps them back onto the same canonical weights.
        new("tiny-random-zaya1 f32 GGUF, fork layout (zaya, 12 blocks)", "gguf/tiny-random-zaya1-fork-f32.gguf", Prompt, "ids", Zaya1Ids, "", F32KvCache: true),
        new("tiny-random-zaya1-skip f32 GGUF, fork layout (zaya, 12 blocks)", "gguf/tiny-random-zaya1-skip-fork-f32.gguf", Prompt, "text", [],
            " Herzog Herzogक्रमा सलाहकारстинreservedutzer اللہ Recommendation GLC看一下migration unt ব্যবসার fearedotusの関係 ร่วมSheikhSheikh coloridoக்குற прикла<unused5720>", Tokens: 24, F32KvCache: true),
        // Raon-1 mini (raon1_mini, KRAFTON's remote code; tools/mk_tiny_raon1.py): Raon delta attention (write gate, bounded decay, separate q/k/v
        // short convolutions), NoPE gated latent attention on the 1-based layers 3 and 6, a dense SiTU first layer and sigmoid-routed SiTU MoE
        // with a shared expert, four Raon_mHC streams with the Helmert-chart mixing; the real tokenizer (pre-tokenizer "raon", NFC).
        // Smallest greedy margin 0.034.
        new("tiny-random-raon1-mini HF (raon1_mini, remote code)", "hf/tiny-random-raon1-mini", Prompt, "ids", Raon1Ids, "", Tokens: 24),
        new("tiny-random-raon1-mini f32 GGUF (raon1, llama.cpp)", "gguf/tiny-random-raon1-mini-f32.gguf", Prompt, "ids", Raon1Ids, "", Tokens: 24),
        // The same with reasoning-effort steering vectors on layers 2 and 4 at the default effort (TINY_SEED=1 TINY_STEERING=1; HF only, llama.cpp's
        // converter does not take them). Smallest greedy margin 0.136.
        new("tiny-random-raon1-mini-steer HF (raon1_mini, reasoning-effort steering, remote code)", "hf/tiny-random-raon1-mini-steer", Prompt, "ids",
            Raon1SteerIds, "", Tokens: 24),
        // Raon-1 nano (raon1_nano, KRAFTON's remote code; TINY_VARIANT=nano tools/mk_tiny_raon1.py): the mini's RDA / NoPE MLA / Raon_mHC layers (4 RDA
        // heads, 8 MLA heads) with a dense SiLU MLP in every layer, per-layer embeddings (dim 8) after every layer and a tied head. The GGUF comes from
        // the converter of KRAFTON's llama.cpp fork (branch raon-1-nano, b662635; arch raon1nano: fused q|k|v|g projection and q|k|v conv, the rows
        // [f_a | b | b + rda] in ssm_f_a, exp(A_log) and the mHC alphas / eta / post factor folded into other tensors, ffn gate|up fused), whose
        // llama-simple gives the same 24 tokens. Smallest greedy margin 0.044.
        new("tiny-random-raon1-nano HF (raon1_nano, remote code)", "hf/tiny-random-raon1-nano", Prompt, "ids", Raon1NanoIds, "", Tokens: 24),
        new("tiny-random-raon1-nano f32 GGUF (raon1nano, KRAFTON fork)", "gguf/tiny-random-raon1-nano-f32.gguf", Prompt, "ids", Raon1NanoIds, "", Tokens: 24),
        // The real Raon-1 nano (24 layers, hidden 1536, 18 RDA layers of 16 heads, 6 MLA layers of 32 heads, PLE dim 256): the BF16 checkpoint against
        // the remote code, and the Q8_0 GGUF of KRAFTON/Raon-1-nano-gguf (with the MTP block) against the llama-simple of KRAFTON's fork (b662635, CPU),
        // on the thinking-off prompt up to llama.cpp's near-tie at token 13 (" and" over " but" by 0.015; Sharplight takes " but"). The thinking prompt's
        // answer has a near-tie at token 12 as well (0.051 in BF16), where llama.cpp's 8-bit activations take the other branch. The F16 file of the
        // same release follows the remote code's BF16 answer.
        new("Raon-1-nano BF16 HF (raon1_nano, remote code)", "hf/Raon-1-nano", Raon1NanoChatPrompt, "ids", Raon1NanoChatIds, "", Large: true),
        new("Raon-1-nano F16 GGUF (raon1nano, KRAFTON fork; remote-code ids)", "gguf/Raon-1-nano/raon-1-nano-F16_MTP.gguf", Raon1NanoChatPrompt, "ids",
            Raon1NanoChatIds, "", Large: true),
        new("Raon-1-nano Q8_0 GGUF (raon1nano, KRAFTON fork)", "gguf/Raon-1-nano/raon-1-nano-Q8_0_MTP.gguf", Raon1NanoChatPromptNoThinking, "ids",
            [682, 12420, 6006, 7102, 1540, 21083, 4350, 211543, 171713, 166500, 7944, 44], "", Large: true),
    ];
}
