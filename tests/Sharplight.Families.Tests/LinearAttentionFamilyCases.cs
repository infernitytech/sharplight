using static Sharplight.Families.Tests.FamilyGenerationTests;

namespace Sharplight.Families.Tests;

/// <summary>
/// Linear-attention hybrids: Kimi-Linear and Ling 3 (delta attention with a decay per key channel next to latent attention, on the latent decoder) and
/// MiniMax-01 (lightning attention, a decay-only linear attention with fixed per-head slopes, next to softmax attention) and GigaChat4 (Gated
/// DeltaNet next to latent attention). The tiny float32
/// checkpoints come from <c>tools/mk_tiny_decoders.py</c> (transformers 5.20); references are greedy ids and prompt logits from transformers
/// (<c>tools/hf_greedy_reference.py --logits</c>). Every case skips when its files are missing.
/// </summary>
internal static class LinearAttentionFamilyCases
{
    private const string Prompt = "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art";

    private static readonly int[] KimiLinearIds = [557, 11, 454, 503, 751, 672, 454, 385, 944, 952, 13, 911, 677, 155, 45, 827, 460, 405, 842, 897, 370, 530, 232, 708];
    private static readonly int[] BailingHybridIds = [993, 61, 888, 389, 1011, 903, 269, 297, 320, 898, 247, 417, 258, 60, 97, 170, 348, 847, 381, 89, 437, 49, 180, 880];
    private static readonly int[] MiniMaxIds = [830, 765, 140, 69, 325, 1019, 707, 784, 359, 498, 815, 198, 45, 784, 770, 149, 450, 325, 607, 1006, 476, 253, 815, 435];
    // GigaChat4 (seed 24): the 22nd token is a 0.012 near-tie, so 21 are compared (smallest margin among them 0.067).
    private static readonly int[] GigaChat4Ids = [10000, 89701, 127207, 50782, 19539, 69480, 61744, 104090, 38101, 42912, 106559, 93766, 114293, 81707, 54456,
        43848, 73300, 76037, 72276, 96593, 12558];
    private static readonly int[] GigaChat4CutIds = [120297, 11170, 108241, 1606, 1857, 18535, 2542, 85, 41803, 128255, 26264, 14082, 105410, 3805, 89255, 49931,
        4607, 9529, 3692, 6839, 4329, 1857, 17884, 84611];
    private static readonly int[] MiniMaxLlamaCppIds = [923, 717, 383, 934, 416, 119, 26, 785, 782, 17, 799, 314, 598, 434, 979, 934, 103, 466, 812, 71, 825, 860, 226, 383];

    /// <summary>The cases, appended to the case list of <see cref="FamilyGenerationTests"/>.</summary>
    public static readonly Case[] All =
    [
        // Kimi-Linear: three delta-attention layers (low-rank decay and output-gate projections) around a latent-attention layer without rope,
        // sigmoid routing over two groups with a correction bias and a shared expert, a dense first layer.
        new("tiny-random-kimi-linear-f32 HF (kimi_linear, transformers)", "hf/tiny-random-kimi-linear-f32", Prompt, "ids", KimiLinearIds, ""),
        // Ling 3: delta attention with the bounded gate, latent attention with rope and a per-head output gate every third layer, two dense layers.
        new("tiny-random-bailing-hybrid HF (bailing_hybrid, transformers)", "hf/tiny-random-bailing-hybrid", Prompt, "ids", BailingHybridIds, ""),
        // MiniMax-01: lightning attention every other layer, residuals from the normalized input with (alpha, beta) scales, softmax-routed experts.
        new("tiny-random-minimax HF (minimax, transformers)", "hf/tiny-random-minimax", Prompt, "ids", MiniMaxIds, ""),
        // The GGUF files (tools/convert_tiny_gguf.py) give the same greedy ids in llama.cpp b11177 (CPU) as transformers does on the checkpoints.
        new("tiny-random-kimi-linear f32 GGUF (kimi-linear, llama.cpp)", "gguf/tiny-random-kimi-linear-f32.gguf", Prompt, "ids", KimiLinearIds, ""),
        new("tiny-random-bailing-hybrid f32 GGUF (bailingmoe3, llama.cpp)", "gguf/tiny-random-bailing-hybrid.gguf", Prompt, "ids", BailingHybridIds, ""),
        // MiniMax-01 in the form llama.cpp supports (one residual scale, beta factors 1, the layer pattern written as attention.recurrent_layers).
        new("tiny-random-minimax-llamacpp HF (minimax, transformers)", "hf/tiny-random-minimax-llamacpp", Prompt, "ids", MiniMaxLlamaCppIds, ""),
        new("tiny-random-minimax-llamacpp f32 GGUF (minimax-01, llama.cpp)", "gguf/tiny-random-minimax-llamacpp.gguf", Prompt, "ids", MiniMaxLlamaCppIds, ""),
        // GigaChat4 (remote code, tools/mk_tiny_remote_code.py gigachat4): Gated DeltaNet layers (grouped value heads, sigmoid-gated norm × 2) and
        // latent attention with an output gate, alpha-scaled query latent / latent and a top-4 DSA indexer; gated norms, sandwich norms, clamped SwiGLU,
        // soft-capped logits. The GGUF is the same checkpoint in ai-sage's gigachat4 layout (tools/mk_tiny_gigachat4_gguf.py), its prompt logits checked
        // against the HF reference_logits.json copied beside it as tiny-random-gigachat4-f32.reference_logits.json.
        new("tiny-random-gigachat4 HF (gigachat4, remote code)", "hf/tiny-random-gigachat4", Prompt, "ids", GigaChat4Ids, ""),
        new("tiny-random-gigachat4 f32 GGUF (gigachat4, ai-sage layout)", "gguf/tiny-random-gigachat4-f32.gguf", Prompt, "ids", GigaChat4Ids, ""),
        // ai-sage/GigaChat4-37B-A4B-GGUF Q4_K_M (67a2535) cut to blocks 0-3 and 7 and 16 experts (tools/truncate-gguf-remote.py ... 0 --select-layers 0-3,7
        // --experts 16; artifact models/gigachat4-q4km-cut-issue-191.tar.gz, into ~/models/gguf/GigaChat4-37B-A4B/cut/): transformers in float32 on exactly
        // the cut's weights (tools/gigachat4-gguf-to-hf.py) gives 24 ids; with the int-dot matvec off (as here) CPU and CUDA reproduce all of them
        // (#200; 8-bit activations leave them at the 9th token, a 0.05 margin; the 7th has a 0.0012 margin). The prompt logits are checked against
        // GigaChat4-37B-A4B-Q4_K_M-L0-3,7-E16.reference_logits.json in the artifact (CPU 1.5e-3, CUDA 0.022 of a largest logit of 10.7).
        // The GPUs check it teacher-forced with the 7th step as a near tie (#219): its margin (0.0013) is far below what the f16 GEMMs move the
        // logits (0.02-0.08 here, with any configuration), and both CUDA and NVIDIA Vulkan on the RTX PRO 6000 pick 6412 there by 0.002-0.003
        // with this test's 256 rows per pass. Which way it falls follows from the routers' top-8 of 16 experts: at 256-1024 rows the routers
        // (f32 [2560 -> 16]) run the exact f32 SIMT GEMM, at 2048 the split-f16 one, and with the f16 rounding of the native K-quant decode
        // GEMM the former lands 0.083 off transformers instead of 0.021 (an expert near tie, not a provider difference: all-f32 GEMMs are
        // 0.0014 off with either). Every other step keeps a margin of at least 0.035 and has to match.
        new("GigaChat4-37B-A4B Q4_K_M cut GGUF (gigachat4, blocks 0-3+7, 16 experts)", "gguf/GigaChat4-37B-A4B/cut/GigaChat4-37B-A4B-Q4_K_M-L0-3,7-E16.gguf",
            Prompt, "ids", GigaChat4CutIds, "", GpuNearTies: [6]),
    ];
}
