using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Greedy generation of the newer model families against golden outputs captured from the reference implementations:
/// Hugging Face transformers (fp32 compute on the checkpoint's bf16 weights) for HF checkpoints, llama.cpp b11177 for GGUF files.
/// Every case skips when its model files are absent (under ~/models, see the case list); each runs on the CPU provider and on the
/// first Vulkan device when one is present (the discrete GPU unless SHARPLIGHT_TEST_VK_DEVICE selects another), and with
/// SHARPLIGHT_TEST_CUDA=1 on the first CUDA device.
/// </summary>
public class FamilyGenerationTests
{
    private const string CpuProviderName = "cpu";

    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    /// <summary>
    /// One model to generate with. <c>Kind</c> "ids": <c>Ids</c> are the expected generated token ids (transformers); "text": <c>Text</c> is the
    /// expected continuation of <c>Tokens</c> greedy tokens (llama.cpp). <c>F32KvCache</c> keeps the KV caches in f32 (models whose top-k selection
    /// of cache entries has near-ties that f16 rounding flips). <c>GpuNearTies</c>: steps of an "ids" case whose reference margin is below
    /// the f16 GEMMs' logit error; on the GPU such a case is checked teacher-forced on the reference history (every other step must pick
    /// the reference token, these may pick another one within <see cref="NearTieTolerance"/> of it), so a flip there does not derail the
    /// steps after it. Needs the prompt ids of the case's reference logits file. <c>Context</c>: the context the model is loaded with (prompt plus
    /// generated tokens must fit).
    /// </summary>
    public sealed record Case(string Name, string Path, string Prompt, string Kind, int[] Ids, string Text, bool NeedsCpuFallback = false, bool Large = false, int Tokens = 40,
        bool F32KvCache = false, int[]? GpuNearTies = null, int Context = 256);

    /// <summary>How far below the top logit the reference token of a <see cref="Case.GpuNearTies"/> step may fall on the GPU.</summary>
    private const float NearTieTolerance = 0.01f;

    private static readonly string P1 = "Once upon a time, in a small village by the sea, there lived";
    private static readonly string P2 = "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art";
    internal static readonly int[] NemotronLatentIds = [84012, 129322, 91089, 61166, 57719, 115899, 122038, 107646, 54732, 45163, 112622, 59619, 129776, 92402, 51306, 104421];
    private const string Gemma4Story = " a young girl named Lily. Lily had hair the color of spun gold and eyes the deep blue of the ocean. She loved spending her days by the sparkling sea, collecting seashells and watching the waves dance";

    /// <summary>The case names; <c>SHARPLIGHT_TEST_CASE</c> limits them to those containing that text (to run one family).</summary>
    public static IEnumerable<TheoryDataRow<string>> CaseNames()
    {
        string? filter = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_CASE");
        return Cases.Where(c => filter is null || c.Name.Contains(filter, StringComparison.OrdinalIgnoreCase)).Select(c => new TheoryDataRow<string>(c.Name));
    }

    private static readonly Case[] Cases =
    [
        // Gemma 4 E2B: per-layer embeddings, KV sharing, 256/512 head sizes, proportional rope, v-norm, layer scalars, 30-capped logits.
        new("gemma-4-E2B-it HF (transformers)", "hf/gemma-4-E2B-it", P1, "ids",
            [496, 3184, 3953, 7489, 60708, 236761, 60708, 1053, 5324, 506, 2258, 529, 69597, 5122, 532, 6114, 506, 5268, 3730, 529, 506, 12461, 236761, 2625, 9312, 11704, 1116, 2668, 684, 506, 52160, 5442, 236764, 24595, 228535, 532, 10685, 506, 11707, 12847], ""),
        new("gemma-4-E2B-it BF16 GGUF (llama.cpp)", "gguf/gemma-4-E2B-it/gemma-4-E2B-it-BF16.gguf", P1, "text", [], Gemma4Story),
        new("gemma-4-E2B-it Q8_0 GGUF (llama.cpp CPU)", "gguf/gemma-4-E2B-it/gemma-4-E2B-it-Q8_0.gguf", P1, "text", [], Gemma4Story),
        // Gemma 4 26B-A4B (MoE: a dense MLP and 128 routed experts side by side in every layer), Unsloth's UD-Q4_K_XL mix (Q8_0, Q5_1, Q4_K,
        // Q5_K). The prompt is the chat turn written out (the raw continuation of an instruct prompt degenerates); llama.cpp b11177 (CPU and
        // Vulkan) gives this text with log-probability margins of at least 13.
        new("gemma-4-26B-A4B-it UD-Q4_K_XL GGUF (gemma4 MoE, llama.cpp)", "gguf/gemma-4-26B-A4B-it/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
            "<|turn>user\nList the first ten prime numbers, separated by commas.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", "text", [],
            "2, 3, 5, 7, 11, 13, 17, 19, 23, ", Large: true, Tokens: 32),
        // Nemotron-H Nano 4B: Mamba-2 / attention / relu² MLP hybrid.
        new("NVIDIA-Nemotron-3-Nano-4B HF (transformers)", "hf/NVIDIA-Nemotron-3-Nano-4B", "The capital of France is", "ids",
            [6993, 2613, 5646, 1681, 2925, 1338, 3890, 1395, 2156, 2258, 31544, 1063, 1531, 4098, 8223, 1429, 11018, 1307, 1278, 3629, 21166, 1395, 2925, 10555, 1321, 2342, 1925, 1395, 2925, 1338, 3890, 2878], ""),
        new("NVIDIA-Nemotron-3-Nano-4B Q8_0 GGUF (llama.cpp)", "gguf/NVIDIA-Nemotron-3-Nano-4B/NVIDIA-Nemotron-3-Nano-4B-Q8_0.gguf", "The capital of France is", "text", [],
            " Paris.\"] output: ```python\ndef extract_capital(sentence):\n    # Split the sentence into words\n    words = sentence.split()\n    #", Tokens: 32),
        // Nemotron-H with every layer kind (Mamba-2 with 2 groups, MoE with biased sigmoid routing + shared expert, attention, MLP): tiny random HF model (embedding tensor renamed to backbone.embeddings.weight).
        new("tiny-random-nemotron-h HF (transformers)", "hf/tiny-random-nemotron-h", "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art", "ids",
            [24000,92554,26777,83490,2319,37593,69072,35539,21983,120599,93,62682,121133,65255,47383,128871], "", NeedsCpuFallback: true),
        // A latent mixture of experts (moe_latent_size, Nemotron 3 Super / Ultra): experts in a 16-wide latent space entered by
        // fc1_latent_proj / ffn_latent_down and left by fc2_latent_proj / ffn_latent_up, router and shared expert on the full rows
        // (tools/mk_tiny_nemotron_h_latent.py; its f32 GGUF from llama.cpp's converter gives the same ids on llama.cpp 8ca5a80, CPU and Vulkan).
        new("tiny-random-nemotron-h-latent HF (transformers)", "hf/tiny-random-nemotron-h-latent", P2, "ids", NemotronLatentIds, "", NeedsCpuFallback: true),
        new("tiny-random-nemotron-h-latent f32 GGUF (transformers, llama.cpp)", "gguf/tiny-random-nemotron-h-latent/tiny-random-nemotron-h-latent-f32.gguf", P2, "ids",
            NemotronLatentIds, "", NeedsCpuFallback: true),
        // The same file with a multi-token-prediction block appended as llama.cpp's converter writes the Nemotron 3.5 MTP head
        // (nextn_predict_layers 1, tools/mk_tiny_nemotron_h_mtp.py): the trunk loads without it and decodes as before (llama.cpp 8ca5a80 too).
        // The HF form (mtp.layers.0 fusion + attention, mtp.layers.1 experts + head norm; tools/mk_tiny_nemotron_h_mtp_hf.py), whose
        // llama.cpp conversion has the block layout of the GGUF case below.
        new("tiny-random-nemotron-h-mtp HF (trunk)", "hf/tiny-random-nemotron-h-mtp", P2, "ids", NemotronLatentIds, "", NeedsCpuFallback: true),
        new("tiny-random-nemotron-h-mtp f32 GGUF (trunk, llama.cpp)", "gguf/tiny-random-nemotron-h-latent/tiny-random-nemotron-h-mtp-f32.gguf", P2, "ids",
            NemotronLatentIds, "", NeedsCpuFallback: true),
        // Heterogeneous ("Puzzle", Nemotron 3.5 Bolt): the second MoE layer has 6 of the 8 experts and selects 3, the first 2
        // (expert_used_count per layer; tools/mk_tiny_nemotron_h_puzzle.py), vs llama.cpp 8ca5a80 (CPU and Vulkan agree).
        new("tiny-random-nemotron-h-puzzle f32 GGUF (llama.cpp)", "gguf/tiny-random-nemotron-h-latent/tiny-random-nemotron-h-puzzle-f32.gguf", P2, "text", [],
            "emblance 얼른 propuls shortestombo�ှိ� 시장odu Dio pojedaccepted últim+(-toggle힌 Moyen", NeedsCpuFallback: true, Tokens: 16),
        // Gemma 4 E4B finetune (NVIDIA Nemotron 3.5 Bolt E4B, arch gemma4): IQ4_NL per-layer embedding table, 42 layers with 18 shared-KV layers.
        new("NVIDIA-Nemotron-3.5-Bolt-E4B UD-Q4_K_XL GGUF (llama.cpp)", "gguf/NVIDIA-Nemotron-3.5-Bolt-E4B/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf", "def fibonacci(n):", "text", [],
            "\n    if n <= 1:\n        return n\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\n# Test cases\nprint"),
        // The same model as NVIDIA's own Q4_K_M file (NVIDIA-Nemotron-3.5-Bolt-E4B-4GB, 6.2 GB); llama.cpp b11177 gives this text on the CPU and on Vulkan.
        new("NVIDIA-Nemotron-3.5-Bolt-E4B-4GB Q4_K_M GGUF (NVIDIA, llama.cpp)", "gguf/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf",
            "def fibonacci(n):", "text", [],
            "\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n\n# Test cases\nprint(f\"fib"),
        // Muse Glimmer: sandwich norms, sigmoid-gated attention, NoPE global layers, weight-less embedding norm, scaled+capped logits (tiny random HF model).
        new("tiny-random-muse-glimmer HF (transformers)", "hf/tiny-random-muse-glimmer", "The capital of France is", "ids",
            [88179, 31190, 88859, 146248, 146248, 98533, 196087, 39796, 187054, 134096, 16817, 4968, 3047, 169161, 51166, 87988], ""),
        new("Muse-Glimmer-30B Q4_K_XL GGUF (llama.cpp)", "gguf/Muse-Glimmer-30B/Muse-Glimmer-30B-UD-Q4_K_XL.gguf", "The planets of the solar system in order from the Sun are Mercury, Venus, Earth, Mars,", "text", [],
            " Jupiter, Saturn, Uranus, and Neptune. The dwarf planets are Ceres, Pluto, Haumea, Makemake, and Eris.\n\nThe planets of the solar system are Mercury,", Large: true),
        // Flint: attention sinks, sigmoid-routed experts + shared expert, NoPE full layers (tiny random model from tools/mk_tiny_flint.py; the MoE runs on the CPU when the GPU lacks MatMulId).
        new("tiny-random-flint HF (transformers)", "hf/tiny-random-flint", "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art", "ids",
            [140756, 125813, 22985, 123010, 143067, 136720, 86988, 72881, 88183, 83127, 61195, 133527, 129060, 110388, 65465, 7319, 86512, 79741, 81427, 118452, 20753, 25666, 5229, 81385], "", NeedsCpuFallback: true),
        // Multi-head latent attention (latent cache, absorbed queries) with yarn, sigmoid routing + selection bias + groups (n_group 8,
        // topk_group 4), shared expert, dense first layer: tiny random DeepSeek-V3.1 (references: tools/ref_latent_decoder.py).
        new("tiny-random-deepseek-v3.1 HF (transformers)", "hf/tiny-random-deepseek-v3.1", "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art", "ids",
            [7397, 121552, 120965, 121552, 86995, 31212, 127346, 72580, 121552, 86995, 31212, 127346, 72580, 121552, 86995, 31212], ""),
        // DeepSeek-V2-Lite (deepseek2): MLA without query compression, yarn, softmax routing over 64 experts + 2 shared, dense first
        // layer, combined attn_kv_b split at load. The CPU reference: llama.cpp's CUDA and Vulkan builds pick other words at a 0.05 near-tie.
        new("DeepSeek-V2-Lite-Chat Q4_K_M GGUF (llama.cpp CPU)", "gguf/DeepSeek-V2-Lite-Chat/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf", "The capital of France is", "text", [],
            " Paris.\n\nThe official language is French.\n\nThe currency is the Euro (€).\n\nFrance is a member of the European Union and the Schengen Agreement.\n\nFrance"),
        // MiniCPM3-4B (minicpm3): MLA with longrope, scaled embeddings / residuals / logits. The 9th token (" capital" / " city") is a
        // near-tie that llama.cpp's own backends disagree on (CPU margin 0.33, Vulkan 0.02), so the comparison stops before it.
        new("MiniCPM3-4B Q4_K_M GGUF (llama.cpp CPU)", "gguf/MiniCPM3-4B/minicpm3-4b-q4_k_m.gguf", "The capital of France is", "text", [],
            " Paris.\n\n- Paris, the", Tokens: 8),
        // GLM-4.7-Flash (glm4_moe_lite): MLA with rope theta 1e6, sigmoid routing with bias, 64 experts. Hidden size 8 keeps the logits
        // close together: the 10th token is a 3e-4 tie in transformers itself, so only the first 9 are compared.
        new("tiny-random-glm-4.7-flash HF (transformers)", "hf/tiny-random-glm-4.7-flash", "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art", "ids",
            [15970, 15970, 15970, 15970, 15970, 15970, 15970, 15970, 15970], ""),
        // MiniCPM3: MLA with neox rope + longrope factors, embedding / residual / logit scales (latent rank 4: attention falls back to the CPU on Vulkan).
        new("tiny-random-minicpm3 HF (transformers)", "hf/tiny-random-minicpm3", "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art", "ids",
            [2446, 2446, 2446, 2446, 2446, 2446, 2446, 2446, 2446, 2446, 2446, 2446, 2446, 2446, 2446, 2446], "", NeedsCpuFallback: true),
        // Hybrid layer-stack adapter (canonical "hybrid"): Granite-4.0-H (Mamba-2 + NoPE attention + dense / shared-expert MoE), Falcon-H1 (parallel attention + Mamba-2, folded multipliers), Mamba-2.
        new("tiny-random-granite-4.0-h HF (transformers)", "hf/tiny-random-granite-4.0-h", P2, "ids",
            [33484, 74759, 33484, 74759, 33484, 74759, 33484, 74759, 33484, 74759, 33484, 74759, 33484, 74759, 33484, 74759], ""),
        new("tiny-random-granite-moe-hybrid HF (transformers)", "hf/tiny-random-granite-moe-hybrid", P2, "ids",
            [33484, 74759, 33484, 74759, 33484, 74759, 33484, 74759, 33484, 74759, 33484, 74759, 33484, 74759, 33484, 74759], ""),
        new("tiny-random-falcon-h1 HF (transformers)", "hf/tiny-random-falcon-h1", P2, "ids",
            [31844, 260248, 31844, 260248, 31844, 260248, 31844, 260248, 31844, 260248, 31844, 260248, 31844, 260248, 31844, 260248], ""),
        new("granite-4.0-h-350m HF (transformers)", "hf/granite-4.0-h-350m", P2, "ids",
            [11, 11401, 11, 323, 36105, 13, 11450, 11, 433, 374, 3967, 369, 1202, 18112, 11, 11401], ""),
        new("Falcon-H1-0.5B-Instruct HF (transformers)", "hf/Falcon-H1-0.5B-Instruct", P2, "ids",
            [535, 16379, 535, 823, 6535, 537, 1692, 1179, 774, 26731, 813, 14793, 5897, 823, 774, 2220], ""),
        // LFM2: gated short convolutions + QK-normed attention.
        new("tiny-random-lfm2 HF (transformers)", "hf/tiny-random-lfm2", P2, "ids",
            [11762, 12390, 31881, 32488, 20232, 42609, 52418, 27614, 2051, 53259, 32162, 53259, 32162, 53259, 32162, 53259], ""),
        new("LFM2.5-1.2B-Instruct HF (transformers)", "hf/LFM2.5-1.2B-Instruct", P2, "ids",
            [521, 12688, 521, 810, 11458, 523, 941, 3771, 856, 1236, 779, 6584, 3771, 797, 779, 3374], ""),
        new("LFM2.5-1.2B-Instruct Q4_K_M GGUF (llama.cpp)", "gguf/LFM2.5-1.2B-Instruct/LFM2.5-1.2B-Instruct-Q4_K_M.gguf", "The capital of France is", "text", [],
            " the city of Paris. It is the most populous city in the country and", Tokens: 16),
        // LFM2-MoE: sigmoid-routed experts with a selection bias (shared MoeBlock) after the leading dense layers. The GGUF reference is
        // llama.cpp's Vulkan backend; its CUDA backend picks " Paris" over " the" for the first token (logit margin 0.1). The 13th token
        // is a tie between " the" and " France" (margin 0.05 on both CPU and Vulkan), so the comparison stops before it.
        new("tiny-random-lfm2-moe HF (transformers)", "hf/tiny-random-lfm2-moe", P2, "ids",
            [60355, 59557, 60355, 59557, 60355, 59557, 60355, 59557, 60355, 59557, 60355, 27023, 60355, 27023, 60355, 27023], ""),
        new("LFM2.5-8B-A1B Q4_K_M GGUF (llama.cpp Vulkan)", "gguf/LFM2.5-8B-A1B/LFM2.5-8B-A1B-Q4_K_M.gguf", "The capital of France is", "text", [],
            " the city of Paris. city of Paris is a city in", Tokens: 12),
        // Mamba-1 (per-channel decay, low-rank dt) and Jamba (Mamba-1 + attention + dt/B/C norms).
        new("mamba-130m-hf HF (transformers)", "hf/mamba-130m-hf", "The capital of France is", "ids",
            [275, 253, 2846, 273, 7785, 15, 187, 187, 510, 2846, 273, 7785, 310, 275, 253, 2846], ""),
        new("AI21-Jamba-Reasoning-3B Q4_K_M GGUF (llama.cpp)", "gguf/AI21-Jamba-Reasoning-3B/jamba-reasoning-3b-Q4_K_M.gguf", "The capital of France is", "text", [],
            " Paris.\n\nThe capital of Germany is", Tokens: 9),
        // RWKV-7 G1 (Wkv7 recurrence, value residual, LoRA decay / learning rate / gate); RWKV-6 is covered by LogprobReferenceTests.
        new("rwkv7-g1h-1.5b Q4_K_M GGUF (llama.cpp)", "gguf/rwkv7-g1h-1.5b/rwkv7-g1h-1.5b-20260710-ctx10240.i1-Q4_K_M.gguf", "The capital of France is", "text", [],
            " Paris.\nThe capital of France is Paris.\nThe capital of France is", Tokens: 16),
        new("mamba2-130m-hf HF (transformers)", "hf/mamba2-130m-hf", "The capital of France is", "ids",
            [247, 2846, 273, 253, 5112, 952, 13, 285, 253, 5347, 273, 253, 5112, 4687, 15, 733], ""),
        new("granite-4.0-h-350m Q4_K_M GGUF (llama.cpp)", "gguf/granite-4.0-h-350m/granite-4.0-h-350m-Q4_K_M.gguf", "The capital of France is", "text", [], " Paris.", Tokens: 16),
        new("granite-4.0-h-tiny Q4_K_M GGUF (llama.cpp CPU/Vulkan)", "gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q4_K_M.gguf", "The capital of France is", "text", [],
            " Paris. Paris is known for its historical landmarks, such as the Eiffel", Tokens: 16),
        new("Falcon-H1-0.5B-Instruct Q4_K_M GGUF (llama.cpp)", "gguf/Falcon-H1-0.5B-Instruct/Falcon-H1-0.5B-Instruct-Q4_K_M.gguf", "The capital of France is", "text", [],
            " Paris. Paris is known for its iconic landmarks such as the Eiffel", Tokens: 16),
        // Qwen3.5/3.6/3.8 MoE hybrids: gated delta + gated attention layers, softmax top-k experts plus a sigmoid-gated shared expert
        // (per-expert tensors stacked, or fused 3-D gate_up tensors for 3.8). References: tools/hf_greedy_reference.py; the 3.6
        // checkpoint nests its text model three times, which the tool collapses (transformers alone would initialize it randomly).
        new("tiny-random-qwen3.5-moe HF (transformers)", "hf/tiny-random-qwen3.5-moe", "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art", "ids",
            [132029, 22595, 212119, 133773, 4415, 198543, 219592, 20547, 220921, 172932, 151129, 212119, 133773, 239941, 239941], ""),
        new("tiny-random-qwen3.6-moe HF (transformers)", "hf/tiny-random-qwen3.6-moe", "The capital of France is", "ids",
            [171219, 28127, 89241, 147994, 147994, 194404, 115056, 51300, 108175, 25743, 24907, 133054, 2637, 51409, 225298, 94434], ""),
        new("tiny-random-qwen3.8-moe HF (transformers)", "hf/tiny-random-qwen3.8-moe", "The capital of France is", "ids",
            [102419, 116372, 131665, 29461, 41257, 39053, 42030, 35046, 3484, 115260, 59741, 160416, 28413, 208877, 186922, 189616], ""),
        // Qwen3-Next: fused in_proj_qkvz / in_proj_ba, value heads grouped by key head, plain partial RoPE.
        new("tiny-random-qwen3-next-moe HF (transformers)", "hf/tiny-random-qwen3-next-moe", "The capital of France is", "ids",
            [32652, 49041, 83843, 51624, 109256, 116828, 29463, 49041, 22433, 245, 143247, 28709, 49988, 109256, 51255, 117540], ""),
        // Qwen3.8-Flash-Next (qwen4_exp): hyper-connections, hashed n-gram embedding (the second prompt resets the n-gram context at
        // <|endoftext|>), QSA indexer. The tiny n-gram table has 1-wide rows, which the Vulkan gather leaves to the CPU.
        new("tiny-random-qwen3.8-flash-next HF (transformers)", "hf/tiny-random-qwen3.8-flash-next", "The capital of France is", "ids",
            [144327, 144327, 225506, 211030, 97146, 233136, 9370, 73769, 109242, 214491, 226975, 16650, 238421, 24763, 218821, 87098], "", NeedsCpuFallback: true),
        new("tiny-random-qwen3.8-flash-next HF, end-of-text in the prompt (transformers)", "hf/tiny-random-qwen3.8-flash-next", "Hi there<|endoftext|>The capital of France is", "ids",
            [144327, 144327, 144327, 225506, 128955, 40177, 244551, 164360, 41110, 144327, 41110, 144327, 144327, 144327, 225506, 128955], "", NeedsCpuFallback: true),
        // Qwen4 MoE (official Qwen4-35B-A3B release, qwen4_moe: the qwen4_exp architecture under its release name) in the release's folder
        // layout: a remote-code tiktoken tokenizer in the model folder, the transformers tokenizer in tokenizer-compat/ (tools/mk_tiny_qwen4_moe.py).
        new("tiny-random-qwen4-moe HF (transformers)", "hf/tiny-random-qwen4-moe", "The capital of France is", "ids",
            [223135, 63407, 195726, 41492, 201216, 5729, 207638, 193930, 231140, 138999, 127307, 244273, 123499, 201703, 239189, 48073], "", NeedsCpuFallback: true),
        new("tiny-random-qwen4-moe HF, end-of-text in the prompt (transformers)", "hf/tiny-random-qwen4-moe", "Hi there<|endoftext|>The capital of France is", "ids",
            [46491, 213400, 239964, 24198, 1698, 189919, 91721, 38101, 5476, 107296, 166777, 139894, 59646, 45840, 183945, 134281], "", NeedsCpuFallback: true),
        // Qwen3-VL text model (decoder with interleaved M-RoPE; image prompts are checked in Sharplight.Vision.Tests).
        new("Qwen3-VL-2B-Instruct HF (transformers)", "hf/Qwen3-VL-2B-Instruct", "The capital of France is", "ids",
            [12095, 11, 323, 279, 6722, 315, 17689, 374, 24081, 13, 1416, 279, 6722, 315, 9625, 374], ""),
        new("Qwen3-VL-2B-Instruct Q4_K_M GGUF (llama.cpp)", "gguf/Qwen3-VL-2B-Instruct/Qwen3VL-2B-Instruct-Q4_K_M.gguf", "The capital of France is", "text", [],
            " Paris, and the capital of Germany is Berlin. If the capital of France is", Tokens: 16),
        // Qwen3.6-35B-A3B (qwen35moe, 256 experts top-8) and Qwen3-Coder-Next (qwen3next, 512 experts top-10, MXFP4 shared expert).
        new("Qwen3.6-35B-A3B UD-Q4_K_M GGUF (llama.cpp)", "gguf/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "The capital of France is", "text", [],
            " Paris, a city renowned for its iconic landmarks such as the Eiffel Tower,\n\n", Large: true, Tokens: 16),
        new("Qwen3-Coder-Next Q4_K_M GGUF (llama.cpp)", "gguf/Qwen3-Coder-Next/Qwen3-Coder-Next-Q4_K_M.gguf", "The capital of France is", "text", [],
            " Paris. The capital of Germany is Berlin. The capital of Italy is Rome.\n\n", Large: true, Tokens: 16),
        // Qwen3.8 27B (qwen35 dense hybrid) Q4_K_M: the model feed's 4-bit variant, against llama.cpp b11177 CUDA and Vulkan (identical); its CPU
        // build takes the other side of a near-tie after 33 tokens ("getting dirtier and dirt").
        new("Qwen3.8-27B Q4_K_M GGUF (llama.cpp)", "gguf/Qwen3.8-27B/Qwen3.8-27B-Q4_K_M.gguf", P1, "text", [],
            " a young boy named Tom. Tom was a curious and adventurous kid who loved to explore the world around him.\n\nOne day, Tom noticed that the sea near his village was getting a bit strange.", Large: true),
        // Qwen3.5-122B-A10B (qwen35moe, 48 layers, 256 experts top-8), Unsloth's UD-IQ2_XXS mix (36.6 GB): on a 32 GB GPU the routed experts
        // that do not fit run on the CPU (the first layers'), the rest on the GPU. llama.cpp b11177 gives these texts on CUDA (-ngl 38) and on the
        // CPU alike.
        new("Qwen3.5-122B-A10B UD-IQ2_XXS GGUF (llama.cpp)", "gguf/Qwen3.5-122B-A10B/Qwen3.5-122B-A10B-UD-IQ2_XXS.gguf", "The capital of France is", "text", [],
            " Paris.\nThe capital of France is Paris.\nThe capital of France is Paris.\nThe capital of France is Paris.\nThe capital of France is",
            NeedsCpuFallback: true, Large: true, Tokens: 32),
        new("Qwen3.5-122B-A10B UD-IQ2_XXS GGUF, chat turn (llama.cpp)", "gguf/Qwen3.5-122B-A10B/Qwen3.5-122B-A10B-UD-IQ2_XXS.gguf",
            "<|im_start|>user\nList the first ten prime numbers, separated by commas.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "text", [],
            "2, 3, 5, 7, 11, 13, 17, 19, 23,", NeedsCpuFallback: true, Large: true, Tokens: 32),
        // The story: llama.cpp's CPU text; its CUDA run (-ngl 38) leaves it at a near-tie (" ocean" instead of " mysteries of the ocean").
        new("Qwen3.5-122B-A10B UD-IQ2_XXS GGUF, story (llama.cpp CPU)", "gguf/Qwen3.5-122B-A10B/Qwen3.5-122B-A10B-UD-IQ2_XXS.gguf", P1, "text", [],
            " a curious young boy named Tom. Tom loved to explore the world around him, especially the mysteries of the ocean.\n\nOne day, Tom decided to go on",
            NeedsCpuFallback: true, Large: true, Tokens: 32),
        // Qwen3.5-122B-A10B's official FP8 / GPTQ-Int4 and NVIDIA's NVFP4 checkpoints cut to layers 0-3 (three gated-delta layers and one
        // attention layer) and experts 0-31 (router rows sliced to match), text-only (tools/qwen35moe-truncate.py); the reference is transformers
        // in fp32 on the dequantized weights (tools/qwen35moe-truncated-reference.py, which also writes reference_logits.json).
        new("Qwen3.5-122B-A10B FP8 truncated (transformers)", "hf/Qwen3.5-122B-A10B-trunc-FP8", "The capital of France is", "ids",
            [346, 111324, 4979, 1388, 785, 2405, 2405, 122390, 4979, 90035, 90035, 90035, 90035, 21693, 21693, 3035], ""),
        new("Qwen3.5-122B-A10B GPTQ-Int4 truncated (transformers)", "hf/Qwen3.5-122B-A10B-trunc-GPTQ-Int4", "The capital of France is", "ids",
            [346, 111324, 4979, 1388, 785, 470, 470, 92969, 2022, 1815, 287, 57870, 17881, 793, 858, 7023], ""),
        new("Qwen3.5-122B-A10B NVFP4 truncated (transformers)", "hf/Qwen3.5-122B-A10B-trunc-NVFP4", "The capital of France is", "ids",
            [346, 111324, 4979, 1388, 785, 2405, 2405, 122390, 4979, 90035, 90035, 90035, 90035, 21693, 21693, 3035], ""),
        // Qwen3.8-Flash-Next (qwen4exp, 111 GB): the layers that do not fit on the GPU run on the CPU; the 28.8 GB n-gram table
        // exercises weight rows beyond 4 GiB.
        new("Qwen3.8-Flash-Next UD-Q4_K_XL GGUF (llama.cpp)",
            "gguf/Qwen3.8-Flash-Next-UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", "The capital of France is", "text", [],
            " Paris. The capital of Germany is Berlin. The capital of Italy is Rome.\n\n", NeedsCpuFallback: true, Large: true, Tokens: 16),
        // Qwen4-35B-A3B (the release's qwen4_moe is qwen4exp in GGUF; "qwen4" pre-tokenizer = qwen35 split + ignore_merges), ggml-org's Q4_K_M
        // (33 GB in 3 shards, ggml-org/Qwen4-35B-A3B-GGUF@06c1bf24; the single imatrix file #1396 checked was replaced on 2026-12-04): 32 tokens,
        // which llama.cpp b13001 (CUDA, --fit and --n-cpu-moe 20) and Sharplight (CUDA, Vulkan) all give. Token 33 is a near-tie
        // (" print" -1.319 vs " main" -1.458 in llama.cpp) that llama.cpp and Sharplight each resolve differently between placements; the
        // prompt-logit KL to llama.cpp equals llama.cpp's own -ub noise (docs/model-support/1396.md, #1402 section).
        new("Qwen4-35B-A3B Q4_K_M GGUF (llama.cpp)", "gguf/Qwen4-35B-A3B/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", "def fibonacci(n):", "text", [],
            "\n    if n <= 1:\n        return n\n    else:\n        return fibonacci(n-1) + fibonacci(n-2)\n\ndef",
            NeedsCpuFallback: true, Large: true, Tokens: 32),
        // Qwen4-35B-A3B BF16 release (Qwen/Qwen4-35B-A3B@849378c8, 114 GB; tokenizer and template from tokenizer-compat/): transformers
        // 5.27.0.dev0 bf16 on the GPU greedy ids (docs/model-support/1393.md). Where the BF16 weights do not fit, the rest runs on the CPU.
        // "The capital of France is": 8 tokens; step 9 is a near-tie in transformers bf16 (" Lyon" -0.894 vs runner-up -1.144), which Sharplight's CUDA run takes the other side of.
        new("Qwen4-35B-A3B BF16 HF (transformers)", "hf/Qwen4-35B-A3B", "The capital of France is", "ids",
            [11751, 13, 561, 6511, 314, 9338, 369, 524], "", NeedsCpuFallback: true, Large: true),
        new("Qwen4-35B-A3B BF16 HF, chat turn (transformers)", "hf/Qwen4-35B-A3B",
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nList the first ten prime numbers, separated by commas.<|im_end|>\n<|im_start|>assistant\n<think>", "ids",
            [760, 1156, 6587, 279, 1118, 5600, 9944, 4947, 18101, 539, 73982, 13, 8722, 25, 220, 17, 11, 220, 18, 11, 220, 20, 11, 220, 22, 11, 220, 16, 16, 11,
             220, 16, 18, 11, 220, 16, 22, 11, 220, 16, 24, 11, 220, 17, 18, 11, 220, 17, 24, 13, 248069, 17, 11, 220, 18, 11, 220, 20, 11, 220, 22, 11, 220, 16], "",
            NeedsCpuFallback: true, Large: true),
        // Generic-decoder families (waves 0 and 2 of docs/model-support.md section 5).
        .. DecoderFamilyCases.All,
        // Routed-MoE families, gpt-oss and BitNet (waves 3 and 6).
        .. RoutedMoeFamilyCases.All,
        // Tiny random GGUF files checked against llama.cpp (Qwen v1, XVERSE, ChatGLM, dots1, MiniMax-M2, Hunyuan, EXAONE-MoE, Falcon).
        .. TinyGgufFamilyCases.All,
        // Families brought up as importer mappings onto the existing adapters (Qwen2-MoE, ...).
        .. MappedFamilyCases.All,
        // Linear-attention hybrids: delta attention with per-channel decay (Kimi-Linear, Ling 3) and lightning attention (MiniMax-01).
        .. LinearAttentionFamilyCases.All,
        // Bring-up round 7: Chameleon (per-head q/k layer norms, swin norm, suppressed image-token logits), ...
        .. ExtendedFamilyCases.All,
        // Bring-up round 9: vision-language families (HunyuanOCR with XD-RoPE).
        .. VisionLanguageFamilyCases.All,
        // Bring-up round 9: HRM-Text (hierarchical cycles), SenseNova-U1, Limite.
        .. CrossLayerFamilyCases.All,
        // Bring-up round 9: the DeepSeek-OCR language model (deepseek2-ocr: DeepSeek-V2 MoE with multi-head attention).
        .. DeepseekOcrFamilyCases.All,
        // Bring-up round 9: MoE variants (GroveMoE adjugate experts, ...).
        .. MoeVariantFamilyCases.All,
        // Bring-up round 11: Hugging Face model types the round-10 Hub sweep found unsupported (LFM3, ...).
        .. HubSweepFamilyCases.All,
        // Bring-up round 9: per-token switched adapters (Granite Switch).
        .. AdapterFamilyCases.All,
        // Bring-up round 9: QSA block selection (Qwen3.8-Flash-Next) in its sparse regime.
        .. SparseQsaCases.All,
        // Bring-up round 9: Kimi K3 (attention residuals, situ, latent MoE on Kimi-Linear) and K3.1 (DSA indexer without rope).
        .. KimiK3FamilyCases.All,
        // Bring-up round 9: DeepSeek-V4 (compressed-KV attention, hash routing).
        .. DeepSeekV4Cases.All,
        // Bring-up round 11: Inkling (relative bias, residual short convolutions, router-scored shared experts).
        .. InklingFamilyCases.All,
        // Architectures llama.cpp added after 8ca5a80 (Domyn Edge, ...).
        .. LlamaCppAdditionsFamilyCases.All,
    ];

    private static (LlmModel Model, DeviceSlot[] Slots) Load(string path, string provider, bool cpuFallback, bool f32Kv, int context = 256)
    {
        DeviceSlot slot, fallback = null!;
        bool gpu = provider != CpuProviderName;
        if (gpu)
        {
            IExecutionProvider p = provider == CudaProvider.ProviderName ? new CudaProvider() : new VulkanProvider();
            if (!p.CheckAvailability().IsAvailable)
            {
                throw new SkipException($"{p.Name} is not available");
            }

            var devs = p.GetDevices();
            var dev = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_VK_DEVICE") is { } e && int.TryParse(e, out int i) && i < devs.Count && p is VulkanProvider ? devs[i]
                : devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault() ?? throw new SkipException($"no {p.Name} device");
            slot = new DeviceSlot { Device = p.OpenDevice(dev) };
        }
        else
        {
            var p = new CpuProvider();
            slot = new DeviceSlot { Device = p.OpenDevice(p.GetDevices()[0]) };
        }
        if (gpu && cpuFallback)
        {
            var c = new CpuProvider();
            fallback = new DeviceSlot { Device = c.OpenDevice(c.GetDevices()[0]) };
        }
        // Exact greedy strings have no tolerance: the integer-dot matvec (DeviceFeatures.IntDot, on by default for short batches)
        // quantizes activations to 8 bits per 32 values like llama.cpp's MMVQ and flips near-tied tokens of some quantized models.
        // It is off here so these cases check the model wiring; its precision is covered by the Vulkan kernel tests.
        var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [slot], Fallback = gpu && cpuFallback ? fallback : null, ContextLength = context, MaxBatchTokens = 256,
            DisabledFeatures = new HashSet<string> { DeviceFeatures.IntDot }, KvCacheType = f32Kv ? Sharplight.Tensors.DataType.F32 : null,
        }));
        return (model, gpu && cpuFallback ? [slot, fallback] : [slot]);
    }

    private sealed class SkipException(string reason) : Exception(reason);

    /// <summary>
    /// Logits of the last prompt position written by <c>tools/hf_greedy_reference.py --logits</c> next to a tiny checkpoint
    /// (<c>reference_logits.json</c> in its directory, or <c>&lt;name&gt;.reference_logits.json</c> beside a single-file GGUF, e.g. the HF
    /// checkpoint's file copied next to its conversion); null when there is none.
    /// </summary>
    private sealed record ReferenceLogits(int[] PromptIds, float[] Logits)
    {
        public static ReferenceLogits? TryLoad(string path)
        {
            string file = Directory.Exists(path) ? System.IO.Path.Combine(path, "reference_logits.json") : System.IO.Path.ChangeExtension(path, ".reference_logits.json");
            if (!File.Exists(file))
            {
                return null;
            }

            using var json = System.Text.Json.JsonDocument.Parse(File.ReadAllText(file));
            var root = json.RootElement;
            return new ReferenceLogits(
                [.. root.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32())],
                [.. root.GetProperty("logits").EnumerateArray().Select(e => (float)e.GetDouble())]);
        }
    }

    /// <summary>Largest absolute logit difference allowed, relative to the reference's largest absolute logit (fp32 CPU; f16 GPU paths).</summary>
    private static double LogitTolerance(bool gpu) => gpu ? 2e-2 : 2e-3;

    private static void CheckLogits(LlmModel model, ReferenceLogits reference, bool gpu)
    {
        using var session = model.CreateSession(WellKnown.DecodeGraph);
        var logits = session.Process(reference.PromptIds);
        // A reference cut to the unpadded vocabulary (Inkling): the padded ids beyond it must be suppressed.
        Assert.True(logits.Length >= reference.Logits.Length, $"{logits.Length} logits, the reference has {reference.Logits.Length}");
        for (int i = reference.Logits.Length; i < logits.Length; i++)
        {
            Assert.True(logits[i] < -1e30f, $"padded token {i} has logit {logits[i]}");
        }

        double scale = reference.Logits.Max(MathF.Abs);
        double worst = 0;
        for (int i = 0; i < reference.Logits.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(logits[i] - reference.Logits[i]));
        }

        Assert.True(worst <= LogitTolerance(gpu) * scale, $"prompt logits differ from transformers by {worst:G4} (largest reference logit {scale:G4})");
    }

    private static (int[] Ids, string Text) Generate(string path, string prompt, int n, string provider, bool cpuFallback, ReferenceLogits? reference = null, bool f32Kv = false,
        int[]? teacherIds = null, int[]? nearTies = null, int context = 256)
    {
        var (model, slots) = Load(path, provider, cpuFallback, f32Kv, context);
        try
        {
            if (reference is not null)
            {
                CheckLogits(model, reference, provider != CpuProviderName);
            }

            if (teacherIds is not null && reference is not null)
            {
                CheckTeacherForced(model, reference.PromptIds, teacherIds, nearTies ?? []);
                return (teacherIds, "");
            }

            using var session = model.CreateSession(WellKnown.DecodeGraph);
            var gen = new Generator(session, model.Tokenizer);
            var toks = gen.Generate(prompt, new TextGenerationOptions { MaxTokens = n, Sampling = SamplingOptions.Greedy }).ToList();
            return ([.. toks.Where(t => t.Id >= 0).Select(t => t.Id)], string.Concat(toks.Select(t => t.Text)));   // an id of -1 is the flush of trailing partial UTF-8 bytes
        }
        finally
        {
            model.Dispose();
            foreach (var s in slots)
            {
                s.Device.Dispose();
            }
        }
    }

    /// <summary>
    /// Feeds <paramref name="ids"/> after the prompt one at a time and checks that each step's top token is the next reference id, except at
    /// the <paramref name="nearTies"/> steps, where the reference id only has to be within <see cref="NearTieTolerance"/> of the top logit.
    /// </summary>
    private static void CheckTeacherForced(LlmModel model, int[] promptIds, int[] ids, int[] nearTies)
    {
        using var session = model.CreateSession(WellKnown.DecodeGraph);
        var logits = session.Process(promptIds);
        for (int step = 0; step < ids.Length; step++)
        {
            int top = 0;
            for (int i = 1; i < logits.Length; i++)
            {
                if (logits[i] > logits[top])
                {
                    top = i;
                }
            }

            int expected = ids[step];
            if (Array.IndexOf(nearTies, step) >= 0)
            {
                Assert.True(logits[top] - logits[expected] <= NearTieTolerance,
                    $"near-tie step {step}: reference token {expected} is {logits[top] - logits[expected]:G4} below the top token {top}");
            }
            else
            {
                Assert.True(top == expected, $"step {step}: top token {top} ({logits[top]:G6}), reference token {expected} ({logits[expected]:G6})");
            }

            if (step + 1 < ids.Length)
            {
                logits = session.Process([expected]);
            }
        }
    }

    private void Run(string name, string provider)
    {
        bool gpu = provider != CpuProviderName;
        if (provider == CudaProvider.ProviderName && Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_CUDA") != "1")
        {
            Assert.Skip("the CUDA provider runs with SHARPLIGHT_TEST_CUDA=1 (CUDA_VISIBLE_DEVICES selects the GPU)");
            return;
        }

        var c = Cases.Single(x => x.Name == name);
        string path = System.IO.Path.Combine(Home, "models", c.Path);
        if (!Sharplight.Tests.ModelFiles.HasWeights(path))
        {
            Assert.Skip($"{c.Name}: {path} not present");
            return;
        }
        if (gpu && c.Large && Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_LARGE") is null)
        {
            Assert.Skip("large model: set SHARPLIGHT_TEST_LARGE=1 to run it");
            return;
        }
        if (!gpu && c.Large)
        {
            Assert.Skip("large model is only run on the GPU");
            return;
        }
        (int[] ids, string text) result;
        var reference = c.Kind == "ids" ? ReferenceLogits.TryLoad(path) : null;
        try
        {
            bool teacherForced = gpu && c.Kind == "ids" && c.GpuNearTies is not null;
            result = Generate(path, c.Prompt, c.Kind == "ids" ? c.Ids.Length : c.Tokens, provider, c.NeedsCpuFallback, reference, c.F32KvCache,
                teacherForced ? c.Ids : null, teacherForced ? c.GpuNearTies : null, c.Context);
        }
        catch (SkipException s)
        {
            Assert.Skip(s.Message);
            return;
        }
        if (c.Kind == "ids")
        {
            Assert.Equal(c.Ids, result.ids);
        }
        else
        {
            Assert.Equal(c.Text.TrimEnd(), result.text.TrimEnd());
        }
    }

    [Theory, MemberData(nameof(CaseNames))]
    public void Generation_matches_reference_on_cpu(string name) => Run(name, CpuProviderName);

    [Theory, MemberData(nameof(CaseNames))]
    public void Generation_matches_reference_on_vulkan(string name) => Run(name, "vulkan");

    /// <summary>The GPU cases on the CUDA provider (opt-in with <c>SHARPLIGHT_TEST_CUDA=1</c>).</summary>
    [Theory, MemberData(nameof(CaseNames))]
    public void Generation_matches_reference_on_cuda(string name) => Run(name, CudaProvider.ProviderName);
}
