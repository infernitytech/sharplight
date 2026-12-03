using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Continuous batching: a <see cref="MultiSequenceDecoder"/> advancing several sequences per step must produce the
/// logits of independent single-sequence sessions fed the same chunks.
/// </summary>
public class MultiSequenceTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    public static TheoryData<string, string> Cases => new()
    {
        { "qwen35-0.8b", "cpu" }, { "qwen35-0.8b", "vulkan" },
        { "qwen2.5-0.5b", "cpu" }, { "qwen2.5-0.5b", "vulkan" },
        { "gemma3-1b", "vulkan" }, { "gemma3-1b", "cpu" },
        { "mamba2-130m", "cpu" }, { "mamba2-130m", "vulkan" },
        { "nemotron-h-4b", "vulkan" },
        { "nemotron-h-puzzle-tiny", "cpu" }, { "nemotron-h-puzzle-tiny", "vulkan" },
        { "granite-4.0-h-350m", "cpu" }, { "granite-4.0-h-350m", "vulkan" },
        { "lfm2.5-1.2b", "cpu" }, { "lfm2.5-1.2b", "vulkan" },
        { "mamba-130m", "cpu" }, { "mamba-130m", "vulkan" },
        { "rwkv7-g1h-1.5b", "cpu" }, { "rwkv7-g1h-1.5b", "vulkan" },
        { "rwkv6-1.6b", "cpu" }, { "rwkv6-1.6b", "vulkan" },
    };

    private static string ModelPath(string m) => m switch
    {
        "qwen35-0.8b" => Env.Gguf08,
        "qwen2.5-0.5b" => Path.Combine(Home, "models/gguf/Qwen2.5-0.5B-Instruct/qwen2.5-0.5b-instruct-fp16.gguf"),
        "gemma3-1b" => Path.Combine(Home, "models/gguf/gemma-3-1b-it/gemma-3-1b-it-BF16.gguf"),
        "mamba2-130m" => Path.Combine(Home, "models/gguf/mamba2-130m-hf/mamba2-130m-hf-q8_0.gguf"),
        "nemotron-h-4b" => Path.Combine(Home, "models/gguf/NVIDIA-Nemotron-3-Nano-4B/NVIDIA-Nemotron-3-Nano-4B-Q8_0.gguf"),
        // Latent experts and per-layer expert / selection counts (tools/mk_tiny_nemotron_h_puzzle.py).
        "nemotron-h-puzzle-tiny" => Path.Combine(Home, "models/gguf/tiny-random-nemotron-h-latent/tiny-random-nemotron-h-puzzle-f32.gguf"),
        "granite-4.0-h-350m" => Path.Combine(Home, "models/gguf/granite-4.0-h-350m/granite-4.0-h-350m-Q4_K_M.gguf"),
        "lfm2.5-1.2b" => Path.Combine(Home, "models/gguf/LFM2.5-1.2B-Instruct/LFM2.5-1.2B-Instruct-Q4_K_M.gguf"),
        "mamba-130m" => Path.Combine(Home, "models/gguf/mamba-130m-hf/mamba-130m-hf.Q4_K_M.gguf"),
        "rwkv7-g1h-1.5b" => Path.Combine(Home, "models/gguf/rwkv7-g1h-1.5b/rwkv7-g1h-1.5b-20260710-ctx10240.i1-Q4_K_M.gguf"),
        "rwkv6-1.6b" => Path.Combine(Home, "models/gguf/rwkv-6-world-1b6/rwkv-6-world-1.6b-Q8_0.gguf"),
        _ => throw new ArgumentException(m),
    };

    private static int[] Tokens(int seed, int n)
    {
        var r = new Random(seed);
        return [.. Enumerable.Range(0, n).Select(_ => r.Next(100, 5000))];
    }

    /// <summary>Models with attention layers (the paged KV cache applies to them; recurrent state keeps its slot dimension).</summary>
    public static TheoryData<string, string> PagedCases => new()
    {
        { "qwen2.5-0.5b", "cpu" }, { "qwen2.5-0.5b", "vulkan" },
        { "gemma3-1b", "vulkan" }, { "gemma3-1b", "cpu" },
        { "qwen35-0.8b", "vulkan" }, { "granite-4.0-h-350m", "vulkan" },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void Matches_Independent_Sessions(string model, string device) => Run(model, device, 0);   // contiguous (0; paged is the default)

    /// <summary>
    /// The same script on a paged KV cache smaller than slots x context: blocks are taken as contexts grow and the reset slot's
    /// blocks are reused by others, so sequences end up in interleaved, non-contiguous blocks.
    /// </summary>
    [Theory]
    [MemberData(nameof(PagedCases))]
    public void Paged_Matches_Independent_Sessions(string model, string device) => Run(model, device, 640);

    private static void Run(string model, string device, long? kvCacheTokens)
    {
        Assert.SkipWhen(Environment.GetEnvironmentVariable("MSEQ_CASE") is { } only && only != $"{model}/{device}", "filtered");
        var path = ModelPath(model);
        Assert.SkipUnless(File.Exists(path), $"model not found: {path}");
        var slot = device == "cpu" ? Env.Cpu() : Env.Vulkan();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        // The integer-dot matvec (DeviceFeatures.IntDot) quantizes activations to 8 bits, so whether a chunk runs there or in a
        // larger tensor-core batch would change its logits by percents (tens of percents on outlier-heavy Mamba layers); it is
        // off here so the comparison checks the multi-sequence bookkeeping. Its precision is covered by the Vulkan kernel tests.
        // The int8 MMA GEMMs (DeviceFeatures.MatrixInt8: CUDA's hand-written MMQ, Vulkan's mmq.slang) quantize activations to q8_1 the
        // same way and serve K-quant batches from a row count that depends on the SM count (CUDA Blackwell Q4_K: 65 rows up to 128 SMs,
        // 96 above), so step 1's 72 rows took them on an 82-SM RTX PRO 4500 but not on a 188-SM RTX PRO 6000: RWKV-7 Q4_K_M then
        // differed from the per-token sessions by rms 0.012-0.015 (#728). They are off for the same reason.
        using var llm = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [slot!], ContextLength = 256, MaxBatchTokens = 128,
            DisabledFeatures = new HashSet<string> { DeviceFeatures.IntDot, DeviceFeatures.MatrixInt8 },
        }));
        using var dec = llm.CreateBatchDecoder(4, 256, kvCacheTokens: kvCacheTokens);
        Assert.IsType<MultiSequenceDecoder>(dec);
        Assert.Equal(kvCacheTokens is 0 ? 0 : MultiSequenceDecoder.DefaultKvBlockSize, dec.KvBlockSize);

        // Script: per step, (slot, tokens) inputs. Slot 0 is reset and reused for a new sequence at step 5.
        // Shapes cover: prompts of several flash-attention tiles next to decode rows, short mixed rows (per-query
        // attention kernel), pure batched decode (split kernel), steps of more than 64 rows that split attention between
        // split-K decoding (short runs) and flash attention (long runs), and a slot starting over (fresh recurrent state).
        var steps = new List<(int Slot, int[] Tokens)[]>
        {
            new[] { (0, Tokens(1, 40)), (1, Tokens(2, 7)) },
            new[] { (0, Tokens(3, 1)), (1, Tokens(4, 1)), (2, Tokens(5, 70)) },
            new[] { (0, Tokens(6, 1)), (1, Tokens(7, 1)), (2, Tokens(8, 1)), (3, Tokens(9, 3)) },
            new[] { (0, Tokens(10, 1)), (1, Tokens(11, 1)), (2, Tokens(12, 1)), (3, Tokens(13, 1)) },
            new[] { (1, Tokens(14, 2)), (2, Tokens(15, 33)), (3, Tokens(23, 30)) },   // > 64 rows: decode + flash attention split
            new[] { (0, Tokens(16, 9)), (3, Tokens(17, 1)) },   // slot 0: new sequence
            new[] { (0, Tokens(18, 1)), (1, Tokens(19, 1)), (2, Tokens(20, 1)), (3, Tokens(21, 1)) },
        };
        const int ResetStep = 5;
        const int ResetSlot = 0;

        // Reference: one session per sequence, fed the same chunks in order.
        var refs = new Dictionary<(int Slot, int Gen), InferenceSession>();
        try
        {
            float worst = 0;
            for (int s = 0; s < steps.Count; s++)
            {
                if (s == ResetStep)
                {
                    dec.Reset(ResetSlot);
                }

                var inputs = steps[s].Select(i => new SequenceInput(i.Slot, i.Tokens)).ToList();
                var got = dec.Step(inputs);
                for (int u = 0; u < inputs.Count; u++)
                {
                    var key = (steps[s][u].Slot, steps[s][u].Slot == ResetSlot && s >= ResetStep ? 1 : 0);
                    if (!refs.TryGetValue(key, out var sess))
                    {
                        refs[key] = sess = llm.CreateSession();
                    }

                    var want = sess.Process(steps[s][u].Tokens);
                    var row = got[u].ToArray();
                    var (maxAbs, _, rms) = Env.Compare(row, want);
                    worst = Math.Max(worst, (float)rms);
                    // CPU: same math per row up to summation order. Vulkan: f16 tensor-core paths depend on the batch shape (more visibly on the tiny Mamba-2 model);
                    // K-quant weights in a tensor-core batch are decoded in packed half math (scale and min rounded to f16), while a
                    // short chunk runs the f32 matvec.
                    bool kQuant = device == "vulkan" && path.Contains("Q4_K", StringComparison.OrdinalIgnoreCase);
                    bool loose = kQuant || model.StartsWith("mamba", StringComparison.Ordinal) || model.StartsWith("rwkv", StringComparison.Ordinal);
                    // CPU, Qwen2.5: the GEMM (8+ rows) vs the row dots and the tiled vs the general attention kernel pick different
                    // summation orders depending on how many rows a step has (about 5e-6 apart with an f32 KV cache). Rounding K/V to
                    // the f16 cache turns that into occasional one-ulp flips (2^-11), and this model is sensitive to them: the f16
                    // cache alone moves its logits about 2e-3 against an f32 cache, for the batch and the sessions alike (scalar
                    // tier too), so batch and sessions are each within f16 rounding of the f32-cache result but up to ~2e-3 apart.
                    double cpuTolerance = model == "qwen2.5-0.5b" ? 5e-3 : 1e-3;
                    Assert.True(rms < (device == "cpu" ? cpuTolerance : loose ? 1e-2 : 5e-3), $"step {s} slot {key.Item1}: rms {rms:G3} maxAbs {maxAbs:G3}");
                    int wantTop = ArgMax(want), gotTop = ArgMax(row);
                    Assert.True(wantTop == gotTop,
                        $"step {s} slot {key.Item1}: top token {gotTop} vs {wantTop} (logits {row[gotTop]:G4} / {row[wantTop]:G4}, reference {want[gotTop]:G4} / {want[wantTop]:G4}, rms {rms:G3})");
                    Assert.Equal(sess.Position, dec.Length(key.Item1));
                }
            }

            if (kvCacheTokens is { } pool && pool > 0)
            {
                int held = Enumerable.Range(0, 4).Sum(slot => (dec.Length(slot) + dec.KvBlockSize - 1) / dec.KvBlockSize);
                Assert.Equal((int)(pool / dec.KvBlockSize) - held, dec.KvBlocksFree);
            }
            TestContext.Current.TestOutputHelper?.WriteLine($"{model}/{device}: worst relative rms {worst:G3}");
        }
        finally
        {
            foreach (var r in refs.Values)
            {
                r.Dispose();
            }
        }
    }

    private static int ArgMax(float[] v)
    {
        int b = 0;
        for (int i = 1; i < v.Length; i++)
        {
            if (v[i] > v[b])
            {
                b = i;
            }
        }

        return b;
    }
}
