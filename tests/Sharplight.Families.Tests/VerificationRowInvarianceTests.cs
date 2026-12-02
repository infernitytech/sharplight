using Sharplight.Cuda;
using Sharplight.Llm.Serving;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Greedy speculative decoding keeps a draft while it equals the target's own choice, so its output equals decoding without
/// speculation only when a verification row (the pending token plus drafts, several rows of one sequence in one step) computes
/// bit-identical logits to the single-row step that would have produced the same position. This teacher-forces one token
/// sequence through the single-sequence session (what non-speculative generation runs), through a multi-sequence decoder
/// compiled for speculation in steps of one row, and through the same decoder in steps of 1 + drafts rows, and compares every
/// position's logits bit for bit. Skips when the model file is absent.
/// </summary>
public class VerificationRowInvarianceTests(ITestOutputHelper output)
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    /// <summary>
    /// Model, whether it is large, the prompt length and the drafts per step (5 and 6: verification rows past the 4 rows
    /// Q8_0's plain int-dot matvec stops at, #440; 7: 8 rows, where flash attention starts in plain compiles, #450): Q8_0 runs few-row batches on the integer-dot matvec, Q4_K_M (Q4_K and Q6_K; unsloth/Qwen3-0.6B-GGUF) single rows too, FP8 few-row batches on the skinny GEMM, and the 27B has recurrent (gated
    /// delta rule) layers; the 700-token prompts are prefilled in two chunks. GigaChat4 (latent attention on <c>fa_mqa</c>, Gated DeltaNet,
    /// Q4_K / Q6_K experts; the 37B-A4B Q4_K_M cut to layers 0-3 and 7 with 16 experts, artifact
    /// <c>models/gigachat4-q4km-cut-issue-191.tar.gz</c> in <c>~/models/gguf/GigaChat4-37B-A4B/cut</c>): until #485 its prompt chunks
    /// of 33-64 rows split their keys in multi-sequence compiles, and with 8 verification rows its q / gate / kv_down projections ran
    /// one multi-output GEMM there, so the prompt's logits differed from the session's. The 516- and 520-token prompts end in a
    /// chunk of 4 / 8 rows, within the speculative decoder's row-invariant range (#536): see <see cref="PromptTailIsRowInvariant"/>.
    /// </summary>
    public static TheoryData<string, bool, int, int> Models() => new()
    {
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf", false, 40, 3 },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf", false, 40, 5 },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf", false, 40, 6 },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf", false, 40, 7 },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf", false, 40, 3 },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf", false, 40, 6 },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf", false, 40, 7 },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf", false, 700, 3 },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf", false, 700, 7 },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf", false, 516, 3 },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf", false, 516, 3 },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf", false, 520, 7 },
        { "gguf/tiny-random-gigachat4-f32.gguf", false, 40, 3 },
        { "gguf/GigaChat4-37B-A4B/cut/GigaChat4-37B-A4B-Q4_K_M-L0-3,7-E16.gguf", false, 40, 3 },
        { "gguf/GigaChat4-37B-A4B/cut/GigaChat4-37B-A4B-Q4_K_M-L0-3,7-E16.gguf", false, 40, 7 },
        { "gguf/GigaChat4-37B-A4B/cut/GigaChat4-37B-A4B-Q4_K_M-L0-3,7-E16.gguf", false, 64, 7 },
        { "gguf/GigaChat4-37B-A4B/cut/GigaChat4-37B-A4B-Q4_K_M-L0-3,7-E16.gguf", false, 700, 3 },
        { "lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q8_0.gguf", true, 700, 3 },
        { "lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q8_0.gguf", true, 700, 7 },
        { "lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q8_0.gguf", true, 516, 3 },
        { "hf-vllm/Qwen3.8-27B-FP8", true, 700, 3 },
        { "hf-vllm/Qwen3.8-27B-FP8", true, 700, 7 },
        { "hf-vllm/Qwen3.8-27B-FP8", true, 516, 3 },
    };

    [Theory]
    [MemberData(nameof(Models))]
    public void VerificationRows_MatchSingleRowSteps(string file, bool large, int promptLength, int drafts)
    {
        string path = Path.Combine(Home, "models", file);
        if (!Directory.Exists(path) && file.StartsWith("hf-vllm/", StringComparison.Ordinal))
        {
            path = Path.Combine(Home, "models", "hf", Path.GetFileName(file));
        }

        if (!File.Exists(path) && !Directory.Exists(path))
        {
            Assert.Skip($"{path} not present");
        }

        if (large && Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_LARGE") is null)
        {
            Assert.Skip("large model: set SHARPLIGHT_TEST_LARGE=1 to run it");
        }

        const int Steps = 6;
        const int Warm = 1;   // one single row between the prompt and the verification steps
        IExecutionProvider provider = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() == CudaProvider.ProviderName
            ? new CudaProvider()
            : new VulkanProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, $"{provider.Name} is not available");
        var devices = provider.GetDevices();
        var info = devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices[0];
        using var device = provider.OpenDevice(info);
        using var model = LlmModel.Load(TestHost.Loader, path, new LlmLoadOptions
        {
            Devices = [new DeviceSlot { Device = device }], ContextLength = promptLength + 64, MaxBatchTokens = 512, DeviceSampling = false,
        });
        var rng = new Random(3);
        int[] tokens = [.. Enumerable.Range(0, promptLength + Warm + Steps * (drafts + 1)).Select(_ => rng.Next(100, 20000))];

        // Non-speculative generation: the session, prompt in chunks of the batch size, then one row per step.
        var session = new List<float[]>();
        using (var s = model.CreateSession(WellKnown.DecodeGraph))
        {
            session.Add([.. s.Process(tokens.AsSpan(0, promptLength))]);
            for (int i = promptLength; i < tokens.Length; i++)
            {
                session.Add([.. s.Process(tokens.AsSpan(i, 1))]);
            }
        }

        // Non-speculative serving of one sequence: the multi-sequence decoder without drafts (no row-invariant rows).
        var plain = new List<float[]>();
        using (var decoder = model.CreateBatchDecoder(1, null, null, null, null, 0, null, false, singleSlotSession: false))
        {
            plain.Add(Prefill(decoder, tokens, promptLength));
            for (int i = promptLength; i < tokens.Length; i++)
            {
                plain.Add(decoder.Step([new SequenceInput(0, tokens.AsMemory(i, 1))])[0].ToArray());
            }
        }

        // The speculative decoder: same prompt, then single rows, and then 1 + drafts rows per step (all drafts kept).
        var single = new List<float[]>();
        var verify = new List<float[]>();
        using (var decoder = model.CreateBatchDecoder(1, maxLogitsRows: drafts + 1, draftTokens: drafts))
        {
            single.Add(Prefill(decoder, tokens, promptLength));
            for (int i = promptLength; i < tokens.Length; i++)
            {
                single.Add(decoder.Step([new SequenceInput(0, tokens.AsMemory(i, 1))])[0].ToArray());
            }

            decoder.Reset(0);
            verify.Add(Prefill(decoder, tokens, promptLength));
            for (int i = promptLength; i < promptLength + Warm; i++)
            {
                verify.Add(decoder.Step([new SequenceInput(0, tokens.AsMemory(i, 1))])[0].ToArray());
            }

            for (int i = promptLength + Warm; i < tokens.Length; i += drafts + 1)
            {
                var rows = decoder.Step([new SequenceInput(0, tokens.AsMemory(i, drafts + 1), LogitsRows: drafts + 1, Speculative: true)]);
                // One input: its rows' logits back to back.
                var all = rows[0].ToArray();
                int vocab = all.Length / (drafts + 1);
                for (int r = 0; r <= drafts; r++)
                {
                    verify.Add(all[(r * vocab)..((r + 1) * vocab)]);
                }
            }
        }

        // The prompt in chunks of the batch size, as the engine feeds it; the last chunk's logits.
        static float[] Prefill(IBatchDecoder decoder, int[] tokens, int length)
        {
            float[] last = [];
            for (int start = 0; start < length; start += 512)
            {
                int n = Math.Min(512, length - start);
                last = decoder.Step([new SequenceInput(0, tokens.AsMemory(start, n), WantLogits: start + n == length)])[0].ToArray();
            }

            return last;
        }

        string Report(List<float[]> a, List<float[]> b)
        {
            var bad = new List<string>();
            for (int i = 0; i < Math.Min(a.Count, b.Count); i++)
            {
                double diff = 0;
                for (int v = 0; v < a[i].Length; v++)
                {
                    diff = Math.Max(diff, Math.Abs(a[i][v] - b[i][v]));
                }

                if (diff != 0)
                {
                    bad.Add($"{i}:{diff:G3}");
                }
            }

            return bad.Count == 0 ? "identical" : string.Join(" ", bad);
        }

        output.WriteLine($"session vs plain decoder: {Report(session, plain)}");
        output.WriteLine($"session vs single-row decoder: {Report(session, single)}");
        output.WriteLine($"single-row vs verification rows: {Report(single, verify)}");
        output.WriteLine($"session vs verification rows: {Report(session, verify)}");
        // Non-speculative serving computes what the session does.
        Assert.Equal("identical", Report(session, plain));
        if (PromptTailIsRowInvariant(promptLength, drafts))
        {
            // A known limit (#536): the speculative decoder's last prompt chunk of 2 .. drafts + 1 rows runs the row-invariant
            // kernels (the compile cannot tell it from verification rows), so it and every later position differ from the
            // session's batched prefill (Qwen3-0.6B on CUDA: up to 0.19 / 0.25 at the prompt's last row for Q8_0 / Q4_K_M). The
            // verification rows still reproduce the same decoder's single-row steps.
            Assert.Equal("identical", Report(single, verify));
            return;
        }

        Assert.Equal("identical", Report(session, verify));
    }

    /// <summary>
    /// True when a prompt of <paramref name="length"/> tokens, prefilled in chunks of 512, ends in a chunk of 2 .. <paramref name="drafts"/> + 1
    /// rows: a speculative decoder computes that chunk on its row-invariant kernels, a session on the batched ones (#536).
    /// </summary>
    private static bool PromptTailIsRowInvariant(int length, int drafts)
    {
        int tail = length % 512 == 0 ? 512 : length % 512;
        return tail >= 2 && tail <= drafts + 1;
    }
}
