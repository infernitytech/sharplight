using Sharplight.Cpu;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// The families of bring-up rounds 7 to 9 (<see cref="ExtendedFamilyCases"/>) behind the continuous-batching engine: greedy output of prompts of
/// different lengths decoded together, prefilled in small chunks, is token-identical to decoding each prompt alone.
/// </summary>
public class ExtendedFamilyServingTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");

    /// <summary>
    /// Models whose Vulkan runs keep the f16 matrix units off. The tiny Kolibri 1.1 checkpoints round their sparse layers' keys and values to
    /// NVFP4: the f16 GEMMs of prompt-sized passes move some values across a rounding step, and the indexer's picks flip with them (#259; with
    /// f32 GEMMs a 37-row prompt pass equals token-by-token decoding to 1e-3). The rows per pass differ between the batched and the
    /// single-sequence run, so only f32 GEMMs make the comparison a check of the indexer's multi-sequence kernels.
    /// </summary>
    private static readonly HashSet<string> s_f32Gemms = ["hf/tiny-random-kolibri1_1", "gguf/tiny-random-kolibri1_1-f32.gguf"];

    /// <summary>Model paths under ~/models, each on the CPU and on Vulkan.</summary>
    public static TheoryData<string, bool> Cases()
    {
        var data = new TheoryData<string, bool>();
        string[] models =
        [
            // hf/tiny-random-chameleon is left out: one of these prompts has a top-2 margin of 0.001 at its first token, which the
            // batched kernels' accumulation order flips on Vulkan. The variants exercise the same per-head layer norms.
            "hf/tiny-random-chameleon-mha",
            "hf/tiny-random-chameleon-swin",
            "gguf/tiny-random-chameleon-swin-f32.gguf",
            "hf/tiny-random-minimax-m3",
            "gguf/tiny-random-minimax-m3-f32.gguf",
            "hf/tiny-random-glm5-next",
            "gguf/tiny-random-glm5-next-f32.gguf",
            // Round 8: the indexers in their sparse regime (budgets of 12 and 8 positions), per-head block selection and pooled selection.
            "hf/tiny-random-minimax-m3-sparse",
            "gguf/tiny-random-minimax-m3-sparse-f32.gguf",
            "hf/tiny-random-glm5-next-sparse",
            "gguf/tiny-random-glm5-next-sparse-f32.gguf",
            "gguf/tiny-random-mistral-large4-f32.gguf",
            "gguf/tiny-random-dots3note-f32.gguf",
            // Round 9: HunyuanOCR's language model (XD-RoPE; text rows carry their position on all four axes).
            "hf/tiny-random-hunyuan-vl",
            "gguf/tiny-random-hunyuan-vl-f32.gguf",
            "hf/tiny-random-cogvlm",
            "gguf/tiny-random-cogvlm-f32.gguf",
            // Round 9: the DeepSeek-OCR language model (multi-head attention, softmax-routed experts with shared experts).
            // hf/tiny-random-deepseek-ocr2 is left out: for one of these prompts a router's third and fourth expert differ by 0.00008 in
            // probability, which the batched kernels' accumulation order flips on Vulkan. tiny-random-unlimited-ocr has the same layers.
            "hf/tiny-random-unlimited-ocr",
            "gguf/tiny-random-deepseek-ocr-f32.gguf",
            // Round 9: per-token adapters (the router's KV cache next to the layers').
            "hf/tiny-random-granite-switch",
            "gguf/tiny-random-granite-switch-f32.gguf",
            // Round 9: Kimi K3 (attention residuals per row, delta attention, latent MoE).
            "hf/tiny-random-kimi-k3-f32",
            "gguf/tiny-random-kimi-k3-f32.gguf",
            // Kimi K3.1: the indexer without rope in its sparse regime (8 positions).
            "hf/tiny-random-kimi-k31-f32",
            "gguf/tiny-random-kimi-k31-f32.gguf",
            // Kimi K3.1 with a layer that reuses the previous layer's selection; the original checkpoint (MXFP4 experts, tiktoken).
            "hf/tiny-random-kimi-k31-shared-f32",
            "gguf/tiny-random-kimi-k31-shared-f32.gguf",
            // hf/tiny-random-kimi-k3 (the original bf16 / MXFP4 checkpoint) is left out: its greedy distribution is near-uniform over the
            // 163840-token vocabulary (logprobs ~ -11.9), and one of these prompts has a top-2 margin of 0.00014 at its 13th token, which the
            // AVX2 batched kernels' accumulation order flips (v128 and scalar keep it; #377). kimi-k31-shared-f32 has the same checkpoint format.
            // Round 9: QSA block selection in its sparse regime (budget of two blocks of 4 plus the tail).
            "hf/tiny-random-qwen3.8-flash-next-sparse",
            "gguf/tiny-random-qwen3.8-flash-next-sparse-f32.gguf",
            // Kolibri 1.1: the key indexer's selection and pools, NVFP4 keys and values, shared KV and pool layers (#192).
            "hf/tiny-random-kolibri1_1",
            "gguf/tiny-random-kolibri1_1-f32.gguf",
        ];
        foreach (string model in models)
        {
            data.Add(model, false);
            data.Add(model, true);
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task Batched_GreedyOutput_Matches_SingleSequence(string name, bool vulkan)
    {
        string path = Path.Combine(Models, name);
        Assert.SkipUnless(Directory.Exists(path) || File.Exists(path), $"{path} not present");
        using var device = OpenDevice(vulkan);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 128, MaxBatchTokens = 16,
            DisabledFeatures = vulkan && s_f32Gemms.Contains(name) ? new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixF16Small } : new HashSet<string>(),
        }, cancellationToken: TestContext.Current.CancellationToken));
        var rng = new Random(3);
        int[][] prompts = [.. new[] { 5, 13, 22, 37 }.Select(n => Enumerable.Range(0, n).Select(_ => rng.Next(10, 1000)).ToArray())];
        var ct = TestContext.Current.CancellationToken;

        var expected = new int[prompts.Length][];
        for (int i = 0; i < prompts.Length; i++)
        {
            expected[i] = (await Generate(model, model.CreateBatchDecoder(slots: 1), [prompts[i]], ct))[0];
        }

        var actual = await Generate(model, model.CreateBatchDecoder(slots: prompts.Length), prompts, ct);
        for (int i = 0; i < prompts.Length; i++)
        {
            Assert.Equal(expected[i], actual[i]);
        }
    }

    private static async Task<int[][]> Generate(LlmModel model, IBatchDecoder decoder, int[][] prompts, CancellationToken ct)
    {
        using var engine = new InferenceEngine(decoder, model.Tokenizer, new EngineOptions());
        var handles = prompts.Select(p => engine.Submit(new GenerationRequest
        {
            PromptTokens = p, MaxTokens = 24, StopAtEog = false, Logprobs = true, Sampling = SamplingOptions.Greedy,
        }, ct)).ToList();
        var results = await Task.WhenAll(handles.Select(h => h.CompleteAsync(ct)));
        foreach (var r in results)
        {
            Assert.Null(r.Failure);
        }

        return [.. results.Select(r => r.Logprobs.Select(l => l.Id).ToArray())];
    }

    private static IComputeDevice OpenDevice(bool vulkan)
    {
        if (!vulkan)
        {
            var cpu = new CpuProvider();
            return cpu.OpenDevice(cpu.GetDevices()[0]);
        }

        var p = new VulkanProvider();
        Assert.SkipUnless(p.CheckAvailability().IsAvailable, "Vulkan is not available");
        var devs = p.GetDevices();
        var dev = devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
        Assert.SkipWhen(dev is null, "no Vulkan device");
        return p.OpenDevice(dev!);
    }
}
