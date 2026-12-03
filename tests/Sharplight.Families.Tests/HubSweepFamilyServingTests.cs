using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// The families of bring-up round 11 (<see cref="HubSweepFamilyCases"/>), of <see cref="LlamaCppAdditionsFamilyCases"/> and GigaChat4 behind the continuous-batching engine: greedy output of prompts of different
/// lengths decoded together, prefilled in small chunks, is token-identical to decoding each prompt alone. On the GPU a sequence may part
/// from its single-sequence run at a greedy near-tie (<see cref="GpuNearTie"/>).
/// </summary>
public class HubSweepFamilyServingTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");

    /// <summary>Model paths under ~/models, each on the CPU and on Vulkan, with whether the KV cache is kept in f32.</summary>
    public static TheoryData<string, bool, bool> Cases()
    {
        // The tiny PaliGemma models scale their final norm far above one, so f16 KV rounding decides near-ties; their caches are kept in f32
        // as in the generation cases.
        // tiny ZAYA1's router has near-ties that f16 KV rounding flips on the CPU (see LlamaCppAdditionsFamilyCases).
        string[] f32Kv = ["hf/tiny-random-paligemma", "hf/tiny-random-paligemma2", "hf/tiny-random-zaya1", "gguf/tiny-random-zaya1-skip-f32.gguf"];
        var data = new TheoryData<string, bool, bool>();
        string[] models =
        [
            "hf/tiny-random-lfm3",
            "hf/tiny-random-spark2_5",
            "hf/tiny-random-clover-moe",
            "hf/tiny-random-nemotron-h-omni-puzzle",
            "hf/tiny-random-paligemma",
            "hf/tiny-random-paligemma2",
            "hf/tiny-random-mimo-v2",
            "hf/tiny-random-llava-onevision2",
            // Architectures llama.cpp added after 8ca5a80 (LlamaCppAdditionsFamilyCases).
            "hf/tiny-random-domynedge",
            "hf/tiny-random-zaya1",
            // The ZAYA1 variant whose skip expert wins for part of the tokens (llama.cpp's converter keeps its class bias of 0).
            "gguf/tiny-random-zaya1-skip-f32.gguf",
            "hf/tiny-random-raon1-mini",
            "gguf/tiny-random-raon1-mini-f32.gguf",
            "hf/tiny-random-raon1-nano",
            "gguf/tiny-random-raon1-nano-f32.gguf",
            // GigaChat4 (#191, #200): Gated DeltaNet next to latent attention with a top-4 indexer, GatedNorm everywhere. Only the f32 GGUF:
            // the HF checkpoint's bf16 weights take f16 tensor-core GEMMs for batched rows on CUDA and the matvec for single rows, and that
            // rounding moves one of these random prompts' greedy ids at token 23 (passes with matrix_f16 disabled).
            "gguf/tiny-random-gigachat4-f32.gguf",
        ];
        foreach (string model in models)
        {
            data.Add(model, false, f32Kv.Contains(model));
            data.Add(model, true, f32Kv.Contains(model));
        }

        return data;
    }

    /// <summary>
    /// Greedy margin (nats) below which a GPU run may pick another of the single-sequence run's best tokens. Batching changes the row
    /// count of every step, and on CUDA the bf16 weights of the HF checkpoints run f16 tensor-core GEMMs for many rows and f32 matvecs
    /// for few: tiny clover-moe (248k-token vocabulary over a 64-wide hidden state) parts at its first token at margins of 3e-4 and 1.1e-3
    /// on an RTX 4090 (#525; Vulkan passes exactly). That is rounding: a batching bug moves logprobs by tenths. The CPU keeps exact parity.
    /// </summary>
    private const double GpuNearTie = 0.005;

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task Batched_GreedyOutput_Matches_SingleSequence(string name, bool vulkan, bool f32Kv)
    {
        string path = Path.Combine(Models, name);
        Assert.SkipUnless(Directory.Exists(path) || File.Exists(path), $"{path} not present");
        using var device = OpenDevice(vulkan);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 128, MaxBatchTokens = 16,
            KvCacheType = f32Kv ? Sharplight.Tensors.DataType.F32 : null,
        }, cancellationToken: TestContext.Current.CancellationToken));
        var rng = new Random(3);
        int[][] prompts = [.. new[] { 5, 13, 22, 37 }.Select(n => Enumerable.Range(0, n).Select(_ => rng.Next(10, 1000)).ToArray())];
        var ct = TestContext.Current.CancellationToken;

        var expected = new TokenLogprob[prompts.Length][];
        for (int i = 0; i < prompts.Length; i++)
        {
            expected[i] = (await Generate(model, model.CreateBatchDecoder(slots: 1), [prompts[i]], ct))[0];
        }

        var actual = await Generate(model, model.CreateBatchDecoder(slots: prompts.Length), prompts, ct);
        for (int i = 0; i < prompts.Length; i++)
        {
            GreedyNearTie.AssertSameGreedy(
                [.. expected[i].Select(t => t.Id)], [.. expected[i].Select(t => t.TopAlternatives)], [.. actual[i].Select(t => t.Id)], vulkan ? GpuNearTie : 0, $"prompt {i}: ");
        }
    }

    private static async Task<TokenLogprob[][]> Generate(LlmModel model, IBatchDecoder decoder, int[][] prompts, CancellationToken ct)
    {
        using var engine = new InferenceEngine(decoder, model.Tokenizer, new EngineOptions());
        var handles = prompts.Select(p => engine.Submit(new GenerationRequest
        {
            PromptTokens = p, MaxTokens = 24, StopAtEog = false, Logprobs = true, TopLogprobs = GreedyNearTie.TopAlternatives, Sampling = SamplingOptions.Greedy,
        }, ct)).ToList();
        var results = await Task.WhenAll(handles.Select(h => h.CompleteAsync(ct)));
        foreach (var r in results)
        {
            Assert.Null(r.Failure);
        }

        return [.. results.Select(r => r.Logprobs.ToArray())];
    }

    private static IComputeDevice OpenDevice(bool vulkan)
    {
        if (!vulkan)
        {
            var cpu = new CpuProvider();
            return cpu.OpenDevice(cpu.GetDevices()[0]);
        }

        // The GPU variant runs on Vulkan, or on CUDA with SHARPLIGHT_TEST_PROVIDER=cuda (hosts without a working Vulkan ICD).
        IExecutionProvider p = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() == CudaProvider.ProviderName
            ? new CudaProvider()
            : new VulkanProvider();
        Assert.SkipUnless(p.CheckAvailability().IsAvailable, $"{p.Name} is not available");
        var devs = p.GetDevices();
        var dev = devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
        Assert.SkipWhen(dev is null, $"no {p.Name} device");
        return p.OpenDevice(dev!);
    }
}
