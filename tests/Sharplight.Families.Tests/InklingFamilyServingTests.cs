using Sharplight.Cpu;
using Sharplight.Import.Gguf;
using Sharplight.Import.HuggingFace;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Inkling (<see cref="InklingFamilyCases"/>) behind the continuous-batching engine: greedy output of prompts
/// of different lengths decoded together, prefilled in small chunks, is token-identical to decoding each prompt alone (the prompts run past
/// the sliding window, the relative-bias extent and the temperature floor, and the short-convolution states follow each sequence). Inkling 2
/// (tiny-random-inkling2, HF and GGUF) adds per-token sinks, the per-token convolution windows and the loop's per-pass caches and windows;
/// Inkling-2-Small (tiny-random-inkling2-small) the same blocks without the loop.
/// Batched passes round differently from single-sequence ones (up to ~1e-3 in a log-probability here), so a sequence may part at a near tie of
/// the single run (#984: tiny-random-inkling2-small's 5-token prompt, step 1: 470 vs 953 by 3.3e-5, flipped on NEON); the comparison stops there.
/// </summary>
public class InklingFamilyServingTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");

    /// <summary>Model paths under ~/models, each on the CPU and on Vulkan.</summary>
    public static TheoryData<string, bool> Cases()
    {
        var data = new TheoryData<string, bool>();
        string[] models =
        [
            "hf/tiny-random-inkling",
            "gguf/tiny-random-inkling-f32.gguf",
            "hf/tiny-random-inkling2",
            "gguf/tiny-random-inkling2-f32.gguf",
            "hf/tiny-random-inkling2-small",
            "gguf/tiny-random-inkling2-small-f32.gguf",
        ];
        foreach (string model in models)
        {
            data.Add(model, false);
            data.Add(model, true);
        }

        return data;
    }

    /// <summary>The header-only checks (config / GGUF header) accept the tiny checkpoints that the importers load, and report the full vocabulary as their shape.</summary>
    [Fact]
    public void HeaderOnlyCheck_AgreesWithTheImport()
    {
        string hf = Path.Combine(Models, "hf/tiny-random-inkling");
        string gguf = Path.Combine(Models, "gguf/tiny-random-inkling-f32.gguf");
        Assert.SkipUnless(Directory.Exists(hf) && File.Exists(gguf), "tiny Inkling checkpoints not present");

        string config = File.ReadAllText(Path.Combine(hf, "config.json"));
        Assert.Equal(SupportLevel.Supported, HfSupport.GetArchitectureSupport(HfSupport.GetModelType(config)));
        Assert.Empty(HfSupport.Validate(config));

        var header = File.ReadAllBytes(gguf);
        var check = GgufSupport.Validate(GgufHeaderProbe.ReadMetadata(header), GgufHeaderProbe.ReadTensorTable(header)!);
        Assert.True(check.IsAccepted, string.Join(" ", check.Problems));

        foreach (string path in new[] { hf, gguf })
        {
            using var device = OpenDevice(vulkan: false);
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = device }], ContextLength = 64 }, cancellationToken: TestContext.Current.CancellationToken));
            Assert.Equal(1024, model.Tokenizer.VocabSize);
        }
    }

    /// <summary>The header-only checks accept the tiny Inkling 2 checkpoints (release layout, Mini and Small) and their GGUFs that the importers load.</summary>
    [Theory]
    [InlineData("tiny-random-inkling2")]
    [InlineData("tiny-random-inkling2-small")]
    public void Inkling2_HeaderOnlyCheck_AgreesWithTheImport(string name)
    {
        string hf = Path.Combine(Models, "hf", name);
        string gguf = Path.Combine(Models, "gguf", name + "-f32.gguf");
        Assert.SkipUnless(Directory.Exists(hf) && File.Exists(gguf), "tiny Inkling 2 checkpoints not present");
        string config = File.ReadAllText(Path.Combine(hf, "config.json"));
        Assert.Equal(SupportLevel.Supported, HfSupport.GetArchitectureSupport(HfSupport.GetModelType(config)));
        Assert.Empty(HfSupport.Validate(config));

        var header = File.ReadAllBytes(gguf);
        var check = GgufSupport.Validate(GgufHeaderProbe.ReadMetadata(header), GgufHeaderProbe.ReadTensorTable(header)!);
        Assert.True(check.IsAccepted, string.Join(" ", check.Problems));

        // The GGUF's tokenizer has the unpadded vocabulary (llama.cpp requires it); the checkpoint's tokenizer.json has 1024 entries.
        int[] vocabularies = [1024, 1000];
        string[] paths = [hf, gguf];
        for (int i = 0; i < paths.Length; i++)
        {
            using var device = OpenDevice(vulkan: false);
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = paths[i], Devices = [new DeviceSlot { Device = device }], ContextLength = 64 }, cancellationToken: TestContext.Current.CancellationToken));
            Assert.Equal(vocabularies[i], model.Tokenizer.VocabSize);
        }
    }

    /// <summary>Inkling 2 stored as an <c>.slm</c> package (converted once) gives the checkpoint's prompt logits bit for bit.</summary>
    [Fact]
    public void Inkling2_Package_GivesTheCheckpointsLogits()
    {
        string hf = Path.Combine(Models, "hf/tiny-random-inkling2");
        Assert.SkipUnless(Directory.Exists(hf), "tiny Inkling 2 checkpoint not present");
        string folder = Path.Combine(Path.GetTempPath(), "families-tests");
        Directory.CreateDirectory(folder);
        string package = Path.Combine(folder, $"inkling2-{Guid.NewGuid():N}.slm");
        try
        {
            TestHost.Packages.Convert(hf, package, cancellationToken: TestContext.Current.CancellationToken);
            int[] prompt = [.. Enumerable.Range(0, 40).Select(i => 10 + (i * 37 % 900))];
            float[] Logits(string path)
            {
                using var device = OpenDevice(vulkan: false);
                using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = device }], ContextLength = 64 }));
                using var session = model.CreateSession(WellKnown.DecodeGraph);
                return session.Process(prompt);
            }

            Assert.Equal(Logits(hf), Logits(package));
        }
        finally
        {
            File.Delete(package);
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task Batched_GreedyOutput_Matches_SingleSequence(string name, bool vulkan)
    {
        string path = Path.Combine(Models, name);
        Assert.SkipUnless(Directory.Exists(path) || File.Exists(path), $"{path} not present");
        using var device = OpenDevice(vulkan);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = device }], ContextLength = 128, MaxBatchTokens = 16 }, cancellationToken: TestContext.Current.CancellationToken));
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
            AssertSameUpToNearTie(expected[i], actual[i], $"prompt {i}");
        }
    }

    /// <summary>Largest top-2 log-probability margin of the single run at which the batched run may take the runner-up (and the sequences part).</summary>
    private const float NearTie = 5e-3f;

    /// <summary>
    /// The batched ids equal the single run's, except that at a step whose top-2 margin in the single run is below <see cref="NearTie"/> the
    /// batched run may pick the runner-up; the sequences continue from different histories after that, so the comparison ends there.
    /// </summary>
    private static void AssertSameUpToNearTie(TokenLogprob[] single, TokenLogprob[] batched, string what)
    {
        Assert.Equal(single.Length, batched.Length);
        for (int t = 0; t < single.Length; t++)
        {
            if (single[t].Id == batched[t].Id)
            {
                continue;
            }

            var top = single[t].TopAlternatives;
            float margin = top.Count > 1 ? top[0].Logprob - top[1].Logprob : float.PositiveInfinity;
            bool runnerUp = top.Count > 1 && top[1].Id == batched[t].Id;
            Assert.True(runnerUp && margin < NearTie,
                $"{what}, step {t}: batched {batched[t].Id} vs single {single[t].Id} (single run's runner-up "
                + $"{(top.Count > 1 ? top[1].Id : -1)}, margin {margin:G3}); single [{string.Join(", ", single.Select(l => l.Id))}], "
                + $"batched [{string.Join(", ", batched.Select(l => l.Id))}]");
            TestContext.Current.SendDiagnosticMessage($"{what}: parted at step {t}, a near tie of the single run (margin {margin:G3})");
            return;
        }
    }

    private static async Task<TokenLogprob[][]> Generate(LlmModel model, IBatchDecoder decoder, int[][] prompts, CancellationToken ct)
    {
        using var engine = new InferenceEngine(decoder, model.Tokenizer, new EngineOptions());
        var handles = prompts.Select(p => engine.Submit(new GenerationRequest
        {
            PromptTokens = p, MaxTokens = 24, StopAtEog = false, Logprobs = true, TopLogprobs = 2, Sampling = SamplingOptions.Greedy,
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

        var p = new VulkanProvider();
        Assert.SkipUnless(p.CheckAvailability().IsAvailable, "Vulkan is not available");
        var devs = p.GetDevices();
        var dev = devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
        Assert.SkipWhen(dev is null, "no Vulkan device");
        return p.OpenDevice(dev!);
    }
}
