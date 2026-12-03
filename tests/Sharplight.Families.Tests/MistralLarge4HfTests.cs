using System.Text.Json;
using Sharplight.Cpu;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Families.Tests;

/// <summary>
/// Mistral Large 4 from transformers' checkpoint (#877, <c>mistral_large4</c> through <c>LatentDecoderHfMapping</c>): the tiny model of
/// <c>tools/mk_tiny_mistral_large4_hf.py</c> (NoPE layers, a shared latent cache, shared indexer layers with a top-k of 6 below the 14-token
/// prompt, SSMax, LeRoPE under YaRN, FP8-rounded weights) gives transformers' float32 logits, teacher-forced along its greedy ids. Both its forms
/// (transformers' names and the release's consolidated shards) import into the same canonical weights as llama.cpp's conversion
/// (<c>MistralLarge4ImportTests</c>), so this also checks the engine's <c>mistral-large4</c> graph against transformers.
/// </summary>
public class MistralLarge4HfTests
{
    private static readonly string s_home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    [Theory]
    [InlineData("tiny-random-mistral-large4-hf")]
    [InlineData("tiny-random-mistral-large4")]
    public void MatchesTransformers(string folder)
    {
        string dir = Path.Combine(s_home, "models/hf", folder);
        string referencePath = Path.Combine(s_home, "models/hf/tiny-random-mistral-large4-hf/reference.json");
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "config.json")) && File.Exists(referencePath), $"{dir} not present (tools/mk_tiny_mistral_large4_hf.py)");
        var provider = new CpuProvider();
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [new DeviceSlot { Device = device }], ContextLength = 64, MaxBatchTokens = 32 }, cancellationToken: TestContext.Current.CancellationToken));

        using var json = JsonDocument.Parse(File.ReadAllText(referencePath));
        int[] prompt = [.. json.RootElement.GetProperty("prompt").EnumerateArray().Select(e => e.GetInt32())];
        int[] ids = [.. json.RootElement.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32())];
        float[][] reference = [.. json.RootElement.GetProperty("logits").EnumerateArray().Select(r => r.EnumerateArray().Select(e => e.GetSingle()).ToArray())];

        using var session = model.CreateSession(WellKnown.DecodeGraph);
        Check(reference[0], session.Process(prompt), "prompt");
        for (int i = 0; i + 1 < ids.Length; i++)
        {
            Check(reference[i + 1], session.Process([ids[i]]), $"step {i + 1}");
        }
    }

    private static void Check(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = 0;
        double worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            scale = Math.Max(scale, Math.Abs(expected[i]));
            worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
        }

        Assert.True(worst <= 2e-3 * scale, $"{what}: logits differ from transformers by {worst:G4} (largest reference logit {scale:G4})");
    }
}
