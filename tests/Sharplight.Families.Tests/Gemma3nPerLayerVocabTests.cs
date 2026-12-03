using System.Text.Json;
using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Gemma 3n Hugging Face checkpoints whose per-layer embedding table has fewer rows than the vocabulary (<c>vocab_size_per_layer_input</c>;
/// the published models: 262144 of 262400): ids past the table read its row 0, as in transformers (#614). The fixture
/// (tools/mk_tiny_gemma3n_per_layer_vocab.py: 48 of 64 rows) carries transformers' logits of every prompt position.
/// </summary>
public class Gemma3nPerLayerVocabTests
{
    private static readonly string s_path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "gemma3n-per-layer-vocab");

    public static TheoryData<string> Providers => ["cpu", "vulkan", "cuda"];

    [Theory]
    [MemberData(nameof(Providers))]
    public void MatchesTransformers(string providerName)
    {
        IExecutionProvider provider = providerName == "cuda" ? new CudaProvider()
            : providerName == "vulkan" ? new VulkanProvider() : new CpuProvider();
        var availability = provider.CheckAvailability();
        Assert.SkipUnless(availability.IsAvailable, $"{providerName}: {availability.Reason}");
        var devices = provider.GetDevices();
        Assert.SkipUnless(devices.Count > 0, $"no {providerName} device");
        using var device = provider.OpenDevice(devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices[0]);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = s_path, Devices = [new DeviceSlot { Device = device }], ContextLength = 64, MaxBatchTokens = 32 }, cancellationToken: TestContext.Current.CancellationToken));

        using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(s_path, "reference.json")));
        int[] prompt = [.. json.RootElement.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32())];
        float[][] reference = [.. json.RootElement.GetProperty("logits").EnumerateArray().Select(r => r.EnumerateArray().Select(e => e.GetSingle()).ToArray())];
        Assert.Contains(prompt, id => id >= 48);
        double tolerance = providerName == "cpu" ? 2e-3 : 2e-2;

        using (var session = model.CreateSession(WellKnown.DecodeGraph))
        {
            Assert.Equal(64, session.EmbeddingRows);   // the per-layer table does not lower the bound on token ids
            Check(reference[^1], session.Process(prompt), tolerance, "prompt");
            session.Reset();
            for (int i = 0; i < prompt.Length; i++)
            {
                Check(reference[i], session.Process([prompt[i]]), tolerance, $"position {i}");
            }
        }

        // The multi-sequence graph builds its own per-layer inputs.
        using var decoder = model.CreateBatchDecoder(2, 64);
        Assert.Equal(64, decoder.EmbeddingRows);
        Check(reference[^1], decoder.Step([new SequenceInput(0, prompt)])[0].Span, tolerance, "decoder");
    }

    private static void Check(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = 0;
        double worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            scale = Math.Max(scale, Math.Abs(expected[i]));
            worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
        }

        Assert.True(worst <= tolerance * scale, $"{what}: logits differ from transformers by {worst:G4} (largest reference logit {scale:G4})");
    }
}
