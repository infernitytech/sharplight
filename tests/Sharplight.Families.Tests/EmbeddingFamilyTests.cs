using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cpu;
using Sharplight.Llm.Embeddings;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Bidirectional (embedding) families against reference embeddings stored next to the model as <c>reference_embeddings.json</c>
/// (<c>inputs</c>: token-id sequences, <c>embeddings</c>: the expected pooled vectors before normalization, <c>pooling</c>). Tiny Hugging Face
/// checkpoints get theirs from transformers (<c>tools/mk_tiny_encoders.py</c>); tiny GGUF files (<c>tools/mk_tiny_gguf.py</c>, references named
/// <c>&lt;file&gt;.reference_embeddings.json</c>) from llama.cpp b11177's llama-server (<c>tools/llamacpp_embeddings.py</c>). Every case runs on the
/// CPU provider and on the first Vulkan device, without a CPU fallback, and skips when its files are missing.
/// </summary>
public class EmbeddingFamilyTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    /// <summary>Model path under ~/models and a description.</summary>
    public static TheoryData<string, string, bool> Cases()
    {
        var data = new TheoryData<string, string, bool>();
        string[] models =
        [
            // transformers references.
            "hf/tiny-random-eurobert",
            "hf/tiny-random-embeddinggemma",
            "hf/tiny-random-modernbert",
            // jina-embeddings-v3 in transformers' native form (XLM-RoBERTa post-norm layers with rope).
            "hf/tiny-random-jina-embeddings-v3",
            // EmbeddingGemma 2 (embedding_gemma2_text): per-layer head sizes, projection-only per-layer embeddings, the embedding projection.
            "hf/tiny-random-embeddinggemma2",
            // T5 encoders (mk_tiny_t5.py): relative position bias, the 150-token input beyond the bias range.
            "hf/tiny-random-t5",
            "hf/tiny-random-t5-v1_1",
            // BART-family encoders (mk_tiny_bart.py): learned positions, post-norm (BART) and pre-norm with scaled embeddings (mBART).
            "hf/tiny-random-bart",
            "hf/tiny-random-mbart",
            // llama.cpp references.
            "gguf/tiny-random-eurobert-f32.gguf",
            "gguf/tiny-random-neo-bert-f32.gguf",
            "gguf/tiny-random-llama-embed-f32.gguf",
            "gguf/tiny-random-gemma-embedding-f32.gguf",
            "gguf/tiny-random-modern-bert-f32.gguf",
            "gguf/tiny-random-jina-bert-v2-f32.gguf",
            "gguf/tiny-random-jina-bert-v3-f32.gguf",
            "gguf/tiny-random-nomic-bert-moe-f32.gguf",
            // EmbeddingGemma 2: tiny-random-embeddinggemma2 converted with llama.cpp 8ca5a80's convert_hf_to_gguf.py (gpt2 vocabulary for its byte-level
            // test tokenizer, mean pooling), against transformers on the same weights: llama.cpp's llama-embedding is 7e-4 from transformers on a
            // 6-token input and 0.29 on a 55-token one (beyond the 4-key windows), so transformers is the reference (b11177 lacks the architecture).
            "gguf/tiny-random-gemma-embedding2-f32.gguf",
            // t5encoder: tiny-random-t5's encoder alone (architectures T5EncoderModel, decoder tensors dropped) converted with convert_hf_to_gguf.py;
            // the reference is transformers' T5EncoderModel (tools/hf_t5encoder_reference.py: llama-server's t5encoder embeddings disagree with it).
            "gguf/tiny-random-t5encoder-f32.gguf",
            // Real checkpoints: ModernBERT-base and EuroBERT-210m (transformers, mk_tiny_encoders.py --reference), jina-embeddings-v2-small-en
            // converted with convert_hf_to_gguf.py (llama.cpp).
            "hf/ModernBERT-base",
            "hf/EuroBERT-210m",
            "gguf/real-embed/jina-embeddings-v2-small-en-f32.gguf",
        ];
        foreach (string model in models)
        {
            data.Add(model, model, false);
            data.Add(model, model, true);
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task MatchesReference(string model, string name, bool vulkan)
    {
        _ = name;
        string path = Path.Combine(Home, "models", model);
        string referencePath = Directory.Exists(path) ? Path.Combine(path, "reference_embeddings.json") : path + ".reference_embeddings.json";
        if (!File.Exists(referencePath))
        {
            Assert.Skip($"{model} or its reference embeddings are missing");
        }

        using var json = JsonDocument.Parse(File.ReadAllText(referencePath));
        var root = json.RootElement;
        var inputs = root.GetProperty("inputs").EnumerateArray().Select(a => (IReadOnlyList<int>)[.. a.EnumerateArray().Select(e => e.GetInt32())]).ToList();
        var expected = root.GetProperty("embeddings").EnumerateArray().Select(a => a.EnumerateArray().Select(e => (float)e.GetDouble()).ToArray()).ToList();
        string pooling = root.GetProperty("pooling").GetString()!;

        // The test owns the device (models do not): disposed after the embedder, so no device outlives the test.
        var slot = Device(vulkan);
        using var device = slot.Device;
        using var taskModel = TaskModel.Load(TestHost.Loader, new TaskLoadOptions
        {
            ModelPath = path, Devices = [slot], MaxBatchTokens = 256, WeightStorage = WeightStorage.HalfOnGpu,
            Adapter = new AdapterOptions { EmbeddingPooling = pooling, EmbeddingNormalize = false },
        }, TestContext.Current.CancellationToken);
        using var embedder = TestHost.Services.GetRequiredService<TaskClientProvider>().Create<ITextEmbedder>(taskModel);
        var result = await embedder.EmbedTokensAsync(inputs, cancellationToken: TestContext.Current.CancellationToken);
        for (int i = 0; i < inputs.Count; i++)
        {
            var got = result.Vectors[i];
            Assert.Equal(expected[i].Length, got.Length);
            double scale = expected[i].Max(MathF.Abs);
            double maxDiff = expected[i].Zip(got.ToArray(), (a, b) => (double)MathF.Abs(a - b)).Max();
            // fp32 CPU; the Vulkan flash-attention kernel runs Q, K and P in f16.
            double tolerance = (vulkan ? 2e-2 : 2e-3) * scale;
            Assert.True(maxDiff <= tolerance, $"{model} input {i}: max |diff| {maxDiff:G4} (largest |value| {scale:G4})");
        }
    }

    private static DeviceSlot Device(bool vulkan)
    {
        if (!vulkan)
        {
            var cpu = new CpuProvider();
            return new DeviceSlot { Device = cpu.OpenDevice(cpu.GetDevices()[0]) };
        }

        var provider = new VulkanProvider();
        if (!provider.CheckAvailability().IsAvailable)
        {
            Assert.Skip("Vulkan is not available");
        }

        var devices = provider.GetDevices();
        var device = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_VK_DEVICE") is { } e && int.TryParse(e, out int index) && index < devices.Count ? devices[index]
            : devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices.FirstOrDefault();
        if (device is null)
        {
            Assert.Skip("no Vulkan device");
        }

        return new DeviceSlot { Device = provider.OpenDevice(device!) };
    }
}
