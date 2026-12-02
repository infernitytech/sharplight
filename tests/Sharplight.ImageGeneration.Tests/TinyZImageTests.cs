using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// The tiny random Z-Image pipeline (tools/make-tiny-zimage.py): the chat-templated Qwen3 prompt tokens, the text encoder's
/// second-to-last hidden states, the transformer (image and caption padding, caption length from the mask), the VAE and a whole
/// text-to-image run against diffusers, on the CPU and on Vulkan, from the diffusers folder and from the transformer-only files (original
/// names, Q8_0 GGUF) with the folder's text encoder and VAE as companions.
/// </summary>
public sealed class TinyZImageTests
{
    private static string Root => Env.TinyZImage;

    private static float[] Tensor(string name) => Env.ReadFloats(Path.Combine(Root, "reference", name + ".f32"));

    private static JsonElement Index()
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Root, "reference", "index.json")));
        return document.RootElement.Clone();
    }

    private static bool Present => File.Exists(Path.Combine(Root, "reference", "index.json"));

    private static TaskModel Load(string source, DeviceSlot slot, bool? exactSingleRows = null)
    {
        string diffusers = Path.Combine(Root, "diffusers");
        if (source == "diffusers")
        {
            return Env.Load(diffusers, slot);
        }

        return Env.Load(Path.Combine(Root, "single", source == "gguf" ? "zimage-Q8_0.gguf" : "zimage.safetensors"), slot, new Dictionary<string, string>
        {
            [AuxiliaryRoles.TextEncoder] = Path.Combine(diffusers, "text_encoder"),
            [AuxiliaryRoles.Vae] = Path.Combine(diffusers, "vae", "diffusion_pytorch_model.safetensors"),
        }, exactSingleRows);
    }

    public static TheoryData<string, string> Cases()
    {
        var data = new TheoryData<string, string>();
        foreach (string device in new[] { "cpu", "vulkan" })
        {
            foreach (string source in new[] { "diffusers", "single", "gguf" })
            {
                data.Add(device, source);
            }
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void GraphsMatchDiffusers(string device, string source)
    {
        Assert.SkipUnless(Present, "tiny-random-zimage missing");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = Load(source, slot!);
        var index = Index();
        int height = index.GetProperty("height").GetInt32();
        int width = index.GetProperty("width").GetInt32();
        var dims = new Dictionary<string, long> { [DiffusionGraphs.Height] = height, [DiffusionGraphs.Width] = width };
        int i = 0;
        foreach (var prompt in index.GetProperty("tokens").EnumerateObject())
        {
            int[] tokens = [.. prompt.Value.EnumerateArray().Select(t => t.GetInt32())];
            int length = index.GetProperty("lengths").GetProperty(prompt.Name).GetInt32();
            var hidden = GraphRunner.Run(model, ModelComponentRoles.TextEncoder, DiffusionGraphs.TextEncode, DiffusionGraphs.Hidden, 0, (DiffusionGraphs.Tokens, tokens));
            int d = hidden.Length / tokens.Length;
            var (maxAbs, rms) = Env.Compare(hidden.AsSpan(0, length * d), Tensor($"text_hidden_{i}").AsSpan(0, length * d));
            Assert.True(rms < 1e-4, $"text encoder {i}: max {maxAbs}, relative RMS {rms}");
            i++;
        }

        var (transformerMax, transformerRms) = Env.Compare(Denoise(model, dims), Tensor(source == "gguf" ? "transformer_q8_out" : "transformer_out"));
        // Q8_0 matrices: the integer dot products quantize the activations to per-32 q8_1 blocks. On these random caption features
        // that costs ~2 % on the CPU; on Vulkan ~1.4 %, all of it from the single rows (timestep embedding, adaLN modulation), which take
        // the int-dot matvec by default since #157 (ExactSingleRowActivations null) — the text-to-image runs stay above 40 dB.
        // Vulkan's f16 attention products: 2.5e-4.
        double tolerance = source == "gguf" ? (device == "cpu" ? 3e-2 : 2e-2) : (device == "cpu" ? 1e-4 : 1e-3);
        Assert.True(transformerRms < tolerance, $"transformer: max {transformerMax}, relative RMS {transformerRms}");
        if (source == "gguf" && device != "cpu")
        {
            // With the single rows on the f32 matvec the Q8_0 transformer matches the dequantized reference like the f32 files (3.7e-6).
            using var exact = Load(source, slot!, exactSingleRows: true);
            var (exactMax, exactRms) = Env.Compare(Denoise(exact, dims), Tensor("transformer_q8_out"));
            Assert.True(exactRms < 1e-3, $"transformer, exact single rows: max {exactMax}, relative RMS {exactRms}");
        }

        const float scaling = 0.3611f;
        const float shift = 0.1159f;
        var decoded = GraphRunner.Run(model, ModelComponentRoles.Vae, DiffusionGraphs.VaeDecode, DiffusionGraphs.Image, 1, dims,
            (DiffusionGraphs.Latent, Tensor("vae_latent").Select(v => (v - shift) * scaling).ToArray()));
        var (vaeMax, vaeRms) = Env.Compare(decoded, Tensor("vae_decoded").Select(v => Math.Clamp(v / 2 + 0.5f, 0f, 1f)).ToArray());
        Assert.True(vaeRms < 1e-4, $"vae decode: max {vaeMax}, relative RMS {vaeRms}");
    }

    private static float[] Denoise(TaskModel model, Dictionary<string, long> dims)
        => GraphRunner.Run(model, ModelComponentRoles.Denoiser, DiffusionGraphs.Denoise, DiffusionGraphs.Prediction, 1, dims,
            (DiffusionGraphs.Latent, Tensor("transformer_latent")),
            (DiffusionGraphs.Timestep, Tensor("transformer_timestep")),
            (DiffusionGraphs.Context, Tensor("transformer_context")),
            (DiffusionGraphs.ContextMask, Tensor("transformer_context_mask")));

    [Fact]
    public void PromptTokensFollowTheChatTemplate()
    {
        Assert.SkipUnless(Present, "tiny-random-zimage missing");
        using var model = Load("diffusers", Env.Cpu());
        var index = Index();
        Assert.Equal(index.GetProperty("template").GetString(), model.Description.Component(ModelComponentRoles.Tokenizer).ConfigValue<string?>(DiffusionConfigKeys.PromptTemplate, null));
        var tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        string template = index.GetProperty("template").GetString()!;
        int at = template.IndexOf("{prompt}", StringComparison.Ordinal);
        foreach (var prompt in index.GetProperty("tokens").EnumerateObject())
        {
            int length = index.GetProperty("lengths").GetProperty(prompt.Name).GetInt32();
            int[] expected = [.. prompt.Value.EnumerateArray().Select(t => t.GetInt32()).Take(length)];
            int[] actual = [.. tokenizer.Encode(template[..at], addSpecial: false, parseSpecial: true),
                .. tokenizer.Encode(prompt.Name, addSpecial: false, parseSpecial: false),
                .. tokenizer.Encode(template[(at + "{prompt}".Length)..], addSpecial: false, parseSpecial: true)];
            Assert.Equal(expected, actual);
            Assert.Equal(prompt.Value[length].GetInt32(), tokenizer.PadId);
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task TextToImageMatchesDiffusers(string device, string source)
    {
        Assert.SkipUnless(Present, "tiny-random-zimage missing");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = Load(source, slot!);
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        var index = Index();
        int height = index.GetProperty("height").GetInt32();
        int width = index.GetProperty("width").GetInt32();
        var options = new ImageGenerationOptions
        {
            Width = width,
            Height = height,
            Steps = index.GetProperty("steps").GetInt32(),
            InitialNoise = Tensor("noise"),
        };
        var result = await generator.GenerateAsync(new ImageGenerationRequest { Prompt = index.GetProperty("prompt").GetString()! }, options,
            TestContext.Current.CancellationToken);
        var expected = PlanarImage.FromPlanar(Tensor(source == "gguf" ? "q8_image" : "image"), width, height, 0f, 1f);
        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), expected.Rgb.AsArray());
        Assert.True(psnr > 40, $"Z-Image from {source} on {device}: PSNR {psnr:F1} dB");
    }
}
