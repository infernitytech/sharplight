using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.VideoGeneration;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// The tiny random Mochi 1 pipeline (tools/make-tiny-mochi.py): the masked T5 conditioning, the asymmetric transformer (joint attention
/// with masked text keys, per-head RoPE, attention pooling; a prompt with 7 tokens and an empty one), the causal VAE decoder streamed
/// latent frame by latent frame against diffusers' one-shot decode, and a whole text-to-video run (Euler on the linear-quadratic levels
/// with inverted σ) against diffusers, on the CPU and on Vulkan.
/// </summary>
public sealed class TinyMochiTests
{
    private static string Root => Path.Combine(Env.VideoRoot, "tiny-random-mochi");

    private static float[] Tensor(string name) => Env.ReadFloats(Path.Combine(Root, "reference", name + ".f32"));

    private static JsonElement Index()
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Root, "reference", "index.json")));
        return document.RootElement.Clone();
    }

    private static bool Present => File.Exists(Path.Combine(Root, "reference", "index.json"));

    public static TheoryData<string> Devices() => ["cpu", "vulkan"];

    private static Dictionary<string, long> Dimensions(JsonElement index) => new()
    {
        [VideoDiffusionGraphs.FramesDimension] = (index.GetProperty("frames").GetInt32() - 1) / 6 + 1,
        [VideoDiffusionGraphs.Height] = index.GetProperty("height").GetInt32(),
        [VideoDiffusionGraphs.Width] = index.GetProperty("width").GetInt32(),
    };

    [Theory]
    [MemberData(nameof(Devices))]
    public void GraphsMatchDiffusers(string device)
    {
        Assert.SkipUnless(Present, "tiny-random-mochi missing");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = Env.Load(Path.Combine(Root, "diffusers"), slot!);
        var index = Index();
        var dims = Dimensions(index);
        var tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        int length = index.GetProperty("max_sequence_length").GetInt32();
        int i = 0;
        foreach (var prompt in index.GetProperty("tokens").EnumerateObject())
        {
            int[] expected = [.. prompt.Value.EnumerateArray().Select(t => t.GetInt32())];
            Assert.Equal(expected, tokenizer.Encode(prompt.Name, addSpecial: true, parseSpecial: false));
            var tokens = new int[length];
            expected.CopyTo(tokens, 0);
            var mask = Tensor($"text_mask_{i}");
            Assert.Equal(expected.Length, (int)mask.Sum());
            var hidden = GraphRunner.Run(model, ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode, VideoDiffusionGraphs.Hidden, 0,
                (VideoDiffusionGraphs.Tokens, tokens), (VideoDiffusionGraphs.TokenMask, mask));
            // The padding rows are zeroed by the pipeline (and masked by the transformer): compare the prompt's rows.
            int rowValues = hidden.Length / length;
            var (maxAbs, rms) = Env.Compare(hidden[..(expected.Length * rowValues)], Tensor($"text_hidden_{i}")[..(expected.Length * rowValues)]);
            Assert.True(rms < 1e-4, $"T5 {i}: max {maxAbs}, relative RMS {rms}");
            i++;
        }

        foreach (string name in (string[])["", "_empty"])
        {
            var prediction = GraphRunner.Run(model, ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, VideoDiffusionGraphs.Prediction, 0, dims,
                (VideoDiffusionGraphs.Latent, Tensor("transformer_latent")),
                (VideoDiffusionGraphs.Timestep, Tensor("transformer_timestep")),
                (VideoDiffusionGraphs.Context, Tensor("transformer_context")),
                (VideoDiffusionGraphs.ContextMask, Tensor("transformer_mask" + name)));
            var (transformerMax, transformerRms) = Env.Compare(prediction, Tensor("transformer_out" + name));
            Assert.True(transformerRms < 1e-4, $"transformer{name}: max {transformerMax}, relative RMS {transformerRms}");
        }

        var decoded = DecodeVideo(model, dims, Tensor("vae_latent"), (int)dims[VideoDiffusionGraphs.FramesDimension]);
        var (vaeMax, vaeRms) = Env.Compare(decoded, Tensor("vae_decoded"));
        Assert.True(vaeRms < 1e-4, $"VAE decode: max {vaeMax}, relative RMS {vaeRms}");
    }

    [Theory]
    [MemberData(nameof(Devices))]
    public async Task TextToVideoMatchesDiffusers(string device)
    {
        Assert.SkipUnless(Present, "tiny-random-mochi missing");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = Env.Load(Path.Combine(Root, "diffusers"), slot!);
        using var generator = Env.Clients.Create<IVideoGenerator>(model);
        var index = Index();
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        int frames = index.GetProperty("frames").GetInt32();
        var request = new VideoGenerationRequest { Prompt = index.GetProperty("prompt").GetString()!, NegativePrompt = index.GetProperty("negative_prompt").GetString() };
        var options = new VideoGenerationOptions
        {
            Width = width,
            Height = height,
            Frames = frames,
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance_scale").GetSingle(),
            InitialNoise = Tensor("noise"),
        };
        var result = await generator.GenerateAsync(request, options, TestContext.Current.CancellationToken);
        Assert.Equal(frames, result.Video.Frames.Count);
        var expected = Tensor("video");
        int frameValues = 3 * width * height;
        for (int f = 0; f < frames; f++)
        {
            var reference = PlanarImage.FromPlanar(expected.AsSpan(f * frameValues, frameValues), width, height, 0f, 1f);
            double psnr = Env.Psnr(result.Video.Frames[f].Rgb.AsArray(), reference.Rgb.AsArray());
            Assert.True(psnr > 40, $"Mochi on {device}: frame {f} PSNR {psnr:F1} dB");
        }
    }

    /// <summary>Decodes a latent video [C, T, h, w] one latent frame per chunk; returns frames [F, 3, H, W].</summary>
    private static float[] DecodeVideo(TaskModel model, IReadOnlyDictionary<string, long> dims, float[] latents, int latentFrames)
    {
        using var first = model.CompileComponent(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeFirst, null, dims);
        using var next = latentFrames > 1 ? model.CompileComponent(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeNext, null, dims) : null;
        int plane = (int)(dims[VideoDiffusionGraphs.Height] / 8 * (dims[VideoDiffusionGraphs.Width] / 8));
        int channels = latents.Length / latentFrames / plane;
        var stream = new CausalDecoderStream();
        var all = new List<float>();
        for (int t = 0; t < latentFrames; t++)
        {
            var chunk = new float[channels * plane];
            for (int c = 0; c < channels; c++)
            {
                latents.AsSpan((c * latentFrames + t) * plane, plane).CopyTo(chunk.AsSpan(c * plane));
            }

            all.AddRange(stream.Decode(t == 0 ? first : next!, chunk).Pixels);
        }

        return [.. all];
    }
}
