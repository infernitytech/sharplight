using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.VideoGeneration;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// The tiny random CogVideoX pipelines (tools/make-tiny-cogvideox.py): the spiece.model-only T5 tokenizer, the unmasked T5 conditioning,
/// the transformer (variant "2b": sinusoidal 3-D positions; "5b": 3-D RoPE on the crop region of the base grid), the causal VAE decoder
/// streamed in batches of two latent frames (odd and even frame counts) and a whole text-to-video run (CogVideoX DDIM) against diffusers,
/// on the CPU and on Vulkan.
/// </summary>
public sealed class TinyCogVideoXTests
{
    private static string Root(string variant) => Path.Combine(Env.VideoRoot, "tiny-random-cogvideox", variant);

    private static float[] Tensor(string variant, string name) => Env.ReadFloats(Path.Combine(Root(variant), "reference", name + ".f32"));

    private static JsonElement Index(string variant)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Root(variant), "reference", "index.json")));
        return document.RootElement.Clone();
    }

    private static bool Present(string variant) => File.Exists(Path.Combine(Root(variant), "reference", "index.json"));

    public static TheoryData<string, string> Cases()
    {
        var data = new TheoryData<string, string>();
        foreach (string device in new[] { "cpu", "vulkan" })
        {
            data.Add(device, "2b");
            data.Add(device, "5b");
        }

        return data;
    }

    private static Dictionary<string, long> Dimensions(JsonElement index, int? latentFrames = null) => new()
    {
        [VideoDiffusionGraphs.FramesDimension] = latentFrames ?? (index.GetProperty("frames").GetInt32() - 1) / 4 + 1,
        [VideoDiffusionGraphs.Height] = index.GetProperty("height").GetInt32(),
        [VideoDiffusionGraphs.Width] = index.GetProperty("width").GetInt32(),
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void GraphsMatchDiffusers(string device, string variant)
    {
        Assert.SkipUnless(Present(variant), $"tiny-random-cogvideox {variant} missing");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = Env.Load(Path.Combine(Root(variant), "diffusers"), slot!);
        var index = Index(variant);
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
            var hidden = GraphRunner.Run(model, ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode, VideoDiffusionGraphs.Hidden, 0,
                (VideoDiffusionGraphs.Tokens, tokens));
            var (maxAbs, rms) = Env.Compare(hidden, Tensor(variant, $"text_hidden_{i}"));
            Assert.True(rms < 1e-4, $"T5 {i}: max {maxAbs}, relative RMS {rms}");
            i++;
        }

        var prediction = GraphRunner.Run(model, ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, VideoDiffusionGraphs.Prediction, 0, dims,
            (VideoDiffusionGraphs.Latent, Tensor(variant, "transformer_latent")),
            (VideoDiffusionGraphs.Timestep, Tensor(variant, "transformer_timestep")),
            (VideoDiffusionGraphs.Context, Tensor(variant, "transformer_context")));
        var (transformerMax, transformerRms) = Env.Compare(prediction, Tensor(variant, "transformer_out"));
        Assert.True(transformerRms < 1e-4, $"transformer: max {transformerMax}, relative RMS {transformerRms}");

        foreach (string name in (string[])["vae", "vae_even"])
        {
            var latent = Tensor(variant, name + "_latent");
            int latentFrames = (int)dims[VideoDiffusionGraphs.FramesDimension] - (name == "vae" ? 0 : 1);
            var decoded = DecodeVideo(model, Dimensions(index, latentFrames), latent, latentFrames);
            var (vaeMax, vaeRms) = Env.Compare(decoded, Tensor(variant, name + "_decoded"));
            Assert.True(vaeRms < 1e-4, $"{name} decode: max {vaeMax}, relative RMS {vaeRms}");
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task TextToVideoMatchesDiffusers(string device, string variant)
    {
        Assert.SkipUnless(Present(variant), $"tiny-random-cogvideox {variant} missing");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = Env.Load(Path.Combine(Root(variant), "diffusers"), slot!);
        using var generator = Env.Clients.Create<IVideoGenerator>(model);
        var index = Index(variant);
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
            InitialNoise = Tensor(variant, "noise"),
        };
        var result = await generator.GenerateAsync(request, options, TestContext.Current.CancellationToken);
        Assert.Equal(frames, result.Frames.Count);
        var expected = Tensor(variant, "video");
        int frameValues = 3 * width * height;
        for (int f = 0; f < frames; f++)
        {
            var reference = PlanarImage.FromPlanar(expected.AsSpan(f * frameValues, frameValues), width, height, 0f, 1f);
            double psnr = Env.Psnr(result.Frames[f].Rgb.AsArray(), reference.Rgb.AsArray());
            Assert.True(psnr > 40, $"CogVideoX {variant} on {device}: frame {f} PSNR {psnr:F1} dB");
        }
    }

    /// <summary>Decodes a latent video [C, T, h, w] in CogVideoX's frame batches (2 + T % 2 first, then 2); returns frames [F, 3, H, W].</summary>
    private static float[] DecodeVideo(TaskModel model, IReadOnlyDictionary<string, long> dims, float[] latents, int latentFrames)
    {
        using var first = model.CompileComponent(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeFirst, null, dims);
        using var next = latentFrames > CogVideoXVaeGraphBuilder.ChunkFrames
            ? model.CompileComponent(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeNext, null, dims)
            : null;
        int plane = (int)(dims[VideoDiffusionGraphs.Height] / 8 * (dims[VideoDiffusionGraphs.Width] / 8));
        var stream = new CausalDecoderStream();
        var all = new List<float>();
        int start = 0;
        int count = CogVideoXVaeGraphBuilder.FirstChunkFrames(latentFrames);
        while (start < latentFrames)
        {
            var chunk = LatentFrames(latents, latentFrames, plane, start, count);
            all.AddRange(stream.Decode(start == 0 ? first : next!, chunk).Pixels);
            start += count;
            count = CogVideoXVaeGraphBuilder.ChunkFrames;
        }

        return [.. all];
    }

    /// <summary>Frames [start, start + count) of a latent video [C, T, h, w].</summary>
    private static float[] LatentFrames(float[] latents, int latentFrames, int plane, int start, int count)
    {
        int channelValues = latents.Length / latentFrames / plane;
        var result = new float[channelValues * count * plane];
        for (int c = 0; c < channelValues; c++)
        {
            latents.AsSpan((c * latentFrames + start) * plane, count * plane).CopyTo(result.AsSpan(c * count * plane));
        }

        return result;
    }
}
