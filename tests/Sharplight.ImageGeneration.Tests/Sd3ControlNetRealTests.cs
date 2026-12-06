using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// Real SD3 ControlNets (#840) against diffusers' StableDiffusion3ControlNetPipeline on the very same weights
/// (tools/make-sd3-controlnet-real-references.py: f32 without TF32 on CUDA, the control latents the VAE encoder's mean, the control image as
/// given): InstantX/SD3-Controlnet-Canny and
/// alimama-creative/SD3-Controlnet-Inpainting (the model card's image and mask as the request's Image + Mask, against
/// StableDiffusion3ControlNetInpaintingPipeline) on SD3 Medium (an ungated mirror of the diffusers folder, fp16 files) and
/// stabilityai/stable-diffusion-3.5-large-controlnet-canny / -depth on SD3.5 Large (city96's transformer-only Q8_0 GGUF with the component
/// files of an ungated SD3.5 Large diffusers folder as companions, the model cards' sample control images; <c>large-canny-card</c>: the Canny
/// ControlNet with its model card's control image processor, x · 255 · 0.5 + 0.5 into the VAE encoder, #1744, as
/// <see cref="ControlImageEncoding.HalfByteRange"/>), all under <c>~/models/sd3</c>
/// (<c>controlnet/</c>: the ControlNet folders and <c>&lt;kind&gt;-reference</c>): one ControlNet + transformer evaluation at 512×512 and a
/// whole controlled image (1024×1024, 28 steps) from the same noise, on Vulkan and on CUDA (with <c>SHARPLIGHT_TEST_CUDA=1</c>). Skips when the
/// files, the references or the device are missing.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class Sd3ControlNetRealTests
{
    private static readonly string ControlNets = Path.Combine(Env.Sd3Root, "controlnet");

    /// <summary>Stable Diffusion 3 Medium as a diffusers folder (fp16 files; an ungated mirror of the official repository).</summary>
    private static readonly string Sd3Medium = Path.Combine(Env.Sd3Root, "stable-diffusion-3-medium-diffusers");

    /// <summary>SD3.5 Large without its transformer weights (configs, tokenizers, text encoders, VAE; an ungated mirror).</summary>
    private static readonly string Sd35LargeCompanions = Path.Combine(Env.Sd3Root, "stable-diffusion-3.5-large-companions");

    /// <summary>city96's transformer-only SD3.5 Large Q8_0 GGUF.</summary>
    private static readonly string Sd35LargeGguf = Path.Combine(Env.Sd3Root, "stable-diffusion-3.5-large-gguf", "sd3.5_large-Q8_0.gguf");

    public static TheoryData<string, string> Cases()
    {
        var data = new TheoryData<string, string>();
        foreach (string device in new[] { "vulkan", "cuda" })
        {
            foreach (string kind in new[] { "instantx-canny", "inpainting", "large-canny", "large-canny-card", "large-depth" })
            {
                data.Add(device, kind);
            }
        }

        return data;
    }

    private static string ControlNet(string kind) => Path.Combine(ControlNets, kind switch
    {
        "instantx-canny" => "SD3-Controlnet-Canny",
        "inpainting" => "SD3-Controlnet-Inpainting",
        "large-canny" or "large-canny-card" => "sd3.5-large-controlnet-canny",
        _ => "sd3.5-large-controlnet-depth",
    });

    private static string Reference(string kind) => Path.Combine(ControlNets, kind switch
    {
        "instantx-canny" => "sd3-medium-instantx-canny-reference",
        "inpainting" => "sd3-medium-inpainting-reference",
        "large-canny" => "sd35-large-canny-reference",
        "large-canny-card" => "sd35-large-canny-card-reference",
        _ => "sd35-large-depth-reference",
    });

    private static float[] Tensor(string kind, string name) => Env.ReadFloats(Path.Combine(Reference(kind), name + ".f32"));

    private static JsonElement Index(string kind)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Reference(kind), "index.json")));
        return document.RootElement.Clone();
    }

    /// <summary>The reference's control image encoding (the tool's --control-encoding; references before #1744 have none: signed).</summary>
    private static ControlImageEncoding? Encoding(JsonElement index)
        => index.TryGetProperty("control_encoding", out var value) && value.GetString() == "half-byte-range" ? ControlImageEncoding.HalfByteRange : null;

    private static bool OnSd3Medium(string kind) => kind is "instantx-canny" or "inpainting";

    private static Runtime.DeviceSlot? Device(string device, string kind)
    {
        bool baseModel = OnSd3Medium(kind)
            ? File.Exists(Path.Combine(Sd3Medium, "transformer", "diffusion_pytorch_model.safetensors"))
            : File.Exists(Sd35LargeGguf) && File.Exists(Path.Combine(Sd35LargeCompanions, "vae", "diffusion_pytorch_model.safetensors"));
        return baseModel && File.Exists(Path.Combine(ControlNet(kind), "diffusion_pytorch_model.safetensors")) && File.Exists(Path.Combine(Reference(kind), "index.json"))
            ? Env.Device(device)
            : null;
    }

    private static Tasks.TaskModel Load(string kind, Runtime.DeviceSlot slot)
    {
        if (OnSd3Medium(kind))
        {
            return Env.Load(Sd3Medium, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = ControlNet(kind) });
        }

        return Env.Load(Sd35LargeGguf, slot, new Dictionary<string, string>
        {
            [AuxiliaryRoles.TextEncoder] = Path.Combine(Sd35LargeCompanions, "text_encoder", "model.safetensors"),
            [AuxiliaryRoles.SecondTextEncoder] = Path.Combine(Sd35LargeCompanions, "text_encoder_2", "model.safetensors"),
            [AuxiliaryRoles.ThirdTextEncoder] = Path.Combine(Sd35LargeCompanions, "text_encoder_3", "model-00001-of-00002.safetensors"),
            [AuxiliaryRoles.Vae] = Path.Combine(Sd35LargeCompanions, "vae", "diffusion_pytorch_model.safetensors"),
            [AuxiliaryRoles.ControlNet] = ControlNet(kind),
        });
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void TransformerWithControlNetMatchesDiffusers(string device, string kind)
    {
        var slot = Device(device, kind);
        Assert.SkipWhen(slot is null, $"the {kind} ControlNet, its base model, its references or the {device} device missing (CUDA runs with SHARPLIGHT_TEST_CUDA=1)");
        using var model = Load(kind, slot!);
        Assert.True(model.Description.Component(DiffusionGraphs.ControlNetRole).ConfigValue(DiffusionGraphs.ControlLatentConfigKey, false));
        int size = Index(kind).GetProperty("graph_size").GetInt32();
        var dims = new Dictionary<string, long> { [DiffusionGraphs.Height] = size, [DiffusionGraphs.Width] = size };
        var prediction = GraphRunner.Run(model, DiffusionGraphs.ControlNetRole, DiffusionGraphs.DenoiseControl, DiffusionGraphs.Prediction, 1, dims,
            (DiffusionGraphs.Latent, Tensor(kind, "graph_latent")), (DiffusionGraphs.Timestep, Tensor(kind, "graph_timestep")),
            (DiffusionGraphs.Context, Tensor(kind, "graph_context")), (DiffusionGraphs.Pooled, Tensor(kind, "graph_pooled")),
            (DiffusionGraphs.ControlLatent, Tensor(kind, "graph_control_latent")), (DiffusionGraphs.ControlScale, Tensor(kind, "graph_scale")));
        var expected = Tensor(kind, "graph_out");
        var (max, rms) = Env.Compare(prediction, expected);
        var (_, fromPlain) = Env.Compare(Tensor(kind, "graph_plain_out"), expected);
        TestContext.Current.SendDiagnosticMessage($"SD3 ControlNet {kind} on {device}: max {max:E2}, relative RMS {rms:E2} (the transformer alone is {fromPlain:E2} away)");
        Assert.True(rms < 1e-2, $"{kind} on {device}: max {max}, relative RMS {rms}");
        Assert.True(fromPlain > 5 * rms, $"{kind}: the ControlNet barely changes the prediction ({fromPlain:E2})");
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task ImageMatchesDiffusers(string device, string kind)
    {
        var slot = Device(device, kind);
        Assert.SkipWhen(slot is null, $"the {kind} ControlNet, its base model, its references or the {device} device missing (CUDA runs with SHARPLIGHT_TEST_CUDA=1)");
        var index = Index(kind);
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        using var model = Load(kind, slot!);
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        Assert.True(generator.Capabilities.SupportsControl);
        Assert.Equal(kind == "inpainting", generator.Capabilities.SupportsInpaintingControl);
        var control = PngCodec.Read(Path.Combine(Reference(kind), "control.png"));
        // The inpainting ControlNet takes the request's image and mask; its condition repeats the image to set the scale.
        var request = new ImageGenerationRequest
        {
            Prompt = index.GetProperty("prompt").GetString()!,
            Controls = [new ControlCondition(control) { Scale = index.GetProperty("scale").GetSingle(), Encoding = Encoding(index) }],
        };
        if (kind == "inpainting")
        {
            request = request with { Image = control, Mask = PngCodec.Read(Path.Combine(Reference(kind), "mask.png")) };
        }

        var result = await generator.GenerateAsync(request, new ImageGenerationOptions
        {
            Width = width,
            Height = height,
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance").GetSingle(),
            InitialNoise = Tensor(kind, "noise"),
        }, TestContext.Current.CancellationToken);
        Assert.Equal(width, result.Images[0].Width);
        Assert.Equal(height, result.Images[0].Height);
        var expected = RgbImage.FromPlanar(Tensor(kind, "image"), width, height, 0f, 1f);
        var uncontrolled = RgbImage.FromPlanar(Tensor(kind, "image_base"), width, height, 0f, 1f);
        string output = Environment.GetEnvironmentVariable("SHARPLIGHT_SD_TEST_OUTPUT") ?? "";
        if (output.Length > 0)
        {
            Directory.CreateDirectory(output);
            File.WriteAllBytes(Path.Combine(output, $"sd3-controlnet-{kind}-{device}-sharplight.png"), PngCodec.Encode(result.Images[0]).ToArray());
            File.WriteAllBytes(Path.Combine(output, $"sd3-controlnet-{kind}-diffusers.png"), PngCodec.Encode(expected).ToArray());
            File.WriteAllBytes(Path.Combine(output, $"sd3-controlnet-{kind}-uncontrolled.png"), PngCodec.Encode(uncontrolled).ToArray());
        }

        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), expected.Rgb.AsArray());
        double fromBase = Env.Psnr(result.Images[0].Rgb.AsArray(), uncontrolled.Rgb.AsArray());
        TestContext.Current.SendDiagnosticMessage($"SD3 ControlNet {kind} on {device}: {psnr:F1} dB from diffusers, {fromBase:F1} dB from the image without control");
        Assert.True(psnr > 30, $"{kind} on {device}: PSNR {psnr:F1} dB");
        Assert.True(fromBase < psnr - 10, $"{kind}: the control barely changes the image ({fromBase:F1} dB from the uncontrolled one)");
    }
}
