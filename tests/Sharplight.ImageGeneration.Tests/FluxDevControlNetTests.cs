using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// Real FLUX.1-dev ControlNets as the <c>controlnet</c> auxiliary source of FLUX.1-dev (city96's Q8_0 GGUF with the T5 GGUF,
/// clip_l.safetensors and ae.safetensors as companions, as in <see cref="FluxDevTests"/>) against diffusers' FluxControlNetPipeline on the very
/// same weights (tools/make-flux-controlnet-real-references.py: the GGUF transformer and T5 dequantized by diffusers, f32 (no TF32), the control
/// latents the VAE encoder's mean), each with a Canny map of the same picture: <c>canny</c> InstantX/FLUX.1-dev-Controlnet-Canny (diffusers
/// folder <c>~/models/flux/FLUX.1-dev-Controlnet-Canny</c>, references <c>controlnet-canny-reference</c>; #719), <c>union</c>
/// InstantX/FLUX.1-dev-Controlnet-Union in its canny mode 0 (<c>FLUX.1-dev-Controlnet-Union</c>, <c>controlnet-union-reference</c>; #785) and
/// <c>xlabs</c> XLabs-AI/flux-controlnet-canny-v3 from XLabs' original single file (<c>flux-controlnet-canny-v3/flux-canny-controlnet-v3.safetensors</c>;
/// the reference ran XLabs-AI/flux-controlnet-canny-diffusers, the same weights in diffusers' names; <c>controlnet-xlabs-reference</c>; #785):
/// one ControlNet + transformer evaluation at 512×512 and a whole controlled image (768×768, 20 steps, guidance 3.5) from the same noise, on
/// Vulkan and on CUDA (with <c>SHARPLIGHT_TEST_CUDA=1</c>). Skips when the files, the references or the device are missing.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class FluxDevControlNetTests
{
    private static string Reference(string kind) => Path.Combine(Env.FluxRoot, $"controlnet-{kind}-reference");

    private static string ControlNet(string kind) => kind switch
    {
        "canny" => Path.Combine(Env.FluxRoot, "FLUX.1-dev-Controlnet-Canny"),
        "union" => Path.Combine(Env.FluxRoot, "FLUX.1-dev-Controlnet-Union"),
        "xlabs" => Path.Combine(Env.FluxRoot, "flux-controlnet-canny-v3", "flux-canny-controlnet-v3.safetensors"),
        _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, null),
    };

    public static TheoryData<string, string> Cases()
    {
        var data = new TheoryData<string, string>();
        foreach (string kind in new[] { "canny", "union", "xlabs" })
        {
            foreach (string device in new[] { "vulkan", "cuda" })
            {
                data.Add(kind, device);
            }
        }

        return data;
    }

    private static float[] Tensor(string kind, string name) => Env.ReadFloats(Path.Combine(Reference(kind), name + ".f32"));

    private static JsonElement Index(string kind)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Reference(kind), "index.json")));
        return document.RootElement.Clone();
    }

    private static int? Mode(JsonElement index) => index.TryGetProperty("mode", out var mode) ? mode.GetInt32() : null;

    private static Runtime.DeviceSlot? Device(string kind, string device)
        => File.Exists(Env.FluxDevGguf) && File.Exists(Env.T5XxlGguf) && Path.Exists(ControlNet(kind)) && File.Exists(Path.Combine(Reference(kind), "index.json"))
            ? Env.Device(device)
            : null;

    private static string Missing(string kind, string device)
        => $"FLUX.1-dev GGUF, the {kind} ControlNet, its references or the {device} device missing (CUDA runs with SHARPLIGHT_TEST_CUDA=1)";

    private static Tasks.TaskModel Load(string kind, Runtime.DeviceSlot slot)
    {
        string companions = Path.GetDirectoryName(Env.T5XxlGguf)!;
        return Env.Load(Env.FluxDevGguf, slot, new Dictionary<string, string>
        {
            [AuxiliaryRoles.TextEncoder] = Path.Combine(companions, "clip_l.safetensors"),
            [AuxiliaryRoles.SecondTextEncoder] = Env.T5XxlGguf,
            [AuxiliaryRoles.Vae] = Path.Combine(companions, "ae.safetensors"),
            [AuxiliaryRoles.ControlNet] = ControlNet(kind),
        });
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void TransformerWithControlNetMatchesDiffusers(string kind, string device)
    {
        var slot = Device(kind, device);
        Assert.SkipWhen(slot is null, Missing(kind, device));
        using var model = Load(kind, slot!);
        bool xlabs = kind == "xlabs";
        Assert.Equal(!xlabs, model.Description.Component(DiffusionGraphs.ControlNetRole).ConfigValue(DiffusionGraphs.ControlLatentConfigKey, false));
        var index = Index(kind);
        int size = index.GetProperty("graph_size").GetInt32();
        var dims = new Dictionary<string, long> { [DiffusionGraphs.Height] = size, [DiffusionGraphs.Width] = size };
        var inputs = new List<(string, Array)>
        {
            (DiffusionGraphs.Latent, Tensor(kind, "graph_latent")), (DiffusionGraphs.Timestep, Tensor(kind, "graph_timestep")),
            (DiffusionGraphs.Context, Tensor(kind, "graph_context")), (DiffusionGraphs.Pooled, Tensor(kind, "graph_pooled")),
            (DiffusionGraphs.Guidance, Tensor(kind, "graph_guidance")), (DiffusionGraphs.ControlScale, Tensor(kind, "graph_scale")),
            xlabs
                ? (DiffusionGraphs.ControlImage, Tensor(kind, "graph_control_image"))
                : (DiffusionGraphs.ControlLatent, Tensor(kind, "graph_control_latent")),
        };
        if (Mode(index) is int mode)
        {
            inputs.Add((DiffusionGraphs.ControlMode, new[] { mode }));
        }

        var prediction = GraphRunner.Run(model, DiffusionGraphs.ControlNetRole, DiffusionGraphs.DenoiseControl, DiffusionGraphs.Prediction, 1, dims, [.. inputs]);
        var expected = Tensor(kind, "graph_out");
        var (max, rms) = Env.Compare(prediction, expected);
        var (_, fromPlain) = Env.Compare(Tensor(kind, "graph_plain_out"), expected);
        TestContext.Current.SendDiagnosticMessage($"FLUX.1-dev + {kind} ControlNet on {device}: max {max:E2}, relative RMS {rms:E2} (the transformer alone is {fromPlain:E2} away)");
        Assert.True(rms < 1e-2, $"{kind} on {device}: max {max}, relative RMS {rms}");
        Assert.True(fromPlain > 5 * rms, $"the {kind} ControlNet barely changes the prediction ({fromPlain:E2})");
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task ImageMatchesDiffusers(string kind, string device)
    {
        var slot = Device(kind, device);
        Assert.SkipWhen(slot is null, Missing(kind, device));
        var index = Index(kind);
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        using var model = Load(kind, slot!);
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        Assert.True(generator.Capabilities.SupportsControl);
        Assert.Equal([kind == "union" ? 10 : 0], generator.Capabilities.ControlModes);
        var result = await generator.GenerateAsync(new ImageGenerationRequest
        {
            Prompt = index.GetProperty("prompt").GetString()!,
            Controls = [new ControlCondition(PngCodec.Read(Path.Combine(Reference(kind), "control.png"))) { Scale = index.GetProperty("scale").GetSingle(), Mode = Mode(index) }],
        }, new ImageGenerationOptions
        {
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
            File.WriteAllBytes(Path.Combine(output, $"flux-dev-controlnet-{kind}-{device}-sharplight.png"), PngCodec.Encode(result.Images[0]).ToArray());
            File.WriteAllBytes(Path.Combine(output, $"flux-dev-controlnet-{kind}-diffusers.png"), PngCodec.Encode(expected).ToArray());
            File.WriteAllBytes(Path.Combine(output, $"flux-dev-controlnet-{kind}-uncontrolled.png"), PngCodec.Encode(uncontrolled).ToArray());
        }

        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), expected.Rgb.AsArray());
        double fromBase = Env.Psnr(result.Images[0].Rgb.AsArray(), uncontrolled.Rgb.AsArray());
        TestContext.Current.SendDiagnosticMessage($"FLUX.1-dev + {kind} ControlNet on {device}: {psnr:F1} dB from diffusers, {fromBase:F1} dB from the image without control");
        Assert.True(psnr > 30, $"{kind} on {device}: PSNR {psnr:F1} dB");
        Assert.True(fromBase < psnr - 10, $"the control barely changes the image ({fromBase:F1} dB from the uncontrolled one)");
    }
}
