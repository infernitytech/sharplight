using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Import.Diffusers;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// LoRAs merged at load (tools/make-tiny-lora.py): random LoRAs for the tiny SD 1.x, SDXL, FLUX.1-dev, SD3.5, Z-Image and FLUX.2 (Klein) pipelines in
/// diffusers' PEFT format and kohya-ss' format (SD 1.x: diffusers module names; SDXL: the SGM UNet's names and both text encoders; FLUX:
/// the original names with fused q/k/v; SD3.5: Stability's MMDiT names with fused q/k/v and (shift, scale) modulations, which diffusers
/// does not read, so its reference is the PEFT image; Z-Image: the original names with the fused qkv; FLUX.2: Black Forest Labs names), loaded with strength 0.8 (role
/// <c>lora@0.8</c>), give diffusers' <c>load_lora_weights</c> images from the same initial noise; on the CPU, Vulkan and CUDA.
/// </summary>
public sealed class TinyLoraTests
{
    public static TheoryData<string, string, string> Cases()
    {
        var data = new TheoryData<string, string, string>();
        foreach (string device in new[] { "cpu", "vulkan", "cuda" })
        {
            foreach (string family in new[] { "sd1", "sdxl", "flux", "sd3", "zimage", "flux2" })
            {
                foreach (string format in new[] { "peft", "kohya" })
                {
                    data.Add(device, family, format);
                }
            }
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task LoraImageMatchesDiffusers(string device, string family, string format)
    {
        string folder = Path.Combine(Env.TinyLora, family);
        string referenceFolder = Path.Combine(folder, "reference");
        Assert.SkipUnless(File.Exists(Path.Combine(referenceFolder, "index.json")), "tiny-lora references missing");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, $"no {device} device");
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(referenceFolder, "index.json")));
        var index = document.RootElement;
        float[] Tensor(string name) => Env.ReadFloats(Path.Combine(referenceFolder, name + ".f32"));
        string pipeline = family switch
        {
            "flux" => Path.Combine(Env.TinyFlux, "dev", "diffusers"),
            "sd3" => Path.Combine(Env.TinySd3, "sd35", "diffusers"),
            "zimage" => Path.Combine(Env.TinyZImage, "diffusers"),
            "flux2" => Path.Combine(Env.TinyFlux2, "diffusers"),
            _ => Path.Combine(Env.TinyRoot(family), "diffusers"),
        };
        string role = $"{AuxiliaryRoles.Lora}@{index.GetProperty("scale").GetSingle().ToString(System.Globalization.CultureInfo.InvariantCulture)}";
        using var model = Env.Load(pipeline, slot!, new Dictionary<string, string> { [role] = Path.Combine(folder, format + ".safetensors") });
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        int width = index.TryGetProperty("width", out var w) ? w.GetInt32() : index.GetProperty("size").GetInt32();
        int height = index.TryGetProperty("height", out var h) ? h.GetInt32() : index.GetProperty("size").GetInt32();
        var options = new ImageGenerationOptions
        {
            Width = width,
            Height = height,
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance").GetSingle(),
            InitialNoise = Tensor("noise"),
        };
        var result = await generator.GenerateAsync(new ImageGenerationRequest { Prompt = index.GetProperty("prompt").GetString()! }, options,
            TestContext.Current.CancellationToken);
        var expected = RgbImage.FromPlanar(Tensor("image_" + format), width, height, 0f, 1f);
        var unadapted = RgbImage.FromPlanar(Tensor("image_base"), width, height, 0f, 1f);
        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), expected.Rgb.AsArray());
        double fromBase = Env.Psnr(result.Images[0].Rgb.AsArray(), unadapted.Rgb.AsArray());
        TestContext.Current.SendDiagnosticMessage($"{family} {format} on {device}: {psnr:F1} dB from diffusers with the LoRA, {fromBase:F1} dB from the image without it");
        // #1537: the SDXL references made with LoRA std 0.3 are ill-conditioned under CFG 7.5 (diffusers' own f32 vs f64 ~47 dB), 37.7 dB on
        // fedora-ws; a machine still holding them fails here until it refreshes ~/models from the artifact (std 0.15, 82 dB).
        string stale = family == "sdxl" ? " (a ~/models/lora/tiny-lora/sdxl made before #1537 is ill-conditioned: extract artifact models/tiny-sdxl-lora-issue-1537.tar.gz into ~/models, or rerun tools/make-tiny-lora.py --families sdxl)" : "";
        Assert.True(psnr > 40, $"{family} {format} LoRA on {device}: PSNR {psnr:F1} dB{stale}");
        Assert.True(fromBase < psnr - 10, $"{family} {format}: the LoRA barely changes the image ({fromBase:F1} dB from the unadapted one)");
    }

    // PEFT's adapter metadata as diffusers' save_lora_weights writes it (safetensors __metadata__ "lora_adapter_metadata"): rsLoRA with α 128 on
    // rank-4 modules, which diffusers' load_lora_weights would apply as 128 / √4 = 64 (alpha_pattern 32 / 4 = 8 for the matched modules).
    private static readonly string s_peftMetadata = new JsonObject
    {
        ["transformer.r"] = 4,
        ["transformer.lora_alpha"] = 128,
        ["transformer.use_rslora"] = true,
        ["transformer.alpha_pattern"] = new JsonObject { ["single_transformer_blocks.0.attn.to_out"] = 32 },
        ["transformer.rank_pattern"] = new JsonObject(),
        ["transformer.target_modules"] = new JsonArray("to_q", "to_k", "to_v", "to_out"),
    }.ToJsonString();

    /// <summary>
    /// PEFT's <c>lora_adapter_metadata</c> (lora_alpha, use_rslora, alpha_pattern) is ignored, as ComfyUI does (#770): a PEFT module without an
    /// <c>.alpha</c> tensor merges as strength · up · down whatever the metadata declares.
    /// </summary>
    [Fact]
    public void PeftAdapterMetadataLeavesTheFactorAtOne()
    {
        string path = Path.Combine(Path.GetTempPath(), $"sharplight-lora-metadata-{Guid.NewGuid():N}.safetensors");
        try
        {
            float[] down = [.. Enumerable.Range(0, 4 * 8).Select(i => i * 0.01f)];
            float[] up = [.. Enumerable.Range(0, 8 * 4).Select(i => i * -0.02f)];
            WriteSafetensors(path, new Dictionary<string, (long[] Shape, float[] Values)>
            {
                ["transformer.single_transformer_blocks.0.attn.to_out.lora_A.weight"] = ([4, 8], down),
                ["transformer.single_transformer_blocks.0.attn.to_out.lora_B.weight"] = ([8, 4], up),
                ["transformer.transformer_blocks.0.attn.to_q.lora_A.weight"] = ([4, 8], down),
                ["transformer.transformer_blocks.0.attn.to_q.lora_B.weight"] = ([8, 4], up),
            }, new Dictionary<string, string> { ["lora_adapter_metadata"] = s_peftMetadata, ["format"] = "pt" });
            var source = LoraCheckpoint.Open(path, null);
            try
            {
                var patch = Assert.IsType<DiffusionLoraPatch>(source.FormatData);
                Assert.Equal(2, patch.Modules.Count);
                Assert.All(patch.Modules, module =>
                {
                    Assert.Null(module.Alpha);
                    Assert.Equal(1f, module.Factor);
                });
            }
            finally
            {
                foreach (var resource in source.OwnedResources)
                {
                    resource.Dispose();
                }
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    /// The tiny FLUX.2 PEFT LoRA with rsLoRA metadata added (α 128 on rank 4: 64× in diffusers) still gives the reference image written
    /// without metadata, so the metadata changes nothing (#770; ComfyUI parity, docs/model-support.md section 15 "LoRA").
    /// </summary>
    [Fact]
    public async Task PeftAdapterMetadataDoesNotChangeTheImage()
    {
        string folder = Path.Combine(Env.TinyLora, "flux2");
        string referenceFolder = Path.Combine(folder, "reference");
        Assert.SkipUnless(File.Exists(Path.Combine(referenceFolder, "index.json")), "tiny-lora references missing");
        var slot = Env.Device("cpu")!;
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(referenceFolder, "index.json")));
        var index = document.RootElement;
        float[] Tensor(string name) => Env.ReadFloats(Path.Combine(referenceFolder, name + ".f32"));
        string path = Path.Combine(Path.GetTempPath(), $"sharplight-lora-metadata-{Guid.NewGuid():N}.safetensors");
        try
        {
            WithMetadata(Path.Combine(folder, "peft.safetensors"), path, new Dictionary<string, string> { ["lora_adapter_metadata"] = s_peftMetadata });
            string role = $"{AuxiliaryRoles.Lora}@{index.GetProperty("scale").GetSingle().ToString(System.Globalization.CultureInfo.InvariantCulture)}";
            using var model = Env.Load(Path.Combine(Env.TinyFlux2, "diffusers"), slot, new Dictionary<string, string> { [role] = path });
            using var generator = Env.Clients.Create<IImageGenerator>(model);
            int width = index.GetProperty("width").GetInt32();
            int height = index.GetProperty("height").GetInt32();
            var options = new ImageGenerationOptions
            {
                Width = width,
                Height = height,
                Steps = index.GetProperty("steps").GetInt32(),
                GuidanceScale = index.GetProperty("guidance").GetSingle(),
                InitialNoise = Tensor("noise"),
            };
            var result = await generator.GenerateAsync(new ImageGenerationRequest { Prompt = index.GetProperty("prompt").GetString()! }, options,
                TestContext.Current.CancellationToken);
            var expected = RgbImage.FromPlanar(Tensor("image_peft"), width, height, 0f, 1f);
            double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), expected.Rgb.AsArray());
            TestContext.Current.SendDiagnosticMessage($"flux2 peft with rsLoRA metadata on cpu: {psnr:F1} dB from diffusers without the metadata");
            Assert.True(psnr > 40, $"PEFT metadata changed the merged LoRA: PSNR {psnr:F1} dB from the image without metadata");
        }
        finally
        {
            File.Delete(path);
        }
    }

    // Copies a safetensors file with the __metadata__ entries replaced.
    private static void WithMetadata(string source, string destination, IReadOnlyDictionary<string, string> metadata)
    {
        byte[] bytes = File.ReadAllBytes(source);
        int length = checked((int)BitConverter.ToUInt64(bytes, 0));
        var header = JsonNode.Parse(bytes.AsSpan(8, length))!.AsObject();
        header.Remove("__metadata__");
        header["__metadata__"] = new JsonObject(metadata.Select(pair => KeyValuePair.Create(pair.Key, (JsonNode?)JsonValue.Create(pair.Value))));
        byte[] json = Encoding.UTF8.GetBytes(header.ToJsonString());
        using var stream = File.Create(destination);
        stream.Write(BitConverter.GetBytes((ulong)json.Length));
        stream.Write(json);
        stream.Write(bytes.AsSpan(8 + length));
    }

    // Writes F32 tensors and __metadata__ entries as a safetensors file.
    private static void WriteSafetensors(string path, IReadOnlyDictionary<string, (long[] Shape, float[] Values)> tensors,
        IReadOnlyDictionary<string, string> metadata)
    {
        var header = new JsonObject
        {
            ["__metadata__"] = new JsonObject(metadata.Select(pair => KeyValuePair.Create(pair.Key, (JsonNode?)JsonValue.Create(pair.Value)))),
        };
        long offset = 0;
        foreach (var (name, (shape, values)) in tensors)
        {
            long end = offset + values.Length * sizeof(float);
            header[name] = new JsonObject
            {
                ["dtype"] = "F32",
                ["shape"] = new JsonArray([.. shape.Select(d => (JsonNode?)d)]),
                ["data_offsets"] = new JsonArray(offset, end),
            };
            offset = end;
        }

        byte[] json = Encoding.UTF8.GetBytes(header.ToJsonString());
        using var stream = File.Create(path);
        stream.Write(BitConverter.GetBytes((ulong)json.Length));
        stream.Write(json);
        foreach (var (_, (_, values)) in tensors)
        {
            foreach (float value in values)
            {
                stream.Write(BitConverter.GetBytes(value));
            }
        }
    }
}
