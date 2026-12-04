using Sharplight.Architectures;
using Sharplight.Import.Gguf;
using Sharplight.Import.HuggingFace;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Vision.Tests;

/// <summary>The Hugging Face importer and the GGUF mmproj importer must produce the same canonical vision description.</summary>
public class MappingTests
{
    private static bool Have(string p) => Sharplight.Tests.ModelFiles.HasWeights(p);

    [Fact]
    public void Hf_and_mmproj_give_the_same_canonical_tower()
    {
        Assert.SkipUnless(Have(Env.Hf08) && Have(Env.Mmproj08), "Qwen3.5-0.8B HF checkpoint or its converted mmproj (.work/mmproj-0.8B-f32.gguf) not available");
        using var _ = new Disposer(out var res);
        var hf = HuggingFaceImporter.Open(Env.Hf08);
        var gg = GgufImporter.Open(Env.Mmproj08);
        res.AddRange(hf.OwnedResources);
        res.AddRange(gg.OwnedResources);

        Assert.Equal("qwen3_5", gg.Architecture);
        var ph = VisionParameters.FromMetadata(hf.Metadata, "qwen3_5.vision.")!;
        var pg = VisionParameters.FromMetadata(gg.Metadata, "qwen3_5.vision.")!;
        Assert.Equal(ph with { ImageMean = [], ImageStd = [] }, pg with { ImageMean = [], ImageStd = [] });
        Assert.Equal(ph.ImageMean, pg.ImageMean);
        Assert.Equal(ph.ImageStd, pg.ImageStd);

        var hw = hf.Weights.Where(k => k.Key.StartsWith("vision.")).ToDictionary(k => k.Key, k => k.Value);
        var gw = gg.Weights.ToDictionary(k => k.Key, k => k.Value);
        Assert.Equal(hw.Keys.Order(), gw.Keys.Order());
        double worst = 0;
        foreach (var (name, h) in hw)
        {
            var g = gw[name];
            Assert.Equal(h.Shape.ToString(), g.Shape.ToString());
            var a = WeightValues.ReadFloats(h);
            var b = WeightValues.ReadFloats(g);
            double maxDiff = 0;
            for (int i = 0; i < a.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(a[i] - b[i]));
            }

            worst = Math.Max(worst, maxDiff);
            Assert.True(maxDiff == 0, $"{name}: max |hf - gguf| = {maxDiff}");
        }
        Console.Error.WriteLine($"HF vs mmproj: {hw.Count} canonical vision weights identical (max diff {worst}), hyper-parameters equal");
    }

    /// <summary>
    /// The tiny MiniCPM-V 4.6 and 4.7 checkpoints (with and without the ViT merger) read from safetensors give the canonical tower of their llama.cpp
    /// mmproj: the same vision parameters (4.7: canvas image positions) and the same tensors, bit for bit (#142, #258).
    /// </summary>
    [Theory]
    [InlineData("tiny-random-minicpmv4_6")]
    [InlineData("tiny-random-minicpmv4_6-4x")]
    [InlineData("tiny-random-minicpmv4_7")]
    [InlineData("tiny-random-minicpmv4_7-4x")]
    public void Minicpmv4_6_safetensors_give_the_mmproj_tower(string name) => CompareMiniCpmVTowers(name, textScaledInGguf: false);

    // textScaledInGguf: the legacy resampler mmproj scales the image rows with the text embeddings (its proj is divided by scale_emb), the HF
    // checkpoint leaves them unscaled; the canonical towers are otherwise equal.
    private static void CompareMiniCpmVTowers(string name, bool textScaledInGguf)
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string dir = Path.Combine(home, "models/hf", name);
        string mmproj = Path.Combine(home, "models/gguf", $"mmproj-{name}-f32.gguf");
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "model.safetensors")) && File.Exists(mmproj), $"{name} or its mmproj not available");
        AssertNotStale141(name, dir);
        CompareMiniCpmVTowers(dir, mmproj, textScaledInGguf);
    }

    // #141's tiny 4.5 / 2.5 HF checkpoints hold the patch kernel at f32 values the mmproj rounds to f16 (max diff ~1.2e-4); #172 re-uploaded them
    // rounded. Name the stale extract instead of failing on the diff (#1037).
    private static void AssertNotStale141(string name, string dir) =>
        Assert.True(name is not ("tiny-random-minicpmv4_5" or "tiny-random-minicpmv2_5") || TinyQwenVlImageTests.PatchKernelIsF16(Path.Combine(dir, "model.safetensors")),
            $"{name}: stale #141 checkpoint (patch kernel not at f16 values); re-extract artifact models/tiny-minicpmv-resampler-assets-issue-172.tar.gz into ~/models");

    private static void CompareMiniCpmVTowers(string dir, string mmproj, bool textScaledInGguf)
    {
        using var _ = new Disposer(out var res);
        var hf = HuggingFaceImporter.Open(dir);
        var gg = GgufImporter.Open(mmproj);
        res.AddRange(hf.OwnedResources);
        res.AddRange(gg.OwnedResources);
        Assert.Equal(gg.Architecture, hf.Architecture);
        string prefix = hf.Architecture + ".vision.";
        var ph = VisionParameters.FromMetadata(hf.Metadata, prefix)!;
        var pg = VisionParameters.FromMetadata(gg.Metadata, prefix)!;
        Assert.Equal(textScaledInGguf, pg.TextScaled);
        Assert.False(ph.TextScaled);
        Assert.Equal(pg with { ImageMean = [], ImageStd = [], TextScaled = false }, ph with { ImageMean = [], ImageStd = [] });
        Assert.Equal(pg.ImageMean, ph.ImageMean);
        Assert.Equal(pg.ImageStd, ph.ImageStd);

        var hw = hf.Weights.Where(k => k.Key.StartsWith("vision.", StringComparison.Ordinal)).ToDictionary(k => k.Key, k => k.Value);
        var gw = gg.Weights.ToDictionary(k => k.Key, k => k.Value);
        Assert.Equal(gw.Keys.Order(), hw.Keys.Order());
        foreach (var (key, h) in hw)
        {
            var g = gw[key];
            Assert.Equal(g.Shape.ToString(), h.Shape.ToString());
            var a = WeightValues.ReadFloats(h);
            var b = WeightValues.ReadFloats(g);
            double maxDiff = 0;
            for (int i = 0; i < a.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(a[i] - b[i]));
            }

            Assert.True(maxDiff == 0, $"{key}: max |hf - gguf| = {maxDiff}");
        }
    }

    /// <summary>
    /// The tiny perceiver-resampler MiniCPM-V checkpoints (openbmb's remote-code layout: 4.5 with the SigLIP tower, Llama3-V 2.5 with Idefics2's) read
    /// from safetensors give the canonical tower and resampler of the mmproj llama.cpp's legacy converter writes from the same weights: the same vision
    /// parameters and tensors, bit for bit (#172).
    /// </summary>
    [Theory]
    [InlineData("tiny-random-minicpmv4_5")]
    [InlineData("tiny-random-minicpmv2_5")]
    public void Minicpmv_resampler_safetensors_give_the_mmproj_tower(string name) => CompareMiniCpmVTowers(name, textScaledInGguf: true);

    /// <summary>
    /// MiniCPM-o (HF <c>minicpmo</c>, #773) is a resampler release plus speech parts: the tiny 4.5 checkpoint relabelled <c>minicpmo</c> with an extra
    /// shard of <c>apm.*</c> / <c>audio_projection_layer.*</c> / <c>tts.*</c> tensors imports to the same tower and text model, the speech tensors left out.
    /// </summary>
    [Fact]
    public void Minicpmo_safetensors_skip_the_speech_parts()
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string source = Path.Combine(home, "models/hf/tiny-random-minicpmv4_5");
        string mmproj = Path.Combine(home, "models/gguf/mmproj-tiny-random-minicpmv4_5-f32.gguf");
        Assert.SkipUnless(File.Exists(Path.Combine(source, "model.safetensors")) && File.Exists(mmproj), "tiny-random-minicpmv4_5 or its mmproj not available");
        AssertNotStale141("tiny-random-minicpmv4_5", source);
        string dir = Directory.CreateTempSubdirectory("minicpmo-").FullName;
        try
        {
            foreach (var file in Directory.EnumerateFiles(source))
            {
                string name = Path.GetFileName(file);
                if (name != "config.json")
                {
                    File.CreateSymbolicLink(Path.Combine(dir, name), file);
                }
            }

            var config = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(source, "config.json")))!.AsObject();
            config["model_type"] = "minicpmo";
            config["architectures"] = new System.Text.Json.Nodes.JsonArray("MiniCPMO");
            File.WriteAllText(Path.Combine(dir, "config.json"), config.ToJsonString());
            WriteF32Safetensors(Path.Combine(dir, "omni.safetensors"),
                ["apm.layers.0.fc1.weight", "apm.conv1.weight", "audio_projection_layer.linear1.weight", "tts.emb_text.weight", "tts.model.layers.0.mlp.up_proj.weight"]);

            CompareMiniCpmVTowers(dir, mmproj, textScaledInGguf: true);
            using var res = new Disposer(out var owned);
            var omni = HuggingFaceImporter.Open(dir);
            owned.AddRange(omni.OwnedResources);
            var plain = HuggingFaceImporter.Open(source);
            owned.AddRange(plain.OwnedResources);
            Assert.Equal(plain.Architecture, omni.Architecture);
            Assert.Equal(plain.Weights.Keys.Order(), omni.Weights.Keys.Order());
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// MiniCPM-o 2.6's audio input (#780): with an <c>audio_config</c> the <c>apm.*</c> (HF WhisperEncoder names) and <c>audio_projection_layer.*</c> tensors
    /// map onto the pooled Whisper tower of <c>MiniCpmoAudioGgufMapping</c> (<c>audio.*</c>, <c>decoder.audio.*</c> keys, the Slaney filter bank), next to the
    /// unchanged vision and text weights; <c>init_audio</c> false leaves them out. The real tower is checked by <c>MiniCpmoAudioTowerTests</c>.
    /// </summary>
    [Fact]
    public void Minicpmo_safetensors_map_the_audio_tower()
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string source = Path.Combine(home, "models/hf/tiny-random-minicpmv4_5");
        Assert.SkipUnless(File.Exists(Path.Combine(source, "model.safetensors")), "tiny-random-minicpmv4_5 not available");
        string dir = Directory.CreateTempSubdirectory("minicpmo-audio-").FullName;
        try
        {
            foreach (var file in Directory.EnumerateFiles(source))
            {
                string name = Path.GetFileName(file);
                if (name != "config.json")
                {
                    File.CreateSymbolicLink(Path.Combine(dir, name), file);
                }
            }

            string[] layer = ["self_attn.q_proj.weight", "self_attn.q_proj.bias", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.v_proj.bias",
                "self_attn.out_proj.weight", "self_attn.out_proj.bias", "self_attn_layer_norm.weight", "self_attn_layer_norm.bias", "final_layer_norm.weight",
                "final_layer_norm.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"];
            string[] tower = ["conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias", "embed_positions.weight", "layer_norm.weight", "layer_norm.bias"];
            string[] projector = ["linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias"];
            WriteF32Safetensors(Path.Combine(dir, "omni.safetensors"),
                [.. tower.Select(n => "apm." + n), .. layer.Select(n => "apm.layers.0." + n), .. projector.Select(n => "audio_projection_layer." + n), "tts.emb_text.weight"]);
            var config = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(source, "config.json")))!.AsObject();
            config["model_type"] = "minicpmo";
            config["architectures"] = new System.Text.Json.Nodes.JsonArray("MiniCPMO");
            config["audio_pool_step"] = 2;
            config["audio_chunk_length"] = 1.0;
            config["audio_config"] = new System.Text.Json.Nodes.JsonObject
            {
                ["model_type"] = "whisper", ["encoder_layers"] = 1, ["d_model"] = 2, ["encoder_attention_heads"] = 1, ["num_mel_bins"] = 80, ["max_source_positions"] = 1500,
            };
            File.WriteAllText(Path.Combine(dir, "config.json"), config.ToJsonString());

            using var res = new Disposer(out var owned);
            var plain = HuggingFaceImporter.Open(source);
            owned.AddRange(plain.OwnedResources);
            var omni = HuggingFaceImporter.Open(dir);
            owned.AddRange(omni.OwnedResources);
            string[] audio =
            [
                "audio.conv.0.weight", "audio.conv.0.bias", "audio.conv.1.weight", "audio.conv.1.bias", "audio.position_embedding.weight", "audio.output_norm.weight",
                "audio.output_norm.bias", "audio.layers.0.attention.q.weight", "audio.layers.0.attention.q.bias", "audio.layers.0.attention.k.weight",
                "audio.layers.0.attention.v.weight", "audio.layers.0.attention.v.bias", "audio.layers.0.attention.o.weight", "audio.layers.0.attention.o.bias",
                "audio.layers.0.input_norm.weight", "audio.layers.0.input_norm.bias", "audio.layers.0.post_attention_norm.weight", "audio.layers.0.post_attention_norm.bias",
                "audio.layers.0.mlp.up.weight", "audio.layers.0.mlp.up.bias", "audio.layers.0.mlp.down.weight", "audio.layers.0.mlp.down.bias",
                "audio.projector.1.weight", "audio.projector.1.bias", "audio.projector.2.weight", "audio.projector.2.bias",
            ];
            Assert.Equal(plain.Weights.Keys.Concat(audio).Order(), omni.Weights.Keys.Order());
            var p = AudioTowerParameters.From(omni)!;
            Assert.Equal(AudioTowerParameters.PooledWhisper, p.Tower);
            Assert.Equal((1, 2, 1, 80, 2, 50, 3000, 2, "relu"), (p.Layers, p.Hidden, p.Heads, p.MelBins, p.PoolStep, p.AttentionChunkRows, p.WindowFrames, p.ConvCount, p.Activation));
            Assert.Equal(80 * 201 * 4, omni.Attachments[SpeechRecognitionDescription.MelFiltersAttachment].ByteLength);
            Assert.Equal(400, omni.Arch("audio.fft_size", 0));
            // 4.5 keeps MiniCPM-o's default chat layout (one group per recording, the tokenizer's template); 2.6 writes audio.chat.chunked / template (#847).
            Assert.Equal("", omni.Arch("audio.chat.template", ""));
            Assert.False(omni.Arch("audio.chat.chunked", false));

            config["init_audio"] = false;
            File.WriteAllText(Path.Combine(dir, "config.json"), config.ToJsonString());
            var noAudio = HuggingFaceImporter.Open(dir);
            owned.AddRange(noAudio.OwnedResources);
            Assert.Equal(plain.Weights.Keys.Order(), noAudio.Weights.Keys.Order());
            Assert.Null(AudioTowerParameters.From(noAudio));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>A safetensors file of 2×2 f32 tensors (zeros) under the given names.</summary>
    private static void WriteF32Safetensors(string path, IReadOnlyList<string> names)
    {
        var header = new System.Text.Json.Nodes.JsonObject();
        for (int i = 0; i < names.Count; i++)
        {
            header[names[i]] = new System.Text.Json.Nodes.JsonObject
            {
                ["dtype"] = "F32", ["shape"] = new System.Text.Json.Nodes.JsonArray(2, 2), ["data_offsets"] = new System.Text.Json.Nodes.JsonArray(i * 16, (i + 1) * 16),
            };
        }

        var json = System.Text.Encoding.UTF8.GetBytes(header.ToJsonString());
        using var f = File.Create(path);
        f.Write(BitConverter.GetBytes((ulong)json.Length));
        f.Write(json);
        f.Write(new byte[names.Count * 16]);
    }

    [Fact]
    public void Mmproj_27b_has_the_canonical_tower_of_a_qwen3_vit()
    {
        Assert.SkipUnless(Have(Env.Mmproj27), "27B mmproj not available");
        var src = GgufImporter.Open(Env.Mmproj27);
        using var _ = new Disposer(src.OwnedResources);
        var p = VisionParameters.FromMetadata(src.Metadata, "qwen3_5.vision.")!;
        Assert.Equal((27, 1152, 4304, 16, 16, 2, 2, 2304, 5120), (p.LayerCount, p.HiddenSize, p.FfnHiddenSize, p.HeadCount, p.PatchSize, p.TemporalPatchSize, p.SpatialMergeSize, p.PositionEmbeddingCount, p.OutHiddenSize));
        Assert.Equal(72, p.HeadDim);
        Assert.Equal(new Shape(1152, 1536), src.Weights["vision.patch_embed.weight"].Shape);
        Assert.Equal(new Shape(3456, 1152), src.Weights["vision.layers.26.attention.qkv.weight"].Shape);
        Assert.Equal(new Shape(5120, 4608), src.Weights["vision.merger.down.weight"].Shape);
        Assert.Equal(27 * 12 + 9, src.Weights.Count);
    }
}
