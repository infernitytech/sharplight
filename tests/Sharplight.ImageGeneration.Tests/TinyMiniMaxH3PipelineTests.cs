using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Tasks;
using Sharplight.Video;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// The complete tiny random MiniMax H3 pipeline (tools/make-tiny-minimax-h3-pipeline.py: transformer, cut Qwen3-VL text encoder, video
/// VAE and audio VAE as single files in ComfyUI's folders) end to end against diffusers' pieces run in the order of its modular
/// pipeline, with fixed noise: a text request, a first / last frame request and a reference request (picture, video with soundtrack,
/// audio clip) — the decoded frames and the stereo sound.
/// </summary>
public sealed class TinyMiniMaxH3PipelineTests
{
    private static string Root => Env.TinyMiniMaxH3Pipeline;

    private static string Reference => Path.Combine(Root, "reference");

    private static bool Present => File.Exists(Path.Combine(Reference, "index.json"));

    private static string Transformer(string variant) => Path.Combine(Root, "diffusion_models", $"minimax_h3_{variant}_tiny.safetensors");

    private static float[] Tensor(string name) => Env.ReadFloats(Path.Combine(Reference, name + ".f32"));

    private static JsonElement Index()
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Reference, "index.json")));
        return document.RootElement.Clone();
    }

    private static int[] Shape(JsonElement index, string name) => [.. index.GetProperty("tensors").GetProperty(name).EnumerateArray().Select(v => v.GetInt32())];

    private static byte[] Bytes(ReadOnlySpan<float> values)
    {
        var bytes = new byte[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            bytes[i] = (byte)values[i];
        }

        return bytes;
    }

    private static RgbImage Image(JsonElement index, string name)
    {
        int[] shape = Shape(index, name);
        return new RgbImage(shape[1], shape[0], Bytes(Tensor(name)));
    }

    private static VideoClip Clip(JsonElement index, string name, AudioBuffer? audio)
    {
        int[] shape = Shape(index, name);
        float[] values = Tensor(name);
        int frame = shape[1] * shape[2] * 3;
        var frames = Enumerable.Range(0, shape[0]).Select(f => new RgbImage(shape[2], shape[1], Bytes(values.AsSpan(f * frame, frame)))).ToList();
        return new VideoClip(frames, MiniMaxH3Layout.FramesPerSecond) { Audio = audio };
    }

    private static AudioBuffer Sound(JsonElement index, string name) => new(Tensor(name), index.GetProperty("sample_rate").GetInt32(), 2);

    private static MiniMaxH3VideoGenerator Generator(TaskModel model, string name)
    {
        var generator = Assert.IsType<MiniMaxH3VideoGenerator>(Env.Clients.Create<IVideoGenerator>(model));
        // The tiny canvas rules (the released checkpoint: 2048, 768, 768 · 1344).
        generator.ReferenceImageShortEdge = 64;
        generator.CanvasShortEdge = 64;
        generator.CanvasMaxPixels = 64 * 112;
        generator.Noise = (stream, count) =>
        {
            string[] parts = stream.Split(':');
            float[] noise = Tensor(parts.Length == 1 ? $"{name}_{parts[0]}_noise" : $"{name}_{parts[0]}_{parts[1]}");
            Assert.Equal(count, noise.Length);
            return noise;
        };
        return generator;
    }

    private static VideoGenerationRequest Request(JsonElement index, string name)
    {
        var testCase = index.GetProperty("cases").GetProperty(name);
        RgbImage? first = null;
        RgbImage? last = null;
        var references = new List<VideoReference>();
        foreach (var item in testCase.GetProperty("media").EnumerateArray())
        {
            AudioBuffer? sound = item.TryGetProperty("sound", out var s) ? Sound(index, $"{name}_sound_{s.GetInt32()}") : null;
            switch (item.GetProperty("kind").GetString())
            {
                case "keyframe" when first is null:
                    first = Image(index, $"{name}_image_{item.GetProperty("image").GetInt32()}");
                    break;
                case "keyframe":
                    last = Image(index, $"{name}_image_{item.GetProperty("image").GetInt32()}");
                    break;
                case "image":
                    references.Add(VideoReference.FromImage(Image(index, $"{name}_image_{item.GetProperty("image").GetInt32()}")));
                    break;
                case "video":
                    references.Add(VideoReference.FromVideo(Clip(index, $"{name}_video_{item.GetProperty("video").GetInt32()}", sound)));
                    break;
                default:
                    references.Add(VideoReference.FromAudio(sound!));
                    break;
            }
        }

        return new VideoGenerationRequest { Prompt = testCase.GetProperty("prompt").GetString()!, Image = first, LastImage = last, References = references };
    }

    private static VideoGenerationOptions Options(JsonElement index, string name)
    {
        var testCase = index.GetProperty("cases").GetProperty(name);
        return new VideoGenerationOptions
        {
            Width = testCase.GetProperty("width").GetInt32(),
            Height = testCase.GetProperty("height").GetInt32(),
            Frames = testCase.GetProperty("frames").GetInt32(),
            Steps = testCase.GetProperty("points").GetInt32(),
            InitialNoise = Tensor($"{name}_noise"),
        };
    }

    private static float[] Planar(VideoClip clip)
    {
        int plane = clip.Width * clip.Height;
        var values = new float[clip.Frames.Count * 3 * plane];
        for (int f = 0; f < clip.Frames.Count; f++)
        {
            clip.Frames[f].ToPlanar(values.AsSpan(f * 3 * plane, 3 * plane), 0f, 1f);
        }

        return values;
    }

    [Theory]
    [InlineData("t2va", "fl2va")]
    [InlineData("fl2va", "fl2va")]
    [InlineData("ref2va", "ref2va")]
    [InlineData("ref2va_video", "ref2va")]
    public async Task GeneratesLikeDiffusers(string name, string variant)
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3-pipeline missing (tools/make-tiny-minimax-h3-pipeline.py)");
        var index = Index();
        var testCase = index.GetProperty("cases").GetProperty(name);
        // The text encoder and both VAEs are found in the sibling folders.
        using var model = Env.Load(Transformer(variant), Env.Cpu());
        using var generator = Generator(model, name);
        var updates = new List<VideoGenerationUpdate>();
        await foreach (var update in generator.GenerateStreamingAsync(Request(index, name), Options(index, name), TestContext.Current.CancellationToken))
        {
            updates.Add(update);
        }

        using var result = updates[^1].Result!;
        int evaluations = testCase.GetProperty("points").GetInt32() - 1;
        Assert.Equal(evaluations, updates.Count(update => update.Phase == VideoGenerationPhase.Denoising));
        var clip = result.Video;
        Assert.Equal(testCase.GetProperty("frames").GetInt32(), clip.Frames.Count);
        Assert.Equal(MiniMaxH3Layout.FramesPerSecond, clip.FramesPerSecond);

        // 8-bit frames against the reference's floats: half a level of rounding (1 / 510 absolute) on top of the numeric difference.
        float[] expected = Tensor($"{name}_frames");
        var (max, rms) = Env.Compare(Planar(clip), expected);
        TestContext.Current.SendDiagnosticMessage($"{name}: frames relative RMS {rms:E2}, max {max}");
        Assert.True(max < 0.004f && rms < 5e-3, $"frames: max {max}, relative RMS {rms}");

        var audio = clip.Audio;
        Assert.NotNull(audio);
        Assert.Equal(2, audio.Channels);
        Assert.Equal(index.GetProperty("sample_rate").GetInt32(), audio.SampleRate);
        Assert.Equal(testCase.GetProperty("audio_latents").GetInt32() * index.GetProperty("hop").GetInt32(), audio.FrameCount);
        var (audioMax, audioRms) = Env.Compare(audio.Samples.Span, Tensor($"{name}_audio"));
        TestContext.Current.SendDiagnosticMessage($"{name}: audio relative RMS {audioRms:E2}, max {audioMax}");
        Assert.True(audioRms < 2e-3, $"audio: max {audioMax}, relative RMS {audioRms}");
    }

    [Fact]
    public void TheCompanionsAreFoundInTheSiblingFolders()
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3-pipeline missing");
        var companions = TestHost.Loader.Importers.FindCompanions(Transformer("fl2va"));
        Assert.Equal(Path.Combine(Root, "text_encoders", "qwen3vl_tiny_minimax_h3.safetensors"), companions[AuxiliaryRoles.TextEncoder]);
        Assert.Equal(Path.Combine(Root, "vae", "minimax_h3_video_vae_tiny.safetensors"), companions[AuxiliaryRoles.Vae]);
        Assert.Equal(Path.Combine(Root, "vae", "minimax_h3_audio_vae_tiny.safetensors"), companions[AuxiliaryRoles.AudioVae]);
    }

    [Fact]
    public async Task TheCheckpointTellsWhatARequestMayCarry()
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3-pipeline missing");
        var ct = TestContext.Current.CancellationToken;
        var picture = new RgbImage(64, 64, new byte[64 * 64 * 3]);
        var sound = new AudioBuffer(new float[400], 1600, 1);

        using (var model = Env.Load(Transformer("fl2va"), Env.Cpu()))
        using (var generator = Env.Clients.Create<IVideoGenerator>(model))
        {
            var capabilities = generator.Capabilities;
            Assert.True(capabilities is { SupportsImage: true, SupportsLastImage: true, SupportsLastImageAlone: true, RequiresImage: false, GeneratesAudio: true, UsesGuidance: false, FixedSampler: true });
            Assert.Equal((0, 32, 17, 22), (capabilities.MaxReferences, capabilities.SizeMultiple, capabilities.FrameStep, capabilities.FrameBase));
            Assert.Equal((1f, Samplers.Euler, 24.0), (generator.Defaults.GuidanceScale, generator.Defaults.Sampler, generator.Defaults.FramesPerSecond));
            await Assert.ThrowsAsync<NotSupportedException>(() => generator.GenerateAsync(
                new VideoGenerationRequest { Prompt = "a", References = [VideoReference.FromImage(picture)] }, cancellationToken: ct));
            await Assert.ThrowsAsync<NotSupportedException>(() => generator.GenerateAsync(
                new VideoGenerationRequest { Prompt = "a" }, new VideoGenerationOptions { Sampler = Samplers.DpmPlusPlus2M }, ct));
            await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(new VideoGenerationRequest { Prompt = " " }, cancellationToken: ct));
        }

        using (var model = Env.Load(Transformer("ref2va"), Env.Cpu()))
        using (var generator = Env.Clients.Create<IVideoGenerator>(model))
        {
            var capabilities = generator.Capabilities;
            Assert.True(capabilities is { SupportsImage: false, SupportsLastImage: false, GeneratesAudio: true });
            Assert.Equal((12, 9, 3, 3), (capabilities.MaxReferences, capabilities.MaxReferenceImages, capabilities.MaxReferenceVideos, capabilities.MaxReferenceAudio));
            await Assert.ThrowsAsync<NotSupportedException>(() => generator.GenerateAsync(new VideoGenerationRequest { Prompt = "a", Image = picture }, cancellationToken: ct));
            // Sound alone is no reference, and each kind has its limit.
            await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(
                new VideoGenerationRequest { Prompt = "a", References = [VideoReference.FromAudio(sound)] }, cancellationToken: ct));
            await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(
                new VideoGenerationRequest { Prompt = "a", References = [.. Enumerable.Repeat(VideoReference.FromImage(picture), 10)] }, cancellationToken: ct));
        }

    }

    [Fact]
    public async Task SeededRequestsRepeatAndSmallFrameCountsRoundUp()
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3-pipeline missing");
        var ct = TestContext.Current.CancellationToken;
        using var model = Env.Load(Transformer("fl2va"), Env.Cpu());
        using var generator = Env.Clients.Create<IVideoGenerator>(model);
        var request = new VideoGenerationRequest { Prompt = "a paper boat on a pond", LastImage = new RgbImage(48, 40, Enumerable.Range(0, 48 * 40 * 3).Select(i => (byte)(i * 7)).ToArray()) };
        // 3 frames cannot be decoded (2 latent frames): the smallest video is 22 frames. The keyframe is resized onto the canvas.
        var options = new VideoGenerationOptions { Width = 64, Height = 64, Frames = 3, Steps = 3, Seed = 11 };
        using var first = await generator.GenerateAsync(request, options, ct);
        using var second = await generator.GenerateAsync(request, options, ct);
        using var other = await generator.GenerateAsync(request, options with { Seed = 12 }, ct);
        Assert.Equal(22, first.Video.Frames.Count);
        Assert.Equal(11, first.Seed);
        Assert.Equal(first.Video.Frames[5].Rgb.ToArray(), second.Video.Frames[5].Rgb.ToArray());
        Assert.Equal(first.Video.Audio!.Samples.ToArray(), second.Video.Audio!.Samples.ToArray());
        Assert.NotEqual(first.Video.Frames[5].Rgb.ToArray(), other.Video.Frames[5].Rgb.ToArray());
    }

    [Fact]
    public async Task ThePipelineIsStorableAsAPackage()
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3-pipeline missing");
        var ct = TestContext.Current.CancellationToken;
        _ = Env.Services;
        string path = Path.Combine(Path.GetTempPath(), $"tiny-minimax-h3-{Guid.NewGuid():N}.slm");
        try
        {
            TestHost.Packages.Convert(Transformer("ref2va"), path, cancellationToken: ct);
            var info = ModelPackage.Inspect(path);
            Assert.Equal(ModelKinds.VideoGeneration, info.Definition.Description.Kind);
            Assert.Equal(["text-encoder", "tokenizer", "transformer", "vae", "scheduler", "audio-vae"], info.Definition.Description.Components.Select(c => c.Role));

            var request = new VideoGenerationRequest { Prompt = "a kite over dunes" };
            var options = new VideoGenerationOptions { Width = 64, Height = 64, Frames = 22, Steps = 3, Seed = 4 };
            byte[] expected;
            float[] expectedSound;
            using (var files = Env.Load(Transformer("ref2va"), Env.Cpu()))
            using (var generator = Env.Clients.Create<IVideoGenerator>(files))
            using (var result = await generator.GenerateAsync(request, options, ct))
            {
                expected = result.Video.Frames[^1].Rgb.ToArray();
                expectedSound = result.Video.Audio!.Samples.ToArray();
            }

            using var package = Env.Load(path, Env.Cpu());
            using var fromPackage = Env.Clients.Create<IVideoGenerator>(package);
            // The variant travels with the package (the file name is gone).
            Assert.Equal(12, fromPackage.Capabilities.MaxReferences);
            using var again = await fromPackage.GenerateAsync(request, options, ct);
            Assert.Equal(expected, again.Video.Frames[^1].Rgb.ToArray());
            Assert.Equal(expectedSound, again.Video.Audio!.Samples.ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }
}
