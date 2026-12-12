using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Import.Gguf;
using Sharplight.Video;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// MiniMax H3 on the released weights (#2341): the unsloth GGUF transformers and text encoder with Comfy-Org's VAEs in ComfyUI's layout
/// under <c>~/models/video/MiniMax-H3</c>, against tools/minimax-h3-released-reference.py (diffusers' and transformers' pieces on the same
/// GGUF weights, dequantized, computed in f32) on CUDA: a text request, a first + last frame request and a reference request (picture
/// and sound clip), all fed the reference's noise. Compared: the text encoder's states, the first denoiser evaluation, the denoised
/// latents and the decoded frames / sound. Skips without the files (the nightly machines do not have the model).
/// </summary>
public sealed class MiniMaxH3ReleasedTests
{
    // The transformer files' quantization (SHARPLIGHT_MINIMAX_H3_QUANT, default Q4_K) and its reference folder reference-<Q>.
    private static string Quantization => Environment.GetEnvironmentVariable("SHARPLIGHT_MINIMAX_H3_QUANT") is { Length: > 0 } quantization ? quantization : "Q4_K";

    private static string Root => Path.Combine(Env.VideoRoot, "MiniMax-H3");

    private static string Reference => Path.Combine(Root, $"reference-{Quantization}");

    private static string Transformer(string variant) => Path.Combine(Root, "diffusion_models", $"minimax_h3_{variant}_pruned-{Quantization}.gguf");

    private static bool Present(string variant) => File.Exists(Path.Combine(Reference, "index.json")) && File.Exists(Transformer(variant));

    private static float[] Tensor(string name) => Env.ReadFloats(Path.Combine(Reference, name + ".f32"));

    private static JsonElement Index()
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Reference, "index.json")));
        return document.RootElement.Clone();
    }

    private static int[] Shape(JsonElement index, string name) => [.. index.GetProperty("tensors").GetProperty(name).EnumerateArray().Select(v => v.GetInt32())];

    private static RgbImage Image(JsonElement index, string name)
    {
        int[] shape = Shape(index, name);
        float[] values = Tensor(name);
        var bytes = new byte[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            bytes[i] = (byte)values[i];
        }

        return new RgbImage(shape[1], shape[0], bytes);
    }

    private static VideoGenerationRequest Request(JsonElement index, string name)
    {
        var testCase = index.GetProperty("cases").GetProperty(name);
        RgbImage? first = null;
        RgbImage? last = null;
        var references = new List<VideoReference>();
        foreach (var item in testCase.GetProperty("media").EnumerateArray())
        {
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
                default:
                    var sound = new AudioBuffer(Tensor($"{name}_sound_{item.GetProperty("sound").GetInt32()}"), index.GetProperty("sample_rate").GetInt32(), 2);
                    references.Add(VideoReference.FromAudio(sound));
                    break;
            }
        }

        return new VideoGenerationRequest { Prompt = testCase.GetProperty("prompt").GetString()!, Image = first, LastImage = last, References = references };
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

    private static double Psnr(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        double sum = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double d = actual[i] - expected[i];
            sum += d * d;
        }

        return 10 * Math.Log10(1 / Math.Max(sum / actual.Length, 1e-12));
    }

    private static double MedianRowError(float[] actual, float[] expected, int rows)
    {
        int width = expected.Length / rows;
        var errors = new double[rows];
        for (int row = 0; row < rows; row++)
        {
            double d = 0;
            double r = 0;
            for (int i = row * width; i < (row + 1) * width; i++)
            {
                d += (double)(actual[i] - expected[i]) * (actual[i] - expected[i]);
                r += (double)expected[i] * expected[i];
            }

            errors[row] = Math.Sqrt(d / Math.Max(r, 1e-30));
        }

        Array.Sort(errors);
        return errors[rows / 2];
    }

    private static double Rms(ReadOnlySpan<float> values)
    {
        double sum = 0;
        foreach (float v in values)
        {
            sum += (double)v * v;
        }

        return Math.Sqrt(sum / values.Length);
    }

    /// <param name="name">The reference case.</param>
    /// <param name="referenceContext">Whether the engine's text-encoder states are replaced by the reference's (the denoiser, the VAEs and
    /// the sampler alone are compared then).</param>
    [Theory]
    [InlineData("t2va", false)]
    [InlineData("fl2va", false)]
    [InlineData("ref2va", false)]
    [InlineData("ref2va", true)]
    public async Task GeneratesLikeTheReference(string name, bool referenceContext)
    {
        string variant = name == "ref2va" ? "ref2va" : "fl2va";
        Assert.SkipUnless(Present(variant), $"MiniMax H3 {Quantization} or its reference missing (tools/minimax-h3-released-reference.py)");
        var cuda = Env.Cuda();
        Assert.SkipWhen(cuda is null, "no CUDA device");
        var index = Index();
        Assert.SkipUnless(index.GetProperty("cases").TryGetProperty(name, out var testCase), $"reference-{Quantization} has no case {name}");
        var watch = Stopwatch.StartNew();
        using var model = Env.Load(Transformer(variant), cuda!);
        var load = watch.Elapsed;
        using var generator = Assert.IsType<MiniMaxH3VideoGenerator>(Env.Clients.Create<IVideoGenerator>(model));
        generator.Noise = (stream, count) =>
        {
            string[] parts = stream.Split(':');
            float[] noise = Tensor(parts.Length == 1 ? $"{name}_{parts[0]}_noise" : $"{name}_{parts[0]}_{parts[1]}");
            Assert.Equal(count, noise.Length);
            return noise;
        };
        var seen = new Dictionary<string, float[]>();
        float[] expectedContext = Tensor($"{name}_context");
        // SHARPLIGHT_MINIMAX_H3_DUMP: the engine's tensors as they are made (raw f32), for analysis beside the reference's.
        string? dump = Environment.GetEnvironmentVariable("SHARPLIGHT_MINIMAX_H3_DUMP") is { Length: > 0 } folder ? Directory.CreateDirectory(folder).FullName : null;
        string tag = referenceContext ? $"{name}_refctx" : name;
        generator.Inspect = (key, values) =>
        {
            seen[key] = [.. values];
            if (dump is not null)
            {
                File.WriteAllBytes(Path.Combine(dump, $"{tag}_{key.Replace(':', '_')}.f32"), MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
            }

            if (key == "context" && referenceContext)
            {
                expectedContext.CopyTo(values, 0);
            }
        };
        var options = new VideoGenerationOptions
        {
            Width = testCase.GetProperty("width").GetInt32(),
            Height = testCase.GetProperty("height").GetInt32(),
            Frames = testCase.GetProperty("frames").GetInt32(),
            Steps = testCase.GetProperty("points").GetInt32(),
            InitialNoise = Tensor($"{name}_noise"),
        };
        var stamps = new List<(VideoGenerationPhase Phase, TimeSpan At)>();
        watch.Restart();
        VideoGenerationResult? result = null;
        await foreach (var update in generator.GenerateStreamingAsync(Request(index, name), options, TestContext.Current.CancellationToken))
        {
            stamps.Add((update.Phase, watch.Elapsed));
            result = update.Result ?? result;
        }

        using var _ = result;
        var denoising = stamps.Where(s => s.Phase == VideoGenerationPhase.Denoising).Select(s => s.At).ToList();
        var conditioned = stamps.Last(s => s.Phase == VideoGenerationPhase.Conditioning).At;
        var log = TestContext.Current;
        log.SendDiagnosticMessage($"{name}{(referenceContext ? " (reference context)" : "")}: load {load.TotalSeconds:F1} s, conditioning {conditioned.TotalSeconds:F1} s, "
            + $"denoising {(denoising[^1] - conditioned).TotalSeconds:F1} s ({denoising.Count} evaluations, first {(denoising[0] - conditioned).TotalSeconds:F2} s, "
            + $"then {(denoising[^1] - denoising[0]).TotalSeconds / Math.Max(1, denoising.Count - 1):F2} s each), decoding {(watch.Elapsed - denoising[^1]).TotalSeconds:F1} s");

        // The text encoder's states (prompt order), the first evaluation (engine-own inputs), the denoised latents, frames and sound.
        var (contextMax, contextRms) = Env.Compare(seen["context"], expectedContext);
        var (stepMax, stepRms) = Env.Compare(seen["prediction:0"], Tensor($"{name}_step0_prediction"));
        var (audioStepMax, audioStepRms) = Env.Compare(seen["audio_prediction:0"], Tensor($"{name}_step0_audio_prediction"));
        float[] expectedLatent = Tensor($"{name}_latent");
        var (latentMax, latentRms) = Env.Compare(seen["latent"], expectedLatent);
        var (audioLatentMax, audioLatentRms) = Env.Compare(seen["audio_latent"], Tensor($"{name}_audio_latent"));
        var clip = result!.Video;
        float[] frames = Planar(clip);
        if (dump is not null)
        {
            File.WriteAllBytes(Path.Combine(dump, $"{tag}_frames.f32"), MemoryMarshal.AsBytes(frames.AsSpan()).ToArray());
        }

        float[] expectedFrames = Tensor($"{name}_frames");
        double psnr = Psnr(frames, expectedFrames);
        var (audioMax, audioRms) = Env.Compare(clip.Audio!.Samples.Span, Tensor($"{name}_audio"));
        log.SendDiagnosticMessage($"{name}{(referenceContext ? " (reference context)" : "")}: context relative RMS {contextRms:E2} (max {contextMax:G3}); first evaluation video {stepRms:E2} (max {stepMax:G3}), "
            + $"audio {audioStepRms:E2}; latent RMS {Rms(seen["latent"]):F4} vs {Rms(expectedLatent):F4}, relative RMS {latentRms:E2} (max {latentMax:G3}); "
            + $"audio latent {audioLatentRms:E2}; frames PSNR {psnr:F1} dB; sound relative RMS {audioRms:E2}");

        Assert.Equal(testCase.GetProperty("frames").GetInt32(), clip.Frames.Count);
        Assert.Equal(2, clip.Audio!.Channels);
        // A wrong weight layout or tensor type gives noise: relative errors near 1, frames near 10 dB. What the engine's numbers differ by
        // (#2341, docs/benchmarks/2341.md): the denoiser's products of quantized weights read f16 activations (#2558: first evaluation 0.15-0.35 %
        // on t2va / fl2va; 0.6-3 % with the q8_1 activations before), the text encoder's rows of pictures differ by ~1 % (median; the encoder's
        // q8_1 activations, #2982), and seven steps of the distilled sampler amplify that 5-40x on some requests (t2va, ref2va: the same scene, other details). So the bounds
        // check the first evaluation, the rows of the text encoder and that the result is the reference's video, not that every trajectory
        // ends at the same pixels. The overall context bound catches a massive-activation row the reference does not have: an f16 rounding
        // in the vision tower grew one on the 2048² picture (#2557: overall 0.23 instead of 0.02; fl2va 0.18 instead of 6e-3).
        double contextRow = MedianRowError(seen["context"], expectedContext, testCase.GetProperty("text_rows").GetInt32());
        log.SendDiagnosticMessage($"{name}: text-encoder rows: median relative error {contextRow:E2}");
        Assert.True(contextRow < 0.03, $"context: median row error {contextRow}");
        Assert.True(contextRms < 0.05, $"context: relative RMS {contextRms}");
        Assert.True(stepRms < 0.05 && audioStepRms < 0.05, $"first evaluation: video {stepRms}, audio {audioStepRms}");
        Assert.True(Math.Abs(Rms(seen["latent"]) / Rms(expectedLatent) - 1) < 0.05, "latent RMS");
        Assert.True(latentRms < 0.5 && audioLatentRms < 0.5, $"latents: video {latentRms}, audio {audioLatentRms}");
        Assert.True(psnr > 16, $"frames: PSNR {psnr} dB");
    }

    /// <summary>
    /// Every quantization unsloth publishes (Q2_K, Q3_K, Q4_K, Q5_0, Q6_K, Q8_0, UD-Q2_K_XL, UD-Q3_K_XL; the first 8 MB of each file,
    /// <c>headers/</c>, from HTTP range requests): the engine reads every tensor type, and the tensors are those of the Q4_K file the
    /// generation tests load — the same names and shapes, so the importer sees the same model.
    /// </summary>
    [Fact]
    public void EveryPublishedQuantizationHasTheTensorsOfTheLoadedOne()
    {
        string headers = Path.Combine(Root, "headers");
        Assert.SkipUnless(Directory.Exists(headers) && File.Exists(Transformer("fl2va")) && File.Exists(Transformer("ref2va")), "MiniMax H3 headers missing");
        var expected = new Dictionary<string, Dictionary<string, string>>();
        foreach (string variant in new[] { "fl2va", "ref2va" })
        {
            using var file = GgufFile.OpenHeader(Transformer(variant));
            expected[variant] = file.Tensors.ToDictionary(t => t.Name, t => t.Shape.ToString());
        }

        var files = Directory.GetFiles(headers, "minimax_h3_*_pruned-*.gguf").Order(StringComparer.Ordinal).ToList();
        Assert.True(files.Count >= 14, $"{files.Count} header files");
        foreach (string path in files)
        {
            string variant = Path.GetFileName(path).Contains("ref2va", StringComparison.Ordinal) ? "ref2va" : "fl2va";
            using var file = GgufFile.OpenHeader(path);
            var shapes = file.Tensors.ToDictionary(t => t.Name, t => t.Shape.ToString());
            Assert.Equal(expected[variant].Keys.Order(StringComparer.Ordinal), shapes.Keys.Order(StringComparer.Ordinal));
            foreach (var (name, shape) in shapes)
            {
                Assert.True(expected[variant][name] == shape, $"{Path.GetFileName(path)}: {name} {shape} vs {expected[variant][name]}");
            }

            var types = file.Tensors.GroupBy(t => t.DataType.ToString()).Select(g => $"{g.Key} {g.Count()}");
            TestContext.Current.SendDiagnosticMessage($"{Path.GetFileName(path)}: {string.Join(", ", types)}");
        }
    }
}
