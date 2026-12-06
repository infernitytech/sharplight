using System.Text.Json;
using Sharplight.Import.HuggingFace;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Tasks;
using Sharplight.Video;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Video input of Qwen2-VL and Qwen2.5-VL checkpoints (#1068): the importer's video keys (<c>&lt;|video_pad|&gt;</c>, time positions per second, frame
/// bounds from <c>video_preprocessor_config.json</c>) and a synthetic clip through <see cref="ModelService"/> against transformers 5.25
/// (<c>tests/Sharplight.Families.Tests/tools/qwen2_vl_video_reference.py ref</c> on the tiny checkpoints of <c>mk_tiny_qwen2_vl.py</c>, references in
/// <c>reference-video/</c> next to the weights; checkpoints made before #1068 need <c>qwen2_vl_video_reference.py video-config</c> first): the resized
/// frames, prompt ids, M-RoPE positions, the tower's video rows and greedy ids. Positions follow Qwen's original <c>get_rope_index</c> (text after a video
/// at its largest position + 1, as transformers 4.x and vLLM); transformers 5's moves on by max(h, w) / merge only, so where the time positions reach further
/// (Qwen2.5-VL's <c>video</c> and <c>video_slow</c>) the reference's ids come from an explicit-position greedy loop.
/// <c>video_slow</c>: 8 frames at 1 fps (Qwen2.5-VL: 2-s slices, 8 positions apart); <c>video_large</c>: 320×240 frames shrunk to the 50176-pixel bound.
/// Release checkpoint (#1186): Qwen2.5-VL-3B-Instruct (<c>~/models/hf</c>, references from artifact <c>refs/qwen25-vl-3b-video-refs-issue-1186.tar.gz</c>)
/// with its own template and the video processor's frame bounds (it ships no video processor config); <c>video_slower</c> (8 frames at 0.5 fps, 4-s slices)
/// is the case where transformers 5.25's positions differ.
/// </summary>
public class TinyQwenVlVideoTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    [Theory]
    [InlineData("qwen2_vl", null, 0f)]
    [InlineData("qwen2_5_vl", 2, 2f)]
    [InlineData("qwen2_5_vl", null, 4f)]
    [InlineData("qwen3_vl", 2, -1f)]
    [InlineData("qwen2_5_omni", null, -1f)]
    public void Importer_sets_the_video_keys(string modelType, int? tokensPerSecond, float expected)
    {
        var dir = Directory.CreateTempSubdirectory("qwen-vl-video-keys-");
        try
        {
            string tps = tokensPerSecond is { } t ? $", \"tokens_per_second\": {t}" : "";
            string json = "{\"model_type\": \"" + modelType + "\", \"vision_config\": {\"depth\": 2, \"embed_dim\": 32, \"hidden_size\": 64, "
                + "\"num_heads\": 2, \"patch_size\": 14" + tps + "}}";
            var md = new Dictionary<string, object>(StringComparer.Ordinal);
            QwenVisionHfMapping.AddVisionHyperParameters(HfConfig.Parse(json, dir.FullName), md, "decoder");
            if (expected < 0)
            {
                Assert.DoesNotContain("decoder.vision.video.token", md.Keys);
                return;
            }

            Assert.Equal("<|video_pad|>", md["decoder.vision.video.token"]);
            Assert.Equal(expected, md["decoder.vision.video.positions_per_second"]);
            Assert.Equal(VisionParameters.DefaultVideoMinPixels, md["decoder.vision.video.min_pixels"]);
            Assert.Equal(VisionParameters.DefaultVideoMaxPixels, md["decoder.vision.video.max_pixels"]);

            // video_preprocessor_config.json: size bounds, overridden by min_pixels / max_pixels.
            File.WriteAllText(Path.Combine(dir.FullName, "video_preprocessor_config.json"),
                """{"size": {"shortest_edge": 3136, "longest_edge": 50176}, "max_pixels": 60000}""");
            md.Clear();
            QwenVisionHfMapping.AddVisionHyperParameters(HfConfig.Parse(json, dir.FullName), md, "decoder");
            Assert.Equal(3136L, md["decoder.vision.video.min_pixels"]);
            Assert.Equal(60000L, md["decoder.vision.video.max_pixels"]);

            // transformers 5's processor_config.json with a nested video_processor (used when there is no video_preprocessor_config.json).
            File.Delete(Path.Combine(dir.FullName, "video_preprocessor_config.json"));
            File.WriteAllText(Path.Combine(dir.FullName, "processor_config.json"),
                """{"video_processor": {"size": {"shortest_edge": 1000, "longest_edge": 2000}}}""");
            md.Clear();
            QwenVisionHfMapping.AddVisionHyperParameters(HfConfig.Parse(json, dir.FullName), md, "decoder");
            Assert.Equal(1000L, md["decoder.vision.video.min_pixels"]);
            Assert.Equal(2000L, md["decoder.vision.video.max_pixels"]);
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }

    [Theory]
    [InlineData("tiny-random-qwen2-vl-wide", "video")]
    [InlineData("tiny-random-qwen2-vl-wide", "video_slow")]
    [InlineData("tiny-random-qwen2-vl-wide", "video_large")]
    [InlineData("tiny-random-qwen2-5-vl-wide", "video")]
    [InlineData("tiny-random-qwen2-5-vl-wide", "video_slow")]
    [InlineData("tiny-random-qwen2-5-vl-wide", "video_large")]
    [InlineData("Qwen2.5-VL-3B-Instruct", "video")]
    [InlineData("Qwen2.5-VL-3B-Instruct", "video_slow")]
    [InlineData("Qwen2.5-VL-3B-Instruct", "video_slower")]
    [InlineData("Qwen2.5-VL-3B-Instruct", "video_large")]
    public async Task Chat_with_video_matches_transformers(string checkpoint, string name)
    {
        string dir = Path.Combine(Home, "models/hf", checkpoint);
        string refs = Path.Combine(dir, "reference-video");
        string json = Path.Combine(refs, name + ".json");
        Assert.SkipUnless(File.Exists(json) && File.Exists(Path.Combine(dir, "config.json")), $"{checkpoint} or its video reference '{name}' not available");
        var ct = TestContext.Current.CancellationToken;
        var reference = JsonDocument.Parse(File.ReadAllText(json)).RootElement;
        int[] Ints(JsonElement e) => [.. e.EnumerateArray().Select(x => x.GetInt32())];
        var expectedIds = Ints(reference.GetProperty("prompt_ids"));
        var expectedPositions = reference.GetProperty("positions").EnumerateArray().Select(Ints).ToArray();
        var generated = Ints(reference.GetProperty("generated_ids"));
        var v = reference.GetProperty("video");
        int frameCount = v.GetProperty("frames").GetInt32();
        int width = v.GetProperty("width").GetInt32();
        int height = v.GetProperty("height").GetInt32();
        double fps = v.GetProperty("fps").GetDouble();

        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [Env.Cpu()], ContextLength = 1024 }, TestContext.Current.CancellationToken));
        using var images = new ImagePrompts(model.CreateVisionEncoder(), model.Tokenizer, ownsEncoder: true);
        var p = images.Encoder.Parameters;
        Assert.True(p.TakesVideo);
        Assert.False(p.TakesAudioInVideo);
        // Qwen2-VL: slice t at time position t; Qwen2.5-VL: vision_config.tokens_per_second (2 in the releases, transformers' default 4 when absent).
        var visionConfig = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "config.json"))).RootElement.GetProperty("vision_config");
        float positionsPerSecond = reference.GetProperty("model_type").GetString() == "qwen2_vl" ? 0f
            : visionConfig.TryGetProperty("tokens_per_second", out var tps) ? tps.GetSingle() : 4f;
        Assert.Equal(positionsPerSecond, p.VideoPositionsPerSecond);
        // A release without video_preprocessor_config.json keeps the video processor's own frame bounds (the reference passes them explicitly).
        if (!File.Exists(Path.Combine(dir, "video_preprocessor_config.json")))
        {
            Assert.Equal((VisionParameters.DefaultVideoMinPixels, VisionParameters.DefaultVideoMaxPixels), (p.VideoMinPixels, p.VideoMaxPixels));
        }

        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        // A release renders its own template (the reference used the release's, "chat_template": "model"); the tiny checkpoints carry Qwen2.5's
        // text-only template, so their reference renders the Qwen2-VL release template and stores it.
        bool release = reference.TryGetProperty("chat_template", out var templateSource) && templateSource.GetString() == "model";
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions
        {
            ModelName = checkpoint, ChatTemplate = release ? null : File.ReadAllText(Path.Combine(refs, "chat_template.jinja")),
        }, images, null);
        Assert.True(service.SupportsVideo);

        // The processor's resize (torchvision's antialiased bicubic on uint8 frames) against ours, as in the Qwen2.5-Omni video test.
        int resizedWidth = v.GetProperty("resized_width").GetInt32();
        int resizedHeight = v.GetProperty("resized_height").GetInt32();
        var original = Qwen25OmniAudioChatTests.Frames(Path.Combine(refs, name + ".video.rgb"), frameCount, width, height);
        var resized = Qwen25OmniAudioChatTests.Frames(Path.Combine(refs, name + ".video.resized.rgb"), frameCount, resizedWidth, resizedHeight);
        var fromOriginal = images.Encoder.Preprocessor.ProcessVideo(new VideoClip(original, fps));
        Assert.All(fromOriginal.Slices, s => Assert.Equal((resizedWidth, resizedHeight), (s.Width, s.Height)));
        int differing = 0;
        int largest = 0;
        for (int f = 0; f < frameCount; f++)
        {
            var ours = VisionPreprocessor.Resize(original[f].Rgb.ToArray(), width, height, resizedWidth, resizedHeight, p.ResizeFilter,
                p.VideoResizeReference);
            var theirs = resized[f].Rgb.Span;
            for (int i = 0; i < ours.Length; i++)
            {
                int d = Math.Abs(ours[i] - theirs[i]);
                differing += d > 0 ? 1 : 0;
                largest = Math.Max(largest, d);
            }
        }

        double share = differing / (double)(frameCount * resizedWidth * resizedHeight * 3);
        Console.Error.WriteLine($"{checkpoint} {name}: resized frames differ in {share:P2} of the bytes, by at most {largest}");
        // torchvision's uint8 arithmetic (#1846): the frames match bit for bit.
        Assert.True(largest == 0, $"resized frames differ in {share:P2} of the bytes, by up to {largest}");

        // The rest runs on the processor's resized frames, so the tower and the answer see the same pixels as the reference.
        var chat = new ChatRequest
        {
            Messages = [new ChatTurn("user", Parts: [ChatPart.FromText(reference.GetProperty("question").GetString()!),
                ChatPart.FromVideo(VideoData.FromFrames(new VideoClip(resized, fps)))])],
            Sampling = SamplingOptions.Greedy, MaxTokens = generated.Length,
        };
        var prompt = service.BuildPrompt(chat);
        Assert.Equal(reference.GetProperty("prompt_text").GetString(), prompt.Text);
        Assert.Single(prompt.Videos);
        if (v.GetProperty("second_per_grid").ValueKind == JsonValueKind.Number)
        {
            Assert.Equal(v.GetProperty("second_per_grid").GetDouble(), fromOriginal.SecondsPerSlice, 6);
        }

        var request = images.WithImages(new GenerationRequest { PromptTokens = prompt.Tokens }, prompt.Images, prompt.Videos, [0]);
        Assert.Equal(expectedIds.Length, service.CountTokens(chat));

        // Video rows carry token 0 in the engine's prompt (their embeddings replace them), the processor's <|video_pad|>: compare the rest.
        var tokens = request.PromptTokens.ToArray();
        int videoToken = model.Tokenizer.TokenId("<|video_pad|>")!.Value;
        var videoMedia = request.PromptMedia.Where(m => m.Content is ImageMedia).ToList();
        foreach (var m in videoMedia)
        {
            tokens.AsSpan(m.Start, m.Content.Rows).Fill(videoToken);
        }

        Assert.Equal(expectedIds, tokens);
        int n = expectedIds.Length;
        var positions = request.PromptPositions.ToArray();
        int axes = positions.Length / n;
        for (int a = 0; a < 3; a++)
        {
            Assert.Equal(expectedPositions[a], Enumerable.Range(0, n).Select(i => positions[(i * axes) + a]));
        }

        Assert.Equal(expectedPositions.Max(q => q.Max()) + 1, request.NextPosition);
        int[] grid = Ints(v.GetProperty("grid_thw"));
        var slices = videoMedia.Select(m => ((ImageMedia)m.Content).Image).Distinct().ToList();
        Assert.Equal(grid[0], slices.Count);
        Assert.All(slices, s => Assert.Equal((grid[1], grid[2]), (s.GridHeight, s.GridWidth)));

        var videoRows = images.Encode([.. videoMedia.Select(m => m.Content)]).SelectMany(r => r).ToArray();
        double videoErr = Qwen25OmniAudioChatTests.RelativeRms(videoRows, Path.Combine(refs, name + ".video.f32"));
        Console.Error.WriteLine($"{checkpoint} {name}: {slices.Count} slices, video rows relative RMS {videoErr:G3}");
        // A release's 32-layer tower in bf16 weights against transformers' float32 run: ~3.6e-5 (the tiny two-layer towers: ~6e-7).
        Assert.True(videoErr < (release ? 1e-4 : 1e-5), $"video rows relative RMS {videoErr}");

        // The "wide" checkpoints scale lm_head by 4: CPU rounding moves their log-probabilities by up to ~0.04 (noise, no growth over the steps; same ids).
        await Qwen25OmniAudioChatTests.CheckGreedyAsync(engine, model, request, reference, real: release, ct, logprobTolerance: release ? null : 0.08);
    }
}
