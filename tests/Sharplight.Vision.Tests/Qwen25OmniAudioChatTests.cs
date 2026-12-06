using System.Text.Json;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Tasks;
using Sharplight.Video;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Qwen2.5-Omni's thinker with audio (and image) input from the HF release (#869): the checkpoint folder imports as a chat model whose audio parts go through
/// the chunked Whisper tower (<c>whisper-chunked</c>), compared with transformers' <c>Qwen2_5OmniThinkerForConditionalGeneration</c> (CPU, float32 activations)
/// by <c>tests/Sharplight.Families.Tests/tools/qwen25_omni_reference.py</c>: prompt ids (chat template + processor expansion), TMRoPE positions
/// (<c>get_rope_index</c>), the audio tower's rows, greedy ids and every step's top-5 log-probabilities (teacher-forced on the same history while the ids
/// agree; a different id is accepted only at a reference near tie, after which the comparison stops). Tiny random checkpoint
/// <c>~/models/hf/tiny-random-qwen2_5-omni</c> with <c>reference/</c> (<c>make-tiny</c> from Qwen/Qwen2.5-Omni-3B's files; artifact
/// <c>models/tiny-random-qwen2_5-omni-issue-964.tar.gz</c>): an 11-s clip, a 44-s clip (three tower passes), a 2.3-s clip ending in a part-filled chunk,
/// an image + audio turn, and the video cases of <see cref="Chat_with_video_matches_transformers"/>. The real 3B release (<c>SHARPLIGHT_QWEN25_OMNI_DIR</c>, default <c>~/models/hf/Qwen2.5-Omni-3B</c>) with
/// <c>sharplight-reference/</c> (artifact <c>refs/qwen25-omni-3b-refs-issue-869.tar.gz</c>) and the 7B release (#965;
/// <c>SHARPLIGHT_QWEN25_OMNI_7B_DIR</c>, default <c>~/models/hf/Qwen2.5-Omni-7B</c>, artifact <c>refs/qwen25-omni-7b-refs-issue-965.tar.gz</c>).
/// The audio cases also run on the GPU under test (<c>gpu: true</c>, <see cref="Env.Vulkan"/>: <c>SHARPLIGHT_TEST_PROVIDER=vulkan|cuda|metal</c>, #963).
/// </summary>
public class Qwen25OmniAudioChatTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string TinyDir = Path.Combine(Home, "models/hf/tiny-random-qwen2_5-omni");
    private static readonly string Real3BDir = Environment.GetEnvironmentVariable("SHARPLIGHT_QWEN25_OMNI_DIR") ?? Path.Combine(Home, "models/hf/Qwen2.5-Omni-3B");
    private static readonly string Real7BDir = Environment.GetEnvironmentVariable("SHARPLIGHT_QWEN25_OMNI_7B_DIR") ?? Path.Combine(Home, "models/hf/Qwen2.5-Omni-7B");

    /// <summary>Where the reference of a case lives: (model folder, reference folder) of <c>tiny</c>, <c>3B</c> or <c>7B</c>.</summary>
    private static (string Model, string References) Paths(string size) => size switch
    {
        "tiny" => (TinyDir, Path.Combine(TinyDir, "reference")),
        "3B" => (Real3BDir, Path.Combine(Real3BDir, "sharplight-reference")),
        "7B" => (Real7BDir, Path.Combine(Real7BDir, "sharplight-reference")),
        _ => throw new ArgumentOutOfRangeException(nameof(size)),
    };

    [Theory]
    [InlineData("tiny", "audio", false)]
    [InlineData("tiny", "audio", true)]
    [InlineData("tiny", "long", false)]
    [InlineData("tiny", "long", true)]
    [InlineData("tiny", "short", false)]
    [InlineData("tiny", "short", true)]
    [InlineData("tiny", "image_audio", false)]
    [InlineData("tiny", "image_audio", true)]
    [InlineData("3B", "jfk", false)]
    [InlineData("3B", "jfk", true)]
    [InlineData("3B", "jfk_long", false)]
    [InlineData("3B", "jfk_long", true)]
    [InlineData("7B", "jfk", false)]
    [InlineData("7B", "jfk", true)]
    [InlineData("7B", "jfk_long", false)]
    [InlineData("7B", "jfk_long", true)]
    public async Task Chat_with_audio_matches_transformers(string size, string name, bool gpu)
    {
        bool real = size != "tiny";
        var (dir, refs) = Paths(size);
        string json = Path.Combine(refs, name + ".json");
        Assert.SkipUnless(File.Exists(json) && File.Exists(Path.Combine(dir, "config.json")), $"Qwen2.5-Omni {size} checkpoint or reference '{name}' not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no GPU under test");
        var ct = TestContext.Current.CancellationToken;
        var reference = JsonDocument.Parse(File.ReadAllText(json)).RootElement;
        int[] Ints(JsonElement e) => [.. e.EnumerateArray().Select(x => x.GetInt32())];
        var expectedIds = Ints(reference.GetProperty("prompt_ids"));
        var expectedPositions = reference.GetProperty("positions").EnumerateArray().Select(Ints).ToArray();
        var generated = Ints(reference.GetProperty("generated_ids"));
        string? imageFile = reference.GetProperty("image").ValueKind == JsonValueKind.String ? reference.GetProperty("image").GetString() : null;

        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [slot], ContextLength = 2048 }, cancellationToken: TestContext.Current.CancellationToken));
        Assert.True(model.SupportsAudio);
        using var audio = model.CreateAudioPrompts();
        using var images = imageFile is null ? null : new ImagePrompts(model.CreateVisionEncoder(), model.Tokenizer, ownsEncoder: true);
        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "qwen2.5-omni" }, images, audio);
        var wav = File.ReadAllBytes(Path.Combine(refs, name + ".wav"));
        var parts = new List<ChatPart> { ChatPart.FromText(reference.GetProperty("question").GetString()!) };
        if (imageFile is not null)
        {
            parts.Add(ChatPart.FromImage(new ImageData(File.ReadAllBytes(Path.Combine(refs, name + Path.GetExtension(imageFile))), "image/png", null)));
        }

        parts.Add(ChatPart.FromAudio(new AudioData(wav, "wav")));
        var chat = new ChatRequest { Messages = [new ChatTurn("user", Parts: parts)], Sampling = SamplingOptions.Greedy, MaxTokens = generated.Length };

        // Prompt: the template's text, then images and recordings expanded as the processor does.
        var prompt = service.BuildPrompt(chat);
        Assert.Equal(reference.GetProperty("prompt_text").GetString(), prompt.Text);
        var request = new GenerationRequest { PromptTokens = prompt.Tokens };
        if (images is not null)
        {
            request = images.WithImages(request, prompt.Images);
        }

        request = audio.WithAudio(request, prompt.Audio);
        // Image rows carry token 0 in the engine's prompt (their embeddings replace them), the processor's <|IMAGE|>: compare the rest.
        var tokens = request.PromptTokens.ToArray();
        int imageToken = model.Tokenizer.TokenId("<|IMAGE|>")!.Value;
        foreach (var m in request.PromptMedia.Where(m => m.Content is ImageMedia))
        {
            Assert.All(expectedIds.AsSpan(m.Start, m.Content.Rows).ToArray(), id => Assert.Equal(imageToken, id));
            tokens.AsSpan(m.Start, m.Content.Rows).Fill(imageToken);
        }

        Assert.Equal(expectedIds, tokens);
        Assert.Equal(expectedIds.Length, service.CountTokens(chat));
        var audioMedia = Assert.Single(request.PromptMedia, m => m.Content is AudioMedia);
        Assert.Equal(reference.GetProperty("audio_rows").GetInt32(), audioMedia.Content.Rows);

        // TMRoPE positions: with an image the request carries them (time, height, width + an unused fourth axis); without, every row's index.
        int n = expectedIds.Length;
        if (request.PromptPositions.IsEmpty)
        {
            for (int a = 0; a < 3; a++)
            {
                Assert.Equal(Enumerable.Range(0, n), expectedPositions[a]);
            }
        }
        else
        {
            var positions = request.PromptPositions.ToArray();
            int axes = positions.Length / n;
            for (int a = 0; a < 3; a++)
            {
                Assert.Equal(expectedPositions[a], Enumerable.Range(0, n).Select(i => positions[(i * axes) + a]));
            }

            Assert.Equal(expectedPositions.Max(p => p.Max()) + 1, request.NextPosition);
        }

        // The audio tower's rows.
        var ours = audio.Encode([audioMedia.Content])[0];
        var expected = new float[ours.Length];
        var raw = File.ReadAllBytes(Path.Combine(refs, name + ".audio.f32"));
        Assert.Equal(expected.Length * sizeof(float), raw.Length);
        Buffer.BlockCopy(raw, 0, expected, 0, raw.Length);
        double err = 0;
        double norm = 0;
        for (int i = 0; i < ours.Length; i++)
        {
            err += (ours[i] - expected[i]) * (double)(ours[i] - expected[i]);
            norm += expected[i] * (double)expected[i];
        }

        double relRms = Math.Sqrt(err / norm);
        Console.Error.WriteLine($"Qwen2.5-Omni {size} {name} ({(gpu ? "GPU" : "CPU")}): audio rows {audioMedia.Content.Rows}, relative RMS {relRms:G3}");
        // GPU (Metal, M6, #963): the 3B's bf16 weights run f16 GEMMs, 1.6e-3 / 1.7e-3 (CPU 2.3e-5 / 4.2e-5); the tiny f32 checkpoint 3.3e-7 as on the CPU.
        Assert.True(relRms < (real ? (gpu ? 5e-3 : 2e-4) : (gpu ? 1e-4 : 1e-5)), $"audio rows relative RMS {relRms}");

        // Top-5 log-probabilities on Metal: 3B 8.3e-3 / 8.0e-3 (CPU 7.0e-3 / 7.1e-3), tiny up to 2.6e-4 (CPU 2.4e-4) — the CPU bounds hold.
        await CheckGreedyAsync(engine, model, request, reference, real, ct);
    }

    /// <summary>Greedy ids with each step's top-5 log-probabilities against the reference (a different id only at a reference near tie, then the comparison stops).</summary>
    /// <param name="engine">Runs the request.</param>
    /// <param name="model">Decodes the ids for the log.</param>
    /// <param name="request">The prompt with its media.</param>
    /// <param name="reference">The reference JSON (generated_ids, steps, answer).</param>
    /// <param name="real">A released checkpoint (wider near-tie and log-probability bounds) rather than a tiny one.</param>
    /// <param name="ct">Cancels the generation.</param>
    /// <param name="logprobTolerance">The top-5 log-probability bound; null: 0.05 for real checkpoints, 2e-3 for tiny ones.</param>
    internal static async Task CheckGreedyAsync(IGenerationEngine engine, LlmModel model, GenerationRequest request, JsonElement reference, bool real, CancellationToken ct,
        double? logprobTolerance = null)
    {
        int[] Ints(JsonElement e) => [.. e.EnumerateArray().Select(x => x.GetInt32())];
        var generated = Ints(reference.GetProperty("generated_ids"));
        var steps = reference.GetProperty("steps").EnumerateArray().ToArray();
        var result = await engine.Submit(request with
        {
            MaxTokens = generated.Length, StopAtEog = false, Logprobs = true, TopLogprobs = 5, Sampling = SamplingOptions.Greedy,
        }, ct).CompleteAsync(ct);
        Assert.Null(result.Failure);
        var ids = result.Logprobs.Select(l => l.Id).ToArray();
        Console.Error.WriteLine($"  ours:      {model.Tokenizer.Decode(ids)}");
        Console.Error.WriteLine($"  reference: {reference.GetProperty("answer").GetString()}");
        double nearTie = real ? 0.3 : 0.02;
        double worstLogprob = 0;
        for (int s = 0; s < generated.Length; s++)
        {
            var step = steps[s];
            var topIds = Ints(step.GetProperty("ids"));
            var topLogprobs = step.GetProperty("logprobs").EnumerateArray().Select(x => x.GetDouble()).ToArray();
            var alternatives = result.Logprobs[s].TopAlternatives;
            for (int k = 0; k < topIds.Length; k++)
            {
                if (alternatives.FirstOrDefault(t => t.Id == topIds[k]) is { Text: not null } alt)
                {
                    worstLogprob = Math.Max(worstLogprob, Math.Abs(alt.Logprob - topLogprobs[k]));
                }
            }

            if (ids[s] != generated[s])
            {
                double margin = step.GetProperty("margin").GetDouble();
                Assert.True(margin < nearTie && ids[s] == topIds[1], $"step {s}: {ids[s]} vs {generated[s]} at a reference margin of {margin}");
                break;
            }
        }

        Console.Error.WriteLine($"  top-5 log-probabilities: max |d| {worstLogprob:G3}");
        Assert.True(worstLogprob < (logprobTolerance ?? (real ? 0.05 : 2e-3)), $"top-5 log-probabilities differ by up to {worstLogprob}");
    }

    /// <summary>
    /// Video input (#964): a synthetic clip as one video part, alone or with its audio track interleaved (<c>use_audio_in_video</c>) in 2-s chunks, compared
    /// with <c>qwen25_omni_reference.py ref ... --video-frames</c>: prompt ids (the processor's expansion), TMRoPE positions (<c>get_rope_index</c>), the
    /// vision tower's video rows (slice by slice), the audio rows and greedy ids. <c>video_audio_slow</c> (0.5 frames per second, 5 frames padded to 6) has
    /// slices that transformers' chunking splits between two audio chunks.
    /// </summary>
    [Theory]
    [InlineData("video")]
    [InlineData("video_audio")]
    [InlineData("video_audio_slow")]
    public async Task Chat_with_video_matches_transformers(string name)
    {
        var (dir, refs) = Paths("tiny");
        string json = Path.Combine(refs, name + ".json");
        Assert.SkipUnless(File.Exists(json) && File.Exists(Path.Combine(dir, "config.json")), $"Qwen2.5-Omni tiny checkpoint or reference '{name}' not available");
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
        bool inVideo = v.GetProperty("audio_in_video").GetBoolean();

        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [Env.Cpu()], ContextLength = 2048 }, cancellationToken: TestContext.Current.CancellationToken));
        using var audio = model.CreateAudioPrompts();
        using var images = new ImagePrompts(model.CreateVisionEncoder(), model.Tokenizer, ownsEncoder: true);
        Assert.True(images.Encoder.Parameters.TakesAudioInVideo);
        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "qwen2.5-omni" }, images, audio);
        Assert.True(service.SupportsAudioInVideo);
        // The processor's resize (torchvision's antialiased bicubic on uint8 frames, fixed-point weights): ours against its frames, recovered from its
        // patches. VisionParameters.VideoResizeArithmetic (torchvision, #1846) reproduces it bit for bit.
        int resizedWidth = v.GetProperty("resized_width").GetInt32();
        int resizedHeight = v.GetProperty("resized_height").GetInt32();
        var original = Frames(Path.Combine(refs, name + ".video.rgb"), frameCount, width, height);
        var resized = Frames(Path.Combine(refs, name + ".video.resized.rgb"), frameCount, resizedWidth, resizedHeight);
        var p = images.Encoder.Parameters;
        var slicesFromOriginal = images.Encoder.Preprocessor.ProcessVideo(new VideoClip(original, v.GetProperty("fps").GetDouble())).Slices;
        Assert.All(slicesFromOriginal, s => Assert.Equal((resizedWidth, resizedHeight), (s.Width, s.Height)));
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
        Console.Error.WriteLine($"Qwen2.5-Omni tiny {name}: resized frames differ in {share:P2} of the bytes, by at most {largest}");
        // torchvision's uint8 arithmetic (#1846): the frames match bit for bit.
        Assert.True(largest == 0, $"resized frames differ in {share:P2} of the bytes, by up to {largest}");

        // The rest runs on the processor's resized frames, so the tower and the answer see the same pixels as the reference.
        var video = new VideoClip(resized, v.GetProperty("fps").GetDouble())
        {
            Audio = inVideo ? Sharplight.Audio.WavFile.Read(new MemoryStream(File.ReadAllBytes(Path.Combine(refs, name + ".wav")))) : null,
        };
        var chat = new ChatRequest
        {
            Messages = [new ChatTurn("user", Parts: [ChatPart.FromText(reference.GetProperty("question").GetString()!), ChatPart.FromVideo(VideoData.FromFrames(video))])],
            Sampling = SamplingOptions.Greedy, MaxTokens = generated.Length,
        };

        // Prompt: the template's text, then the video (and its track) expanded as the processor does, as ModelService expands it.
        var prompt = service.BuildPrompt(chat);
        Assert.Equal(reference.GetProperty("prompt_text").GetString(), prompt.Text);
        var track = Assert.Single(prompt.Videos).Audio;
        Assert.Equal(inVideo, track is not null);
        var request = images.WithImages(new GenerationRequest { PromptTokens = prompt.Tokens }, prompt.Images, prompt.Videos, [track is null ? 0 : audio.RowsFor(track)]);
        request = audio.WithVideoAudio(audio.WithAudio(request, prompt.Audio), track is null ? [] : [track]);
        Assert.Equal(expectedIds.Length, service.CountTokens(chat));

        // Video rows carry token 0 in the engine's prompt (their embeddings replace them), the processor's <|VIDEO|>: compare the rest.
        var tokens = request.PromptTokens.ToArray();
        int videoToken = model.Tokenizer.TokenId("<|VIDEO|>")!.Value;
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

        Assert.Equal(expectedPositions.Max(p => p.Max()) + 1, request.NextPosition);
        int[] grid = Ints(v.GetProperty("grid_thw"));
        var slices = videoMedia.Select(m => ((ImageMedia)m.Content).Image).Distinct().ToList();
        Assert.Equal(grid[0], slices.Count);
        Assert.All(slices, s => Assert.Equal((grid[1], grid[2]), (s.GridHeight, s.GridWidth)));

        // The video rows, slice after slice (split slices' parts in prompt order give each slice's rows in order).
        var videoRows = images.Encode([.. videoMedia.Select(m => m.Content)]).SelectMany(r => r).ToArray();
        double videoErr = RelativeRms(videoRows, Path.Combine(refs, name + ".video.f32"));
        Console.Error.WriteLine($"Qwen2.5-Omni tiny {name}: {slices.Count} slices, {videoMedia.Count} video media, video rows relative RMS {videoErr:G3}");
        Assert.True(videoErr < 1e-5, $"video rows relative RMS {videoErr}");
        if (inVideo)
        {
            var audioMedia = request.PromptMedia.Where(m => m.Content is AudioMedia).ToList();
            Assert.Equal(reference.GetProperty("audio_rows").GetInt32(), audioMedia.Sum(m => m.Content.Rows));
            var audioRows = audio.Encode([.. audioMedia.Select(m => m.Content)]).SelectMany(r => r).ToArray();
            double audioErr = RelativeRms(audioRows, Path.Combine(refs, name + ".audio.f32"));
            Console.Error.WriteLine($"  audio rows relative RMS {audioErr:G3}");
            Assert.True(audioErr < 1e-5, $"audio rows relative RMS {audioErr}");
        }

        await CheckGreedyAsync(engine, model, request, reference, real: false, ct);
    }

    /// <summary>The frames of a raw uint8 RGB file (frame after frame).</summary>
    internal static List<RgbImage> Frames(string path, int count, int width, int height)
    {
        var rgb = File.ReadAllBytes(path);
        int frameBytes = width * height * 3;
        Assert.Equal(count * frameBytes, rgb.Length);
        return [.. Enumerable.Range(0, count).Select(f => new RgbImage(width, height, rgb.AsMemory(f * frameBytes, frameBytes)))];
    }

    /// <summary>Relative RMS of <paramref name="ours"/> against the row-major f32 file <paramref name="path"/>.</summary>
    internal static double RelativeRms(float[] ours, string path)
    {
        var raw = File.ReadAllBytes(path);
        Assert.Equal(ours.Length * sizeof(float), raw.Length);
        var expected = new float[ours.Length];
        Buffer.BlockCopy(raw, 0, expected, 0, raw.Length);
        double err = 0;
        double norm = 0;
        for (int i = 0; i < ours.Length; i++)
        {
            err += (ours[i] - expected[i]) * (double)(ours[i] - expected[i]);
            norm += expected[i] * (double)expected[i];
        }

        return Math.Sqrt(err / norm);
    }
}
