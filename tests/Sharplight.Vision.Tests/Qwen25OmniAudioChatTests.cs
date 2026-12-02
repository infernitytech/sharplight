using System.Text.Json;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Qwen2.5-Omni's thinker with audio (and image) input from the HF release (#869): the checkpoint folder imports as a chat model whose audio parts go through
/// the chunked Whisper tower (<c>whisper-chunked</c>), compared with transformers' <c>Qwen2_5OmniThinkerForConditionalGeneration</c> (CPU, float32 activations)
/// by <c>tests/Sharplight.Families.Tests/tools/qwen25_omni_reference.py</c>: prompt ids (chat template + processor expansion), TMRoPE positions
/// (<c>get_rope_index</c>), the audio tower's rows, greedy ids and every step's top-5 log-probabilities (teacher-forced on the same history while the ids
/// agree; a different id is accepted only at a reference near tie, after which the comparison stops). Tiny random checkpoint
/// <c>~/models/hf/tiny-random-qwen2_5-omni</c> with <c>reference/</c> (<c>make-tiny</c> from Qwen/Qwen2.5-Omni-3B's files; artifact
/// <c>models/tiny-random-qwen2_5-omni-issue-869.tar.gz</c>): an 11-s clip, a 44-s clip (three tower passes), a 2.3-s clip ending in a part-filled chunk,
/// and an image + audio turn. The real 3B release (<c>SHARPLIGHT_QWEN25_OMNI_DIR</c>, default <c>~/models/hf/Qwen2.5-Omni-3B</c>) with
/// <c>sharplight-reference/</c> (artifact <c>refs/qwen25-omni-3b-refs-issue-869.tar.gz</c>) and the 7B release (#965;
/// <c>SHARPLIGHT_QWEN25_OMNI_7B_DIR</c>, default <c>~/models/hf/Qwen2.5-Omni-7B</c>, artifact <c>refs/qwen25-omni-7b-refs-issue-965.tar.gz</c>).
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
    [InlineData("tiny", "audio")]
    [InlineData("tiny", "long")]
    [InlineData("tiny", "short")]
    [InlineData("tiny", "image_audio")]
    [InlineData("3B", "jfk")]
    [InlineData("3B", "jfk_long")]
    [InlineData("7B", "jfk")]
    [InlineData("7B", "jfk_long")]
    public async Task Chat_with_audio_matches_transformers(string size, string name)
    {
        bool real = size != "tiny";
        var (dir, refs) = Paths(size);
        string json = Path.Combine(refs, name + ".json");
        Assert.SkipUnless(File.Exists(json) && File.Exists(Path.Combine(dir, "config.json")), $"Qwen2.5-Omni {size} checkpoint or reference '{name}' not available");
        var ct = TestContext.Current.CancellationToken;
        var reference = JsonDocument.Parse(File.ReadAllText(json)).RootElement;
        int[] Ints(JsonElement e) => [.. e.EnumerateArray().Select(x => x.GetInt32())];
        var expectedIds = Ints(reference.GetProperty("prompt_ids"));
        var expectedPositions = reference.GetProperty("positions").EnumerateArray().Select(Ints).ToArray();
        var generated = Ints(reference.GetProperty("generated_ids"));
        var steps = reference.GetProperty("steps").EnumerateArray().ToArray();
        string? imageFile = reference.GetProperty("image").ValueKind == JsonValueKind.String ? reference.GetProperty("image").GetString() : null;

        using var model = LlmModel.Load(TestHost.Loader, dir, new LlmLoadOptions { Devices = [Env.Cpu()], ContextLength = 2048 });
        Assert.True(model.SupportsAudio);
        using var audio = model.CreateAudioPrompts();
        using var images = imageFile is null ? null : new ImagePrompts(model.CreateVisionEncoder(), model.Tokenizer, ownsEncoder: true);
        using var engine = new InferenceEngine(model.CreateBatchDecoder(slots: 1, mediaInput: true), model.Tokenizer);
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "qwen2.5-omni" }, images, audio);
        var wav = File.ReadAllBytes(Path.Combine(refs, name + ".wav"));
        var parts = new List<ChatPart> { ChatPart.FromText(reference.GetProperty("question").GetString()!) };
        if (imageFile is not null)
        {
            parts.Add(ChatPart.FromImage(new ImageData(File.ReadAllBytes(Path.Combine(refs, name + Path.GetExtension(imageFile))), "image/png", null)));
        }

        parts.Add(ChatPart.FromAudio(new AudioData(wav, "wav")));
        var chat = new ChatRequest { Messages = [new ChatTurn("user", Parts: parts)], Sampling = SamplingParams.GreedyDefault, MaxTokens = generated.Length };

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
        Console.Error.WriteLine($"Qwen2.5-Omni {size} {name}: audio rows {audioMedia.Content.Rows}, relative RMS {relRms:G3}");
        Assert.True(relRms < (real ? 2e-4 : 1e-5), $"audio rows relative RMS {relRms}");

        // Greedy ids with each step's top-5 log-probabilities.
        var result = await engine.Submit(request with
        {
            MaxTokens = generated.Length, StopAtEog = false, Logprobs = true, TopLogprobs = 5, Sampling = SamplingParams.GreedyDefault,
        }, ct).CompleteAsync(ct);
        Assert.Null(result.Error);
        var ids = result.Logprobs.Select(l => l.TokenId).ToArray();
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
                if (alternatives.FirstOrDefault(t => t.TokenId == topIds[k]) is { Token: not null } alt)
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
        Assert.True(worstLogprob < (real ? 0.05 : 2e-3), $"top-5 log-probabilities differ by up to {worstLogprob}");
    }
}
