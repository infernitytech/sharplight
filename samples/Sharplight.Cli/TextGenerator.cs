using System.Diagnostics;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Samples;
using Sharplight.Templating;
using Sharplight.Vision;

namespace Sharplight.Cli;

/// <summary>
/// Generates text for a prompt (optionally with images) and streams it to the console with timing statistics. With speculative
/// decoding (<see cref="GenerationSettings.DraftTokens"/>) the text prompt runs through a one-slot <see cref="InferenceEngine"/>
/// whose decoder verifies the drafts.
/// </summary>
internal sealed class TextGenerator
{
    private const int SamplingSeed = 42;
    private const string NoChatTemplateMessage = "The model has no chat template.";

    private readonly LoadedModel _loaded;
    private readonly GenerationSettings _settings;

    public TextGenerator(LoadedModel loaded, GenerationSettings settings)
    {
        _loaded = loaded;
        _settings = settings;
    }

    public void Run(IReadOnlyList<RgbImage> images, TextWriter output, TextWriter log, CancellationToken cancellationToken)
    {
        if (_settings.DraftTokens > 0 && images.Count == 0)
        {
            RunSpeculative(output, log, cancellationToken);
            return;
        }

        using var vision = images.Count > 0 ? _loaded.Model.CreateVisionEncoder() : null;
        var generator = new Generator(_loaded.Session, _loaded.Model.Tokenizer, vision);
        var options = CreateOptions();

        foreach (var token in StartGeneration(generator, vision, images, options, output))
        {
            cancellationToken.ThrowIfCancellationRequested();
            output.Write(token.Text);
        }

        output.WriteLine();
        PrintStatistics(generator, images.Count, log);
    }

    private void RunSpeculative(TextWriter output, TextWriter log, CancellationToken cancellationToken)
    {
        var model = _loaded.Model;
        int drafts = _settings.DraftTokens;
        bool mtp = _settings.SpeculateMtp > 0;
        if (mtp && !model.HasDraftHead)
        {
            throw new SampleException("The model has no multi-token-prediction head (--speculate-mtp).");
        }

        int[] prompt;
        if (_settings.UseChatTemplate)
        {
            prompt = RenderChatPrompt(output);
        }
        else
        {
            output.Write(_settings.Prompt);
            prompt = model.Tokenizer.Encode(_settings.Prompt);
        }

        // One text-only slot (no vision / audio tower loaded) speculating with the model's draft head or n-gram drafts.
        using var engine = model.CreateEngine(new ChatModelOptions
        {
            Slots = 1,
            MtpDraftTokens = mtp ? drafts : 0,
            NgramDraftTokens = mtp ? 0 : drafts,
            RgbImage = false,
            AudioInput = false,
        });
        if (!engine.Speculates)
        {
            log.WriteLine("speculative decoding is not available for this model; decoding without it");
        }

        float temperature = _settings.Temperature;
        var request = new GenerationRequest
        {
            PromptTokens = prompt,
            MaxTokens = _settings.MaxNewTokens,
            Sampling = temperature <= 0 ? SamplingOptions.Greedy : new SamplingOptions { Temperature = temperature, Seed = SamplingSeed },
            ReasoningEffort = _settings.ReasoningEffort,
        };
        var sw = Stopwatch.StartNew();
        TimeSpan? firstToken = null;
        GenerationUsage usage = default;
        foreach (var chunk in engine.Submit(request, cancellationToken).ReadAllAsync(cancellationToken).ToBlockingEnumerable(cancellationToken))
        {
            firstToken ??= sw.Elapsed;
            output.Write(chunk.Text);
            if (chunk.Usage is { } u)
            {
                usage = u;
            }

            if (chunk.Failure is { } failure)
            {
                throw new SampleException(failure.Message);
            }
        }

        output.WriteLine();
        var total = sw.Elapsed;
        var prefill = firstToken ?? total;
        var m = engine.GetMetrics();
        double decodeSeconds = (total - prefill).TotalSeconds;
        log.WriteLine(
            $"prompt: {usage.PromptTokens} tok in {prefill.TotalMilliseconds:F0} ms ({usage.PromptTokens / Math.Max(1e-9, prefill.TotalSeconds):F1} tok/s)"
            + $" | generated: {usage.CompletionTokens} tok, {Math.Max(0, usage.CompletionTokens - 1) / Math.Max(1e-9, decodeSeconds):F2} tok/s"
            + $" | {(mtp ? "mtp" : "n-gram")} drafts: {m.AcceptedDraftTokens}/{m.DraftTokens} accepted ({m.DraftAcceptanceRate:P0})");
    }

    private TextGenerationOptions CreateOptions()
    {
        float temperature = _settings.Temperature;
        return new TextGenerationOptions
        {
            MaxTokens = _settings.MaxNewTokens,
            ReasoningEffort = _settings.ReasoningEffort,
            Sampling = temperature <= 0 ? SamplingOptions.Greedy : new SamplingOptions { Temperature = temperature, Seed = SamplingSeed },
        };
    }

    private IEnumerable<GeneratedToken> StartGeneration(Generator generator, VisionEncoder? vision, IReadOnlyList<RgbImage> images, TextGenerationOptions options, TextWriter output)
    {
        if (images.Count > 0)
        {
            return generator.Generate(RenderImageChat(_loaded, _settings, images.Count, vision!.ImageToken), images, options);
        }

        if (_settings.UseChatTemplate)
        {
            var promptIds = RenderChatPrompt(output);
            return generator.Generate(promptIds, options);
        }

        output.Write(_settings.Prompt);
        return generator.Generate(_settings.Prompt, options);
    }

    /// <summary>
    /// The model's chat template applied to one user message with images and the prompt, with the generation prompt. A template that takes
    /// string content only (Qwen2 chatml of MiniCPM-o 2.6 / MiniCPM-V 2.6, InternVL3) gets <paramref name="imageToken"/> in the text where the
    /// image parts were, as the serving path does (#136, #779).
    /// </summary>
    internal static string RenderImageChat(LoadedModel loaded, GenerationSettings settings, int imageCount, string imageToken)
    {
        // The template turns each image part into the model's placeholder tokens.
        var template = new ChatTemplate(RequireChatTemplate(loaded), bosToken: "", eosToken: "");
        var parts = Enumerable.Range(0, imageCount)
            .Select(_ => ChatContentPart.Image())
            .Append(ChatContentPart.FromText(settings.Prompt))
            .ToList();
        var context = new Dictionary<string, object?> { ["enable_thinking"] = settings.EnableThinking };
        var message = new ChatMessage("user", Parts: parts);
        return template.Render([template.TakesImageParts ? message : message.FlattenParts(imageToken)], addGenerationPrompt: true, context);
    }

    private int[] RenderChatPrompt(TextWriter output)
    {
        var rendered = RenderChat(_loaded, _settings.Prompt);
        output.WriteLine("--- rendered prompt ---");
        output.WriteLine(rendered);
        output.WriteLine("-----------------------");

        // The template emits the BOS token itself.
        return _loaded.Model.Tokenizer.Encode(rendered, addSpecial: false, parseSpecial: true);
    }

    /// <summary>The model's chat template applied to one user message, with the generation prompt.</summary>
    internal static string RenderChat(LoadedModel loaded, string prompt)
    {
        var tokenizer = loaded.Model.Tokenizer;
        string? TokenText(int? id) => id is { } tokenId ? tokenizer.TokenString(tokenId) : null;
        var template = new ChatTemplate(RequireChatTemplate(loaded), TokenText(tokenizer.BosId), TokenText(tokenizer.EosId));
        return template.Render([new ChatMessage("user", prompt)], addGenerationPrompt: true);
    }

    private static string RequireChatTemplate(LoadedModel loaded)
    {
        return loaded.Model.ChatTemplate ?? throw new SampleException(NoChatTemplateMessage);
    }

    private static void PrintStatistics(Generator generator, int imageCount, TextWriter log)
    {
        var stats = generator.LastStats!;
        log.WriteLine(
            $"prompt: {stats.PromptTokens} tok in {stats.PrefillTime.TotalMilliseconds:F0} ms ({stats.PrefillTokensPerSecond:F1} tok/s)"
            + $" | generated: {stats.GeneratedTokens} tok, {stats.DecodeTokensPerSecond:F2} tok/s");
        if (imageCount > 0)
        {
            log.WriteLine($"images: {imageCount} preprocessed and encoded in {generator.LastImageTime.TotalMilliseconds:F0} ms");
        }
    }
}
