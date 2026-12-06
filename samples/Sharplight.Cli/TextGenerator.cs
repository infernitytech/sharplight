using System.Diagnostics;
using Sharplight.Cli.Diagnostics;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Samples;
using Sharplight.Templating;

namespace Sharplight.Cli;

/// <summary>
/// Generates text for a text prompt through a one-request <see cref="IGenerationEngine"/> (text only: no vision or audio tower) and streams it to the
/// console with timing statistics; with speculative decoding (<see cref="GenerationSettings.DraftTokens"/>) its decoder verifies the drafts.
/// Prompts with images, recordings or videos go through <see cref="MediaChat"/>.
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

    public void Run(TextWriter output, TextWriter log, CancellationToken cancellationToken)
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
            prompt = model.Tokenizer.Encode(_settings.Prompt, addSpecial: true, parseSpecial: true);
        }

        // One text-only session (no vision / audio tower loaded), speculating with the model's draft head or n-gram drafts when asked to.
        using var engine = model.CreateEngine(new ChatModelOptions
        {
            MaxConcurrentRequests = 1,
            MtpDraftTokens = mtp ? drafts : 0,
            NgramDraftTokens = mtp ? 0 : drafts,
            RgbImage = false,
            AudioInput = false,
        });
        if (drafts > 0 && !engine.Speculates)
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
        double decodeSeconds = (total - prefill).TotalSeconds;
        string statistics = $"prompt: {usage.PromptTokens} tok in {prefill.TotalMilliseconds:F0} ms ({usage.PromptTokens / Math.Max(1e-9, prefill.TotalSeconds):F1} tok/s)"
            + $" | generated: {usage.CompletionTokens} tok, {Math.Max(0, usage.CompletionTokens - 1) / Math.Max(1e-9, decodeSeconds):F2} tok/s";
        if (drafts > 0)
        {
            var m = engine.GetMetrics();
            statistics += $" | {(mtp ? "mtp" : "n-gram")} drafts: {m.AcceptedDraftTokens}/{m.DraftTokens} accepted ({m.DraftAcceptanceRate:P0})";
        }

        log.WriteLine(statistics);
    }

    /// <summary>
    /// What <c>--trace</c> decodes: the chat template's text with images (<see cref="RenderImageChat"/>), the chat template's text
    /// (<c>--chat</c>, which emits BOS itself) or the plain prompt.
    /// </summary>
    public static GreedyTraceSettings TraceSettings(LoadedModel loaded, GenerationSettings settings, int imageCount)
    {
        return new GreedyTraceSettings(
            imageToken => imageToken is not null ? RenderImageChat(loaded, settings, imageCount, imageToken)
                : settings.UseChatTemplate ? RenderChat(loaded, settings.Prompt) : settings.Prompt,
            AddSpecialTokens: !settings.UseChatTemplate,
            settings.MaxNewTokens,
            settings.ReasoningEffort);
    }

    /// <summary>
    /// The model's chat template applied to one user message with images and the prompt, with the generation prompt. A template that takes
    /// string content only (Qwen2 chatml of MiniCPM-o 2.6 / MiniCPM-V 2.6, InternVL3) gets <paramref name="imageToken"/> in the text where the
    /// image parts were, as the serving path does (#136, #779).
    /// </summary>
    private static string RenderImageChat(LoadedModel loaded, GenerationSettings settings, int imageCount, string imageToken)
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
    private static string RenderChat(LoadedModel loaded, string prompt)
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
}
