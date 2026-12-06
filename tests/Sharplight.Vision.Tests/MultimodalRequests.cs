using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;

namespace Sharplight.Vision.Tests;

/// <summary>Image prompts on the single-sequence paths: a generator over a session, and generation requests through an engine.</summary>
internal static class MultimodalRequests
{
    /// <summary>The single-sequence path: a generator over a fresh session (multimodal with the vision encoder for image prompts).</summary>
    internal static int[] SessionGreedy(LlmModel model, VisionEncoder vision, string prompt, RgbImage? image, int count, bool stopAtEog = false)
    {
        using var session = model.CreateSession(image is null ? WellKnown.DecodeGraph : WellKnown.DecodeMultimodalGraph);
        var generator = new Generator(session, model.Tokenizer, vision);
        var options = new TextGenerationOptions { MaxTokens = count, Sampling = SamplingOptions.Greedy, StopAtEog = stopAtEog };
        var tokens = image is null ? generator.Generate(prompt, options) : generator.Generate(prompt, [image], options);
        return [.. tokens.Where(t => t.Id >= 0).Select(t => t.Id)];
    }

    /// <summary>A greedy request of <paramref name="prompt"/> with <paramref name="image"/> (when not null).</summary>
    internal static GenerationRequest Request(LlmModel model, ImagePrompts images, string prompt, RgbImage? image, int count, bool stopAtEog = false)
    {
        var request = new GenerationRequest
        {
            PromptTokens = model.Tokenizer.Encode(prompt, addSpecial: true, parseSpecial: true),
            MaxTokens = count, StopAtEog = stopAtEog, Logprobs = true, Sampling = SamplingOptions.Greedy,
        };
        return image is null ? request : images.WithImages(request, [image]);
    }

    /// <summary>Runs the requests through <paramref name="engine"/> and returns each one's greedy ids and usage.</summary>
    internal static async Task<(int[] Ids, GenerationUsage Usage)[]> Run(IGenerationEngine engine, IEnumerable<GenerationRequest> requests, CancellationToken ct)
    {
        var handles = requests.Select(r => engine.Submit(r, ct)).ToList();
        var results = await Task.WhenAll(handles.Select(h => h.CompleteAsync(ct)));
        foreach (var r in results)
        {
            Assert.Null(r.Failure);
        }

        return [.. results.Select(r => (r.Logprobs.Select(l => l.Id).ToArray(), r.Usage))];
    }
}
