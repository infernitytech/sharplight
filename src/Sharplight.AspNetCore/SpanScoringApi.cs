using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Scoring;

namespace Sharplight.AspNetCore;

/// <summary>
/// Span scoring over HTTP (<see cref="ISpanScorer"/>, decision models such as Clef and vLLM Decision 2.0): <c>POST /v1/score/spans</c> with
/// <c>{ "model", "segments": [segment, ...] }</c> (one prompt) or <c>{ "model", "prompts": [[segment, ...], ...] }</c> (several prompts, one
/// forward pass each), and <c>"parse_special_tokens"</c> (default true). A segment is <c>{ "text", "role": "text" | "question" | "option",
/// "kind": "binary" | "choice" | "score" }</c> (<c>kind</c> only for questions, default <c>choice</c>; <c>noul</c>, llama.cpp's name, is accepted for
/// <c>binary</c>), or a plain string (a <c>text</c> segment). The segments are the prompt in the model's prompt format, each tokenized on its own;
/// an option belongs to the last question before it, or to the first question after it when it comes before any question.
/// The response is <c>{"object": "list", "model", "data": [{"index", "options": [{"index", "question", "score", "probability"}],
/// "questions": [{"index", "kind", "best", "probability"}]}], "usage": {"prompt_tokens", "total_tokens"}}</c>: per option its raw score and its
/// probability among the options of its question (<see cref="SpanScoringResult.Probabilities"/>), per question its best option.
/// The route is not <c>/v1/score</c>: vLLM's <c>/v1/score</c> scores text pairs with cross-encoders, a different request.
/// Scorers are registered with <c>services.AddSharplightSpanScorer(...)</c> or come from the server's <c>ModelHost</c> (task kind
/// <c>span-scoring</c>) when <see cref="SharplightServerOptions.ServeHostModels"/> is on; <c>MapSharplightServer</c> maps the endpoint
/// (<see cref="SharplightEndpointOptions.SpanScoring"/>).
/// </summary>
/// <example>
/// <code>
/// builder.Services.AddSpanScorer(o => { o.ModelPath = "Decision-2.0-Kai-0.6B.gguf"; o.Devices = [slot]; });
/// builder.Services.AddSharplightSpanScorer(provider.GetRequiredService&lt;ISpanScorer&gt;(), "decision");
/// var app = builder.Build();
/// app.MapSharplightServer();
/// // POST /v1/score/spans {"model": "decision", "segments": ["Ticket: the app crashes.\nOptions:",
/// //     {"text": "\n&lt;option&gt;mobile&lt;/option&gt;", "role": "option"}, {"text": "\n&lt;option&gt;billing&lt;/option&gt;", "role": "option"},
/// //     {"text": "\nWhich team?\nDecision:", "role": "question", "kind": "choice"}]}
/// // → {"object": "list", "model": "decision", "data": [{"index": 0,
/// //      "options": [{"index": 0, "question": 0, "score": 3.2, "probability": 0.97}, {"index": 1, "question": 0, "score": -0.3, "probability": 0.03}],
/// //      "questions": [{"index": 0, "kind": "choice", "best": 0, "probability": 0.97}]}], "usage": {"prompt_tokens": 31, "total_tokens": 31}}
/// </code>
/// </example>
internal static class SpanScoringApi
{
    private const string What = "span scoring";

    extension(IEndpointRouteBuilder routes)
    {
        /// <summary>
        /// Maps <c>/v1/score/spans</c> for the registered span scorers, and for the host's when the server serves its models
        /// (<see cref="SharplightServerOptions.ServeHostModels"/>); skipped when there are neither.
        /// </summary>
        /// <returns>The route builder.</returns>
        internal IEndpointRouteBuilder MapSharplightSpanScoring()
        {
            ArgumentNullException.ThrowIfNull(routes);
            bool host = HostTaskModels.Enabled(routes.ServiceProvider);
            var models = routes.ServiceProvider.GetService<SpanScoringApiOptions>() ?? new SpanScoringApiOptions();
            if (host || models.SpanScorers.Count > 0)
            {
                routes.MapPost("/v1/score/spans", http => ApiRequestGuard.HandleWithContextLimit(http, () => Score(http, models)));
            }

            return routes;
        }
    }

    private static async Task Score(HttpContext http, SpanScoringApiOptions models)
    {
        using var document = await HttpJson.ReadBodyAsync(http, models.MaxRequestBodyBytes);
        var body = ClassificationApi.RequireObject(document);
        var (prompts, field) = Prompts(body, models);
        var options = new SpanScoringOptions { ParseSpecialTokens = body.Bool("parse_special_tokens") ?? true };
        using var leased = await ClassificationApi.Pick(http, body.Str("model"), models.SpanScorers, models.DefaultSpanScorer, What);
        var scorer = leased.Client;
        for (int p = 0; p < prompts.Count; p++)
        {
            CheckLimits(prompts[p], scorer, Param(field, prompts.Count, p));
        }

        var data = new JsonArray();
        long tokens = 0;
        for (int p = 0; p < prompts.Count; p++)
        {
            SpanScoringResult result;
            try
            {
                result = await scorer.ScoreAsync(prompts[p], options, http.RequestAborted);
            }
            catch (ArgumentException ex)
            {
                string? code = ex.Message.Contains("at most", StringComparison.Ordinal) ? "context_length_exceeded" : null;
                throw new ApiException(400, "invalid_request_error", ex.Message, code, Param(field, prompts.Count, p));
            }

            tokens += result.TokenCount;
            data.Add((JsonNode)Prompt(p, prompts[p], result));
        }

        SharplightRequestFeature.Of(http)?.AddInput(tokens);
        await HttpJson.WriteAsync(http, ClassificationApi.List(leased.Name, data, tokens));
    }

    private static string Param(string field, int count, int prompt) => field == "prompts" && count > 1 ? $"prompts[{prompt}]" : field;

    private static JsonObject Prompt(int index, IReadOnlyList<PromptSegment> segments, SpanScoringResult result)
    {
        var probabilities = result.Probabilities();
        var options = new JsonArray();
        for (int i = 0; i < result.Scores.Count; i++)
        {
            options.Add((JsonNode)new JsonObject
            {
                ["index"] = i,
                ["question"] = result.OptionQuestions[i],
                ["score"] = ClassificationApi.Finite(result.Scores[i]),
                ["probability"] = ClassificationApi.Finite(probabilities[i]),
            });
        }

        var questions = new JsonArray();
        int q = 0;
        foreach (var segment in segments)
        {
            if (segment.Role != PromptSegmentRole.Question)
            {
                continue;
            }

            int best = result.Best(q);
            questions.Add((JsonNode)new JsonObject
            {
                ["index"] = q,
                ["kind"] = KindName(segment.Kind),
                ["best"] = best,
                ["probability"] = best >= 0 ? ClassificationApi.Finite(probabilities[best]) : null,
            });
            q++;
        }

        return new JsonObject { ["index"] = index, ["options"] = options, ["questions"] = questions };
    }

    private static string KindName(QuestionKind kind) => kind switch
    {
        QuestionKind.Binary => "binary",
        QuestionKind.Score => "score",
        _ => "choice",
    };

    /// <summary>The prompts of the request (<c>segments</c> or <c>prompts</c>) and the field they came from.</summary>
    private static (List<List<PromptSegment>> Prompts, string Field) Prompts(JsonElement body, SpanScoringApiOptions models)
    {
        var single = body.Get("segments");
        var many = body.Get("prompts");
        if (single is not null && many is not null)
        {
            throw ApiException.BadRequest("Give either 'segments' (one prompt) or 'prompts' (several), not both.", "prompts");
        }

        if (single is { } segments)
        {
            return ([Segments(segments, "segments", models.MaxSegments)], "segments");
        }

        if (many is not { ValueKind: JsonValueKind.Array } array)
        {
            throw ApiException.BadRequest(many is null
                ? "'segments' (the prompt as an array of segments) or 'prompts' (an array of such arrays) is required."
                : "'prompts' must be an array of prompts, each an array of segments.", many is null ? "segments" : "prompts");
        }

        int count = array.GetArrayLength();
        if (count == 0)
        {
            throw ApiException.BadRequest("'prompts' must not be empty.", "prompts");
        }

        if (count > models.MaxPrompts)
        {
            throw ApiException.BadRequest($"'prompts' has {count} items; at most {models.MaxPrompts} are accepted.", "prompts");
        }

        var prompts = new List<List<PromptSegment>>(count);
        int p = 0;
        foreach (var prompt in array.EnumerateArray())
        {
            prompts.Add(Segments(prompt, count > 1 ? $"prompts[{p}]" : "prompts", models.MaxSegments));
            p++;
        }

        return (prompts, "prompts");
    }

    private static List<PromptSegment> Segments(JsonElement value, string param, int max)
    {
        if (value.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest($"'{param}' must be an array of segments ({{\"text\", \"role\", \"kind\"}} objects or strings).", param);
        }

        int count = value.GetArrayLength();
        if (count == 0)
        {
            throw ApiException.BadRequest($"'{param}' must not be empty.", param);
        }

        if (count > max)
        {
            throw ApiException.BadRequest($"'{param}' has {count} segments; at most {max} are accepted.", param);
        }

        var segments = new List<PromptSegment>(count);
        int i = 0;
        foreach (var item in value.EnumerateArray())
        {
            segments.Add(Segment(item, param, i));
            i++;
        }

        CheckStructure(segments, param);
        return segments;
    }

    private static PromptSegment Segment(JsonElement item, string param, int index)
    {
        if (item.ValueKind == JsonValueKind.String)
        {
            return new PromptSegment(item.GetString()!);
        }

        if (item.ValueKind != JsonValueKind.Object || item.Get("text") is not { ValueKind: JsonValueKind.String } text)
        {
            throw ApiException.BadRequest($"Segment {index} of '{param}' must be a string or an object with a string 'text'.", param);
        }

        var role = item.Get("role") switch
        {
            null => PromptSegmentRole.Text,
            { ValueKind: JsonValueKind.String } r => r.GetString()!.ToLowerInvariant() switch
            {
                "text" => PromptSegmentRole.Text,
                "question" => PromptSegmentRole.Question,
                "option" => PromptSegmentRole.Option,
                _ => throw ApiException.BadRequest($"Segment {index} of '{param}': 'role' must be \"text\", \"question\" or \"option\".", param),
            },
            _ => throw ApiException.BadRequest($"Segment {index} of '{param}': 'role' must be \"text\", \"question\" or \"option\".", param),
        };
        var kind = item.Get("kind") switch
        {
            null => QuestionKind.Choice,
            { ValueKind: JsonValueKind.String } k => k.GetString()!.ToLowerInvariant() switch
            {
                "binary" or "noul" => QuestionKind.Binary,
                "choice" => QuestionKind.Choice,
                "score" => QuestionKind.Score,
                _ => throw ApiException.BadRequest($"Segment {index} of '{param}': 'kind' must be \"binary\", \"choice\" or \"score\".", param),
            },
            _ => throw ApiException.BadRequest($"Segment {index} of '{param}': 'kind' must be \"binary\", \"choice\" or \"score\".", param),
        };
        if (role != PromptSegmentRole.Text && text.GetString()!.Length == 0)
        {
            throw ApiException.BadRequest($"Segment {index} of '{param}' is an empty {role.ToString().ToLowerInvariant()}; question and option segments need text.", param);
        }

        return new PromptSegment(text.GetString()!, role, kind);
    }

    /// <summary>
    /// At least one question and one option, and an option for every question (the association rule of <see cref="ISpanScorer.ScoreAsync"/>: the
    /// last question before an option, else the first after it).
    /// </summary>
    private static void CheckStructure(List<PromptSegment> segments, string param)
    {
        var optionCounts = new List<int>();
        int pending = 0;
        foreach (var segment in segments)
        {
            if (segment.Role == PromptSegmentRole.Question)
            {
                optionCounts.Add(pending);
                pending = 0;
            }
            else if (segment.Role == PromptSegmentRole.Option)
            {
                if (optionCounts.Count == 0)
                {
                    pending++;
                }
                else
                {
                    optionCounts[^1]++;
                }
            }
        }

        if (optionCounts.Count == 0)
        {
            throw ApiException.BadRequest($"'{param}' has no question segment; a prompt needs at least one question and its options.", param);
        }

        int empty = optionCounts.IndexOf(0);
        if (empty >= 0)
        {
            throw ApiException.BadRequest($"Question {empty} of '{param}' has no option segment.", param);
        }
    }

    private static void CheckLimits(List<PromptSegment> segments, ISpanScorer scorer, string param)
    {
        int questions = segments.Count(s => s.Role == PromptSegmentRole.Question);
        int options = segments.Count(s => s.Role == PromptSegmentRole.Option);
        if (questions > scorer.MaxQuestions)
        {
            throw ApiException.BadRequest($"'{param}' has {questions} questions; the model takes at most {scorer.MaxQuestions} per prompt.", param);
        }

        if (options > scorer.MaxOptions)
        {
            throw ApiException.BadRequest($"'{param}' has {options} options; the model takes at most {scorer.MaxOptions} per prompt.", param);
        }
    }
}
