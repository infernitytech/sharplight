using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Scoring;

namespace Sharplight.AspNetCore;

/// <summary>
/// Typed decisions over HTTP in llama.cpp's shape (llama-server's "TypeSafe-compatible System One API"): <c>POST /v1/systemone</c> with
/// <c>{ "model", "state", "questions": { id: { "type": "choice" | "score" | "noul", "instructions", "criteria" } } }</c>. The state and the
/// instructions are text or JSON values (given to the model as compact JSON with sorted keys); <c>criteria</c> maps each option of a choice to
/// its description (or null), lists the 2 to 10 levels of a score lowest first, or describes "true" / "false" of a noul (yes/no) question.
/// The prompts are rendered in the model's own format (<see cref="DecisionPrompts"/>: Clef decides all questions in one prompt, Decision 2.0
/// one prompt per question). The response is <c>{"model", "answers": {id: {"type", "choice", "probabilities", "confidence"} |
/// {"type", "score", "legend", "probabilities", "confidence"} | {"type", "noul"}}, "usage": {"input_tokens", "output_tokens": 0}}</c>, answers in
/// request order and probabilities in the order the model scores the options. Errors: 400 for an invalid request, 501 for a model that is not a
/// decision model and for media (<c>files</c> / <c>images</c>), which are not supported. The probabilities are not calibrated (temperature 1,
/// no score biases). Models are the span scorers of <see cref="SpanScoringApi"/> (<c>AddSharplightSpanScorer</c> or the host's
/// <c>span-scoring</c> task models); <see cref="SharplightEndpointOptions.Decisions"/> switches the route.
/// </summary>
/// <example>
/// <code>
/// // POST /v1/systemone {"model": "decision", "state": "Customer message: I was charged twice.",
/// //   "questions": {"route": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "payments", "shipping": null}},
/// //                 "angry": {"type": "noul", "instructions": "Is the customer angry?"}}}
/// // → {"model": "decision", "answers": {"route": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.93, "shipping": 0.07},
/// //      "confidence": 0.86}, "angry": {"type": "noul", "noul": 0.41}}, "usage": {"input_tokens": 212, "output_tokens": 0}}
/// </code>
/// </example>
internal static class DecisionApi
{
    private const string What = "decision";

    extension(IEndpointRouteBuilder routes)
    {
        /// <summary>
        /// Maps <c>/v1/systemone</c> for the registered span scorers, and for the host's when the server serves its models; skipped when there are neither.
        /// </summary>
        /// <returns>The route builder.</returns>
        internal IEndpointRouteBuilder MapSharplightDecisions()
        {
            ArgumentNullException.ThrowIfNull(routes);
            bool host = HostTaskModels.Enabled(routes.ServiceProvider);
            var models = routes.ServiceProvider.GetService<SpanScoringApiOptions>() ?? new SpanScoringApiOptions();
            if (host || models.SpanScorers.Count > 0)
            {
                routes.MapPost("/v1/systemone", http => ClassificationApi.Handle(http, () => Decide(http, models)));
            }

            return routes;
        }
    }

    private static async Task Decide(HttpContext http, SpanScoringApiOptions models)
    {
        using var document = await HttpJson.ReadBodyAsync(http, models.MaxRequestBodyBytes);
        var body = ClassificationApi.RequireObject(document);
        foreach (string media in (string[])["files", "images", "videos"])
        {
            if (body.Get(media) is { } m && !(m.ValueKind == JsonValueKind.Array && m.GetArrayLength() == 0))
            {
                throw new ApiException(501, "not_supported_error", $"'{media}' is not supported: the decision models answer about text only.", "media_not_supported", media);
            }
        }

        var request = Parse(body);
        string? requested = body.Str("model");
        ClassificationApi.Leased<ISpanScorer> leased;
        try
        {
            leased = await ClassificationApi.Pick(http, requested, models.SpanScorers, models.DefaultSpanScorer, What);
        }
        catch (ApiException ex) when (ex.Status == 404 && requested is not null && http.RequestServices.GetService<SharplightServerContext>() is { } ctx
            && ctx.Host.Contains(requested))
        {
            throw NotDecisionModel(requested);
        }

        using (leased)
        {
            var scorer = leased.Client;
            if (scorer.DecisionFormat is not { } format)
            {
                throw NotDecisionModel(leased.Name);
            }

            DecisionResult result;
            try
            {
                result = await scorer.DecideAsync(request, format, cancellationToken: http.RequestAborted);
            }
            catch (ArgumentException ex)
            {
                string? code = ex.Message.Contains("at most", StringComparison.Ordinal) ? "context_length_exceeded" : null;
                throw new ApiException(400, "invalid_request_error", ex.Message, code, ParamOf(ex.Message));
            }

            SharplightRequestFeature.Of(http)?.AddInput(result.InputTokens);
            var answers = new JsonObject();
            foreach (var answer in result.Answers)
            {
                answers[answer.Id] = Answer(answer);
            }

            await HttpJson.WriteAsync(http, new JsonObject
            {
                ["model"] = leased.Name,
                ["answers"] = answers,
                ["usage"] = new JsonObject { ["input_tokens"] = result.InputTokens, ["output_tokens"] = 0 },
            });
        }
    }

    private static ApiException NotDecisionModel(string name)
        => new(501, "not_supported_error", $"The model '{name}' is not a decision model.", "model_not_supported", "model");

    private static string? ParamOf(string message)
    {
        if (message.StartsWith("questions.", StringComparison.Ordinal) && message.IndexOf(':', StringComparison.Ordinal) is > 0 and var colon)
        {
            return message[..colon];
        }

        return message.StartsWith("\"state\"", StringComparison.Ordinal) ? "state" : message.StartsWith("\"questions\"", StringComparison.Ordinal) ? "questions" : null;
    }

    private static JsonObject Answer(DecisionAnswer answer)
    {
        var o = new JsonObject { ["type"] = DecisionPrompts.KindName(answer.Kind) };
        if (answer.Kind == QuestionKind.Binary)
        {
            o["noul"] = answer.ProbabilityTrue;
            return o;
        }

        var probabilities = new JsonObject();
        foreach (var (key, p) in answer.Probabilities)
        {
            probabilities[key] = p;
        }

        if (answer.Kind == QuestionKind.Choice)
        {
            o["choice"] = answer.Choice;
            o["probabilities"] = probabilities;
            o["confidence"] = answer.Confidence;
            return o;
        }

        var legend = new JsonObject();
        foreach (var level in answer.Legend ?? [])
        {
            legend[level.Key] = level.Description?.DeepClone();
        }

        o["score"] = answer.Score;
        o["legend"] = legend;
        o["probabilities"] = probabilities;
        o["confidence"] = answer.Confidence;
        return o;
    }

    /// <summary>The typed request; the rules of the prompt format are checked by <see cref="DecisionPrompts.Validate"/>.</summary>
    private static DecisionRequest Parse(JsonElement body)
    {
        var state = body.Get("state") is { } s ? JsonNode.Parse(s.GetRawText()) : null;
        if (state is null)
        {
            throw ApiException.BadRequest("\"state\" must be provided.", "state");
        }

        if (body.Get("questions") is not { ValueKind: JsonValueKind.Object } questionsElement || !questionsElement.EnumerateObject().Any())
        {
            throw ApiException.BadRequest("\"questions\" must be a non-empty object.", "questions");
        }

        var questions = new List<DecisionQuestion>();
        var ids = new HashSet<string>(StringComparer.Ordinal);
        foreach (var property in questionsElement.EnumerateObject())
        {
            string id = property.Name;
            string param = $"questions.{id}";
            ApiException Error(string message) => ApiException.BadRequest($"{param}: {message}", param);
            if (!ids.Add(id))
            {
                throw Error("the id is given twice.");
            }

            var q = property.Value;
            if (q.ValueKind != JsonValueKind.Object)
            {
                throw Error("must be an object.");
            }

            var instructions = q.Get("instructions") is { } i ? JsonNode.Parse(i.GetRawText()) : null;
            var criteria = q.Get("criteria");
            switch (q.Str("type"))
            {
                case "choice":
                    if (criteria is not { ValueKind: JsonValueKind.Object } choices)
                    {
                        throw Error("\"criteria\" must be a non-empty object.");
                    }

                    questions.Add(DecisionQuestion.Choice(id, instructions, choices.EnumerateObject().Select(Option)));
                    break;
                case "score":
                    if (criteria is not { ValueKind: JsonValueKind.Array } levels)
                    {
                        throw Error($"\"criteria\" must be an array of 2 to {DecisionPrompts.MaxScoreLevels} levels.");
                    }

                    questions.Add(DecisionQuestion.Score(id, instructions, levels.EnumerateArray().Select(Node)));
                    break;
                case "noul":
                    if (criteria is { } c && c.ValueKind != JsonValueKind.Object)
                    {
                        throw Error("\"criteria\" must be an object.");
                    }

                    questions.Add(DecisionQuestion.Binary(id, instructions, criteria is { } described ? described.EnumerateObject().Select(Option) : []));
                    break;
                default:
                    throw Error("\"type\" must be one of: choice, score, noul.");
            }
        }

        return new DecisionRequest(state, questions);
    }

    private static DecisionOption Option(JsonProperty p) => new(p.Name, Node(p.Value));

    private static JsonNode? Node(JsonElement e) => e.ValueKind == JsonValueKind.Null ? null : JsonNode.Parse(e.GetRawText());
}
