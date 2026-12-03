using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Classification;
using Sharplight.Tasks;

namespace Sharplight.AspNetCore;

/// <summary>
/// Text classification over HTTP (there is no OpenAI convention for it; the shapes follow the transformers pipelines):
/// <list type="bullet">
/// <item><c>POST /v1/classify</c> (<see cref="ITextClassifier"/>): <c>{ "model", "input": string | string[], "text_pair": string | string[], "top_k",
/// "function_to_apply": "softmax" | "sigmoid" | "none", "truncate" }</c> returns per text its <c>labels</c>, best first.</item>
/// <item><c>POST /v1/classify/zero-shot</c> (<see cref="IZeroShotTextClassifier"/>): <c>{ "model", "input", "candidate_labels": string[],
/// "hypothesis_template", "multi_label", "truncate" }</c> returns the same shape over the candidates.</item>
/// <item><c>POST /v1/classify/tokens</c> (<see cref="ITokenClassifier"/>): <c>{ "model", "input", "aggregation_strategy": "none" | "simple" | "first" |
/// "average" | "max", "ignore_labels": string[] }</c> returns per text its <c>entities</c> (<c>entity_group</c>, or <c>entity</c> with strategy <c>none</c>,
/// with <c>score</c>, <c>word</c>, <c>start</c>, <c>end</c>, <c>index</c>).</item>
/// <item><c>POST /v1/classify/entities</c> (<see cref="IEntityExtractor"/>, zero-shot GLiNER models): <c>{ "model", "input", "labels": string[],
/// "threshold" (default 0.5), "flat_ner" (default true), "multi_label" }</c> returns per text its <c>entities</c> (<c>label</c>, <c>score</c>,
/// <c>text</c>, <c>start</c>, <c>end</c>; the <c>gliner</c> package's <c>predict_entities</c> fields).</item>
/// </list>
/// Responses are <c>{"object": "list", "model", "data": [{"index", ...}], "usage": {"prompt_tokens", "total_tokens"}}</c>. Classifiers are registered
/// with <c>services.AddSharplightTextClassifier(...)</c> and its siblings, or come from the server's <c>ModelHost</c> (task kinds
/// <c>text-classification</c>, <c>zero-shot-classification</c>, <c>token-classification</c>, <c>entity-extraction</c>) when <see cref="SharplightServerOptions.ServeHostModels"/> is on;
/// <c>MapSharplightServer</c> maps the endpoints (<see cref="SharplightEndpointOptions.Classification"/>).
/// </summary>
/// <example>
/// <code>
/// builder.Services.AddTextClassifier(o => { o.ModelPath = "distilbert-sst2"; o.Devices = [slot]; });
/// builder.Services.AddSharplightTextClassifier(provider.GetRequiredService&lt;ITextClassifier&gt;(), "sentiment");
/// var app = builder.Build();
/// app.MapSharplightServer();
/// // POST /v1/classify {"model": "sentiment", "input": ["I loved it"]}
/// // → {"object": "list", "model": "sentiment", "data": [{"index": 0, "labels": [{"label": "POSITIVE", "score": 0.99, "logit": 4.1, "index": 1}, ...]}],
/// //    "usage": {"prompt_tokens": 5, "total_tokens": 5}}
/// </code>
/// </example>
internal static class ClassificationApi
{
    extension(IEndpointRouteBuilder routes)
    {
        /// <summary>
        /// Maps <c>/v1/classify</c>, <c>/v1/classify/zero-shot</c>, <c>/v1/classify/tokens</c> and <c>/v1/classify/entities</c> for the registered classifiers, and for the host's
        /// when the server serves its models (<see cref="SharplightServerOptions.ServeHostModels"/>); a route is skipped when it has neither.
        /// </summary>
        /// <returns>The route builder.</returns>
        internal IEndpointRouteBuilder MapSharplightClassification()
        {
            ArgumentNullException.ThrowIfNull(routes);
            bool host = HostTaskModels.Enabled(routes.ServiceProvider);
            var models = routes.ServiceProvider.GetService<ClassificationApiOptions>() ?? new ClassificationApiOptions();
            if (host || models.TextClassifiers.Count > 0)
            {
                routes.MapPost("/v1/classify", http => Handle(http, () => Classify(http, models)));
            }

            if (host || models.ZeroShotClassifiers.Count > 0)
            {
                routes.MapPost("/v1/classify/zero-shot", http => Handle(http, () => ClassifyZeroShot(http, models)));
            }

            if (host || models.TokenClassifiers.Count > 0)
            {
                routes.MapPost("/v1/classify/tokens", http => Handle(http, () => ClassifyTokens(http, models)));
            }

            if (host || models.EntityExtractors.Count > 0)
            {
                routes.MapPost("/v1/classify/entities", http => Handle(http, () => ExtractEntities(http, models)));
            }

            return routes;
        }
    }

    internal static async Task Handle(HttpContext http, Func<Task> body)
    {
        try
        {
            await body();
        }
        catch (ApiException ex)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (ArgumentException ex)
        {
            string? code = ex.Message.Contains("at most") ? "context_length_exceeded" : null;
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message, code);
        }
        catch (NotSupportedException ex)
        {
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message);
        }
    }

    // ---- /v1/classify -------------------------------------------------------------------------------------------------

    private static async Task Classify(HttpContext http, ClassificationApiOptions models)
    {
        using var document = await HttpJson.ReadBodyAsync(http, models.MaxRequestBodyBytes);
        var body = RequireObject(document);
        var texts = Texts(body, "input", models.MaxInputs, required: true)!;
        var pairs = Texts(body, "text_pair", models.MaxInputs, required: false);
        if (pairs is not null && pairs.Count != texts.Count)
        {
            throw ApiException.BadRequest($"'text_pair' has {pairs.Count} items; 'input' has {texts.Count} (one pair text per input is needed).", "text_pair");
        }

        int? topK = body.Int("top_k");
        if (topK is < 1)
        {
            throw ApiException.BadRequest("'top_k' must be at least 1 (leave it out for every label).", "top_k");
        }

        var options = new TextClassificationOptions
        {
            TopK = topK ?? 0,
            Scoring = Scoring(body),
            Truncate = body.Bool("truncate") ?? true,
        };
        using var leased = await Pick(http, body.Str("model"), models.TextClassifiers, models.DefaultTextClassifier, "text classification");
        var results = pairs is null
            ? await leased.Client.ClassifyAsync(texts, options, http.RequestAborted)
            : await leased.Client.ClassifyPairsAsync(texts, pairs, options, http.RequestAborted);
        await WriteLabels(http, leased.Name, results);
    }

    private static ClassifierScoring Scoring(JsonElement body)
        => body.Str("function_to_apply")?.ToLowerInvariant() switch
        {
            null => ClassifierScoring.Auto,
            "softmax" => ClassifierScoring.Softmax,
            "sigmoid" => ClassifierScoring.Sigmoid,
            "none" => ClassifierScoring.None,
            _ => throw ApiException.BadRequest("'function_to_apply' must be \"softmax\", \"sigmoid\" or \"none\".", "function_to_apply"),
        };

    // ---- /v1/classify/zero-shot ---------------------------------------------------------------------------------------

    private static async Task ClassifyZeroShot(HttpContext http, ClassificationApiOptions models)
    {
        using var document = await HttpJson.ReadBodyAsync(http, models.MaxRequestBodyBytes);
        var body = RequireObject(document);
        var texts = Texts(body, "input", models.MaxInputs, required: true)!;
        var labels = CandidateLabels(body, models.MaxCandidateLabels);
        string template = body.Str("hypothesis_template") ?? ZeroShotClassificationOptions.DefaultHypothesisTemplate;
        if (!template.Contains("{}", StringComparison.Ordinal))
        {
            throw ApiException.BadRequest("'hypothesis_template' must contain \"{}\", where the candidate label goes.", "hypothesis_template");
        }

        var options = new ZeroShotClassificationOptions
        {
            HypothesisTemplate = template,
            MultiLabel = body.Bool("multi_label") ?? false,
            Truncate = body.Bool("truncate") ?? true,
        };
        using var leased = await Pick(http, body.Str("model"), models.ZeroShotClassifiers, models.DefaultZeroShotClassifier, "zero-shot classification");
        var results = await leased.Client.ClassifyAsync(texts, labels, options, http.RequestAborted);
        await WriteLabels(http, leased.Name, results);
    }

    private static List<string> CandidateLabels(JsonElement body, int max, string field = "candidate_labels")
    {
        string Shape = $"'{field}' must be a non-empty array of non-empty strings.";
        if (body.Get(field) is not { ValueKind: JsonValueKind.Array } array)
        {
            throw ApiException.BadRequest($"'{field}' is required. " + Shape, field);
        }

        int count = array.GetArrayLength();
        if (count == 0)
        {
            throw ApiException.BadRequest(Shape, field);
        }

        if (count > max)
        {
            throw ApiException.BadRequest($"'{field}' has {count} items; at most {max} are accepted.", field);
        }

        var labels = new List<string>(count);
        foreach (var item in array.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(item.GetString()))
            {
                throw ApiException.BadRequest(Shape, field);
            }

            labels.Add(item.GetString()!);
        }

        return labels;
    }

    private static async Task WriteLabels(HttpContext http, string model, IReadOnlyList<TextClassificationResult> results)
    {
        long tokens = results.Sum(result => (long)result.TokenCount);
        SharplightRequestFeature.Of(http)?.AddInput(tokens);
        var data = new JsonArray();
        for (int i = 0; i < results.Count; i++)
        {
            var labels = new JsonArray();
            foreach (var prediction in results[i].Predictions)
            {
                labels.Add((JsonNode)new JsonObject
                {
                    ["label"] = prediction.Label,
                    ["score"] = Finite(prediction.Score),
                    ["logit"] = Finite(prediction.Logit),
                    ["index"] = prediction.Index,
                });
            }

            data.Add((JsonNode)new JsonObject { ["index"] = i, ["labels"] = labels });
        }

        await HttpJson.WriteAsync(http, List(model, data, tokens));
    }

    // ---- /v1/classify/tokens ------------------------------------------------------------------------------------------

    private static async Task ClassifyTokens(HttpContext http, ClassificationApiOptions models)
    {
        using var document = await HttpJson.ReadBodyAsync(http, models.MaxRequestBodyBytes);
        var body = RequireObject(document);
        var texts = Texts(body, "input", models.MaxInputs, required: true)!;
        var aggregation = body.Str("aggregation_strategy")?.ToLowerInvariant() switch
        {
            null or "simple" => TokenAggregation.Simple,
            "none" => TokenAggregation.None,
            "first" => TokenAggregation.First,
            "average" => TokenAggregation.Average,
            "max" => TokenAggregation.Max,
            _ => throw ApiException.BadRequest("'aggregation_strategy' must be \"none\", \"simple\", \"first\", \"average\" or \"max\".", "aggregation_strategy"),
        };
        var options = new TokenClassificationOptions { Aggregation = aggregation };
        if (body.Get("ignore_labels") is { } ignore)
        {
            options = options with { IgnoreLabels = IgnoreLabels(ignore) };
        }

        using var leased = await Pick(http, body.Str("model"), models.TokenClassifiers, models.DefaultTokenClassifier, "token classification");
        var results = await leased.Client.ClassifyAsync(texts, options, http.RequestAborted);
        long tokens = results.Sum(result => (long)result.TokenCount);
        SharplightRequestFeature.Of(http)?.AddInput(tokens);
        string labelField = aggregation == TokenAggregation.None ? "entity" : "entity_group";
        var data = new JsonArray();
        for (int i = 0; i < results.Count; i++)
        {
            var entities = new JsonArray();
            foreach (var entity in results[i].Entities)
            {
                entities.Add((JsonNode)new JsonObject
                {
                    [labelField] = entity.Label,
                    ["score"] = Finite(entity.Score),
                    ["word"] = entity.Text,
                    ["start"] = entity.Start,
                    ["end"] = entity.End,
                    ["index"] = entity.TokenIndex,
                });
            }

            data.Add((JsonNode)new JsonObject { ["index"] = i, ["entities"] = entities });
        }

        await HttpJson.WriteAsync(http, List(leased.Name, data, tokens));
    }

    // ---- /v1/classify/entities -----------------------------------------------------------------------------------------

    private static async Task ExtractEntities(HttpContext http, ClassificationApiOptions models)
    {
        using var document = await HttpJson.ReadBodyAsync(http, models.MaxRequestBodyBytes);
        var body = RequireObject(document);
        var texts = Texts(body, "input", models.MaxInputs, required: true)!;
        var labels = CandidateLabels(body, models.MaxCandidateLabels, "labels");
        var options = new EntityExtractionOptions { Flat = body.Bool("flat_ner") ?? true, MultiLabel = body.Bool("multi_label") ?? false };
        if (body.Get("threshold") is { } threshold)
        {
            if (threshold.ValueKind != JsonValueKind.Number || threshold.GetDouble() is < 0 or > 1)
            {
                throw ApiException.BadRequest("'threshold' must be a number from 0 to 1.", "threshold");
            }

            options = options with { Threshold = (float)threshold.GetDouble() };
        }

        using var leased = await Pick(http, body.Str("model"), models.EntityExtractors, models.DefaultEntityExtractor, "entity extraction");
        if (labels.Count > leased.Client.MaxEntityTypes)
        {
            throw ApiException.BadRequest($"'labels' has {labels.Count} items; the model takes at most {leased.Client.MaxEntityTypes}.", "labels");
        }

        IReadOnlyList<EntityExtractionResult> results;
        try
        {
            results = await leased.Client.ExtractAsync(texts, labels, options, http.RequestAborted);
        }
        catch (ArgumentException ex)
        {
            throw ApiException.BadRequest(ex.Message, "labels");
        }

        long tokens = results.Sum(result => (long)result.TokenCount);
        SharplightRequestFeature.Of(http)?.AddInput(tokens);
        var data = new JsonArray();
        for (int i = 0; i < results.Count; i++)
        {
            var entities = new JsonArray();
            foreach (var entity in results[i].Entities)
            {
                entities.Add((JsonNode)new JsonObject
                {
                    ["label"] = entity.Label,
                    ["score"] = Finite(entity.Score),
                    ["text"] = entity.Text,
                    ["start"] = entity.Start,
                    ["end"] = entity.End,
                });
            }

            data.Add((JsonNode)new JsonObject { ["index"] = i, ["entities"] = entities });
        }

        await HttpJson.WriteAsync(http, List(leased.Name, data, tokens));
    }

    private static string[] IgnoreLabels(JsonElement ignore)
    {
        const string Shape = "'ignore_labels' must be an array of strings.";
        if (ignore.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest(Shape, "ignore_labels");
        }

        return [.. ignore.EnumerateArray().Select(item => item.ValueKind == JsonValueKind.String ? item.GetString()! : throw ApiException.BadRequest(Shape, "ignore_labels"))];
    }

    // ---- shared -------------------------------------------------------------------------------------------------------

    internal static JsonObject List(string model, JsonArray data, long tokens) => new()
    {
        ["object"] = "list",
        ["model"] = model,
        ["data"] = data,
        ["usage"] = new JsonObject { ["prompt_tokens"] = tokens, ["total_tokens"] = tokens },
    };

    // JSON cannot carry NaN or infinity (a diverging model); they become null.
    internal static JsonNode? Finite(float value) => float.IsFinite(value) ? JsonValue.Create(value) : null;

    internal static JsonElement RequireObject(JsonDocument document)
        => document.RootElement.ValueKind == JsonValueKind.Object
            ? document.RootElement
            : throw ApiException.BadRequest("The request body must be a JSON object.");

    /// <summary>A string or a non-empty array of strings.</summary>
    private static List<string>? Texts(JsonElement body, string name, int max, bool required)
    {
        string shape = $"'{name}' must be a string or an array of strings.";
        if (body.Get(name) is not { } value)
        {
            return required ? throw ApiException.BadRequest($"'{name}' is required. " + shape, name) : null;
        }

        if (value.ValueKind == JsonValueKind.String)
        {
            return [value.GetString()!];
        }

        if (value.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest(shape, name);
        }

        int count = value.GetArrayLength();
        if (count == 0)
        {
            throw ApiException.BadRequest($"'{name}' must not be empty.", name);
        }

        if (count > max)
        {
            throw ApiException.BadRequest($"'{name}' has {count} items; at most {max} are accepted.", name);
        }

        return [.. value.EnumerateArray().Select(item => item.ValueKind == JsonValueKind.String ? item.GetString()! : throw ApiException.BadRequest(shape, name))];
    }

    /// <summary>
    /// The classifier a request names: a registered one, else a model of the server's host (leased until the response is written). A single
    /// registered classifier answers to any name.
    /// </summary>
    internal static async Task<Leased<T>> Pick<T>(HttpContext http, string? requested, Dictionary<string, T> registered, string? fallback, string what)
        where T : class, ITaskClient
    {
        if (requested is not null && registered.TryGetValue(requested, out var named))
        {
            await SharplightServerContext.AdmitAsync(http, requested);
            return new Leased<T>(named, null, requested);
        }

        if (await HostTaskModels.TryAcquireAsync<T>(http, requested, what) is { } hosted)
        {
            return new Leased<T>(hosted.Client, hosted.Lease, requested!);
        }

        if (registered.Count > 0 && (requested is null || registered.Count == 1))
        {
            string name = fallback is not null && registered.ContainsKey(fallback) ? fallback : registered.Keys.First();
            await SharplightServerContext.AdmitAsync(http, requested ?? name);
            return new Leased<T>(registered[name], null, requested ?? name);
        }

        string available = registered.Count > 0 ? $" (available: {string.Join(", ", registered.Keys)})" : "";
        throw new ApiException(404, "invalid_request_error", requested is null
            ? $"'model' is required: name the {what} model." : $"The {what} model '{requested}' does not exist{available}.", "model_not_found", "model");
    }

    internal readonly record struct Leased<T>(T Client, IDisposable? Lease, string Name) : IDisposable
    {
        public void Dispose() => Lease?.Dispose();
    }
}
