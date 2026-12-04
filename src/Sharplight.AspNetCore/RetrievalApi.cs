using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Embeddings;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.AspNetCore;

/// <summary>
/// Retrieval endpoints: OpenAI-compatible <c>POST /v1/embeddings</c> and Cohere / Jina-compatible <c>POST /v1/rerank</c> (also
/// <c>/v2/rerank</c>, <c>/rerank</c>). Models are registered with <c>services.AddSharplightTextEmbedder(...)</c> /
/// <c>services.AddSharplightTextReranker(...)</c>; <c>MapSharplightServer</c> maps these endpoints (<see cref="SharplightEndpointOptions.Retrieval"/>) when any is registered or
/// the host's models are served.
/// <para><c>/v1/embeddings</c> also serves sparse (SPLADE, <see cref="ISparseEmbedder"/>) models, whose embeddings are
/// <c>{"indices": [...], "values": [...]}</c> objects (Qdrant's sparse vector shape; <c>encoding_format</c> <c>"sparse"</c>), and multi-vector
/// (ColBERT, <see cref="IMultiVectorEmbedder"/>) models, whose embeddings are arrays of per-token vectors (<c>input_type</c> <c>query</c> /
/// <c>document</c>; page images for visual models, <see cref="IVisualDocumentEmbedder"/>). <c>POST /v1/multi-vector</c> is Jina's multi-vector API for the latter (<c>embeddings</c> per item).</para>
/// </summary>
/// <example>
/// <code>
/// var load = TaskLoadOptions.ForKind(ModelKinds.TextEmbedding);   // the encoder defaults; then set what differs
/// load.ModelPath = "bge-small-en-v1.5.slm";
/// load.Devices = [slot];
/// using var model = TaskModel.Load(loader, load);
/// using var embedder = provider.Create&lt;ITextEmbedder&gt;(model);   // the TaskClientProvider
/// builder.Services.AddSharplightTextEmbedder(embedder, name: "bge-small");
/// var app = builder.Build();
/// app.UseSharplightServer();
/// app.MapSharplightServer();   // POST /v1/embeddings with {"model": "bge-small", "input": ["text"]}
/// </code>
/// </example>
internal static class RetrievalApi
{
    extension(IEndpointRouteBuilder routes)
    {
        /// <summary>
        /// Maps <c>/v1/embeddings</c> and the rerank routes when embedding / rerank models are registered, either directly
        /// (<c>AddSharplightTextEmbedder</c>, <c>AddSharplightTextReranker</c>) or as models of kind <c>Embedding</c> / <c>Reranker</c> of the server's
        /// <see cref="Llm.Serving.Hosting.ModelHost"/> (e.g. through Sharplight.Hosting); nothing when there are none.
        /// </summary>
        internal IEndpointRouteBuilder MapSharplightRetrieval()
        {
            var models = routes.ServiceProvider.GetService<RetrievalApiOptions>() ?? new RetrievalApiOptions();
            var context = routes.ServiceProvider.GetService<SharplightServerContext>();
            var host = context?.Host;
            bool dynamic = context?.Options.ServeHostModels ?? false;
            bool HostHas(HostedModelKind kind) => host?.List().Any(model => model.Kind == kind) ?? false;
            if (dynamic || models.Embedders.Count + models.SparseEmbedders.Count + models.MultiVectorEmbedders.Count > 0 || HostHas(HostedModelKind.Embedding))
            {
                routes.MapPost("/v1/embeddings", http => Handle(http, () => Embeddings(http, models, multiVectorRoute: false)));
                routes.MapPost("/v1/multi-vector", http => Handle(http, () => Embeddings(http, models, multiVectorRoute: true)));
            }
            if (dynamic || models.Rerankers.Count > 0 || HostHas(HostedModelKind.Reranker))
            {
                foreach (var path in new[] { "/v1/rerank", "/v2/rerank", "/rerank" })
                {
                    routes.MapPost(path, http => Handle(http, () => Rerank(http, models)));
                }
            }
            return routes;
        }
    }

    /// <summary>Errors become API error bodies even when the host did not add <c>UseSharplight</c>.</summary>
    private static async Task Handle(HttpContext http, Func<Task> body)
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

    /// <summary>
    /// The model a retrieval request names: a directly registered one, else a model of the server's host (leased until the response is
    /// written), within the request's aliases when its context has them. A single directly registered model answers to any name.
    /// </summary>
    private static async Task<(T Model, IDisposable? Lease, string Name)> PickAsync<T>(HttpContext http, Dictionary<string, T> all, string? requested,
        string? fallback, string kind, HostedModelKind hostKind, Func<LoadedModel, T?> extract)
        where T : class
    {
        var ctx = http.RequestServices.GetService<SharplightServerContext>();
        bool anthropic = ApiErrors.IsAnthropic(http);
        if (SharplightServerContext.Aliases(http, out var defaultModel) is { } aliases)
        {
            string? alias = requested ?? defaultModel ?? aliases.FirstOrDefault(entry => all.ContainsKey(entry.Value) || ctx?.Host.Get(entry.Value)?.Kind == hostKind).Key;
            if (alias is null || !aliases.TryGetValue(alias, out var target))
            {
                throw ApiException.ModelNotFound($"The {kind} model '{alias}' does not exist.", anthropic);
            }

            if (all.TryGetValue(target, out var registered))
            {
                await SharplightServerContext.AdmitAsync(http, alias);
                return (registered, null, alias);
            }

            return await FromHostAsync(http, ctx, alias, hostKind, kind, extract);
        }

        if (requested is not null && all.TryGetValue(requested, out var named))
        {
            await SharplightServerContext.AdmitAsync(http, requested);
            return (named, null, requested);
        }

        if (ctx is not null && (requested is null ? all.Count == 0 && ctx.DefaultName(hostKind) is not null : ctx.Host.Contains(requested) && ctx.IsServed(requested)))
        {
            return await FromHostAsync(http, ctx, requested, hostKind, kind, extract);
        }

        // A single model answers to any name (clients often hard-code e.g. "text-embedding-3-small").
        if (all.Count > 0 && (requested is null || all.Count == 1))
        {
            var name = fallback ?? all.Keys.First();
            await SharplightServerContext.AdmitAsync(http, requested ?? name);
            return (all[name], null, requested ?? name);
        }

        throw ApiException.ModelNotFound($"The {kind} model '{requested}' does not exist.", anthropic);
    }

    private static async Task<(T Model, IDisposable? Lease, string Name)> FromHostAsync<T>(HttpContext http, SharplightServerContext? ctx, string? name,
        HostedModelKind hostKind, string kind, Func<LoadedModel, T?> extract)
        where T : class
    {
        if (ctx is null)
        {
            throw ApiException.ModelNotFound($"The {kind} model '{name}' does not exist.", ApiErrors.IsAnthropic(http));
        }

        var lease = await ctx.AcquireAsync(http, name, hostKind);
        var model = extract(lease.As<LoadedModel>());
        if (model is null)
        {
            lease.Dispose();
            throw ApiException.ModelNotFound($"The model '{lease.Name}' is not a {kind} model.", ApiErrors.IsAnthropic(http));
        }

        return (model, lease, SharplightServerContext.ResponseName(http, lease));
    }

    // ---- /v1/embeddings -----------------------------------------------------------------------------------------------

    private static async Task Embeddings(HttpContext http, RetrievalApiOptions models, bool multiVectorRoute)
    {
        using var doc = await HttpJson.ReadBodyAsync(http, models.MaxRequestBodyBytes);
        var b = doc.RootElement;
        string? requested = b.Str("model");
        var all = new Dictionary<string, ITaskClient>(StringComparer.Ordinal);
        foreach (var (key, client) in models.MultiVectorEmbedders)
        {
            all[key] = client;
        }

        if (!multiVectorRoute)
        {
            foreach (var (key, client) in models.SparseEmbedders)
            {
                all[key] = client;
            }

            foreach (var (key, client) in models.Embedders)
            {
                all[key] = client;
            }
        }

        if (multiVectorRoute && requested is not null && (models.Embedders.ContainsKey(requested) || models.SparseEmbedders.ContainsKey(requested)))
        {
            throw ApiException.ModelNotFound($"The model '{requested}' is not a multi-vector embedding model.", ApiErrors.IsAnthropic(http));
        }

        string? fallback = models.DefaultEmbedder is { } preferred && all.ContainsKey(preferred) ? preferred : null;
        var (model, lease, name) = await PickAsync(http, all, requested, fallback, multiVectorRoute ? "multi-vector embedding" : "embedding",
            HostedModelKind.Embedding, loaded => loaded is ITaskClientModel task
                ? multiVectorRoute
                    ? task.FindClient<IMultiVectorEmbedder>()
                    : (ITaskClient?)task.FindClient<ITextEmbedder>() ?? (ITaskClient?)task.FindClient<ISparseEmbedder>() ?? task.FindClient<IMultiVectorEmbedder>()
                : null);
        using var held = lease;
        var response = model switch
        {
            ITextEmbedder dense => await DenseEmbeddings(http, b, dense, models),
            ISparseEmbedder sparse => await SparseEmbeddings(http, b, sparse, models),
            IMultiVectorEmbedder multi => await MultiVectorEmbeddings(http, b, multi, models, multiVectorRoute),
            _ => throw ApiException.ModelNotFound($"The model '{name}' is not an embedding model.", ApiErrors.IsAnthropic(http)),
        };
        response["model"] = name;
        await HttpJson.WriteAsync(http, response);
    }

    private static async Task<JsonObject> DenseEmbeddings(HttpContext http, JsonElement b, ITextEmbedder model, RetrievalApiOptions models)
    {
        string format = b.Str("encoding_format") ?? "float";
        if (format is not ("float" or "base64"))
        {
            throw ApiException.BadRequest(format == "sparse"
                ? "'encoding_format' \"sparse\" needs a sparse (SPLADE) model; this one gives dense vectors (\"float\" or \"base64\")."
                : "'encoding_format' must be \"float\" or \"base64\".", "encoding_format");
        }

        int? dims = b.Int("dimensions");
        if (dims is int d && (d < 1 || d > model.Dimensions))
        {
            throw ApiException.BadRequest($"'dimensions' must be between 1 and {model.Dimensions}.", "dimensions");
        }

        var (inputType, prompt) = ResolvePrompt(b, model);
        var options = new TextEmbeddingOptions { InputType = inputType, Prompt = prompt, Dimensions = dims, Truncate = b.Bool("truncate") ?? models.TruncateByDefault };

        var (texts, tokens) = ParseInput(b, models.MaxInputs);
        // The JSON is written from the result's pooled block; disposing returns the block once the response body exists.
        using var result = texts is not null
            ? await model.EmbedAsync(texts, options, http.RequestAborted)
            : await model.EmbedTokensAsync(tokens!, options, http.RequestAborted);
        SharplightRequestFeature.Of(http)?.AddInput(result.TotalTokens);
        return List(EmbeddingData(result.Embeddings, format == "base64"), result.TotalTokens);
    }

    /// <summary>
    /// A sparse (SPLADE) model's embeddings: <c>{"indices": [...], "values": [...]}</c> per input (vocabulary ids ascending), the shape of
    /// Qdrant's sparse vectors (Milvus takes it as <c>dict(zip(indices, values))</c>, Vespa as the cells of a mapped tensor). Extensions:
    /// <c>max_entries</c> keeps only the largest weights, <c>return_tokens</c> adds each index's vocabulary text as <c>tokens</c>, <c>input_type</c>
    /// <c>query</c> encodes queries (<see cref="SparseEmbeddingOptions.InputType"/>: query prompts, inference-free query weights).
    /// </summary>
    private static async Task<JsonObject> SparseEmbeddings(HttpContext http, JsonElement b, ISparseEmbedder model, RetrievalApiOptions models)
    {
        string format = b.Str("encoding_format") ?? "sparse";
        if (format != "sparse")
        {
            throw ApiException.BadRequest($"The model gives sparse embeddings: 'encoding_format' must be \"sparse\" or left out (got \"{format}\").", "encoding_format");
        }

        if (b.Int("dimensions") is not null)
        {
            throw ApiException.BadRequest("'dimensions' is not supported by sparse embedding models (use 'max_entries' to prune).", "dimensions");
        }

        int? maxEntries = b.Int("max_entries");
        if (maxEntries is < 1)
        {
            throw ApiException.BadRequest("'max_entries' must be at least 1.", "max_entries");
        }

        bool returnTokens = b.Bool("return_tokens") ?? false;
        var texts = TextInputs(b, models.MaxInputs);
        var options = new SparseEmbeddingOptions { Truncate = b.Bool("truncate") ?? models.TruncateByDefault, MaxEntries = maxEntries, InputType = InputType(b) };
        var result = await model.EmbedAsync(texts, options, http.RequestAborted);
        SharplightRequestFeature.Of(http)?.AddInput(result.TotalTokens);
        var data = new JsonArray();
        for (int i = 0; i < result.Embeddings.Count; i++)
        {
            var vector = result.Embeddings[i];
            var embedding = new JsonObject
            {
                ["indices"] = new JsonArray([.. vector.Indices.ToArray().Select(x => (JsonNode)JsonValue.Create(x))]),
                ["values"] = new JsonArray([.. vector.Values.ToArray().Select(x => (JsonNode)JsonValue.Create(x))]),
            };
            var item = new JsonObject { ["object"] = "embedding", ["index"] = i, ["embedding"] = embedding };
            if (returnTokens)
            {
                item["tokens"] = new JsonArray([.. vector.Indices.ToArray().Select(x => (JsonNode?)JsonValue.Create(model.Tokenizer.TokenString(x)))]);
            }

            data.Add((JsonNode)item);
        }

        return List(data, result.TotalTokens);
    }

    /// <summary>
    /// What <c>input_type</c> asks for: queries (<c>query</c>, <c>search_query</c>, <c>retrieval.query</c>) or documents (<c>document</c>,
    /// <c>passage</c>, <c>search_document</c>, <c>retrieval.passage</c>); null when it is left out.
    /// </summary>
    private static EmbeddingInputType? InputType(JsonElement b) => ParseInputType(b.Str("input_type")) is var (known, type) && known
        ? type
        : throw ApiException.BadRequest($"'input_type' must be \"query\" or \"document\" (got \"{b.Str("input_type")}\").", "input_type");

    /// <summary>Whether <paramref name="value"/> is a known <c>input_type</c> (or absent), and the input type it names.</summary>
    private static (bool Known, EmbeddingInputType? Type) ParseInputType(string? value) => value switch
    {
        null => (true, null),
        "document" or "passage" or "search_document" or "retrieval.passage" => (true, EmbeddingInputType.Document),
        "query" or "search_query" or "retrieval.query" => (true, EmbeddingInputType.Query),
        _ => (false, null),
    };

    /// <summary>
    /// A multi-vector (ColBERT) model's embeddings: per input an array of its token vectors (<c>"float"</c>) or of their base64 little-endian
    /// float32 encodings (<c>"base64"</c>; Jina's <c>embedding_type</c> is read too). <c>input_type</c> <c>query</c> (also <c>search_query</c>,
    /// <c>retrieval.query</c>) encodes queries (marker, [MASK] expansion), anything document-like or nothing encodes documents. Inputs are cut
    /// to the model's lengths unless <c>truncate</c> is false. Visual document models (ColPali, <see cref="IVisualDocumentEmbedder"/>) also take
    /// page images as <c>{"image": "data URL or base64"}</c> items. On <c>/v1/multi-vector</c> (Jina) the field is <c>embeddings</c>.
    /// </summary>
    private static async Task<JsonObject> MultiVectorEmbeddings(HttpContext http, JsonElement b, IMultiVectorEmbedder model, RetrievalApiOptions models, bool jina)
    {
        string format = b.Str("encoding_format") ?? b.Str("embedding_type") ?? "float";
        if (format is not ("float" or "base64"))
        {
            throw ApiException.BadRequest("'encoding_format' must be \"float\" or \"base64\" for a multi-vector model.", b.Get("encoding_format") is null ? "embedding_type" : "encoding_format");
        }

        if (b.Int("dimensions") is int d && d != model.Dimensions)
        {
            throw ApiException.BadRequest($"'dimensions' must be {model.Dimensions} (the model's token vector length) when given.", "dimensions");
        }

        var inputType = InputType(b);
        var inputs = MultiVectorInputs.Parse(b, model, models, inputType == EmbeddingInputType.Query,
            http.RequestServices.GetService<IImageDecoder>());
        var options = new MultiVectorEmbeddingOptions { InputType = inputType, Truncate = b.Bool("truncate") ?? true };
        using var result = await inputs.EmbedAsync(model, models, options, http.RequestAborted);
        SharplightRequestFeature.Of(http)?.AddInput(result.TotalTokens);
        var data = new JsonArray();
        for (int i = 0; i < result.Embeddings.Count; i++)
        {
            var embedding = result.Embeddings[i];
            var vectors = new JsonArray();
            for (int row = 0; row < embedding.Count; row++)
            {
                var vector = embedding.Vector(row);
                vectors.Add(format == "base64" ? JsonValue.Create(Convert.ToBase64String(MemoryMarshal.AsBytes(vector))) : FloatArray(vector));
            }

            data.Add((JsonNode)new JsonObject { ["object"] = jina ? "embeddings" : "embedding", ["index"] = i, [jina ? "embeddings" : "embedding"] = vectors });
        }

        return List(data, result.TotalTokens);
    }

    private static JsonObject List(JsonArray data, int tokens) => new()
    {
        ["object"] = "list",
        ["data"] = data,
        ["model"] = null,
        ["usage"] = new JsonObject { ["prompt_tokens"] = tokens, ["total_tokens"] = tokens },
    };

    /// <summary><c>input</c> as texts (a string or an array of strings); sparse models tokenize themselves, so token ids are refused.</summary>
    private static List<string> TextInputs(JsonElement b, int maxInputs)
    {
        var (texts, _) = ParseInput(b, maxInputs);
        return texts ?? throw ApiException.BadRequest("Token-id inputs are not supported by sparse embedding models; send text.", "input");
    }

    /// <summary>
    /// The prompt of a dense embedding request: <c>prompt_name</c> names one of the model's prompts; else <c>input_type</c> (Cohere / Jina /
    /// Voyage style) selects the model's query or document prompt (<see cref="TextEmbeddingOptions.InputType"/>), or names another prompt of
    /// the model (e.g. <c>classification</c>); an <c>input_type</c> the model has no prompt for embeds the input as is.
    /// </summary>
    private static (EmbeddingInputType? InputType, string? Prompt) ResolvePrompt(JsonElement body, ITextEmbedder model)
    {
        string? prompt = body.Str("prompt_name");
        if (prompt is not null)
        {
            return model.Prompts.ContainsKey(prompt)
                ? (null, prompt)
                : throw ApiException.BadRequest($"The model has no prompt named '{prompt}' (available: {string.Join(", ", model.Prompts.Keys)}).", "prompt_name");
        }

        string? inputType = body.Str("input_type");
        var (known, type) = ParseInputType(inputType);
        return known ? (type, null) : (null, model.Prompts.ContainsKey(inputType!) ? inputType : null);
    }

    private static JsonArray EmbeddingData(IReadOnlyList<ReadOnlyMemory<float>> vectors, bool base64)
    {
        var data = new JsonArray();
        for (int i = 0; i < vectors.Count; i++)
        {
            var vector = vectors[i];
            JsonNode embedding = base64
                ? JsonValue.Create(Convert.ToBase64String(MemoryMarshal.AsBytes(vector.Span)))
                : FloatArray(vector.Span);
            data.Add((JsonNode)new JsonObject { ["object"] = "embedding", ["index"] = i, ["embedding"] = embedding });
        }

        return data;
    }

    // A JSON array of the floats, read straight from the (pooled) vector without an intermediate array.
    private static JsonArray FloatArray(ReadOnlySpan<float> vector)
    {
        var array = new JsonArray();
        foreach (float x in vector)
        {
            array.Add((JsonNode)JsonValue.Create(x));
        }

        return array;
    }

    /// <summary>OpenAI's <c>input</c>: a string, an array of strings, an array of token ids or an array of token-id arrays.</summary>
    private static (List<string>? Texts, List<IReadOnlyList<int>>? Tokens) ParseInput(JsonElement b, int maxInputs)
    {
        const string Shape = "'input' must be a string, an array of strings, an array of token ids or an array of token-id arrays.";
        if (b.Get("input") is not { } input)
        {
            throw ApiException.BadRequest("'input' is required.", "input");
        }

        if (input.ValueKind == JsonValueKind.String)
        {
            return ([input.GetString()!], null);
        }

        if (IsImage(input) || (input.ValueKind == JsonValueKind.Array && input.EnumerateArray().Any(IsImage)))
        {
            throw ApiException.BadRequest("The model takes no image inputs (only visual document models such as ColPali do); send text.", "input");
        }

        if (input.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest(Shape, "input");
        }

        int n = input.GetArrayLength();
        if (n == 0)
        {
            throw ApiException.BadRequest("'input' must not be empty.", "input");
        }

        var first = input[0];
        if (first.ValueKind == JsonValueKind.Number)
        {
            return (null, [Ids(input)]);
        }

        if (n > maxInputs)
        {
            throw ApiException.BadRequest($"'input' has {n} items; at most {maxInputs} are accepted.", "input");
        }

        if (first.ValueKind == JsonValueKind.String)
        {
            return ([.. input.EnumerateArray().Select(e => e.ValueKind == JsonValueKind.String ? e.GetString()! : throw ApiException.BadRequest(Shape, "input"))], null);
        }

        if (first.ValueKind == JsonValueKind.Array)
        {
            return (null, [.. input.EnumerateArray().Select(e => e.ValueKind == JsonValueKind.Array ? Ids(e) : throw ApiException.BadRequest(Shape, "input"))]);
        }

        throw ApiException.BadRequest(Shape, "input");

        static bool IsImage(JsonElement e) => e.ValueKind == JsonValueKind.Object && e.Str("image") is not null;

        static IReadOnlyList<int> Ids(JsonElement a)
        {
            if (a.GetArrayLength() == 0)
            {
                throw ApiException.BadRequest("A token-id input must not be empty.", "input");
            }

            return [.. a.EnumerateArray().Select(e => e.ValueKind == JsonValueKind.Number && e.TryGetInt32(out int id) ? id : throw ApiException.BadRequest(Shape, "input"))];
        }
    }

    /// <summary>Cohere v1 / Jina accept <c>{ "text": ... }</c> objects as documents next to plain strings.</summary>
    private static List<string> ParseDocuments(JsonElement documents)
    {
        return [.. documents.EnumerateArray().Select(e => e.ValueKind switch
        {
            JsonValueKind.String => e.GetString()!,
            JsonValueKind.Object when e.Str("text") is { } text => text,
            _ => throw ApiException.BadRequest("Each document must be a string or an object with a \"text\" string.", "documents"),
        })];
    }

    /// <summary>The <paramref name="topN"/> best documents, highest score first (ties keep input order).</summary>
    private static JsonArray RankedResults(IReadOnlyList<float> scores, List<string> docs, int topN, bool returnDocuments)
    {
        var order = Enumerable.Range(0, docs.Count).OrderByDescending(i => scores[i]).ThenBy(i => i).Take(topN);
        var results = new JsonArray();
        foreach (int i in order)
        {
            var result = new JsonObject { ["index"] = i, ["relevance_score"] = scores[i] };
            if (returnDocuments)
            {
                result["document"] = new JsonObject { ["text"] = docs[i] };
            }

            results.Add((JsonNode)result);
        }

        return results;
    }

    // ---- /v1/rerank ---------------------------------------------------------------------------------------------------

    private static async Task Rerank(HttpContext http, RetrievalApiOptions models)
    {
        using var doc = await HttpJson.ReadBodyAsync(http, models.MaxRequestBodyBytes);
        var b = doc.RootElement;
        string? requested = b.Str("model");
        var (model, lease, name) = await PickAsync(http, models.Rerankers, requested, models.DefaultReranker, "rerank", HostedModelKind.Reranker,
            loaded => (loaded as ITaskClientModel)?.FindClient<ITextReranker>());
        using var held = lease;
        string query = b.Str("query") ?? throw ApiException.BadRequest("'query' is required and must be a string.", "query");
        if (b.Get("documents") is not { ValueKind: JsonValueKind.Array } docsEl)
        {
            throw ApiException.BadRequest("'documents' is required and must be an array.", "documents");
        }
        var docs = ParseDocuments(docsEl);
        if (docs.Count > models.MaxInputs)
        {
            throw ApiException.BadRequest($"'documents' has {docs.Count} items; at most {models.MaxInputs} are accepted.", "documents");
        }

        int topN = b.Int("top_n") ?? docs.Count;
        if (topN < 1)
        {
            throw ApiException.BadRequest("'top_n' must be at least 1.", "top_n");
        }

        bool returnDocuments = b.Bool("return_documents") ?? false;
        var options = new TextRerankingOptions { Instruction = b.Str("instruction"), Truncate = b.Bool("truncate") ?? true };

        var result = docs.Count == 0 ? new TextRerankingResult([], [], []) : await model.RerankAsync(query, docs, options, http.RequestAborted);
        SharplightRequestFeature.Of(http)?.AddInput(result.TotalTokens);
        var results = RankedResults(result.Scores, docs, topN, returnDocuments);
        await HttpJson.WriteAsync(http, new JsonObject
        {
            ["id"] = Guid.NewGuid().ToString(),
            ["model"] = name,
            ["results"] = results,
            ["usage"] = new JsonObject { ["prompt_tokens"] = result.TotalTokens, ["total_tokens"] = result.TotalTokens },
            ["meta"] = new JsonObject
            {
                ["billed_units"] = new JsonObject { ["search_units"] = 1 },
                ["tokens"] = new JsonObject { ["input_tokens"] = result.TotalTokens, ["output_tokens"] = 0 },
            },
        });
    }
}
