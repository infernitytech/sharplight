using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.AspNetCore;

/// <summary>
/// ASP.NET Core integration: adds the cross-cutting middleware and maps the
/// OpenAI-compatible (<c>/v1/chat/completions</c>, <c>/v1/responses</c>, <c>/v1/completions</c>, <c>/v1/models</c>), Anthropic-compatible
/// (<c>/v1/messages</c>), embedding / rerank, audio, image, time-series, classification, admin, health and metrics endpoints. The models and
/// options are registered with <c>services.AddSharplightServer(...)</c>.
/// </summary>
/// <example>
/// A server over the models of Sharplight.Hosting's <c>ModelHost</c> (configured in <c>appsettings.json</c>):
/// <code>
/// var builder = WebApplication.CreateBuilder(args);
/// builder.Services.AddSharplight();
/// builder.Services.AddSharplightHosting(o => builder.Configuration.GetSection("sharplight").Bind(o));
/// builder.Services.AddSharplightServer(o => o.ApiKeys.Add("secret"));
///
/// var app = builder.Build();
/// app.UseSharplightServer();                          // CORS, API keys, error mapping
/// app.MapSharplightServer(o => o.Anthropic = false);   // health, metrics, admin, OpenAI API, task endpoints
/// app.Run();
/// </code>
/// </example>
public static class SharplightServerExtensions
{
    extension(IApplicationBuilder app)
    {
        /// <summary>
        /// Adds WebSocket support (the live <c>/v1/audio/conversation</c>), CORS handling, API-key authentication and the mapping of API errors (<see cref="ApiException"/>,
        /// <see cref="EngineException"/>) to JSON error bodies in front of the endpoints. Call it before
        /// <see cref="MapSharplightServer"/>; <c>/health</c> and <c>/metrics</c> stay open when API keys are configured.
        /// </summary>
        /// <exception cref="InvalidOperationException"><c>AddSharplightServer</c> was not called.</exception>
        public IApplicationBuilder UseSharplightServer()
        {
            var ctx = app.ApplicationServices.GetRequiredService<SharplightServerContext>();
            app.UseWebSockets();   // the live conversation endpoint (/v1/audio/conversation)
            app.Use((http, next) => HandleRequestAsync(ctx, http, next));
            return app;
        }
    }

    extension(IEndpointRouteBuilder routes)
    {
        /// <summary>
        /// Maps everything the <see cref="SharplightEndpointOptions"/> switch on: <c>/health</c>, <c>/metrics</c>, the admin endpoints, the OpenAI and the
        /// Anthropic API, and the task endpoints (embeddings and rerank, audio, images, time-series forecasting, classification) for the models
        /// registered with the <c>AddSharplight{Client}</c> methods or, with <see cref="SharplightServerOptions.ServeHostModels"/>, served from the host. The API endpoints run through the Sharplight
        /// request pipeline: authentication (<see cref="IApiKeyValidator"/>), per-request resolution (<see cref="IModelEndpointResolver"/>:
        /// models, defaults, tools, isolation scope), admission (<see cref="IRequestAdmission"/>), usage reporting
        /// (<see cref="IUsageObserver"/>, <see cref="SharplightServerMetrics"/>) and error mapping. Call it on a route group to
        /// serve the APIs under a prefix, several times with different <paramref name="configure"/> hooks for several endpoints or tenants.
        /// </summary>
        /// <param name="configure">Adjusts the <see cref="SharplightEndpointOptions"/> of this mapping, or <see langword="null"/>.</param>
        /// <returns>The route builder.</returns>
        /// <exception cref="InvalidOperationException"><c>AddSharplightServer</c> was not called.</exception>
        /// <example>
        /// <code>
        /// app.MapSharplightServer();                                        // the single-host default at the root
        /// app.MapGroup("/e/{endpoint}").MapSharplightServer(o =>            // per endpoint: own keys, models and defaults
        /// {
        ///     o.Operations = false;
        ///     o.Metrics = false;
        ///     o.Admin = false;
        ///     o.KeyValidator = endpointKeys;
        ///     o.Resolver = endpointResolver;
        /// });
        /// </code>
        /// </example>
        public IEndpointRouteBuilder MapSharplightServer(Action<SharplightEndpointOptions>? configure = null)
        {
            var ctx = routes.ServiceProvider.GetRequiredService<SharplightServerContext>();
            var endpoint = new SharplightEndpointOptions();
            configure?.Invoke(endpoint);
            if (endpoint.Operations)
            {
                routes.MapOperations();
            }

            if (endpoint.Metrics)
            {
                routes.MapMetrics();
            }

            if (endpoint.Admin)
            {
                routes.MapAdmin();
            }

            // Every API endpoint below goes through the request pipeline (wrapped after the handler is built).
            var pipeline = new SharplightRequestPipeline(routes.ServiceProvider, endpoint);
            var api = routes.MapGroup("");
            api.WithMetadata(SharplightApiEndpointMetadata.Instance);
            ((IEndpointConventionBuilder)api).Finally(builder =>
            {
                if (builder.RequestDelegate is { } inner)
                {
                    builder.RequestDelegate = pipeline.Wrap(inner);
                }
            });
            bool openAi = endpoint.OpenAi;
            bool anthropic = endpoint.Anthropic;
            if (openAi || anthropic)
            {
                api.MapModels(ctx, anthropic);
            }

            if (openAi)
            {
                api.MapOpenAi();
                api.MapOpenAiResponses();
            }

            if (anthropic)
            {
                api.MapAnthropic();
            }

            if (endpoint.Retrieval)
            {
                api.MapSharplightRetrieval();
            }

            if (endpoint.Audio)
            {
                api.MapSharplightAudio();
            }

            if (endpoint.Images)
            {
                api.MapSharplightImages();
            }

            if (endpoint.TimeSeries)
            {
                api.MapSharplightTimeSeries();
            }

            if (endpoint.Bio)
            {
                api.MapSharplightBio();
            }

            if (endpoint.Classification)
            {
                api.MapSharplightClassification();
            }

            if (endpoint.SpanScoring)
            {
                api.MapSharplightSpanScoring();
            }

            if (endpoint.Decisions)
            {
                api.MapSharplightDecisions();
            }

            return routes;
        }

        /// <summary>
        /// <c>GET /health</c> (status summary), <c>GET /health/live</c> (liveness: the process serves HTTP and needs no restart),
        /// <c>GET /health/ready</c> (readiness: not draining and a model resident, or with <c>?model=a,b</c> all named models resident; 503 otherwise, 404 for unknown names).
        /// </summary>
        internal IEndpointRouteBuilder MapOperations()
        {
            var ctx = routes.ServiceProvider.GetRequiredService<SharplightServerContext>();
            routes.MapGet("/health", http => WriteHealthAsync(ctx, http));
            routes.MapGet("/health/live", http => WriteLivenessAsync(ctx, http));
            routes.MapGet("/health/ready", http => WriteReadinessAsync(ctx, http));
            return routes;
        }

        /// <summary><c>GET /metrics</c>: the engine and host metrics in the Prometheus text format.</summary>
        internal IEndpointRouteBuilder MapMetrics()
        {
            var ctx = routes.ServiceProvider.GetRequiredService<SharplightServerContext>();
            routes.MapGet("/metrics", async http =>
            {
                http.Response.ContentType = "text/plain; version=0.0.4; charset=utf-8";
                var perModel = ctx.LoadedChatModels().Select(c => (c.Name, c.Instance.Engine.GetMetrics()));
                await http.Response.WriteAsync(Prometheus.Render([.. perModel]) + Prometheus.RenderHost(ctx.Host));
            });
            return routes;
        }

        /// <summary><c>GET /v1/models</c> and <c>/v1/models/{id}</c>, shared by the OpenAI and Anthropic APIs, listing what the request may see.</summary>
        internal void MapModels(SharplightServerContext ctx, bool anthropicApi)
        {
            routes.MapGet("/v1/models", async http =>
            {
                bool anthropic = ApiErrors.IsAnthropic(http) && anthropicApi;
                await HttpJson.WriteAsync(http, anthropic ? AnthropicApi.ModelList(ctx, http) : OpenAiApi.ModelList(ctx, http));
            });
            routes.MapGet("/v1/models/{id}", async http =>
            {
                bool anthropic = ApiErrors.IsAnthropic(http) && anthropicApi;
                string id = (string)http.Request.RouteValues["id"]!;
                if (ctx.FindModel(http, id) is not { } info)
                {
                    await ApiErrors.WriteAsync(http, 404, anthropic ? "not_found_error" : "invalid_request_error", $"The model '{id}' does not exist.", code: "model_not_found");
                    return;
                }

                if (anthropic)
                {
                    await HttpJson.WriteAsync(http, AnthropicApi.ModelObject(info));
                    return;
                }

                var decisions = OpenAiApi.DecisionModels(ctx, http);
                await HttpJson.WriteAsync(http, OpenAiApi.ModelObject(info, ctx.Host, decisions.ContainsKey(info.Name), decisions.GetValueOrDefault(info.Name)));
            });
        }
    }

    extension(SharplightServerContext ctx)
    {
        /// <summary>Loaded chat models and their instances.</summary>
        internal List<(string Name, IChatModel Instance)> LoadedChatModels()
            => [.. ctx.Host.LoadedInstances().Where(x => x.Instance is IChatModel).Select(x => (x.Name, (IChatModel)x.Instance))];
    }

    private static async Task HandleRequestAsync(SharplightServerContext ctx, HttpContext http, RequestDelegate next)
    {
        var options = ctx.Options;
        if (ApplyCors(options, http))
        {
            return;
        }

        var path = http.Request.Path.Value ?? "";
        bool open = path is "/health" or "/health/live" or "/health/ready" or "/metrics" || HttpMethods.IsOptions(http.Request.Method);
        // The API endpoints authenticate in their own pipeline (with the hooks of their MapSharplightServer call).
        bool pipeline = http.GetEndpoint()?.Metadata.GetMetadata<SharplightApiEndpointMetadata>() is not null;
        if (options.ApiKeys.Count > 0 && !open && !pipeline && !KeyIsValid(http, options.ApiKeys))
        {
            await ApiErrors.WriteAsync(http, 401, "authentication_error", "Invalid or missing API key.", code: "invalid_api_key");
            return;
        }

        try
        {
            await next(http);
        }
        catch (ApiException ex)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (EngineException ex)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (DeviceLostException ex) when (!http.Response.HasStarted)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (OperationCanceledException) when (http.RequestAborted.IsCancellationRequested)
        {
            // The client went away; there is nobody to answer.
        }
        catch (Exception ex) when (!http.Response.HasStarted)
        {
            await ApiErrors.WriteAsync(http, 500, "server_error", "Internal error: " + ex.Message);
        }
    }

    /// <summary>Adds the CORS response headers; returns true when the request was a preflight that is now fully answered.</summary>
    private static bool ApplyCors(SharplightServerOptions options, HttpContext http)
    {
        if (options.CorsOrigins.Count == 0 || http.Request.Headers.Origin.Count == 0)
        {
            return false;
        }

        string origin = http.Request.Headers.Origin!;
        bool anyOrigin = options.CorsOrigins.Contains("*");
        if (anyOrigin || options.CorsOrigins.Contains(origin, StringComparer.OrdinalIgnoreCase))
        {
            http.Response.Headers.AccessControlAllowOrigin = anyOrigin ? "*" : origin;
            http.Response.Headers.Vary = "Origin";
            http.Response.Headers.AccessControlExposeHeaders = "*";
        }

        if (!HttpMethods.IsOptions(http.Request.Method))
        {
            return false;
        }

        http.Response.Headers.AccessControlAllowMethods = "GET, POST, OPTIONS";
        http.Response.Headers.AccessControlAllowHeaders = http.Request.Headers.AccessControlRequestHeaders.Count > 0
            ? http.Request.Headers.AccessControlRequestHeaders
            : "*";
        http.Response.Headers.AccessControlMaxAge = "600";
        http.Response.StatusCode = StatusCodes.Status204NoContent;
        return true;
    }

    private static bool KeyIsValid(HttpContext http, IList<string> keys)
    {
        string? presented = Tenants.PresentedKey(http);

        if (presented is null)
        {
            return false;
        }

        var presentedBytes = Encoding.UTF8.GetBytes(presented);
        bool ok = false;
        foreach (var key in keys)
        {
            // Every key is compared (no early exit) so timing does not reveal which one matched.
            ok |= CryptographicOperations.FixedTimeEquals(presentedBytes, Encoding.UTF8.GetBytes(key));
        }

        return ok;
    }

    /// <summary>
    /// Liveness: 200 <c>alive</c>, or 503 <c>restart_required</c> once a device was lost in a way the driver does not recover from within the
    /// process (<see cref="Llm.Serving.Hosting.ModelHost.RestartRequired"/>, #744), so that an orchestrator restarts the process.
    /// </summary>
    private static Task WriteLivenessAsync(SharplightServerContext ctx, HttpContext http)
    {
        http.Response.ContentType = "application/json";
        if (ctx.Host.RestartRequired is not [var loss, ..])
        {
            return http.Response.WriteAsync("{\"status\":\"alive\"}");
        }

        http.Response.StatusCode = 503;
        var body = new JsonObject { ["status"] = "restart_required" };
        AddRestartRequired(body, loss);
        return http.Response.WriteAsync(body.ToJsonString());
    }

    /// <summary>Adds <c>device</c> and <c>error</c> of a loss that needs a restart to a health body.</summary>
    private static void AddRestartRequired(JsonObject body, DeviceLostException loss)
    {
        body["device"] = Llm.Serving.Hosting.ModelHost.RestartDeviceKey(loss);
        body["error"] = loss.Message;
    }

    private static async Task WriteReadinessAsync(SharplightServerContext ctx, HttpContext http)
    {
        var chats = ctx.LoadedChatModels();
        bool draining = chats.Count > 0 && chats.All(c => c.Instance.Engine.IsDraining);
        var models = ctx.ListModels();
        var requested = http.Request.Query["model"].SelectMany(v => (v ?? "").Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
            .Distinct(StringComparer.Ordinal).ToList();
        var unknown = requested.Where(name => !models.Any(m => m.Name == name)).ToList();
        var restart = ctx.Host.RestartRequired;
        string status = restart.Count > 0 ? "restart_required" : ReadinessStatus(draining, models, requested, unknown, ctx.Options.ReadyWhenModelsLoadable);
        http.Response.StatusCode = status switch { "ready" => 200, "unknown_model" => 404, _ => 503 };
        http.Response.ContentType = "application/json";
        var list = new JsonArray();
        foreach (var m in models)
        {
            list.Add((JsonNode)new JsonObject
            {
                ["id"] = m.Name, ["kind"] = HostedModelKindNames.Of(m.Kind), ["state"] = m.State.ToString().ToLowerInvariant(),
                ["resident"] = m.State == Llm.Serving.Hosting.ModelState.Loaded,
            });
        }

        var body = new JsonObject { ["status"] = status, ["models"] = list };
        if (restart.Count > 0)
        {
            AddRestartRequired(body, restart[0]);
        }

        if (unknown.Count > 0)
        {
            body["unknown"] = new JsonArray([.. unknown.Select(n => (JsonNode)n)]);
        }

        await http.Response.WriteAsync(body.ToJsonString());
    }

    /// <summary>
    /// Readiness (#643): ready only while a model is resident (<see cref="Llm.Serving.Hosting.ModelState.Loaded"/>), so an idle-unloaded
    /// lazy model is not ready although its next request would load it; with <paramref name="requested"/> names, all of them must be
    /// resident. <paramref name="loadable"/> (<see cref="SharplightServerOptions.ReadyWhenModelsLoadable"/>) restores the older rule
    /// where an unloaded model counts as ready.
    /// </summary>
    internal static string ReadinessStatus(bool draining, IReadOnlyList<Llm.Serving.Hosting.ModelInfo> models, IReadOnlyList<string> requested,
        IReadOnlyList<string> unknown, bool loadable)
    {
        if (draining)
        {
            return "draining";
        }

        if (unknown.Count > 0)
        {
            return "unknown_model";
        }

        var considered = requested.Count == 0 ? models : [.. models.Where(m => requested.Contains(m.Name))];
        bool Ready(Llm.Serving.Hosting.ModelInfo m) => m.State == Llm.Serving.Hosting.ModelState.Loaded || (loadable && m.State == Llm.Serving.Hosting.ModelState.Unloaded);
        bool ready = considered.Count > 0 && (requested.Count == 0 ? considered.Any(Ready) : considered.All(Ready));
        if (ready)
        {
            return "ready";
        }

        return considered.Any(m => m.State == Llm.Serving.Hosting.ModelState.Loading) ? "loading" : "not_loaded";
    }

    private static async Task WriteHealthAsync(SharplightServerContext ctx, HttpContext http)
    {
        var chats = ctx.LoadedChatModels();
        bool draining = chats.Count > 0 && chats.All(c => c.Instance.Engine.IsDraining);
        var defaultName = ctx.DefaultName();
        var defaultChat = chats.FirstOrDefault(c => c.Name == defaultName);
        var defaultMetrics = defaultChat.Instance?.Engine.GetMetrics();
        var restart = ctx.Host.RestartRequired;
        http.Response.StatusCode = draining || restart.Count > 0 ? 503 : 200;
        http.Response.ContentType = "application/json";
        var models = new JsonArray();
        foreach (var i in ctx.ListModels())
        {
            models.Add((JsonNode)new JsonObject
            {
                ["id"] = i.Name, ["kind"] = HostedModelKindNames.Of(i.Kind), ["state"] = i.State.ToString().ToLowerInvariant(),
            });
        }

        var body = new JsonObject
        {
            ["status"] = restart.Count > 0 ? "restart_required" : draining ? "draining" : "ok",
            ["model"] = defaultName,
            ["slots"] = defaultMetrics?.SlotCount ?? 0,
            ["active"] = chats.Sum(c => c.Instance.Engine.GetMetrics().ActiveSequences),
            ["queued"] = chats.Sum(c => c.Instance.Engine.GetMetrics().QueueDepth),
            ["models"] = models,
        };
        if (restart.Count > 0)
        {
            AddRestartRequired(body, restart[0]);
        }

        await http.Response.WriteAsync(body.ToJsonString());
    }
}
