using System.Net;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.AspNetCore;

/// <summary>
/// Model management: <c>GET /admin/models</c> (state, memory per model and device), <c>GET /admin/status</c> (the Sharplight.Hosting
/// status: free memory per device, loaded models, queue depth, throughput), <c>POST /admin/models/{name}/load</c> and
/// <c>POST /admin/models/{name}/unload[?force=true]</c> and <c>POST /admin/models/{name}/cancel-load</c> (cancels a load in progress,
/// <see cref="ModelHost.CancelLoad"/>; the response's <c>canceled</c> says whether one was). Protected by the API keys when any are configured; without keys only
/// loopback callers are let in (the API-key middleware has nothing to check).
/// </summary>
internal static class AdminApi
{
    extension(IEndpointRouteBuilder routes)
    {
        /// <summary>Maps the <c>/admin/models</c> endpoints (<see cref="SharplightEndpointOptions.Admin"/>).</summary>
        public IEndpointRouteBuilder MapAdmin()
        {
            var ctx = routes.ServiceProvider.GetRequiredService<SharplightServerContext>();
            var host = ctx.Host;

            routes.MapGet("/admin/models", async http =>
            {
                if (!await Allowed(http, ctx))
                {
                    return;
                }

                await HttpJson.WriteAsync(http, Describe(host));
            });
            // The Sharplight.Hosting status (devices, models, load) for dashboards and cluster coordinators, when hosting is registered.
            routes.MapGet("/admin/status", async http =>
            {
                if (!await Allowed(http, ctx))
                {
                    return;
                }

                if (http.RequestServices.GetService<IModelHostManager>() is not { } manager)
                {
                    await ApiErrors.WriteAsync(http, 404, "invalid_request_error", "Hosting status is not available (services.AddSharplightHosting() is not registered).");
                    return;
                }

                http.Response.ContentType = "application/json";
                await http.Response.WriteAsync(manager.GetStatus().ToJson());
            });
            routes.MapPost("/admin/models/{name}/load", async http =>
            {
                if (!await Allowed(http, ctx))
                {
                    return;
                }

                string name = (string)http.Request.RouteValues["name"]!;
                await host.LoadAsync(name, http.RequestAborted);   // errors map to 404 / 503 through the shared handler
                await HttpJson.WriteAsync(http, ModelJson(host.Get(name)!, host));
            });
            routes.MapPost("/admin/models/{name}/unload", async http =>
            {
                if (!await Allowed(http, ctx))
                {
                    return;
                }

                string name = (string)http.Request.RouteValues["name"]!;
                bool force = http.Request.Query.TryGetValue("force", out var f) && f.ToString() is "1" or "true";
                await host.UnloadAsync(name, null, force);
                await HttpJson.WriteAsync(http, ModelJson(host.Get(name)!, host));
            });
            routes.MapPost("/admin/models/{name}/cancel-load", async http =>
            {
                if (!await Allowed(http, ctx))
                {
                    return;
                }

                string name = (string)http.Request.RouteValues["name"]!;
                if (!host.Contains(name))
                {
                    throw new ModelNotFoundException(name);   // 404 through the shared handler
                }

                bool canceled = host.CancelLoad(name);
                var json = ModelJson(host.Get(name)!, host);
                json["canceled"] = canceled;
                await HttpJson.WriteAsync(http, json);
            });
            return routes;
        }
    }

    private static async Task<bool> Allowed(HttpContext http, SharplightServerContext ctx)
    {
        if (ctx.Options.ApiKeys.Count > 0)
        {
            return true;   // the middleware already checked the key
        }

        var ip = http.Connection.RemoteIpAddress;
        if (ip is null || IPAddress.IsLoopback(ip))
        {
            return true;
        }

        await ApiErrors.WriteAsync(http, 403, "permission_error", "Admin endpoints need an API key (or a local caller).", "forbidden");
        return false;
    }

    /// <summary>
    /// The admin view of <paramref name="m"/>; with <paramref name="host"/>, a loaded image generator also carries its defaults and capabilities
    /// (<c>image_generation</c>, <see cref="ImageApi.Describe"/>).
    /// </summary>
    internal static JsonObject ModelJson(ModelInfo m, ModelHost? host = null) => new()
    {
        ["id"] = m.Name, ["kind"] = HostedModelKindNames.Of(m.Kind), ["state"] = m.State.ToString().ToLowerInvariant(),
        ["pinned"] = m.Pinned, ["load_at_startup"] = !m.Lazy, ["resident_bytes"] = m.ResidentBytes, ["estimated_bytes"] = m.EstimatedBytes,
        ["active_requests"] = m.ActiveLeases, ["loaded_at"] = m.LoadedAt, ["last_used"] = m.LastUsed, ["error"] = m.Error, ["description"] = m.Description,
        ["image_generation"] = ImageApi.DescribeHosted(host, m.Name),
    };

    internal static JsonObject Describe(ModelHost host)
    {
        var devices = new JsonArray();
        foreach (var (d, i) in host.MemoryPools())
        {
            devices.Add((JsonNode)new JsonObject
            {
                ["device"] = d.Name, ["total_bytes"] = i.Total, ["budget_bytes"] = i.Budget, ["used_bytes"] = i.Usage,
                ["used_by_sharplight_bytes"] = i.UsedByUs, ["available_bytes"] = i.Available, ["exact"] = i.IsExact,
            });
        }

        return new JsonObject
        {
            ["models"] = new JsonArray(host.List().Select(m => (JsonNode)ModelJson(m, host)).ToArray()),
            ["devices"] = devices,
            ["reserve_bytes"] = host.Options.ReserveBytes, ["max_loaded_models"] = host.Options.MaxLoadedModels,
        };
    }
}
