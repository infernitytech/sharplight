using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using Sharplight.AspNetCore;
using Sharplight.Hosting;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Samples;

namespace Sharplight.Cli;

/// <summary>Hosts the models with Sharplight.Hosting and serves them over the OpenAI and/or Anthropic endpoints of Sharplight.AspNetCore on Kestrel.</summary>
internal static class HttpServer
{
    /// <summary>Serves until <paramref name="cancellationToken"/> is cancelled (Ctrl+C).</summary>
    public static async Task RunAsync(SampleRuntime runtime, SharplightHostingOptions hosting, ServeSettings settings, CancellationToken cancellationToken)
    {
        // No configuration file watching: the server is configured by its command line, and watching the working directory
        // costs CPU on every change there.
        var builder = WebApplication.CreateBuilder(new WebApplicationOptions
        {
            Args = ["--hostBuilder:reloadConfigOnChange=false"],
            ContentRootPath = AppContext.BaseDirectory,
        });
        builder.WebHost.UseUrls(settings.ListenUrl);

        // Prompts can be large; the models' own context limits bound the request size.
        builder.WebHost.ConfigureKestrel(kestrel => kestrel.Limits.MaxRequestBodySize = null);
        builder.Logging.SetMinimumLevel(LogLevel.Warning);
        runtime.AddSharedServices(builder.Services);
        if (hosting.OnDemand)
        {
            builder.Services.AddSingleton<IHostedModelResolver>(new StoreModelResolver(settings.StoreRoot));
        }

        // With several models the load lines need a prefix to tell them apart, and several may load at once (lazily, while serving):
        // then plain progress lines, not one updating line.
        bool prefixLog = hosting.Defaults.Lazy == true || hosting.Models.Any(model => model.Lazy == true) || hosting.OnDemand || hosting.Models.Count > 1;
        hosting.Log = Console.Error.WriteLine;
        hosting.ConfigureLoad = (model, load) =>
        {
            var progress = prefixLog ? new ConsoleLoadProgress($"[{model.Name}] ", live: false) : new ConsoleLoadProgress();
            load.Log = progress.Log;
            load.Progress = progress;
        };

        // The command line and its --config file make the whole options object; it is the hosting options as they are.
        builder.Services.AddSingleton(Options.Create(hosting));
        builder.Services.AddSharplightHosting();
        builder.Services.AddSharplightServer(options =>
        {
            foreach (var key in settings.ApiKeys)
            {
                options.ApiKeys.Add(key);
            }

            foreach (var origin in settings.CorsOrigins)
            {
                options.CorsOrigins.Add(origin);
            }

            // Requests that leave sampling fields out get the command line's, else the model's recommended ones (generation_config.json,
            // GGUF general.sampling.*), else llama.cpp's defaults (#1407): coding agents send none, and the whole vocabulary garbles tool arguments.
            options.SamplingOverrides = settings.SamplingOverrides.IsEmpty ? null : settings.SamplingOverrides;
            options.AllowClientCacheSalt = settings.AllowClientCacheSalt;

            // A single chat model answers to any name (clients often send arbitrary ones); with several, an unknown name is a 404.
            // Task models (speech, images, time-series forecasting) are served from the host per request by their name.
            options.ServeHostModels = hosting.OnDemand || hosting.Models.Any(model => model.Kind is HostedModelKind.TaskModel);
            options.UnknownModelFallsBackToDefault = hosting.Models.Count(model => model.Kind == HostedModelKind.Chat) == 1 && !hosting.OnDemand;
        });

        await using var app = builder.Build();
        app.UseSharplightServer();
        app.MapSharplightServer(endpoint =>
        {
            endpoint.OpenAi = settings.Api is ApiSurface.OpenAi or ApiSurface.Both;
            endpoint.Anthropic = settings.Api is ApiSurface.Anthropic or ApiSurface.Both;
        });
        try
        {
            await app.StartAsync(cancellationToken);
        }
        catch (Exception error) when (error is not OperationCanceledException)
        {
            throw new SampleException($"Cannot load model: {error.Message}", error);
        }

        PrintBanner(app.Services.GetRequiredService<IModelHostManager>(), hosting, settings, string.Join(", ", app.Urls));
        await app.WaitForShutdownAsync(cancellationToken);
    }

    private static void PrintBanner(IModelHostManager manager, SharplightHostingOptions hosting, ServeSettings settings, string urls)
    {
        var names = string.Join(", ", hosting.Models.Select(model => $"'{model.Name}'"));
        var limit = hosting.MaxLoadedModels > 0 ? $", max {hosting.MaxLoadedModels} loaded" : "";
        var api = settings.Api.ToString().ToLowerInvariant();
        Console.Error.WriteLine($"Serving {names} ({api} API, VRAM reserve {(hosting.ReserveBytes is { } reserve ? MemorySize.Format(reserve) : "per device")}{limit}) on {urls}");
        foreach (var model in manager.Host.List())
        {
            var resident = model.State == ModelState.Loaded ? $" {MemorySize.Format(model.ResidentBytes)}" : "";
            Console.Error.WriteLine($"  {model.Name} [{model.Kind}] {model.State}{resident}{(model.Error is null ? "" : " error: " + model.Error)}");
        }
    }
}
