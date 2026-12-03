using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Routing;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The media switches of <c>MapSharplightServer</c>: <see cref="SharplightEndpointOptions.Audio"/> and <see cref="SharplightEndpointOptions.Images"/> decide
/// each on its own (a host serving speech but no image models on a route group), and the operations, metrics and admin switches likewise.
/// </summary>
public sealed class EndpointMediaSwitchTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    [Theory]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public async Task Audio_and_Images_switch_independently(bool audio, bool images)
    {
        using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightServer(host, o => o.ServeHostModels = true);
        await using var app = builder.Build();
        app.MapGroup("/e/{endpoint}").MapSharplightServer(o =>
        {
            o.Operations = false;
            o.Admin = false;
            o.Audio = audio;
            o.Images = images;
        });
        await app.StartAsync(Ct);

        var patterns = app.Services.GetRequiredService<EndpointDataSource>().Endpoints.OfType<RouteEndpoint>().Select(e => e.RoutePattern.RawText ?? string.Empty).ToList();
        foreach (var route in new[] { "/v1/audio/transcriptions", "/v1/audio/translations", "/v1/audio/speech", "/v1/audio/conversation" })
        {
            Assert.Equal(audio, patterns.Any(p => p.EndsWith(route, StringComparison.Ordinal)));
        }

        Assert.Equal(images, patterns.Any(p => p.Contains("/v1/images/", StringComparison.Ordinal)));
        Assert.Equal("openai.audio.speech", SharplightApiNames.Of("/e/{endpoint}/v1/audio/speech"));
        await app.StopAsync(Ct);
    }

    [Theory]
    [InlineData(true, true, true)]
    [InlineData(false, true, false)]
    [InlineData(true, false, true)]
    [InlineData(false, false, false)]
    public async Task Operations_metrics_and_admin_switch_independently(bool operations, bool metrics, bool admin)
    {
        using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightServer(host);
        await using var app = builder.Build();
        app.MapSharplightServer(o =>
        {
            o.Operations = operations;
            o.Metrics = metrics;
            o.Admin = admin;
        });
        await app.StartAsync(Ct);

        var patterns = app.Services.GetRequiredService<EndpointDataSource>().Endpoints.OfType<RouteEndpoint>().Select(e => e.RoutePattern.RawText ?? string.Empty).ToList();
        Assert.Equal(operations, patterns.Contains("/health/ready"));
        Assert.Equal(metrics, patterns.Contains("/metrics"));
        Assert.Equal(admin, patterns.Any(p => p.StartsWith("/admin/", StringComparison.Ordinal)));
        Assert.Contains("/v1/chat/completions", patterns);
        await app.StopAsync(Ct);
    }
}
