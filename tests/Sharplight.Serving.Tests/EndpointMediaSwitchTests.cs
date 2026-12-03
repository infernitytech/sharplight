using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Routing;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The media switches of <c>MapSharplightServer</c>: <see cref="SharplightEndpointOptions.Audio"/> and <see cref="SharplightEndpointOptions.Images"/> follow
/// <see cref="SharplightEndpointOptions.Media"/> when unset and decide on their own when set (a host serving speech but no image models on a route group).
/// </summary>
public sealed class EndpointMediaSwitchTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    [Theory]
    [InlineData(true, null, null, true, true)]
    [InlineData(false, null, null, false, false)]
    [InlineData(false, true, null, true, false)]
    [InlineData(true, false, null, false, true)]
    [InlineData(true, null, false, true, false)]
    public async Task Audio_and_Images_default_to_Media(bool media, bool? audio, bool? images, bool audioMapped, bool imagesMapped)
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
            o.Media = media;
            o.Audio = audio;
            o.Images = images;
        });
        await app.StartAsync(Ct);

        var patterns = app.Services.GetRequiredService<EndpointDataSource>().Endpoints.OfType<RouteEndpoint>().Select(e => e.RoutePattern.RawText ?? string.Empty).ToList();
        foreach (var route in new[] { "/v1/audio/transcriptions", "/v1/audio/translations", "/v1/audio/speech", "/v1/audio/conversation" })
        {
            Assert.Equal(audioMapped, patterns.Any(p => p.EndsWith(route, StringComparison.Ordinal)));
        }

        Assert.Equal(imagesMapped, patterns.Any(p => p.Contains("/v1/images/", StringComparison.Ordinal)));
        Assert.Equal("openai.audio.speech", SharplightApiNames.Of("/e/{endpoint}/v1/audio/speech"));
        await app.StopAsync(Ct);
    }
}
