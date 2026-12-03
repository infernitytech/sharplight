using System.Net;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A device loss the driver does not recover from within the process (#744, <see cref="DeviceLostException.RequiresRestart"/>): the host
/// records it once (<see cref="ModelHost.RestartRequired"/>), and the health endpoints and metrics report it so that an orchestrator restarts
/// the process.
/// </summary>
public sealed class RestartRequiredTests
{
    private const long GiB = 1L << 30;

    private static DeviceLostException Refused() => new(new DeviceInfo { Provider = "cuda", Index = 0, Name = "fake GPU", Kind = DeviceKind.DiscreteGpu },
        "CUDA cuDevicePrimaryCtxRetain failed: an illegal memory access was encountered. Restart the process to use the GPU again.")
    {
        RequiresRestart = true,
    };

    [Fact]
    public async Task AFailedLoadThatNeedsARestart_IsReportedOnce()
    {
        var loader = new FakeLoader(new FakePool("gpu", 10 * GiB), GiB) { LoadError = Refused };
        var reported = new List<DeviceLostException>();
        using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0, RestartRequired = reported.Add });
        host.Register(new ModelRegistration { Name = "a", Loader = loader });
        Assert.Empty(host.RestartRequired);

        for (int i = 0; i < 2; i++)
        {
            var error = await Record.ExceptionAsync(() => host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken));
            Assert.True(DeviceLostException.Find(error) is { RequiresRestart: true }, $"the load failed with {error}");
        }

        Assert.Equal(2, loader.Loads);
        var loss = Assert.Single(reported);
        Assert.Same(loss, Assert.Single(host.RestartRequired));
        Assert.Equal("cuda:0", ModelHost.RestartDeviceKey(loss));
        Assert.Equal(ModelState.Failed, host.Get("a")!.State);
        Assert.False(host.ReportRestartRequired(Refused()));
        Assert.Single(host.RestartRequired);
        Assert.Contains("sharplight_restart_required 1", Prometheus.RenderHost(host));
    }

    [Fact]
    public async Task OtherLosses_AndOtherFailures_NeedNoRestart()
    {
        var loader = new FakeLoader(new FakePool("gpu", 10 * GiB), GiB)
        {
            LoadError = () => new DeviceLostException("fake GPU", "The driver reported VK_ERROR_DEVICE_LOST."),
        };
        using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        host.Register(new ModelRegistration { Name = "a", Loader = loader });
        await Assert.ThrowsAsync<DeviceLostException>(() => host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken));
        Assert.Empty(host.RestartRequired);
        Assert.Contains("sharplight_restart_required 0", Prometheus.RenderHost(host));
    }

    [Fact]
    public async Task HealthEndpoints_ReportRestartRequired()
    {
        var token = TestContext.Current.CancellationToken;
        using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        host.Register(new ModelRegistration { Name = "a", Loader = new FakeLoader(new FakePool("gpu", 10 * GiB), GiB) });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightServer(host);
        await using var app = builder.Build();
        app.UseSharplightServer();
        app.MapSharplightServer();
        await app.StartAsync(token);
        var client = app.GetTestClient();
        await host.LoadAsync("a", token);

        async Task<(HttpStatusCode Status, JsonElement Body)> Get(string path)
        {
            using var response = await client.GetAsync(path, token);
            return (response.StatusCode, JsonDocument.Parse(await response.Content.ReadAsStringAsync(token)).RootElement.Clone());
        }

        Assert.Equal(HttpStatusCode.OK, (await Get("/health/live")).Status);
        Assert.Equal(HttpStatusCode.OK, (await Get("/health/ready")).Status);
        Assert.Equal(HttpStatusCode.OK, (await Get("/health")).Status);

        Assert.True(host.ReportRestartRequired(Refused()));
        foreach (string path in new[] { "/health/live", "/health/ready", "/health" })
        {
            var (status, body) = await Get(path);
            Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
            Assert.Equal("restart_required", body.GetProperty("status").GetString());
            Assert.Equal("cuda:0", body.GetProperty("device").GetString());
            Assert.Contains("illegal memory access", body.GetProperty("error").GetString());
        }
    }
}
