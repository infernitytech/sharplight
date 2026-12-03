using Microsoft.Extensions.DependencyInjection;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// #744: after a loss the manager opens the retired device again at once; a driver that refuses it for the process
/// (<see cref="DeviceLostException.RequiresRestart"/>) is reported in <see cref="HostStatus"/> and, with
/// <see cref="SharplightHostingOptions.RestartExitCode"/>, ends the process.
/// </summary>
public sealed class RestartRequiredHostingTests
{
    private static readonly DeviceInfo s_gpu = new() { Provider = "cuda", Index = 0, Name = "GPU 0", Kind = DeviceKind.DiscreteGpu };

    private static (ServiceProvider Services, ModelHostManager Manager) Create(bool recovers, Action<SharplightHostingOptions>? configure = null)
    {
        int opens = 0;
        var provider = new ListedProvider("cuda", [s_gpu], info => ++opens == 1 || recovers
            ? new FakeMemoryDevice(info, default)
            : throw new DeviceLostException(info, "CUDA cuDevicePrimaryCtxRetain failed: an illegal memory access was encountered.") { RequiresRestart = true });
        var services = new ServiceCollection();
        services.AddSingleton(new ExecutionProviderCatalog([provider]));
        services.AddSharplightHosting(options =>
        {
            options.ReserveBytes = 0;
            configure?.Invoke(options);
        });
        var built = services.BuildServiceProvider();
        return (built, (ModelHostManager)built.GetRequiredService<IModelHostManager>());
    }

    [Fact]
    public async Task ADeviceTheDriverRefuses_IsReportedInTheStatus_AndEndsTheProcessWhenConfigured()
    {
        var exited = new TaskCompletionSource<int>();
        var (services, manager) = Create(recovers: false, options =>
        {
            options.RestartExitCode = 75;
            options.RestartExitDelay = TimeSpan.Zero;
        });
        using var _ = services;
        manager.ExitProcess = code => exited.TrySetResult(code);
        Assert.False(manager.GetStatus().RestartRequired);

        var device = manager.Devices.Open(manager.Devices.Devices[0]);
        manager.Host.Options.DeviceLost!("chat", new DeviceLostException(device, "CUDA_ERROR_ILLEGAL_ADDRESS"));

        Assert.Equal(75, await exited.Task.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken)); // a TimeoutException: the process was not ended
        var status = manager.GetStatus();
        Assert.True(status.RestartRequired);
        Assert.Contains("illegal memory access", status.RestartReason);
        Assert.True(Assert.Single(status.Devices, d => d.Id == "cuda:0").RestartRequired);
        Assert.Contains("\"restartRequired\":true", status.ToJson());
        Assert.True(HostStatus.FromJson(status.ToJson()).RestartRequired);
    }

    [Fact]
    public void ADeviceThatOpensAgain_NeedsNoRestart()
    {
        bool exited = false;
        var (services, manager) = Create(recovers: true, options => options.RestartExitCode = 75);
        using var _ = services;
        manager.ExitProcess = _ => exited = true;

        var device = manager.Devices.Open(manager.Devices.Devices[0]);
        manager.Host.Options.DeviceLost!("chat", new DeviceLostException(device, "VK_ERROR_DEVICE_LOST"));

        var reopened = manager.Devices.FindOpened(manager.Devices.Devices[0]);
        Assert.NotNull(reopened);
        Assert.NotSame(device, reopened);
        Assert.False(manager.GetStatus().RestartRequired);
        Assert.Empty(manager.Host.RestartRequired);
        Assert.False(exited);
    }

    [Fact]
    public void TheExitCode_IsAJsonSetting()
    {
        var options = ModelHostingJson.Parse("""{ "restartExitCode": 75, "restartExitDelay": 1 }""");
        Assert.Equal((75, TimeSpan.FromSeconds(1)), (options.RestartExitCode, options.RestartExitDelay));
        var copy = new SharplightHostingOptions();
        ModelHostingJson.CopyTo(options, copy);
        Assert.Equal((75, TimeSpan.FromSeconds(1)), (copy.RestartExitCode, copy.RestartExitDelay));
        Assert.Null(new SharplightHostingOptions().RestartExitCode);
    }
}
