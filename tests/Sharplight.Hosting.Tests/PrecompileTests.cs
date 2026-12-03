using Microsoft.Extensions.DependencyInjection;
using Sharplight.Runtime;
using Sharplight.Storage;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// <see cref="IModelHostManager.PrecompileAsync"/> with a real GGUF model on the first Vulkan device (Mesa's llvmpipe is enough; skipped
/// without one or without the model): both stages land in the artifact store, a second run compiles nothing, and a load afterwards finds
/// every kernel there.
/// </summary>
public sealed class PrecompileTests : IDisposable
{
    private static readonly string Model = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf");
    private readonly string _root = Directory.CreateTempSubdirectory("sharplight-precompile-test-").FullName;

    [Fact]
    public async Task GgufModel_PrecompiledIntoTheStore_LoadsWithoutCompiling()
    {
        Assert.SkipUnless(File.Exists(Model), "model not found");
        await using var provider = Create();
        var manager = provider.GetRequiredService<IModelHostManager>();
        Assert.SkipUnless(manager.Devices.Devices.Any(device => device.Provider.Name == "vulkan"), "no Vulkan device");
        var model = new HostedModelOptions { Name = "smol", Path = Model, Device = "vulkan", ContextLength = 512, Slots = 2, KvCacheTokens = 1024, KvCacheType = "q8_0" };
        var log = new Progress();
        var ct = TestContext.Current.CancellationToken;

        var first = await manager.PrecompileAsync(model, new ModelPrecompileOptions { Progress = log }, ct);
        var device = Assert.Single(first.Devices);
        Assert.StartsWith("vulkan:", device.DeviceId, StringComparison.Ordinal);
        Assert.True(first.Kernels > 0, "kernels");
        Assert.Equal(first.Kernels, first.KernelsCompiled);
        Assert.Equal(first.Kernels, first.DevicePrograms);
        Assert.Contains(log.Reports, report => report.Stage == LoadStage.DeviceCompiling && report.IsComplete);
        Assert.Empty(manager.Devices.OpenedDevices);

        var second = await manager.PrecompileAsync(model, cancellationToken: ct);
        Assert.Equal(first.Kernels, second.Kernels);
        Assert.Equal(0, second.KernelsCompiled);
        Assert.Equal(second.Devices[0].Kernels, second.Devices[0].KernelsFromStore);
        if (second.DeviceProgramsReused is { } reused)
        {
            Assert.Equal(second.DevicePrograms, reused);
        }

        var load = new Progress();
        manager.Register(new HostedModelOptions { Name = model.Name, Path = model.Path, Device = model.Device, ContextLength = model.ContextLength, Slots = model.Slots,
            KvCacheTokens = model.KvCacheTokens, KvCacheType = model.KvCacheType, Lazy = true });
        Load = load;
        await manager.LoadAsync("smol", ct);
        var compiled = load.Reports.Where(report => report.Stage == LoadStage.Compiling && report.IsComplete).ToList();
        Assert.NotEmpty(compiled);
        Assert.All(compiled, report => Assert.Equal(report.Total, report.Cached));
        Assert.Contains(load.Reports, report => report.Stage == LoadStage.DeviceCompiling && report.IsComplete);
        await manager.UnregisterAsync("smol", force: true, cancellationToken: ct);
    }

    [Fact]
    public async Task Precompile_Cancelled_Throws()
    {
        Assert.SkipUnless(File.Exists(Model), "model not found");
        await using var provider = Create();
        var manager = provider.GetRequiredService<IModelHostManager>();
        Assert.SkipUnless(manager.Devices.Devices.Any(device => device.Provider.Name == "vulkan"), "no Vulkan device");
        using var cancellation = new CancellationTokenSource();
        var log = new Progress(report =>
        {
            if (report.Stage == LoadStage.Compiling)
            {
                cancellation.Cancel();
            }
        });
        var model = new HostedModelOptions { Name = "smol", Path = Model, Device = "vulkan", ContextLength = 512, Slots = 1 };
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => manager.PrecompileAsync(model, new ModelPrecompileOptions { Progress = log }, cancellation.Token));
        Assert.Empty(manager.Devices.OpenedDevices);
    }

    [Fact]
    public async Task CpuModel_HasNothingToPrecompile()
    {
        Assert.SkipUnless(File.Exists(Model), "model not found");
        await using var provider = Create();
        var manager = provider.GetRequiredService<IModelHostManager>();
        var result = await manager.PrecompileAsync(new HostedModelOptions { Name = "smol", Path = Model, Device = "cpu", ContextLength = 512 },
            cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(0, Assert.Single(result.Devices).Kernels);
        Assert.Equal(0, result.DevicePrograms);
    }

    private IProgress<LoadProgress>? Load { get; set; }

    private ServiceProvider Create()
    {
        var services = new ServiceCollection();
        services.AddSharplightStorage(StorageLayout.Create(StorageMode.Custom, _root, StorageEnvironment.Process));
        services.AddSharplight();
        services.AddSharplightHosting(options =>
        {
            options.ReserveBytes = 0;
            options.ConfigureLoad = (_, load) => load.Progress = Load;
        });
        return services.BuildServiceProvider();
    }

    public void Dispose()
    {
        Directory.Delete(_root, recursive: true);
    }

    /// <summary>Records reports synchronously (<see cref="Progress{T}"/> would post them).</summary>
    private sealed class Progress(Action<LoadProgress>? onReport = null) : IProgress<LoadProgress>
    {
        private readonly List<LoadProgress> _reports = [];

        public IReadOnlyList<LoadProgress> Reports
        {
            get
            {
                lock (_reports)
                {
                    return [.. _reports];
                }
            }
        }

        public void Report(LoadProgress value)
        {
            lock (_reports)
            {
                _reports.Add(value);
            }

            onReport?.Invoke(value);
        }
    }
}
