using System.Diagnostics;
using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Metal;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Serving.Tests;

/// <summary>Load progress of a real small model (skipped when the file is absent).</summary>
[Collection("RealModel")]
public class LoadProgressRealTests
{
    private static readonly string ModelPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf");

    private static IComputeDevice OpenCpu()
    {
        var cpu = new CpuProvider();
        return cpu.OpenDevice(cpu.GetDevices()[0]);
    }

    private static IComputeDevice? OpenGpu()
    {
        var vk = new VulkanProvider();
        if (!vk.CheckAvailability().IsAvailable || TestHost.DefaultDevice(vk) is not { } info)
        {
            return null;
        }

        return vk.OpenDevice(info);
    }

    private static void LoadAndCheck(IComputeDevice device, bool expectUpload)
    {
        var log = new ProgressLog();
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = ModelPath,
            Devices = [new DeviceSlot { Device = device }],
            ContextLength = 256,
            MaxBatchTokens = 32,
            Progress = log,
        }));
        Assert.Equal([LoadStage.Reading, LoadStage.Building], log.Stages);
        using var session = model.CreateSession();

        var stages = log.Stages;
        LoadStage[] expected = expectUpload
            ? [LoadStage.Reading, LoadStage.Building, LoadStage.Placing, LoadStage.Compiling, LoadStage.DeviceCompiling, LoadStage.Uploading, LoadStage.Ready]
            : [LoadStage.Reading, LoadStage.Building, LoadStage.Placing, LoadStage.Compiling, LoadStage.Ready];
        Assert.Equal(expected, stages);
        Assert.Equal(LoadStage.Ready, log.Reports[^1].Stage);
        foreach (var stage in stages)
        {
            var last = log.Last(stage);
            Assert.True(last.IsComplete, $"{stage}: {last.Completed} / {last.Total}");
            Assert.True(last.Total > 0, $"{stage} has no work");
        }

        var compiling = log.Last(LoadStage.Compiling);
        Assert.InRange(compiling.Cached, 0, compiling.Total);
        if (expectUpload)
        {
            Assert.True(log.Last(LoadStage.Uploading).Total > 100_000_000, "the weights are several hundred MB");
        }
    }

    [Fact]
    public void Qwen3_Cpu_ReportsStagesInOrder()
    {
        Assert.SkipUnless(File.Exists(ModelPath), "model not found: " + ModelPath);
        using var device = OpenCpu();
        LoadAndCheck(device, expectUpload: false);
    }

    [Fact]
    public void Qwen3_Vulkan_ReportsCompileAndUpload()
    {
        Assert.SkipUnless(File.Exists(ModelPath), "model not found: " + ModelPath);
        using var device = OpenGpu();
        Assert.SkipUnless(device is not null, "no Vulkan device");
        LoadAndCheck(device, expectUpload: true);
    }

    [Fact]
    public void CancelledLoadThrows()
    {
        Assert.SkipUnless(File.Exists(ModelPath), "model not found: " + ModelPath);
        using var device = OpenCpu();
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        Assert.ThrowsAny<OperationCanceledException>(() => new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = ModelPath,
            Devices = [new DeviceSlot { Device = device }],
        }, cts.Token)));
    }

    /// <summary>
    /// A cancel while the GPU's kernels compile (#647, customer item 11: a 0.3.3 load ran on for 8.5 s) ends the load within a few seconds. The
    /// elapsed times are printed; run with <c>SHARPLIGHT_COMPILATION_CACHE=off</c> (and <c>CUDA_CACHE_DISABLE=1</c>) for a cold compile. Vulkan
    /// by default, CUDA or Metal with <c>SHARPLIGHT_TEST_PROVIDER=cuda|metal</c> (#694). Two cancel points: the first kernel compile report
    /// that has done some work, and half-way through the device (pipeline / module) compiles of the first segment.
    /// </summary>
    [Theory]
    [InlineData(LoadStage.Compiling, 0.0)]
    [InlineData(LoadStage.DeviceCompiling, 0.5)]
    public void CancelDuringKernelCompile_EndsTheLoadPromptly(LoadStage cancelStage, double cancelFraction)
    {
        Assert.SkipUnless(File.Exists(ModelPath), "model not found: " + ModelPath);
        IExecutionProvider provider = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() switch
        {
            CudaProvider.ProviderName => new CudaProvider(),
            MetalProvider.ProviderName => new MetalProvider(),
            _ => new VulkanProvider(),
        };
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, $"{provider.Name} is not available");
        // A discrete GPU, else an integrated one (Apple silicon); never Vulkan's llvmpipe.
        var devices = provider.GetDevices();
        var info = devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices.FirstOrDefault(d => d.Kind == DeviceKind.IntegratedGpu);
        Assert.SkipWhen(info is null, $"no {provider.Name} GPU");
        using var device = provider.OpenDevice(info!);
        using var cts = new CancellationTokenSource();
        var clock = Stopwatch.StartNew();
        var progress = new CancelAtCompile(cts, clock, cancelStage, cancelFraction);
        var error = Assert.ThrowsAny<OperationCanceledException>(() =>
        {
            // The model compiles its graphs with the first session; both observe the load's token.
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
            {
                ModelPath = ModelPath,
                Devices = [new DeviceSlot { Device = device }],
                ContextLength = 256,
                MaxBatchTokens = 32,
                Progress = progress,
            }, cts.Token));
            using var session = model.CreateSession();
        });
        Assert.NotNull(progress.CanceledAt);
        var latency = clock.Elapsed - progress.CanceledAt!.Value;
        TestContext.Current.SendDiagnosticMessage(
            $"{provider.Name} {device.Info.Name}: cancelled at {progress.CanceledAt.Value.TotalMilliseconds:F0} ms ({progress.Stage} {progress.Done}), load ended {latency.TotalMilliseconds:F0} ms later ({error.GetType().Name})");
        Assert.True(latency < TimeSpan.FromSeconds(5), $"the load ran on for {latency.TotalMilliseconds:F0} ms after the cancel");
    }

    /// <summary>Cancels at the first report of <paramref name="stage"/> that has done some work and at least <paramref name="fraction"/> of it.</summary>
    private sealed class CancelAtCompile(CancellationTokenSource source, Stopwatch clock, LoadStage stage, double fraction) : IProgress<LoadProgress>
    {
        public TimeSpan? CanceledAt { get; private set; }

        public LoadStage? Stage { get; private set; }

        /// <summary>Completed / total of the report that cancelled.</summary>
        public string Done { get; private set; } = "";

        public void Report(LoadProgress value)
        {
            if (CanceledAt is null && value.Stage == stage && value.Completed > 0 && value.Completed >= fraction * value.Total)
            {
                CanceledAt = clock.Elapsed;
                Stage = value.Stage;
                Done = $"{value.Completed}/{value.Total}";
                source.Cancel();
            }
        }
    }
}
