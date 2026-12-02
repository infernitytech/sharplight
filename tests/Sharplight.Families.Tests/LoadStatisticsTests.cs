using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Public load statistics and the artifact compatibility query on a real GPU (#653): a cold load compiles kernels and records them into
/// the artifact store, the query then finds the store's code set, and a second load on a fresh device takes every kernel from it.
/// </summary>
public class LoadStatisticsTests
{
    private static readonly string s_model = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "SmolLM2-135M", "SmolLM2-135M.Q8_0.gguf");

    public static TheoryData<string> Providers => ["vulkan", "cuda"];

    [Theory]
    [MemberData(nameof(Providers))]
    public void LoadsReportKernelsPipelinesAndStageTimes(string providerName)
    {
        Assert.SkipUnless(File.Exists(s_model), $"{s_model} is missing");
        IExecutionProvider provider = providerName == "cuda" ? new CudaProvider() : new VulkanProvider();
        var availability = provider.CheckAvailability();
        Assert.SkipUnless(availability.IsAvailable, $"{provider.Name}: {availability.Reason}");
        var info = provider.GetDevices().FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu);
        Assert.SkipUnless(info is not null, $"no discrete {provider.Name} device");
        string store = Path.Combine(Path.GetTempPath(), "sl-load-stats-" + Guid.NewGuid().ToString("N"));
        try
        {
            var cold = Load(provider, info, store, out var coldReport);
            Assert.True(cold.Code.Kernels > 0, cold.ToString());
            Assert.True(cold.Code.KernelsCompiled > 0, cold.ToString());
            Assert.True(cold.Code.Pipelines > 0, cold.ToString());
            Assert.True(cold.TimeOf(LoadStage.Compiling) > TimeSpan.Zero, cold.ToString());
            Assert.True(cold.StageTimes.ContainsKey(LoadStage.Reading), cold.ToString());
            Assert.Equal(info.Name, Assert.Single(cold.Devices).Device);
            // The cold load recorded its portable code into the store: a load now finds it there.
            Assert.False(coldReport.CompilesKernels, string.Join("\n", coldReport.Targets.Select(t => t.Description)));
            Assert.Contains(coldReport.Sets, s => s.Source == ArtifactSetSource.Store && s.Status == ArtifactSetStatus.Usable && s.Tier == ArtifactTiers.Code);

            var warm = Load(provider, info, store, out _);
            Assert.Equal(cold.Code.Kernels, warm.Code.Kernels);
            Assert.Equal(warm.Code.Kernels, warm.Code.KernelsFromCache);
            Console.WriteLine($"cold: {cold}\nwarm: {warm}");
        }
        finally
        {
            Directory.Delete(store, recursive: true);
        }
    }

    private static ModelLoadStatistics Load(IExecutionProvider provider, DeviceInfo info, string store, out ArtifactCompatibilityReport report)
    {
        using var device = provider.OpenDevice(info, new DeviceOptions { KernelCacheDirectory = store });
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = s_model, Devices = [new DeviceSlot { Device = device }], ContextLength = 256, MaxBatchTokens = 64 }));
        using (var session = model.CreateSession())
        {
            session.Process([1, 2, 3]);
        }

        report = ArtifactCompatibility.Check(device, model.Source.CompilationCaches);
        return model.LoadStatistics;
    }
}
