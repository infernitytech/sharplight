using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// The automatic rows per pass stay at the device's <see cref="DeviceInfo.PreferredPrefillRows"/> (#1262): rows that fit but prefill no
/// faster per token only hold memory (the M1 Pro customer's Gemma 4 12B took 2048 rows after #1153, +0.68 GB on the GPU, no gain). Devices
/// without a preference keep the largest that fits (phones still choose 2048, <see cref="PhoneAllocationLimitTests"/>); an explicit
/// <see cref="TaskLoadOptions.MaxBatchTokens"/> is taken as given. No GPU is needed: the Android Adreno profile device, with and without a
/// preference, only sizes the passes.
/// </summary>
/// <remarks>Model (skipped when absent): <c>~/models/gguf/gemma-3-1b/gemma-3-1b-it-Q4_K_M.gguf</c>.</remarks>
[Collection(WindowKvPrecompileCollection.Name)]
public sealed class PreferredPrefillRowsTests
{
    private static readonly string Model = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "gemma-3-1b", "gemma-3-1b-it-Q4_K_M.gguf");

    [Theory]
    [InlineData(0, 0, LlmModel.AutomaticMaxBatchTokens)]
    [InlineData(1024, 0, 1024)]
    [InlineData(512, 0, 512)]
    [InlineData(256, 0, LlmModel.AutomaticMinBatchTokens)]
    [InlineData(4096, 0, LlmModel.AutomaticMaxBatchTokens)]
    [InlineData(512, 2048, 2048)]
    public void AutomaticRowsStayAtTheDevicePreference(int preferred, int maxBatchTokens, int expected)
    {
        Assert.SkipUnless(File.Exists(Model), $"{Model} not present.");
        var known = new KnownDeviceOptions();
        known.OptionalFeatures.Add(DeviceFeatures.Float16);
        var profile = new VulkanProvider().CreateKnownProfile("android-adreno", known);
        using var inner = new VulkanProfileDevice(profile, new DeviceOptions());
        using var device = new PreferringDevice(inner, preferred);
        var log = new List<string>();
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = Model,
            Devices = [new DeviceSlot { Device = device }],
            ContextLength = 8192,
            Slots = 2,
            MaxBatchTokens = maxBatchTokens,
            DeviceReserveBytes = 0,
            Log = log.Add,
        }, cancellationToken: TestContext.Current.CancellationToken));

        Assert.Equal(expected, model.BatchTokens);
        string? line = log.FirstOrDefault(l => l.StartsWith("Rows per forward pass", StringComparison.Ordinal));
        TestContext.Current.TestOutputHelper?.WriteLine(line ?? "(explicit rows per pass)");
        if (maxBatchTokens == 0 && preferred > 0 && preferred < LlmModel.AutomaticMaxBatchTokens)
        {
            Assert.Contains($"device preference {preferred}", line, StringComparison.Ordinal);
        }
    }

    /// <summary>Runs as <paramref name="inner"/> and reports <paramref name="preferred"/> as its <see cref="DeviceInfo.PreferredPrefillRows"/>.</summary>
    private sealed class PreferringDevice(IComputeDevice inner, int preferred) : IComputeDevice
    {
        public DeviceInfo Info { get; } = inner.Info with { PreferredPrefillRows = preferred };

        public long AvailableMemory => inner.AvailableMemory;

        public long LargestWeightBuffer => inner.LargestWeightBuffer;

        public OpSupport Supports(Node node) => inner.Supports(node);

        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => inner.Compile(segment, options);

        public void Dispose()
        {
        }
    }
}
