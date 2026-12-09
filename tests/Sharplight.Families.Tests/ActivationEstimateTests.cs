using System.Globalization;
using System.Text;
using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Metal;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// The activation arena estimate (<see cref="PlacementPlanner.EstimateArena"/>, #1153) against the arena the GPU lowering allocates for the
/// same decoder (<see cref="CompileOnlySegment.Buffers"/> of a profile device; no GPU needed): at least the lowered arena and at most 1.5 times
/// it, on the Android Adreno Vulkan profile at 512 / 2048 / 4096 rows and on the Apple family 10 Metal and RTX 4090 CUDA profiles at 2048
/// rows (CUDA only where NVRTC loads). On CUDA at most 1.75 times: its fused gate / up launches serve K-quant pairs at every row count, so
/// the arena holds no separate products and sits at the live peak (#2487: Qwen3-4B 235 MiB against an estimate of 372, 1.58 times), while
/// the device-independent estimate keeps room for the devices that write them. The estimate before #1153 (four largest outputs, with every
/// row's logits in the rows-per-pass choice) counted 4-40 times the arena, which pinned the automatic rows per pass of 1 GiB-allocation devices to the 512 floor.
/// </summary>
/// <remarks>Models: as <see cref="PhoneAllocationLimitTests"/> (skipped when absent).</remarks>
[Collection(WindowKvPrecompileCollection.Name)]
public sealed class ActivationEstimateTests
{
    private const int Context = 32768;

    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf");

    public static TheoryData<string> Cases() => PhoneAllocationLimitTests.Cases();

    [Theory]
    [MemberData(nameof(Cases))]
    public void ArenaEstimateTracksTheLoweredArena(string name)
    {
        string path = Path.Combine(Models, name);
        Assert.SkipUnless(File.Exists(path), $"{path} not present.");
        var known = new KnownDeviceOptions();
        known.OptionalFeatures.Add(DeviceFeatures.Float16);
        var devices = new List<(IComputeDevice Device, int[] Rows, double MaxRatio)>
        {
            (new VulkanProfileDevice(new VulkanProvider().CreateKnownProfile("android-adreno", known), new DeviceOptions()), [512, 2048, 4096], 1.5),
            (new MetalProfileDevice(new MetalProvider().CreateKnownProfile("apple10"), new DeviceOptions()), [2048], 1.5),
        };
        if (NvrtcTranslator.NvrtcVersion is not null)
        {
            using var cuda = new CudaProvider();
            devices.Add((new CudaProfileDevice(cuda.CreateKnownProfile("rtx-4090"), new DeviceOptions()), [2048], 1.75));
        }

        var report = new StringBuilder();
        var failures = new List<string>();
        try
        {
            foreach (var (device, rowsList, maxRatio) in devices)
            {
                foreach (int rows in rowsList)
                {
                    using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
                    {
                        ModelPath = path,
                        Devices = [new DeviceSlot { Device = device }],
                        ContextLength = Context,
                        MaxBatchTokens = rows,
                        DeviceReserveBytes = 0,
                    }, cancellationToken: TestContext.Current.CancellationToken));
                    // The hosts' one-slot multi-sequence decoder, compiled from its plan (Sharplight Server's batching engine runs it).
                    using var decoder = MultiSequenceCompilation.Compile(model.PlanBatchDecoder(1, Context, singleSlotSession: false)!);
                    var compiled = decoder.Compiled;
                    long arena = compiled.Segments.OfType<CompileOnlySegment>().SelectMany(s => s.Buffers).Where(b => b.Kind == BufferKind.Activations).Max(b => b.Bytes);
                    long estimate = PlacementPlanner.EstimateArena(model.Definition.Graph(WellKnown.DecodeGraph), new CompileOptions
                    {
                        MaxTokens = rows,
                        ContextLength = Context,
                        SymbolBounds = new Dictionary<string, long> { ["R"] = 1 },
                    });
                    double ratio = estimate / (double)arena;
                    string line = string.Create(CultureInfo.InvariantCulture, $"{device.Info.Name}, {rows} rows: arena {arena >> 20} MiB, estimate {estimate >> 20} MiB ({ratio:F2}x)");
                    report.AppendLine(line);
                    if (ratio < 1 || ratio > maxRatio)
                    {
                        failures.Add(line);
                    }
                }
            }
        }
        finally
        {
            foreach (var (device, _, _) in devices)
            {
                device.Dispose();
            }
        }

        TestContext.Current.TestOutputHelper?.WriteLine(report.ToString());
        Assert.True(failures.Count == 0, "the arena estimate is outside 1-1.5 (CUDA 1.75) times the lowered arena:\n" + string.Join("\n", failures));
    }
}
