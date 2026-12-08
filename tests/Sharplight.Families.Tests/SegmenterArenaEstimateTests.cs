using System.Globalization;
using System.Text;
using Sharplight.Cuda;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// The footprint estimate of Mask2Former / OneFormer segmenter graphs (<see cref="TaskModel.EstimateComponent"/>, i.e.
/// <see cref="PlacementPlanner.Estimate(Sharplight.Graph.ComputeGraph, CompileOptions, IEnumerable{DeviceSlot}, int, long, long)"/>) against what
/// the GPU lowering allocates for the same graph (<see cref="CompileOnlySegment.Buffers"/> of a profile device; no GPU needed), on the RTX 4090
/// CUDA profile (where NVRTC loads) and the Android Adreno Vulkan profile (#2468). Before #2468 the liveness counted graph order while the
/// lowering runs by dependency level (OneFormer swin-large: 267 MiB live against a 544 MiB CUDA arena) and graph constants (55 MiB of sine
/// tables and Swin shift masks) were not counted, so the estimate was below the compilation (1,543 against 1,550 MiB).
/// The arena estimate must be within 0.95-1.5 times the lowered arena (OneFormer dinat-large's CUDA arena grows to 1.57 times the
/// level-order peak through its placement alternatives), the whole estimate at least every buffer of the compilation.
/// </summary>
/// <remarks>Models: <c>~/models/vision/&lt;name&gt;</c> (skipped when absent).</remarks>
public sealed class SegmenterArenaEstimateTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "vision");

    [Theory]
    [InlineData("oneformer-ade20k-swin-large")]
    [InlineData("oneformer-ade20k-dinat-large")]
    [InlineData("mask2former-swin-large-ade-semantic")]
    [InlineData("mask2former-swin-tiny-ade-semantic")]
    public void EstimateCoversTheCompilation(string name)
    {
        string path = Path.Combine(Models, name);
        Assert.SkipUnless(File.Exists(Path.Combine(path, "config.json")), $"{path} not present.");
        var known = new KnownDeviceOptions();
        known.OptionalFeatures.Add(DeviceFeatures.Float16);
        var devices = new List<IComputeDevice>
        {
            new VulkanProfileDevice(new VulkanProvider().CreateKnownProfile("android-adreno", known), new DeviceOptions()),
        };
        if (NvrtcTranslator.NvrtcVersion is not null)
        {
            using var cuda = new CudaProvider();
            devices.Add(new CudaProfileDevice(cuda.CreateKnownProfile("rtx-4090"), new DeviceOptions()));
        }

        var report = new StringBuilder();
        var failures = new List<string>();
        try
        {
            foreach (var device in devices)
            {
                using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions
                {
                    ModelPath = path,
                    Devices = [new DeviceSlot { Device = device }],
                    DeviceReserveBytes = 0,
                }, TestContext.Current.CancellationToken);
                foreach (var component in model.Description.Components)
                {
                    foreach (string graph in component.Graphs)
                    {
                        var resolved = model.ResolveComponent(component.Role, graph, null);
                        var bounds = new Dictionary<string, long>(component.SymbolBounds, StringComparer.Ordinal);
                        var options = new CompileOptions
                        {
                            MaxTokens = bounds.Remove(Sharplight.Models.WellKnown.TokenSymbol, out long rows) ? rows : model.Options.MaxBatchTokens,
                            SymbolBounds = bounds,
                            ActivationPrecision = model.ActivationPrecisionOf(resolved.Name),
                        };
                        long arenaEstimate = PlacementPlanner.EstimateArena(resolved, options);
                        var footprint = model.EstimateComponent(component.Role, graph);
                        using var compiled = model.CompileComponent(component.Role, graph, cancellationToken: TestContext.Current.CancellationToken);
                        var buffers = compiled.Segments.OfType<CompileOnlySegment>().SelectMany(s => s.Buffers).ToList();
                        long arena = buffers.Where(b => b.Kind == BufferKind.Activations).Max(b => b.Bytes);
                        long held = buffers.Sum(b => b.Bytes);
                        long estimate = footprint.WeightBytes + footprint.StateBytes + footprint.ActivationBytes;
                        double ratio = arenaEstimate / (double)arena;
                        string line = string.Create(CultureInfo.InvariantCulture,
                            $"{device.Info.Name}, {component.Role}/{graph}: arena {arena >> 20} MiB, estimate {arenaEstimate >> 20} MiB ({ratio:F2}x); compilation {held >> 20} MiB, footprint {estimate >> 20} MiB");
                        report.AppendLine(line);
                        if (ratio is < 0.95 or > 1.5 || estimate < held)
                        {
                            failures.Add(line);
                        }
                    }
                }
            }
        }
        finally
        {
            foreach (var device in devices)
            {
                device.Dispose();
            }
        }

        TestContext.Current.TestOutputHelper?.WriteLine(report.ToString());
        Assert.True(failures.Count == 0, "the estimate does not track the compilation:\n" + string.Join("\n", failures));
    }
}
