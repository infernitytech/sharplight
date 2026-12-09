using System.Globalization;
using System.Text;
using Sharplight.Architectures;
using Sharplight.Cuda;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tasks;

namespace Sharplight.Families.Tests;

/// <summary>
/// The arena estimate of Kokoro's graphs (<see cref="PlacementPlanner.EstimateArena"/>) against what the GPU lowering allocates for them at the
/// sizes <see cref="KokoroSynthesizer"/> compiles (<see cref="CompileOnlySegment.Buffers"/> of a profile device; no GPU needed), on the RTX 4090
/// CUDA profile (#2469; the mobile Vulkan profiles' largest buffer cannot hold the acoustic decoder's arena at 3,000 frames). The acoustic decoder's Conv1d layers over 120·T + 1 samples run as im2col +
/// GEMM, whose f32 column matrix (1,933 MiB at 3,000 frames) the lowering allocates next to the values alive at that dependency level: the CUDA
/// arena was 3,680 MiB against an estimate of 2,636 (1.5 times the live peak of 1,757 MiB) before the estimate counted that scratch and freed
/// values as the lowering does, at the end of their last reader's level. The arena estimate must be within 0.95-1.5 times the lowered arena,
/// the whole estimate at least every buffer of the compilation.
/// </summary>
/// <remarks>Model: <c>~/models/tts/kokoro</c> (skipped when absent).</remarks>
public sealed class KokoroArenaEstimateTests
{
    private static readonly string ModelPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "tts", "kokoro");

    [Fact]
    public void EstimateCoversTheCompilation()
    {
        Assert.SkipUnless(Directory.Exists(ModelPath) && Directory.EnumerateFiles(ModelPath, "*.pth").Any(), $"{ModelPath} not present.");
        Assert.SkipUnless(NvrtcTranslator.NvrtcVersion is not null, "NVRTC is not available.");
        var devices = new List<IComputeDevice>();
        using (var cuda = new CudaProvider())
        {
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
                    ModelPath = ModelPath,
                    Devices = [new DeviceSlot { Device = device }],
                    DeviceReserveBytes = 0,
                }, TestContext.Current.CancellationToken);
                foreach (var (role, rows) in new[] { (KokoroAdapter.TextRole, (long)KokoroSynthesizer.ContextLength(model)), (KokoroAdapter.AcousticRole, KokoroSynthesizer.MaxFrames(model)) })
                {
                    var graph = model.ComponentGraph(role);
                    var options = new CompileOptions { MaxTokens = rows, ActivationPrecision = model.ActivationPrecisionOf(graph.Name) };
                    long arenaEstimate = PlacementPlanner.EstimateArena(graph, options);
                    var footprint = model.EstimateGraph(graph, null, rows, null);
                    using var compiled = model.Compile(graph, null, rows, null, TestContext.Current.CancellationToken);
                    var buffers = compiled.Segments.OfType<CompileOnlySegment>().SelectMany(s => s.Buffers).ToList();
                    long arena = buffers.Where(b => b.Kind == BufferKind.Activations).Max(b => b.Bytes);
                    long held = buffers.Sum(b => b.Bytes);
                    long estimate = footprint.WeightBytes + footprint.StateBytes + footprint.ActivationBytes;
                    double ratio = arenaEstimate / (double)arena;
                    string line = string.Create(CultureInfo.InvariantCulture,
                        $"{device.Info.Name}, {role}/{graph.Name} at {rows} rows: arena {arena >> 20} MiB, estimate {arenaEstimate >> 20} MiB ({ratio:F2}x); compilation {held >> 20} MiB, footprint {estimate >> 20} MiB");
                    report.AppendLine(line);
                    // The text encoder's arena is a few MiB of split-K and attention scratch next to a small live set: only its total counts.
                    if ((role == KokoroAdapter.AcousticRole && ratio is < 0.95 or > 1.5) || estimate < held)
                    {
                        failures.Add(line);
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
