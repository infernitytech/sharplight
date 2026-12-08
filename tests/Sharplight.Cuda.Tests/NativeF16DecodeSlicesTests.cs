using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The K-split decode form of the hand-written f16 GEMM (#1960, <c>gemm_f16_native.cu</c>'s <c>H_DKS</c>) at Gemma 4's per-layer-input
/// shapes: gate = GELU(tanh)(x · W1ᵀ) · p ([2560 → 256], the group and the f16 copy the next product reads in the last block's store) and
/// y = gate · W2ᵀ ([256 → 2560], K too short for gemm_cm2 to split: unsplit, the ranged copy's row scales undone in the store, no
/// f16_range_unscale launch). One row of x reaches 2^15 (its f16 copy is row-scaled) and one row of the gate does (its copy is flagged and
/// completed by the range fix-up in the gate's launch, #2362). Decode batches of 9-64 rows, one ending inside a 16-row fragment, against the CPU and the generated GEMMs.
/// Sliced (#2101): p is a column slice of a wider input, as Gemma 4's per-layer input of one layer is of the [T, layers · 256] tensor; the
/// store reads it at its row stride (no dense_f32 copy).
/// </summary>
public sealed class NativeF16DecodeSlicesTests
{
    private const int Hidden = 2560;
    private const int Inner = 256;

    [Theory]
    [InlineData(9, false)]
    [InlineData(16, false)]
    [InlineData(37, false)]
    [InlineData(64, false)]
    [InlineData(16, true)]
    [InlineData(37, true)]
    public void PerLayerInputProductsMatchTheCpuAndTheGeneratedGemms(int rows, bool sliced)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmF16), "The GPU has no hand-written f16 GEMM (compute capability below 8.0).");
        var cpuProvider = new Cpu.CpuProvider();

        var expected = Run(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, sliced, null);
        var launches = new List<string>();
        var actual = Run(provider.OpenDevice(info), rows, sliced, launches);
        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeGemmF16);
        var reference = Run(provider.OpenDevice(info, generated), rows, sliced, null);

        Assert.Contains(launches, l => l.Contains($"[{Hidden}→{Inner}]", StringComparison.Ordinal) && l.Contains(" slices fused[GeluTanh,Mul] f16 copy", StringComparison.Ordinal));
        Assert.Contains(launches, l => l.Contains($"[{Inner}→{Hidden}]", StringComparison.Ordinal) && l.Contains(" slices", StringComparison.Ordinal));
        Assert.DoesNotContain(launches, l => l.Contains("f16_range_unscale", StringComparison.Ordinal));
        // #2362: the gate's last tile completes the flagged rows of its ranged copy in the launch.
        Assert.DoesNotContain(launches, l => l.Contains("f16_range_fixup", StringComparison.Ordinal));
        Assert.DoesNotContain(launches, l => l.Contains("gemm_cm2", StringComparison.Ordinal));
        Assert.DoesNotContain(launches, l => l.Contains("dense_f32", StringComparison.Ordinal));
        for (int t = 0; t < rows; t++)
        {
            // Per row: the scaled rows are orders of magnitude larger than the others.
            double scale = Enumerable.Range(0, Hidden).Max(c => Math.Abs(expected[t * Hidden + c]));
            for (int c = 0; c < Hidden; c++)
            {
                int i = t * Hidden + c;
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 4e-3 * scale, $"y[{t}, {c}]: {actual[i]} vs {expected[i]}");
                Assert.True(Math.Abs(reference[i] - actual[i]) <= 2e-4 * scale, $"y[{t}, {c}]: {actual[i]} vs the generated GEMMs' {reference[i]}");
            }
        }
    }

    /// <summary>
    /// y = (GELU(tanh)(x · W1ᵀ) · p) · W2ᵀ on bf16 weights; x row 3 reaches 4.5 · 10^4, p row 5 scales its gate past 2^15. With
    /// <paramref name="sliced"/> p is columns [256, 512) of an input of 768 columns.
    /// </summary>
    private static float[] Run(IComputeDevice device, int rows, bool sliced, List<string>? launches)
    {
        using (device)
        {
            var tg = new TG("cuda-f16-decode-slices");
            var x = tg.InF("x", TG.T, Hidden);
            int pColumns = sliced ? 3 * Inner : Inner;
            var pIn = tg.InF("p", TG.T, pColumns);
            var p = sliced ? tg.B.Slice(pIn, 1, Inner, Inner) : pIn;
            var gate = tg.B.Mul(tg.B.Unary("GeluTanh", tg.B.MatMul(x, tg.RandW("w1", DataType.BF16, 0.05f, Inner, Hidden))), p);
            tg.B.Output("y", tg.B.MatMul(gate, tg.RandW("w2", DataType.BF16, 0.05f, Hidden, Inner)));
            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64 },
                DeviceReserveBytes = 0,
            });
            var xs = new float[rows * Hidden];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (i % 7 - 3) * 0.25f * (i / Hidden == 3 ? 6e4f : 1f);
            }

            var ps = new float[rows * pColumns];
            for (int i = 0; i < ps.Length; i++)
            {
                int c = i % pColumns;
                ps[i] = (c % 5 - 2) * 0.5f * (i / pColumns == 5 ? 1e5f : 1f) * (sliced && c / Inner != 1 ? 3f : 1f);
            }

            model.SetInput(graph.Inputs.Single(i => i.Name == "x"), System.Runtime.InteropServices.MemoryMarshal.AsBytes(xs.AsSpan()));
            model.SetInput(graph.Inputs.Single(i => i.Name == "p"), System.Runtime.InteropServices.MemoryMarshal.AsBytes(ps.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            CudaSegment[] cuda = launches is null ? [] : [.. model.Segments.OfType<CudaSegment>()];
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            // Twice: the second run sees the counts and flags the first left (zero again after its fix-ups).
            model.Run(parameters);
            model.Run(parameters);
            foreach (var segment in cuda)
            {
                launches!.AddRange(segment.ProfileData.Keys);
                segment.Profile = false;
            }

            var output = new float[rows * Hidden];
            model.GetOutput<float>("y", output);
            return output;
        }
    }
}
