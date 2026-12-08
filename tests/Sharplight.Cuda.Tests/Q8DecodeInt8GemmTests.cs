using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Q8_0 decode batches of 17-32 rows on the hand-written int8 MMA GEMM where it is preferred (GeForce Ada, #1689): products with K of at
/// least 4096 (and LM-head-wide outputs) run <c>gemm_mmq_native</c> from 17 rows instead of split-K gemm_cm2, shorter reductions keep
/// gemm_cm2 below 33 rows; 16 rows stay on the skinny GEMM. Every batch matches the CPU oracle.
/// </summary>
public sealed class Q8DecodeInt8GemmTests
{
    [Theory]
    [InlineData(4096, 1024, true)]
    [InlineData(1024, 2048, false)]
    public void Q8DecodeRowsTakeTheInt8GemmFromSeventeenRows(int k, int n, bool deepK)
    {
        const int MaxRows = 64;
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmInt8Preferred), "The GPU does not prefer the int8 MMA GEMM (GeForce Ada).");
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_MMQ_MIN_ROWS") is not null, "SHARPLIGHT_MMQ_MIN_ROWS overrides the rule.");

        var random = new Random(1689);
        var x = new float[(long)MaxRows * k];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        var tg = new TG("cuda-q8-decode-mmq");
        var input = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(input, tg.RandW("w", DataType.Q8_0, 0.05f, n, k)));
        var graph = tg.B.Build();
        var cpuProvider = new Cpu.CpuProvider();
        using var cpuDevice = cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]);
        using var device = provider.OpenDevice(info, new DeviceOptions());
        CompiledModel Compile(IComputeDevice d) => CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = d }],
            Compile = new CompileOptions { MaxTokens = MaxRows, ContextLength = MaxRows },
            DeviceReserveBytes = 0,
        });
        using var cpu = Compile(cpuDevice);
        using var gpu = Compile(device);

        var launches = new List<string>();
        float[] Run(CompiledModel model, int rows)
        {
            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan(0, rows * k)));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            var cuda = model.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            model.Run(parameters);
            launches.AddRange(cuda.SelectMany(c => c.ProfileData.Keys.Select(key => $"T={rows}: {key.Trim(' ', '|')}")));
            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }

            var y = new float[(long)rows * n];
            model.GetOutput<float>("y", y);
            return y;
        }

        int[] sizes = [16, 17, 24, 32, 33];
        foreach (int rows in sizes)
        {
            var expected = Run(cpu, rows);
            var actual = Run(gpu, rows);
            double scale = expected.Max(MathF.Abs);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-2 * scale,
                    string.Create(CultureInfo.InvariantCulture, $"[{k} -> {n}], {rows} rows: y[{i}] {actual[i]} vs {expected[i]}"));
            }
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Distinct()));
        bool Native(int rows) => launches.Any(l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("gemm_mmq_native", StringComparison.Ordinal));
        Assert.False(Native(16), "16 rows took the int8 MMA GEMM (the skinny GEMM serves them)");
        Assert.True(Native(33), "33 rows did not take the int8 MMA GEMM");
        foreach (int rows in new[] { 17, 24, 32 })
        {
            Assert.True(Native(rows) == deepK, $"[{k} -> {n}] at {rows} rows: int8 MMA GEMM {Native(rows)}, expected {deepK}");
        }
    }
}
