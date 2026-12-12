using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Products marked <c>quantized_activations</c> = false (diffusion denoisers, #2558) keep their activations out of the int8 GEMMs but take
/// the f16 tensor-core GEMM on dequantized weights — not the f32 SIMT GEMM that products marked <c>f32_activations</c> run (17x slower on
/// the RTX PRO 6000 at 8,192 rows); <see cref="PerformanceOptions.QuantizedDenoiserActivations"/> brings the int8 GEMM back. Every form
/// matches the CPU within the activation rounding (the CPU's integer dots quantize x as the int8 GEMM does: 1e-7 there, 3.8e-3 against
/// the f16 form, which is the int8 rounding's share).
/// </summary>
public sealed class DenoiserActivationTests
{
    private const int K = 4096;
    private const int N = 4096;
    private const int Rows = 512;

    [Theory]
    [InlineData("q4_k", false, false)]
    [InlineData("q4_k", true, false)]
    [InlineData("q4_k", true, true)]
    [InlineData("q8_0", false, false)]
    [InlineData("q8_0", true, false)]
    [InlineData("q8_0", true, true)]
    public void MarkedProductsTakeTheF16Gemm(string format, bool marked, bool quantizedDenoiserActivations)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0], new DeviceOptions());
        Assert.SkipUnless(device.Info.Features.Contains(DeviceFeatures.NativeGemmInt8), "no native int8 GEMM on this device");
        var type = format == "q8_0" ? DataType.Q8_0 : DataType.Q4_K;

        var random = new Random(2558);
        var x = new float[(long)Rows * K];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        var tg = new TG("cuda-denoiser-activations");
        tg.B.QuantizedMatMulActivations = !marked;
        tg.B.Output("y", tg.B.MatMul(tg.InF("x", TG.T, K), tg.RandW("w", type, 0.05f, N, K)));
        var graph = tg.B.Build();
        CompiledModel Compile(IComputeDevice d) => CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = d }],
            Compile = new CompileOptions
            {
                MaxTokens = Rows,
                ContextLength = Rows,
                Performance = new PerformanceOptions { QuantizedDenoiserActivations = quantizedDenoiserActivations ? true : null },
            },
            DeviceReserveBytes = 0,
        });

        float[] Run(CompiledModel model, List<string>? launches)
        {
            model.SetInput(graph.Inputs.Single(), MemoryMarshal.AsBytes(x.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = Rows;
            var cuda = model.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = launches is not null;
                segment.ResetProfile();
            }

            model.Run(parameters);
            launches?.AddRange(cuda.SelectMany(c => c.ProfileData.Keys.Select(key => key.Trim(' ', '|'))));
            var y = new float[(long)Rows * N];
            model.GetOutput<float>("y", y);
            return y;
        }

        var cpuProvider = new Cpu.CpuProvider();
        using var cpuDevice = cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]);
        using var cpu = Compile(cpuDevice);
        using var gpu = Compile(device);
        var launches = new List<string>();
        var expected = Run(cpu, null);
        var actual = Run(gpu, launches);

        double diff = 0, norm = 0;
        for (long i = 0; i < expected.Length; i++)
        {
            diff += (actual[i] - expected[i]) * (double)(actual[i] - expected[i]);
            norm += expected[i] * (double)expected[i];
        }

        double rms = Math.Sqrt(diff / norm);
        string report = string.Create(CultureInfo.InvariantCulture, $"{format} marked={marked} int8={quantizedDenoiserActivations}: relative RMS {rms:E2}; {string.Join(" | ", launches)}");
        TestContext.Current.SendDiagnosticMessage(report);
        Assert.True(rms < 2e-2, report);
        bool int8 = !marked || quantizedDenoiserActivations;
        Assert.True(launches.Any(l => l.Contains("mmq", StringComparison.Ordinal)) == int8, report);
        Assert.DoesNotContain(launches, l => l.Contains("gemm_wide", StringComparison.Ordinal));
        if (!int8)
        {
            Assert.Contains(launches, l => l.Contains("gemm_cm2", StringComparison.Ordinal) || l.Contains("native", StringComparison.Ordinal));
        }
    }
}
