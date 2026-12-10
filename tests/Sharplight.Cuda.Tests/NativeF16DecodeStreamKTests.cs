using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The stream-K walk of the hand-written f16 GEMM's decode form (<c>gemm_f16_native.cu</c> <c>H_SK</c> with H_CFG 2, #2847): bf16
/// projections (the single one with a bias row) whose 64-row weight tiles number three more than the SMs (Qwen4-35B-A3B's GDN in_proj [2048 → 8192 + 4096
/// + 64] is 193 tiles on 188 SMs), single and multi-output (three members, the last 64 wide), at decode batches of 33-64 rows (33: x rows
/// past the batch inside the last 16-row fragment, zero-filled). The launch runs stream-K, and its results match the CPU and the generated
/// GEMMs. The outputs come from the second of two unprofiled runs (launched as programmatic dependents where the GPU has them), which
/// sees the flags the first left (zero again).
/// </summary>
public sealed class NativeF16DecodeStreamKTests
{
    private const int K = 2048;

    [Theory]
    [InlineData(33, false)]
    [InlineData(64, false)]
    [InlineData(40, true)]
    [InlineData(64, true)]
    public void StreamKDecodeGemmMatchesTheCpuAndTheGeneratedGemm(int rows, bool multi)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmF16), "The GPU has no hand-written f16 GEMM (compute capability below 8.0).");
        Assert.SkipWhen(Shaders.DiagnosticSwitches.NativeF16DecodeStreamK is false, "SHARPLIGHT_NATIVE_F16_DECODE_SK=0.");
        int sms;
        using (var probe = (CudaDevice)provider.OpenDevice(info))
        {
            sms = probe.Properties.Multiprocessors;
        }

        // Three tiles past one wave: within the default's bound (a fifth of the SMs) from 15 SMs on.
        Assert.SkipWhen(sms < 15, "Fewer than 15 SMs: three tiles past a wave are more than a fifth of them.");
        int n = 64 * (sms + 3);
        int[] widths = multi ? [n - 576, 512, 64] : [n];
        var launches = new List<string>();
        var actual = Run(provider.OpenDevice(info), rows, widths, !multi, launches);
        Assert.Contains(launches, l => l.Contains("native decode", StringComparison.Ordinal) && l.Contains("stream-k", StringComparison.Ordinal));
        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeGemmF16);
        var reference = Run(provider.OpenDevice(info, generated), rows, widths, !multi);
        var cpuProvider = new Cpu.CpuProvider();
        var expected = Run(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, widths, !multi);
        for (int o = 0; o < expected.Length; o++)
        {
            double scale = expected[o].Max(MathF.Abs);
            for (int i = 0; i < expected[o].Length; i++)
            {
                Assert.True(Math.Abs(expected[o][i] - actual[o][i]) <= 2e-3 * scale, $"y{o}[{i / widths[o]}, {i % widths[o]}]: {actual[o][i]} vs {expected[o][i]}");
                Assert.True(Math.Abs(reference[o][i] - actual[o][i]) <= 1e-4 * scale,
                    $"y{o}[{i / widths[o]}, {i % widths[o]}]: {actual[o][i]} vs the generated GEMM's {reference[o][i]}");
            }
        }
    }

    /// <summary>
    /// y_o = x · W_oᵀ (+ b_o with <paramref name="bias"/>) for bf16 weights [<paramref name="widths"/>[o], K] and f32 bias rows of the same activations on
    /// <paramref name="rows"/> rows: a profiled run (its launch labels into <paramref name="launches"/>), then two unprofiled ones.
    /// </summary>
    private static float[][] Run(IComputeDevice device, int rows, int[] widths, bool bias, List<string>? launches = null)
    {
        using (device)
        {
            var tg = new TG("cuda-f16-decode-stream-k");
            var x = tg.InF("x", TG.T, K);
            for (int o = 0; o < widths.Length; o++)
            {
                var y = tg.B.MatMul(x, tg.RandW("w" + o, DataType.BF16, 0.05f, widths[o], K));
                tg.B.Output("y" + o, bias ? tg.B.Add(y, tg.RandW("b" + o, DataType.F32, 0.5f, widths[o])) : y);
            }

            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64 },
                DeviceReserveBytes = 0,
            });
            var input = new float[rows * K];
            for (int i = 0; i < input.Length; i++)
            {
                input[i] = (i % 7 - 3) * 0.25f + (i / K) * 0.01f;
            }

            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            CudaSegment[] cuda = launches is null ? [] : [.. model.Segments.OfType<CudaSegment>()];
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            model.Run(parameters);
            foreach (var segment in cuda)
            {
                launches!.AddRange(segment.ProfileData.Keys);
                segment.Profile = false;
            }

            var outputs = new float[widths.Length][];
            for (int o = 0; o < widths.Length; o++)
            {
                outputs[o] = new float[rows * widths[o]];
            }

            model.Run(parameters);
            model.Run(parameters);
            for (int o = 0; o < widths.Length; o++)
            {
                model.GetOutput<float>("y" + o, outputs[o]);
            }

            return outputs;
        }
    }
}
