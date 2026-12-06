using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Tests;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Q4Z weights with integer zero points (<see cref="WeightInfo.IntegerZero"/>: GPTQ / AWQ / compressed-tensors) on the int8 MMA GEMM's signed-code
/// form (<c>gemm_mmq_native.cu</c> <c>MQN_ZINT</c>, #1387): the B codes are q - z, so no minimum-term FFMA. A layer of q / k / v (the
/// multi-output form), o (single) and gate / up (the dual form with the q8_1 rows for down) and down, at prompt sizes, against the CPU and
/// against the same weights without the flag (the minimum-term form): close to both, and not bit-identical to the latter, which shows that
/// the flag reached the kernel.
/// </summary>
public sealed class NativeMmqIntegerZeroTests
{
    [Theory]
    [InlineData("q4z_g32", 300)]
    [InlineData("q4z_g32", 512)]
    [InlineData("q4z_g128", 200)]
    [InlineData("q4z_g32", 48)]
    [InlineData("q4z_g128", 48)]
    public void SignedCodesMatchTheMinimumTermForm(string format, int rows)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmInt8), "The GPU has no int8 MMA GEMM (compute capability below 8.0).");
        // Decode batches of 33-64 rows take the int8 GEMM only where it is not preferred (Blackwell: #1652, #1943); elsewhere from 65.
        Assert.SkipWhen(rows <= 64 && info.Features.Contains(DeviceFeatures.NativeGemmInt8Preferred), "The int8 GEMM serves Q4Z from 65 rows on this GPU.");
        Assert.SkipUnless(Shaders.DiagnosticSwitches.NativeMmqZint, "SHARPLIGHT_NATIVE_MMQ_ZINT=0.");
        var type = DataType.Get(format);
        var launches = new List<string>();
        var signed = Run(provider.OpenDevice(info), rows, type, integerZero: true, launches);
        Assert.Contains(launches, l => l.Contains("native mmq", StringComparison.Ordinal));
        var minimum = Run(provider.OpenDevice(info), rows, type, integerZero: false);
        var cpuProvider = new Cpu.CpuProvider();
        var cpu = Run(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, type, integerZero: true);
        for (int o = 0; o < cpu.Length; o++)
        {
            double scale = cpu[o].Max(MathF.Abs);
            bool differs = false;
            for (int i = 0; i < cpu[o].Length; i++)
            {
                // 8-bit activations on the GPU against the CPU's products; the two GPU forms differ in rounding (and the q8_1 rows of
                // gate / up that down reads, by up to one code).
                Assert.True(Math.Abs(cpu[o][i] - signed[o][i]) <= 2e-2 * scale, $"y{o}[{i}]: {signed[o][i]} vs the CPU's {cpu[o][i]}");
                Assert.True(Math.Abs(minimum[o][i] - signed[o][i]) <= 2e-3 * scale, $"y{o}[{i}]: {signed[o][i]} vs the minimum-term form's {minimum[o][i]}");
                differs |= BitConverter.SingleToInt32Bits(minimum[o][i]) != BitConverter.SingleToInt32Bits(signed[o][i]);
            }

            Assert.True(differs, $"y{o}: the signed-code form is bit-identical to the minimum-term form (MQN_ZINT not applied?)");
        }
    }

    /// <summary>Outputs q, k, v, o and down of one layer over the same weights, flagged <paramref name="integerZero"/> or not.</summary>
    private static float[][] Run(IComputeDevice device, int rows, DataType type, bool integerZero, List<string>? launches = null)
    {
        using (device)
        {
            const int K = 1024, Ffn = 2048;
            var tg = new TG("cuda-mmq-integer-zero");
            Value W(string name, long n, long k, int seed)
            {
                tg.Weights[name] = new WeightInfo
                {
                    Name = name, Type = type, Shape = new Shape(n, k), Source = new MemSource(Rnd.WeightBytes(type, n * k, seed, 0.05f)), IntegerZero = integerZero,
                };
                return tg.B.Weight(name);
            }

            var x = tg.B.RmsNorm(tg.InF("x", TG.T, K), tg.W("norm", DataType.F32, new Shape(K), Rnd.WeightBytes(DataType.F32, K, 60, 1f)), 1e-6f);
            tg.B.Output("q", tg.B.MatMul(x, W("wq", 1024, K, 71)));
            tg.B.Output("k", tg.B.MatMul(x, W("wk", 256, K, 72)));
            tg.B.Output("v", tg.B.MatMul(x, W("wv", 256, K, 73)));
            tg.B.Output("o", tg.B.MatMul(x, W("wo", 640, K, 74)));
            var hidden = tg.B.Mul(tg.B.Silu(tg.B.MatMul(x, W("gate", Ffn, K, 75))), tg.B.MatMul(x, W("up", Ffn, K, 76)));
            tg.B.Output("down", tg.B.MatMul(hidden, W("down", K, Ffn, 77)));
            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 512, ContextLength = 512 },
                DeviceReserveBytes = 0,
            });
            var input = new float[rows * K];
            for (int i = 0; i < input.Length; i++)
            {
                input[i] = MathF.Sin(i * 0.37f) + 0.3f * MathF.Cos(i * 0.011f);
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

            string[] names = ["q", "k", "v", "o", "down"];
            int[] widths = [1024, 256, 256, 640, K];
            var outputs = new float[names.Length][];
            for (int i = 0; i < names.Length; i++)
            {
                outputs[i] = new float[rows * widths[i]];
                model.GetOutput<float>(names[i], outputs[i]);
            }

            return outputs;
        }
    }
}
