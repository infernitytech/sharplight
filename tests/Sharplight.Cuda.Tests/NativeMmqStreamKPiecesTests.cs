using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Tests;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Stream-K with pieces summed by each tile's owner (<c>gemm_mmq_native.cu</c> <c>MQN_SK 2</c>, #2477): Q4Z_G32 matmuls with integer zero
/// points at batches of one 64-row token tile whose grids lie under one round of column tiles — [5120 → 0.68 x 128 x SMs] (Qwen3.8-27B's
/// in_proj on 188 SMs: 40 steps per tile, ~27 per block, so a tile is two or three blocks' pieces) and [8192 → 1024] (8 tiles of 64 steps:
/// ~3 steps per block, a tile summed from ~20 pieces), and a sibling pair over the same x in the q / k / v form of the same width (in_proj's
/// two members, 0.4 + 0.28 rounds). The pieces' boundaries depend on the grid and the column tiles only, so a row's outputs at 33 rows must
/// equal bit for bit those at 48 rows, and every output must be close to the CPU's product.
/// </summary>
public sealed class NativeMmqStreamKPiecesTests
{
    [Theory]
    [InlineData(5120, 0, false)]
    [InlineData(8192, 1024, false)]
    [InlineData(5120, 0, true)]
    public void PiecesAreRowInvariantAndMatchTheCpu(int k, int n, bool pair)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmInt8), "The GPU has no int8 MMA GEMM (compute capability below 8.0).");
        // Decode batches of 33-64 rows take the int8 GEMM only where it is not preferred (Blackwell: #1652, #1943).
        Assert.SkipWhen(info.Features.Contains(DeviceFeatures.NativeGemmInt8Preferred), "The int8 GEMM serves Q4Z from 65 rows on this GPU.");
        Assert.SkipUnless(Shaders.DiagnosticSwitches.NativeMmqZint, "SHARPLIGHT_NATIVE_MMQ_ZINT=0.");
        Assert.SkipUnless(Shaders.DiagnosticSwitches.NativeMmqStreamKPieces, "SHARPLIGHT_NATIVE_MMQ_SK_PIECES=0.");
        int sms;
        using (var probe = (CudaDevice)provider.OpenDevice(info))
        {
            sms = probe.Properties.Multiprocessors;
        }

        int[] widths = n > 0 ? [n] : pair ? [128 * (int)Math.Round(sms * 0.4), 128 * (int)Math.Round(sms * 0.28)] : [128 * (int)Math.Round(sms * 0.68)];
        var launches = new List<string>();
        var at48 = Run(provider.OpenDevice(info), 48, k, widths, launches);
        // (Profiles drop a launch name's second word: the multi-output form's "multi".)
        Assert.Contains(launches, l => l.Contains("native mmq", StringComparison.Ordinal)
                                       && l.Contains($"[{k}→{string.Join("+", widths)}]", StringComparison.Ordinal));
        var at33 = Run(provider.OpenDevice(info), 33, k, widths);
        var cpuProvider = new Cpu.CpuProvider();
        var cpu = Run(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), 48, k, widths);
        for (int m = 0; m < widths.Length; m++)
        {
            int w = widths[m];
            double scale = cpu[m].Max(MathF.Abs);
            for (int i = 0; i < at48[m].Length; i++)
            {
                if (i < 33 * w)
                {
                    Assert.True(BitConverter.SingleToInt32Bits(at33[m][i]) == BitConverter.SingleToInt32Bits(at48[m][i]),
                        $"y{m}[{i / w}, {i % w}]: {at33[m][i]} at 33 rows vs {at48[m][i]} at 48 rows");
                }

                // 8-bit activations on the GPU against the CPU's products.
                Assert.True(Math.Abs(cpu[m][i] - at48[m][i]) <= 2e-2 * scale, $"y{m}[{i / w}, {i % w}]: {at48[m][i]} vs the CPU's {cpu[m][i]}");
            }
        }
    }

    /// <summary>
    /// x W_m of <paramref name="rows"/> rows per width (x: an RMS-normed input, so that the products' activations are quantized as in a
    /// layer; several widths: sibling products of the same x).
    /// </summary>
    private static float[][] Run(IComputeDevice device, int rows, int k, int[] widths, List<string>? launches = null)
    {
        using (device)
        {
            var tg = new TG("cuda-mmq-stream-k-pieces");
            var x = tg.B.RmsNorm(tg.InF("x", TG.T, k), tg.W("norm", DataType.F32, new Shape(k), Rnd.WeightBytes(DataType.F32, k, 61, 1f)), 1e-6f);
            for (int m = 0; m < widths.Length; m++)
            {
                string name = $"w{m}";
                tg.Weights[name] = new WeightInfo
                {
                    Name = name, Type = DataType.Q4Z_G32, Shape = new Shape(widths[m], k),
                    Source = new MemSource(Rnd.WeightBytes(DataType.Q4Z_G32, (long)widths[m] * k, 81 + m, 0.05f)), IntegerZero = true,
                };
                tg.B.Output($"y{m}", tg.B.MatMul(x, tg.B.Weight(name)));
            }

            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64 },
                DeviceReserveBytes = 0,
            });
            var input = new float[rows * k];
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

            var outputs = new float[widths.Length][];
            for (int m = 0; m < widths.Length; m++)
            {
                outputs[m] = new float[rows * widths[m]];
                model.GetOutput<float>($"y{m}", outputs[m]);
            }

            return outputs;
        }
    }
}
