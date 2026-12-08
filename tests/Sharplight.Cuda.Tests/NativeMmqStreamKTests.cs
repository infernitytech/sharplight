using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Tests;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The stream-K form of the int8 MMA GEMM (<c>gemm_mmq_native.cu</c> <c>MQN_SK</c>, #1959): a gate / up pair of Q4Z_G128 weights with
/// integer zero points whose column tiles number between the SM count and 1.6 times it, at batches of one token tile (48 rows: 64-row
/// tiles, 96 rows: 128-row tiles), where the blocks share all tiles' K steps and a tile's head partial is continued by the next block. Its
/// rows must equal bit for bit those of a 300-row batch (three token tiles: whole tiles, no stream-K; every output's MMA chain over K is the
/// same), and be close to the CPU's products.
/// </summary>
public sealed class NativeMmqStreamKTests
{
    [Theory]
    [InlineData(48, 1.15)]
    [InlineData(96, 1.15)]
    [InlineData(48, 1.5)]
    public void StreamKTilesMatchWholeTiles(int rows, double rounds)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmInt8), "The GPU has no int8 MMA GEMM (compute capability below 8.0).");
        // Decode batches of 33-64 rows take the int8 GEMM only where it is not preferred (Blackwell: #1652, #1943); elsewhere from 65.
        Assert.SkipWhen(rows <= 64 && info.Features.Contains(DeviceFeatures.NativeGemmInt8Preferred), "The int8 GEMM serves Q4Z from 65 rows on this GPU.");
        Assert.SkipUnless(Shaders.DiagnosticSwitches.NativeMmqZint, "SHARPLIGHT_NATIVE_MMQ_ZINT=0.");
        int sms;
        using (var probe = (CudaDevice)provider.OpenDevice(info))
        {
            sms = probe.Properties.Multiprocessors;
        }

        // 2 ffn / 128 column tiles of the dual form, a multiple of 4 (ffn a multiple of 256, the down projection's K) in (sms, 1.6 sms]:
        // ~rounds x the SMs (1.5: past #1959's bound of 1.4, inside #2404's).
        int ffn = 256 * (int)Math.Ceiling(sms * rounds / 4);
        var launches = new List<string>();
        var streamK = Run(provider.OpenDevice(info), rows, ffn, launches);
        Assert.Contains(launches, l => l.Contains("native mmq", StringComparison.Ordinal));
        var whole = Run(provider.OpenDevice(info), 300, ffn);
        var cpuProvider = new Cpu.CpuProvider();
        var cpu = Run(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, ffn);
        double scale = cpu.Max(MathF.Abs);
        for (int i = 0; i < streamK.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(streamK[i]) == BitConverter.SingleToInt32Bits(whole[i]),
                $"hidden[{i / ffn}, {i % ffn}]: {streamK[i]} at {rows} rows vs {whole[i]} at 300 rows");
            // 8-bit activations on the GPU against the CPU's products.
            Assert.True(Math.Abs(cpu[i] - streamK[i]) <= 2e-2 * scale, $"hidden[{i / ffn}, {i % ffn}]: {streamK[i]} vs the CPU's {cpu[i]}");
        }
    }

    /// <summary>SiLU(x W_gate) * (x W_up) of the first <paramref name="rows"/> rows (and the down projection, so that the pair runs as in a layer).</summary>
    private static float[] Run(IComputeDevice device, int rows, int ffn, List<string>? launches = null)
    {
        using (device)
        {
            const int K = 1024;
            var tg = new TG("cuda-mmq-stream-k");
            Value W(string name, long n, long k, int seed)
            {
                tg.Weights[name] = new WeightInfo
                {
                    Name = name, Type = DataType.Q4Z_G128, Shape = new Shape(n, k), Source = new MemSource(Rnd.WeightBytes(DataType.Q4Z_G128, n * k, seed, 0.05f)),
                    IntegerZero = true,
                };
                return tg.B.Weight(name);
            }

            var x = tg.B.RmsNorm(tg.InF("x", TG.T, K), tg.W("norm", DataType.F32, new Shape(K), Rnd.WeightBytes(DataType.F32, K, 60, 1f)), 1e-6f);
            var hidden = tg.B.Mul(tg.B.Silu(tg.B.MatMul(x, W("gate", ffn, K, 75))), tg.B.MatMul(x, W("up", ffn, K, 76)));
            tg.B.Output("hidden", hidden);
            tg.B.Output("down", tg.B.MatMul(hidden, W("down", K, ffn, 77)));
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

            var output = new float[rows * ffn];
            model.GetOutput<float>("hidden", output);
            // The first 48 rows (the stream-K batches' and the 300-row batch's common rows).
            return output[..(48 * ffn)];
        }
    }
}
