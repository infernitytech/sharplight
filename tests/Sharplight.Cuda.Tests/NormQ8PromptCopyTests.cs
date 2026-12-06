using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The row norm writes the q8_1 rows of its int8 GEMM readers for prompt steps (#1778, <c>AddQ8CopyOutput</c>), not only the int-dot
/// matvecs' decode rows: the GEMMs then launch no <c>quantize_q8_1</c> of their own, and where every reader takes those rows the norm skips its
/// f32 rows. A transformer block's shape: h = x + r, n = RmsNorm(h) read by q / k (Q4_K) and v (Q6_K: the int8 GEMM only from 1,024 rows, so
/// its other kernels read the norm's f32 rows or its f16 copy), then m = RmsNorm(h) read only by the gate / up pair (Q4_K). Every step size
/// matches the CPU oracle (a skipped f32 row read by any reader would show as garbage), and the int8 GEMMs' prompt steps run no quantize launch.
/// </summary>
public sealed class NormQ8PromptCopyTests
{
    private const int K = 2048;
    private const int Inner = 5632;
    private const int MaxRows = 320;

    [Fact]
    public void PromptStepsTakeTheNormWrittenQ8RowsAndMatchTheOracle()
    {
        Assert.SkipUnless(Shaders.DiagnosticSwitches.NormQ8Prefill && !Shaders.DiagnosticSwitches.NoNormQ8Copy, "SHARPLIGHT_NORM_Q8_PREFILL=0");
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];

        var random = new Random(1778);
        float[] Values(long count)
        {
            var values = new float[count];
            for (long i = 0; i < count; i++)
            {
                values[i] = (float)(random.NextDouble() * 4 - 2);
            }

            return values;
        }

        var x = Values((long)MaxRows * K);
        var r = Values((long)MaxRows * K);
        var tg = new TG("cuda-norm-q8-prompt-copy");
        var input = tg.InF("x", TG.T, K);
        var residual = tg.InF("r", TG.T, K);
        var h = tg.B.Add(input, residual);
        var n = tg.B.RmsNorm(h, tg.RandW("nw", DataType.F32, 1f, K), 1e-6f);
        tg.B.Output("q", tg.B.MatMul(n, tg.RandW("wq", DataType.Q4_K, 0.03f, K, K)));
        tg.B.Output("k", tg.B.MatMul(n, tg.RandW("wk", DataType.Q4_K, 0.03f, 512, K)));
        tg.B.Output("v", tg.B.MatMul(n, tg.RandW("wv", DataType.Q6_K, 0.03f, 512, K)));
        var m = tg.B.RmsNorm(h, tg.RandW("mw", DataType.F32, 1f, K), 1e-6f);
        var gate = tg.B.MatMul(m, tg.RandW("wg", DataType.Q4_K, 0.03f, Inner, K));
        var up = tg.B.MatMul(m, tg.RandW("wu", DataType.Q4_K, 0.03f, Inner, K));
        tg.B.Output("gu", tg.B.Mul(tg.B.Silu(gate), up));
        var graph = tg.B.Build();
        (string Name, int Width)[] outputs = [("q", K), ("k", 512), ("v", 512), ("gu", Inner)];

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
        Dictionary<string, float[]> Run(CompiledModel model, int rows)
        {
            model.SetInput(graph.Inputs[0], MemoryMarshal.AsBytes(x.AsSpan(0, rows * K)));
            model.SetInput(graph.Inputs[1], MemoryMarshal.AsBytes(r.AsSpan(0, rows * K)));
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

            var result = new Dictionary<string, float[]>();
            foreach (var (name, width) in outputs)
            {
                var values = new float[(long)rows * width];
                model.GetOutput<float>(name, values);
                result[name] = values;
            }

            return result;
        }

        int[] sizes = [1, 8, 40, 96, 200, MaxRows];
        foreach (int rows in sizes)
        {
            var expected = Run(cpu, rows);
            var actual = Run(gpu, rows);
            foreach (var (name, _) in outputs)
            {
                double scale = expected[name].Max(MathF.Abs);
                for (int i = 0; i < expected[name].Length; i++)
                {
                    Assert.True(Math.Abs(expected[name][i] - actual[name][i]) <= 2e-2 * scale,
                        string.Create(CultureInfo.InvariantCulture, $"{name}, {rows} rows: [{i}] {actual[name][i]} vs {expected[name][i]} (max |y| {scale})"));
                }
            }
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Distinct()));
        int Quantizes(int rows) => launches.Count(l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("quantize_q8_1", StringComparison.Ordinal));
        bool Int8Gemm(int rows) => launches.Any(l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("mmq", StringComparison.Ordinal));
        Assert.SkipUnless(Int8Gemm(MaxRows), "The Q4_K products do not take an int8 GEMM at the largest step on this GPU.");
        foreach (int rows in new[] { 200, MaxRows })
        {
            Assert.True(Quantizes(rows) == 0, string.Create(CultureInfo.InvariantCulture,
                $"{Quantizes(rows)} quantize_q8_1 launches at {rows} rows: the int8 GEMMs did not take the norm-written q8_1 rows"));
        }
    }
}
