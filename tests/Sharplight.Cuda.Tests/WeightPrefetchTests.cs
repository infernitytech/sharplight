using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The detached L2 prefetch of a decode matvec's weight after an attention (#568, benchmarks §299): the lowering emits
/// <c>weight_prefetch.cu</c> for a large enough weight behind an attention on devices with bulk copies (9.0 and later), and a captured
/// step graph runs it on the lanes' detached stream without changing any output.
/// </summary>
public sealed class WeightPrefetchTests
{
    private const int Heads = 8;

    private const int HeadSize = 128;

    private const int Hidden = Heads * HeadSize;

    private const float Epsilon = 1e-5f;

    [Theory]
    [InlineData(2048, 120, true)]   // f16 [2048, 1024]: 4 MiB
    [InlineData(512, 120, false)]   // 1 MiB: below the smallest weight the prefetch is for
    [InlineData(2048, 89, false)]   // no bulk copies before 9.0
    public async Task IsEmittedForLargeWeightsBehindAnAttention(int outputs, int computeCapability, bool expected)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        var provider = new CudaProvider();
        var profile = CudaCodeTests.Profile(computeCapability, 99 * 1024);
        var (graph, _, _) = Build(outputs);
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(profile, (device, artifacts, cancellationToken) =>
        {
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64, CacheFor = artifacts.For },
                DeviceReserveBytes = 0,
            });
        }) { DeviceOptions = new DeviceOptions { UseCompilationCache = false } }, TestContext.Current.CancellationToken);

        Assert.NotEmpty(portable.Entries);
        Assert.Equal(expected, portable.Entries.Values.Any(code => Encoding.UTF8.GetString(code.Span).Contains(".entry weight_prefetch", StringComparison.Ordinal)));
    }

    /// <summary>
    /// On a live GPU: decode-sized steps (where the prefetch runs) and an 8-row step (where it does not) give the host product, several
    /// times per shape, so that the step graphs are captured and replayed with the detached launch in them.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(8)]
    public void StepsWithThePrefetchGiveTheProduct(int rows)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        using var device = provider.OpenDevice(info);
        const int outputs = 2048;
        var (graph, input, weight) = Build(outputs);
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64 },
            DeviceReserveBytes = 0,
        });

        var w = MemoryMarshal.Cast<byte, Half>(weight).ToArray();
        for (int step = 0; step < 6; step++)
        {
            // Every row is a sequence of one row (sequence_rows = sequence_keys = 1), so the attention gives v = RmsNorm(x) row by row.
            var x = new float[rows * Hidden];
            for (int i = 0; i < x.Length; i++)
            {
                x[i] = MathF.Sin(i * 0.37f + step) * 0.5f;
            }

            model.SetInput<float>(input, x);
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            model.Run(parameters);
            var y = new float[rows * outputs];
            model.GetOutput<float>("y", y);
            for (int t = 0; t < rows; t++)
            {
                double squares = 0;
                for (int k = 0; k < Hidden; k++)
                {
                    squares += (double)x[t * Hidden + k] * x[t * Hidden + k];
                }

                double norm = 1 / Math.Sqrt(squares / Hidden + Epsilon);
                for (int n = 0; n < outputs; n++)
                {
                    double expected = 0;
                    for (int k = 0; k < Hidden; k++)
                    {
                        expected += (double)(float)w[(long)n * Hidden + k] * x[t * Hidden + k] * norm;
                    }

                    Assert.True(Math.Abs(y[t * outputs + n] - expected) <= 2e-3 * (1 + Math.Abs(expected)),
                        $"step {step} row {t} output {n}: {y[t * outputs + n]} vs {expected}");
                }
            }
        }
    }

    /// <summary>
    /// RmsNorm(x) [T, 1024] as q, k and v of a bidirectional attention over sequences of one row (8 heads of 128), then the output projection with f16
    /// weights [<paramref name="outputs"/>, 1024].
    /// </summary>
    private static (ComputeGraph Graph, Value X, byte[] Weight) Build(int outputs)
    {
        var tg = new TG($"weight-prefetch-{outputs}");
        var x = tg.InF("x", TG.T, Hidden);
        var heads = tg.B.Reshape(tg.B.RmsNorm(x, null, Epsilon), 0, Heads, HeadSize);
        var attention = tg.B.Emit1("Attention", [heads, heads, heads],
            Attributes.From(("scale", 1f / MathF.Sqrt(HeadSize)), ("causal", false), ("sequence_rows", 1L), ("sequence_keys", 1L)));
        var flat = tg.B.Reshape(attention, 0, Hidden);
        var weight = Rnd.WeightBytes(DataType.F16, (long)outputs * Hidden, 11, 0.05f);
        tg.B.Output("y", tg.B.MatMul(flat, tg.W("o_proj", DataType.F16, new Shape(outputs, Hidden), weight)));
        return (tg.B.Build(), x, weight);
    }
}
