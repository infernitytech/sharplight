using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>
/// <c>fa</c>'s tensor-op form (<c>FA_TM</c>, #1140): S = Q·Kᵀ and O += P·V as Metal 4 matmul2d with the output accumulators carried in
/// registers, against the same device without tensor operations, for bidirectional (encoder) attention: the 8x8 simdgroup-matrix forms
/// under reduced precision (<c>fm</c>'s FULL_ATTN form for plain single sequences since #1440, else <c>FA_FRAG8</c>), the f32 encoder kernel (<c>fes</c>) under strict precision (the split-f16 <c>fa</c> only fits
/// 32 KiB of threadgroup memory without FA_FRAG8's P·V staging).
/// </summary>
public sealed class TensorOpsFlashAttentionTests
{
    /// <summary>
    /// Reduced precision (single f16 products) and strict precision (split f16: three products each, per-row / per-tile scales): one
    /// sequence (a vision tower's 197 rows, Whisper's 1500 with key splits), batched sequences, cross attention over more keys than
    /// queries, key and per-query masks, a symmetric window, head sizes 64 / 80 / 96 (V padded past the K width) / 128, row counts that
    /// leave partial tiles, and magnitudes far outside f16's range.
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Strict, 1, 197, 197, 12, 64, 0, 0, 2f)]
    [InlineData(MatrixPrecision.Reduced, 1, 197, 197, 12, 64, 0, 0, 2f)]
    [InlineData(MatrixPrecision.Strict, 1, 1500, 1500, 6, 64, 0, 0, 2f)]
    [InlineData(MatrixPrecision.Reduced, 1, 1500, 1500, 6, 64, 0, 0, 2f)]
    [InlineData(MatrixPrecision.Reduced, 3, 50, 50, 4, 80, 0, 0, 2f)]
    [InlineData(MatrixPrecision.Reduced, 2, 77, 300, 4, 128, 1, 0, 2f)]
    [InlineData(MatrixPrecision.Strict, 2, 77, 300, 4, 64, 1, 0, 2f)]
    [InlineData(MatrixPrecision.Strict, 1, 100, 100, 4, 64, 2, 0, 2f)]
    [InlineData(MatrixPrecision.Reduced, 1, 130, 130, 2, 96, 0, 0, 2f)]
    [InlineData(MatrixPrecision.Strict, 1, 97, 97, 4, 64, 0, 40, 2f)]
    [InlineData(MatrixPrecision.Strict, 2, 97, 97, 4, 64, 0, 0, 1e6f)]
    public void TensorOpsFlashAttentionMatchesTheSimdgroupMatrixForm(MatrixPrecision precision, int batch, int rows, int keys, int heads, int d, int mask,
        int window, float magnitude)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.MatrixTensorOps), "The device has no Metal 4 tensor operations on matrix units.");

        var simdgroup = new DeviceOptions();
        simdgroup.DisabledFeatures.Add(DeviceFeatures.MatrixTensorOps);
        var expected = RunAttention(provider.OpenDevice(info, simdgroup), precision, batch, rows, keys, heads, d, mask, window, magnitude, out var expectedSources);
        var actual = RunAttention(provider.OpenDevice(info), precision, batch, rows, keys, heads, d, mask, window, magnitude, out var actualSources);

        Assert.DoesNotContain(expectedSources, source => source.Contains("sl_fat_", StringComparison.Ordinal));
        Assert.Contains(actualSources, source => source.Contains("sl_fat_", StringComparison.Ordinal) && MetalTensorOps.Uses(source));
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Sqrt(expected.Average(v => (double)v * v));
        Assert.True(scale > 1e-3, $"rms {scale}");
        // Reduced precision multiplies the same f16 values in both forms (only the summation order differs); strict precision is
        // f32-accurate in both kernels.
        double tolerance = precision == MatrixPrecision.Strict ? 2e-5 : 2e-3;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * scale, $"o[{i}]: {actual[i]} vs {expected[i]} (rms {scale})");
        }
    }

    /// <summary>
    /// Bidirectional attention of <paramref name="batch"/> sequences of <paramref name="rows"/> queries over <paramref name="keys"/> keys
    /// (f32 Q / K / V); mask 1 = one bias per key row (every third key masked), 2 = a per-query [rows, keys] mask; <paramref name="window"/>
    /// &gt; 0: a symmetric window (self-attention, one sequence).
    /// </summary>
    private static float[] RunAttention(IComputeDevice device, MatrixPrecision precision, int batch, int rows, int keys, int heads, int d, int mask, int window,
        float magnitude, out List<string> sources)
    {
        using (device)
        {
            var tg = new TG("metal-fa-tm");
            long t = (long)batch * rows, s = (long)batch * keys;
            var q = tg.InF("q", Dim.Of(t), heads, d);
            var k = tg.InF("k", Dim.Of(s), heads, d);
            var v = tg.InF("v", Dim.Of(s), heads, d);
            var attributes = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(d)), ("causal", false) };
            if (window > 0)
            {
                attributes.Add(("window", (long)window));
            }

            if (batch > 1 || keys != rows)
            {
                attributes.Add((BatchedAttention.RowsAttribute, (long)rows));
                attributes.Add((BatchedAttention.KeysAttribute, (long)keys));
            }

            Value[] operands = [q, k, v];
            if (mask == 1)
            {
                operands = [.. operands, tg.Const("mask", [.. Enumerable.Range(0, (int)s).Select(j => j % 3 == 2 ? -10000f : 0.25f * (j % 5))], s)];
            }
            else if (mask == 2)
            {
                operands = [.. operands, tg.Const("mask", [.. Enumerable.Range(0, rows * keys).Select(i => i % keys > i / keys + 1 ? float.NegativeInfinity : 0.1f * (i % 7))],
                    rows, keys)];
            }

            tg.B.Output("o", tg.B.Emit1("Attention", operands, Attributes.From([.. attributes])));
            var graph = tg.B.Build();
            var compiled = new System.Collections.Concurrent.ConcurrentBag<string>();
            ((MetalDevice)device).InvalidSourceFor = kernel =>
            {
                compiled.Add(System.Text.Encoding.UTF8.GetString(kernel.Code));
                return false;
            };
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = (int)Math.Max(t, s), ContextLength = (int)Math.Max(t, s), MatrixPrecision = precision },
                DeviceReserveBytes = 0,
            });
            float[][] data = [Rnd.F(t * heads * d, 1, magnitude), Rnd.F(s * heads * d, 2, magnitude), Rnd.F(s * heads * d, 3, 1f)];
            for (int i = 0; i < 3; i++)
            {
                model.SetInput(graph.Inputs[i], System.Runtime.InteropServices.MemoryMarshal.AsBytes(data[i].AsSpan()));
            }

            model.Run(new RunParameters());
            var values = new float[t * heads * d];
            model.GetOutput<float>("o", values);
            sources = [.. compiled];
            return values;
        }
    }
}
