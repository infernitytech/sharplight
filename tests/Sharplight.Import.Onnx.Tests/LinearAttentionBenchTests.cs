using Xunit;

namespace Sharplight.Import.Onnx.Tests;

/// <summary>
/// Wall time of ONNX LinearAttention (a past state) on the GPU under test, with SHARPLIGHT_BENCH=1 (benchmarks sections 132 and 159);
/// SHARPLIGHT_DELTA_CHUNK=0 gives the per-column kernel instead of the chunked delta-rule kernels. Best of 40 runs, outputs read back.
/// </summary>
public sealed class LinearAttentionBenchTests
{
    [Theory]
    [InlineData(1, 4096, 8, 8, 128, "gated_delta")]
    [InlineData(4, 1024, 8, 8, 128, "gated_delta")]
    [InlineData(16, 256, 8, 8, 64, "delta")]
    [InlineData(1, 4096, 8, 8, 128, "gated")]
    [InlineData(1, 4096, 8, 8, 128, "linear")]
    [InlineData(4, 1024, 8, 8, 128, "gated")]
    [InlineData(16, 256, 8, 8, 64, "linear")]
    [InlineData(1, 4096, 16, 8, 128, "gated_delta")]
    [InlineData(1, 4096, 32, 8, 128, "gated_delta")]
    [InlineData(1, 4096, 32, 8, 128, "gated")]
    [InlineData(4, 1024, 16, 4, 128, "delta")]
    [InlineData(1, 4096, 16, 16, 128, "gated_delta")]
    [InlineData(1, 4096, 48, 48, 128, "gated_delta")]
    [InlineData(1, 4096, 64, 64, 128, "gated_delta")]
    public void LinearAttention(int batch, int tokens, int qHeads, int heads, int d, string rule)
    {
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") != "1")
        {
            return;
        }

        bool gated = rule.StartsWith("gated", StringComparison.Ordinal);
        bool delta = rule.EndsWith("delta", StringComparison.Ordinal);
        int width = heads * d;
        var m = new TestModel().Opset(27).Input("q", "N", tokens, qHeads * d).Input("k", "N", tokens, width).Input("v", "N", tokens, width)
            .Input("s", "N", heads, d, d);
        if (gated)
        {
            m = m.Input("g", "N", tokens, heads);
        }

        if (delta)
        {
            m = m.Input("b", "N", tokens, heads);
        }

        m = m.Output("y", "N", tokens, qHeads * d).Output("sy", "N", heads, d, d)
            .Node("LinearAttention", ["q", "k", "v", "s", gated ? "g" : "", .. delta ? (string[])["b"] : []], ["y", "sy"],
                TestModel.Attr("q_num_heads", qHeads), TestModel.Attr("kv_num_heads", heads), TestModel.AttrS("update_rule", rule));
        int rows = batch * tokens;
        var r = new Random(1);
        float[] Rnd(int n, float scale, float offset) => [.. Enumerable.Range(0, n).Select(_ => (float)(r.NextDouble() * 2 - 1) * scale + offset)];
        List<float[]> inputs = [Rnd(rows * qHeads * d, 0.5f, 0), Rnd(rows * width, 0.05f, 0), Rnd(rows * width, 0.5f, 0), Rnd(batch * heads * d * d, 0.5f, 0)];
        if (gated)
        {
            inputs.Add(Rnd(rows * heads, 0.05f, -0.05f));
        }

        if (delta)
        {
            inputs.Add(Rnd(rows * heads, 0.4f, 0.5f));
        }

        string path = Path.Combine(Path.GetTempPath(), $"sl-linear-attention-bench-{Guid.NewGuid():N}.onnx");
        File.WriteAllBytes(path, m.ToBytes());
        try
        {
            var result = OnnxExec.Run(path, new OnnxImportOptions(), Providers.Get("gpu"), batch, inputs, timedRuns: 40, fallback: false);
            Console.WriteLine($"LinearAttention N={batch} T={tokens} Hq={qHeads} Hkv={heads} D={d} {rule}: {result.RunMs:F2} ms");
        }
        finally
        {
            File.Delete(path);
        }
    }
}
