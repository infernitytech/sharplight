using Xunit;

namespace Sharplight.Import.Onnx.Tests;

/// <summary>
/// Wall time of ONNX LinearAttention (delta rules, a past state) on the GPU under test, with SHARPLIGHT_BENCH=1 (benchmarks section 131);
/// SHARPLIGHT_DELTA_CHUNK=0 gives the per-column kernel instead of the chunked delta-rule kernels. Best of 40 runs, outputs read back.
/// </summary>
public sealed class LinearAttentionBenchTests
{
    [Theory]
    [InlineData(1, 4096, 8, 128, true)]
    [InlineData(4, 1024, 8, 128, true)]
    [InlineData(16, 256, 8, 64, false)]
    public void LinearAttention(int batch, int tokens, int heads, int d, bool gated)
    {
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") != "1")
        {
            return;
        }

        int width = heads * d;
        var m = new TestModel().Opset(27).Input("q", "N", tokens, width).Input("k", "N", tokens, width).Input("v", "N", tokens, width)
            .Input("s", "N", heads, d, d);
        if (gated)
        {
            m = m.Input("g", "N", tokens, heads);
        }

        m = m.Input("b", "N", tokens, heads).Output("y", "N", tokens, width).Output("sy", "N", heads, d, d)
            .Node("LinearAttention", ["q", "k", "v", "s", gated ? "g" : "", "b"], ["y", "sy"], TestModel.Attr("q_num_heads", heads),
                TestModel.Attr("kv_num_heads", heads), TestModel.AttrS("update_rule", gated ? "gated_delta" : "delta"));
        int rows = batch * tokens;
        var r = new Random(1);
        float[] Rnd(int n, float scale, float offset) => [.. Enumerable.Range(0, n).Select(_ => (float)(r.NextDouble() * 2 - 1) * scale + offset)];
        List<float[]> inputs = [Rnd(rows * width, 0.5f, 0), Rnd(rows * width, 0.05f, 0), Rnd(rows * width, 0.5f, 0), Rnd(batch * heads * d * d, 0.5f, 0)];
        if (gated)
        {
            inputs.Add(Rnd(rows * heads, 0.05f, -0.05f));
        }

        inputs.Add(Rnd(rows * heads, 0.4f, 0.5f));
        string path = Path.Combine(Path.GetTempPath(), $"sl-linear-attention-bench-{Guid.NewGuid():N}.onnx");
        File.WriteAllBytes(path, m.ToBytes());
        try
        {
            var result = OnnxExec.Run(path, new OnnxImportOptions(), Providers.Get("gpu"), batch, inputs, timedRuns: 40, fallback: false);
            Console.WriteLine($"LinearAttention N={batch} T={tokens} H={heads} D={d} {(gated ? "gated_delta" : "delta")}: {result.RunMs:F2} ms");
        }
        finally
        {
            File.Delete(path);
        }
    }
}
