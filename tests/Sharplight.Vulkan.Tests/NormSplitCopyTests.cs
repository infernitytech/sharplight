using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// LayerNorms feeding split-f16 GEMMs (f32 weights under strict or fast matrix precision) write the GEMMs' split activation rows
/// themselves (<c>SHARPLIGHT_NORM_SPLIT_COPY</c>, #69), and skip their f32 rows when every reader takes the split rows: the
/// workgroup-per-row LayerNorm (wide rows) and the channel-strided one (ConvNeXt's channels-last view, rows kept in registers up to
/// 384 values, walked twice above), against the CPU at row counts on the matvec and GEMM paths, with the norm output read by an
/// elementwise op too (the norm keeps its f32 rows) or a graph output (outside the arena: the GEMM splits it itself), and read by a
/// second, narrower matmul (SIMT GEMM at small row counts). At 9-16 rows the strict f32 matmuls on Apple GPU family 10 run the
/// two-tile matvec_mma on the f32 rows and the tensor-operation split GEMM only above (#1318): the norm keeps its f32 rows there (#1384).
/// </summary>
public sealed class NormSplitCopyTests
{
    [Theory]
    [InlineData(4, false, false, MatrixPrecision.Strict)]
    [InlineData(9, false, false, MatrixPrecision.Strict)]
    [InlineData(12, false, false, MatrixPrecision.Strict)]
    [InlineData(16, false, false, MatrixPrecision.Strict)]
    [InlineData(17, false, false, MatrixPrecision.Strict)]
    [InlineData(197, false, false, MatrixPrecision.Strict)]
    [InlineData(300, true, false, MatrixPrecision.Strict)]
    [InlineData(300, false, true, MatrixPrecision.Strict)]
    [InlineData(197, false, false, MatrixPrecision.Fast)]
    public void WideLayerNormThenMatMuls(int t, bool keepNorm, bool elementwiseReader, MatrixPrecision precision)
    {
        Gpu.Require();
        const int K = 768;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var n = tg.B.Emit1("LayerNorm", [x, tg.RandW("lw", DataType.F32, 1f, K), tg.RandW("lb", DataType.F32, 1f, K)], Attributes.From(("eps", 1e-6f)));
        tg.B.Output("y", tg.B.MatMul(n, tg.RandW("w", DataType.F32, 0.05f, 2304, K)));
        tg.B.Output("z", tg.B.MatMul(n, tg.RandW("w2", DataType.F32, 0.05f, 256, K)));
        if (keepNorm)
        {
            tg.B.Output("n", n);
        }

        if (elementwiseReader)
        {
            tg.B.Output("s", tg.B.Add(n, x));
        }

        Check("NormSplitCopy.wide", tg, x, t, (long)t * K, precision, $"T={t} keepNorm={keepNorm} add={elementwiseReader} {precision}");
    }

    [Theory]
    [InlineData(1, 96, 2, 2, MatrixPrecision.Strict)]
    [InlineData(2, 96, 7, 7, MatrixPrecision.Strict)]
    [InlineData(3, 384, 5, 5, MatrixPrecision.Strict)]
    [InlineData(2, 512, 4, 5, MatrixPrecision.Strict)]
    [InlineData(2, 96, 7, 7, MatrixPrecision.Fast)]
    public void ChannelsLastLayerNormThenMatMul(int t, int c, int h, int wd, MatrixPrecision precision)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, h, wd);
        var view = tg.B.Permute(x, 0, 2, 3, 1);
        var n = tg.B.Emit1("LayerNorm", [view, tg.RandW("lw", DataType.F32, 1f, c), tg.RandW("lb", DataType.F32, 1f, c)], Attributes.From(("eps", 1e-6f)));
        tg.B.Output("y", tg.B.MatMul(n, tg.RandW("w", DataType.F32, 0.05f, 4 * c, c)));
        Check("NormSplitCopy.channelsLast", tg, x, t, (long)t * c * h * wd, precision, $"T={t} C={c} {h}x{wd} {precision}");
    }

    private static void Check(string op, TG tg, Value x, int t, long elements, MatrixPrecision precision, string what)
    {
        // Fast precision rounds both inputs to 11 significant bits (TF32's class).
        double tolerance = precision == MatrixPrecision.Fast ? 2e-2 : 1e-4;
        Diff.Check(op, tg.B.Build(), new Step(t, 0, (x, Rnd.F(elements, 3, 2f))), atol: tolerance, rtol: tolerance, maxTokens: 320, what: what,
            precision: precision);
    }
}
