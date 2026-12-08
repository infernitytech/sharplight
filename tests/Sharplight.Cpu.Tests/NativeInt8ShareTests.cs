namespace Sharplight.Cpu.Tests;

/// <summary>
/// The column share of <see cref="DynamicInt8MatMulOp"/> on the host's native int8 kernel (<see cref="NativeInt8"/>: SME on Apple M4+, #1803;
/// AMX on Intel Xeon 4th gen+, #2036). Without either, linux-x64 runs them on the scalar form of the AMX kernel
/// (<see cref="AmxReferenceScope"/>: same layouts, packing and slicing); skipped where the library is missing too. In the non-parallel collection because it sets process-wide statics.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class NativeInt8ShareTests
{
    /// <summary>
    /// A static int8 QDQ product (requantized output, bias, residual) gives the same bits with its native share as on the integer tiles alone
    /// and as the graph without integer dots, activation codes -128 / 127 and a partial last panel included; below
    /// <see cref="DynamicInt8MatMulOp.NativeMinRows"/> rows it takes no share.
    /// </summary>
    [Theory]
    [InlineData(70, 50)]
    [InlineData(33, 40)]
    [InlineData(197, 90)]
    [InlineData(20, 50)]   // too few rows on SME (32), a share on AMX (16)
    public void Static_int8_native_share_equals_the_integer_tiles(int tokens, int share)
    {
        using var amxReference = AmxReferenceScope.Begin();
        Assert.SkipUnless(NativeInt8.Available, $"no native int8 kernel: SME {SmeInt8.UnavailableReason}; AMX {AmxGemm.UnavailableReason}");
        Assert.SkipUnless(IntGemm.Enabled && IntGemm.ExactProducts, "exact integer GEMM off on this host");
        const int n = 203;   // partial last SME block and integer panel
        const int k = 576;   // two K chunks of the integer tiles
        var rng = new Random(52);
        var w = new float[n * k];
        for (int i = 0; i < w.Length; i++)
        {
            int code = i % k == 0 ? (i / k % 2 == 0 ? 127 : -127) : rng.Next(-127, 128);
            w[i] = code * 0.001f * (1 + i / k % 7);
        }

        var tg = new TestGraph();
        var b = tg.B;
        var xin = tg.InF("x", TestGraph.T, k);
        var rin = tg.InF("r", TestGraph.T, n);
        var dq = StaticInt8MatMulTests.Requantize(b, xin, 0.03f, "x");
        var product = StaticInt8MatMulTests.Requantize(b, b.MatMul(dq, tg.WF("w", w, n, k)), 0.1f, "y");
        b.Output("y", b.Add(b.Add(tg.WF("b", Kit.Rand(n, 53), n), product), rin));
        var graph = Optimization.FusionKit.Optimize(b.Build());
        var x = Kit.Rand(tokens * k, 54, 3f);
        x[0] = -9f;   // code -128
        x[k + 1] = 9f;   // code 127
        var r = Kit.Rand(tokens * n, 55);
        var p = Kit.P(tokens);
        (float[] Values, long Share, bool OnNative) RunGraph(bool intDot, int nativeShare)
        {
            int saved = MatMulOp.IntGemmAccelerateShare;
            int savedNative = DynamicInt8MatMulOp.NativeShare;
            MatMulOp.IntGemmAccelerateShare = 0;
            DynamicInt8MatMulOp.NativeShare = nativeShare;
            try
            {
                using var m = Kit.Compile(graph, maxTokens: 200, intDot: intDot);
                Kit.Set(m, graph.Inputs.Single(v => v.Name == "x"), x);
                Kit.Set(m, graph.Inputs.Single(v => v.Name == "r"), r);
                m.Run(p);
                m.Run(p);   // second run reuses the packed weight
                var op = m.Segments.OfType<CpuCompiledSegment>().Single().Ops.OfType<DynamicInt8MatMulOp>().SingleOrDefault();
                return (Kit.Out(m, "y", p), op?.ShareColumns ?? -1, op?.ShareOnNative ?? false);
            }
            finally
            {
                MatMulOp.IntGemmAccelerateShare = saved;
                DynamicInt8MatMulOp.NativeShare = savedNative;
            }
        }

        var (reference, _, _) = RunGraph(intDot: false, 0);
        var (plain, plainShare, _) = RunGraph(intDot: true, 0);
        var (native, nativeCols, onNative) = RunGraph(intDot: true, share);
        Assert.Equal(0, plainShare);
        int expected = tokens >= DynamicInt8MatMulOp.NativeMinRows ? n * share / 100 / NativeInt8.Block * NativeInt8.Block : 0;
        Assert.Equal(expected, nativeCols);
        Assert.Equal(expected > 0, onNative);
        Assert.True(reference.AsSpan().SequenceEqual(plain), "integer tiles differ from the f32 GEMM of the codes");
        Assert.True(plain.AsSpan().SequenceEqual(native), $"the {NativeInt8.Name} share differs from the integer tiles");
    }

    /// <summary>
    /// The whole product on the native kernel (share 100, every participant a call: on AMX the default) with row and column slices, and few
    /// rows that leave a single partial 32-row block: same bits as the integer tiles.
    /// </summary>
    [Theory]
    [InlineData(200, 8)]   // 3 column slices x 2 row slices
    [InlineData(17, 3)]
    public void Static_int8_full_native_share_with_row_slices_equals_the_integer_tiles(int tokens, int calls)
    {
        using var amxReference = AmxReferenceScope.Begin();
        Assert.SkipUnless(NativeInt8.Available, $"no native int8 kernel: SME {SmeInt8.UnavailableReason}; AMX {AmxGemm.UnavailableReason}");
        Assert.SkipUnless(IntGemm.Enabled && IntGemm.ExactProducts, "exact integer GEMM off on this host");
        const int n = 96;
        const int k = 608;   // not a multiple of 64: the AMX layout pads K
        var w = new float[n * k];
        var rng = new Random(2036);
        for (int i = 0; i < w.Length; i++)
        {
            w[i] = rng.Next(-127, 128) * 0.002f;
        }

        var tg = new TestGraph();
        var b = tg.B;
        var xin = tg.InF("x", TestGraph.T, k);
        var dq = StaticInt8MatMulTests.Requantize(b, xin, 0.02f, "x");
        b.Output("y", b.MatMul(dq, tg.WF("w", w, n, k)));
        var graph = Optimization.FusionKit.Optimize(b.Build());
        var x = Kit.Rand(tokens * k, 2037, 3f);
        var p = Kit.P(tokens);
        (float[] Values, bool OnNative) RunGraph(int share)
        {
            int saved = MatMulOp.IntGemmAccelerateShare;
            int savedNative = DynamicInt8MatMulOp.NativeShare;
            int savedCalls = DynamicInt8MatMulOp.NativeCalls;
            int savedRows = DynamicInt8MatMulOp.NativeMinRows;
            MatMulOp.IntGemmAccelerateShare = 0;
            DynamicInt8MatMulOp.NativeShare = share;
            DynamicInt8MatMulOp.NativeCalls = calls;
            DynamicInt8MatMulOp.NativeMinRows = 1;
            try
            {
                using var m = Kit.Compile(graph, maxTokens: 200, intDot: true);
                Kit.Set(m, graph.Inputs.Single(v => v.Name == "x"), x);
                m.Run(p);
                var op = m.Segments.OfType<CpuCompiledSegment>().Single().Ops.OfType<DynamicInt8MatMulOp>().Single();
                return (Kit.Out(m, "y", p), op.ShareOnNative);
            }
            finally
            {
                MatMulOp.IntGemmAccelerateShare = saved;
                DynamicInt8MatMulOp.NativeShare = savedNative;
                DynamicInt8MatMulOp.NativeCalls = savedCalls;
                DynamicInt8MatMulOp.NativeMinRows = savedRows;
            }
        }

        var (plain, plainOnNative) = RunGraph(0);
        var (native, onNative) = RunGraph(100);
        Assert.False(plainOnNative);
        Assert.True(onNative);
        Assert.True(plain.AsSpan().SequenceEqual(native), $"the full {NativeInt8.Name} share differs from the integer tiles");
    }
}
