using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// #233: ScatterElements writing over an input that dies at the op (one arena buffer for an R-CNN-style chain), and the flat,
/// parallel forms of Cast and Fill on large tensors.
/// </summary>
public class InPlaceAndBulkTests
{
    private static readonly long[] s_dd = [8, 64, 96];

    private static int[] Indices(int seed, int count, long n)
    {
        var idx = new int[count];
        for (int i = 0; i < count; i++)
        {
            idx[i] = (int)((i * 7919L + seed * 31L + i / 5) % n);
        }

        return idx;
    }

    private static void ScatterRef(float[] y, int[] idx, float[] upd, long[] id, int axis)
    {
        var ds = GeneralKit.Strides(s_dd);
        for (int l = 0; l < idx.Length; l++)
        {
            var ix = GeneralKit.Unravel(l, id);
            ix[axis] = idx[l];
            y[ix.Zip(ds, (u, w) => u * w).Sum()] = upd[l];
        }
    }

    /// <summary>
    /// A chain of three ScatterElements on an intermediate (in place: the chain needs one data-sized arena buffer), next to the
    /// same chain whose first input stays alive afterwards (must not be overwritten). Two runs with different data, since the
    /// arena is reused between runs.
    /// </summary>
    [Fact]
    public void ScatterElements_chain_writes_in_place()
    {
        long[] id = [8, 5, 96];
        int count = (int)GeneralKit.P(id);
        int dataCount = (int)GeneralKit.P(s_dd);
        var tg = new TestGraph();
        var din = tg.InF("d", s_dd.Select(d => (Dim)d).ToArray());
        var iins = Enumerable.Range(0, 3).Select(k => tg.In($"i{k}", DataType.I32, id.Select(d => (Dim)d).ToArray())).ToArray();
        var uin = tg.InF("u", id.Select(d => (Dim)d).ToArray());
        var attrs = GeneralKit.A(("axis", 1L), ("reduction", "none"));
        var chain = tg.B.Add(din, din);
        foreach (var iin in iins)
        {
            chain = tg.B.Emit1("ScatterElements", [chain, iin, uin], attrs);
        }

        tg.B.Output("chain", chain);
        var kept = tg.B.Mul(din, din);
        var scattered = tg.B.Emit1("ScatterElements", [kept, iins[0], uin], attrs);
        tg.B.Output("kept_plus", tg.B.Add(scattered, kept));
        using var m = Kit.Compile(tg.B.Build());
        for (int run = 0; run < 2; run++)
        {
            var data = Kit.Rand(dataCount, 140 + run);
            var upd = Kit.Rand(count, 150 + run);
            var idx = Enumerable.Range(0, 3).Select(k => Indices(k + 3 * run, count, s_dd[1])).ToArray();
            Kit.Set(m, din, data);
            for (int k = 0; k < 3; k++)
            {
                Kit.Set(m, iins[k], idx[k]);
            }

            Kit.Set(m, uin, upd);
            var p = Kit.P(1);
            m.Run(p);
            var exp = data.Select(v => v + v).ToArray();
            for (int k = 0; k < 3; k++)
            {
                ScatterRef(exp, idx[k], upd, id, 1);
            }

            Kit.AssertClose(exp, Kit.Out(m, "chain", p), 0, 0, $"chain run {run}");
            var sq = data.Select(v => v * v).ToArray();
            var sc = (float[])sq.Clone();
            ScatterRef(sc, idx[0], upd, id, 1);
            Kit.AssertClose(sc.Select((v, i) => v + sq[i]).ToArray(), Kit.Out(m, "kept_plus", p), 0, 0, $"kept run {run}");
        }
    }

    /// <summary>The chain alone: pinned inputs and output plus a single data-sized buffer for the intermediate and the chain.</summary>
    [Fact]
    public void ScatterElements_chain_shares_one_buffer()
    {
        long[] id = [8, 5, 96];
        var tg = new TestGraph();
        var din = tg.InF("d", s_dd.Select(d => (Dim)d).ToArray());
        var iin = tg.In("i", DataType.I32, id.Select(d => (Dim)d).ToArray());
        var uin = tg.InF("u", id.Select(d => (Dim)d).ToArray());
        var attrs = GeneralKit.A(("axis", 1L), ("reduction", "none"));
        var chain = tg.B.Add(din, din);
        for (int k = 0; k < 4; k++)
        {
            chain = tg.B.Emit1("ScatterElements", [chain, iin, uin], attrs);
        }

        tg.B.Output("chain", tg.B.Add(chain, din));
        using var m = Kit.Compile(tg.B.Build());
        var seg = (CpuCompiledSegment)m.Segments[0];
        long dataBytes = GeneralKit.P(s_dd) * 4;
        long inputs = dataBytes + 2 * GeneralKit.P(id) * 4;
        // inputs + output + one chain buffer (four separate scatter outputs would need at least two at a time)
        Assert.True(seg.ArenaBytes <= inputs + 2 * dataBytes + 1024, $"arena {seg.ArenaBytes}, inputs {inputs}, data {dataBytes}");
    }

    /// <summary>A large dense f32 → i32 / i32 → f32 cast (flat element ranges, vector conversion) with the scalar cast's special values.</summary>
    [Fact]
    public void Cast_large_flat_matches_scalar_conversion()
    {
        const int n = 300_007;
        float[] specials = [float.NaN, float.PositiveInfinity, float.NegativeInfinity, 3e9f, -3e9f, 2147483520f, -2147483648f, -0.5f, 2.7f, -2.7f, -0f];
        var x = Kit.Rand(n, 160, 1e5f);
        for (int i = 0; i < specials.Length; i++)
        {
            x[i * 9973] = specials[i];
            x[n - 1 - i] = specials[i];
        }

        var tg = new TestGraph();
        var xin = tg.InF("x", 1, n);
        var i32 = tg.B.Emit1("Cast", [xin], GeneralKit.A(("type", "i32")));
        tg.B.Output("i32", i32);
        tg.B.Output("back", tg.B.Emit1("Cast", [i32], GeneralKit.A(("type", "f32"))));
        using var m = Kit.Compile(tg.B.Build());
        Kit.Set(m, xin, x);
        var p = Kit.P(1);
        m.Run(p);
        var exp = x.Select(v => (int)v).ToArray();
        Assert.Equal(exp, Kit.OutI(m, "i32", p));
        Kit.AssertClose(exp.Select(v => (float)v).ToArray(), Kit.Out(m, "back", p), 0, 0);
    }

    /// <summary>A cast of a strided view converts row by row.</summary>
    [Fact]
    public void Cast_strided_view()
    {
        const int r = 300;
        const int c = 257;
        var x = Kit.Rand(r * c, 161, 1000f);
        var tg = new TestGraph();
        var xin = tg.InF("x", r, c);
        tg.B.Output("y", tg.B.Emit1("Cast", [tg.B.Permute(xin, 1, 0)], GeneralKit.A(("type", "i32"))));
        using var m = Kit.Compile(tg.B.Build());
        Kit.Set(m, xin, x);
        var p = Kit.P(1);
        m.Run(p);
        var exp = new int[r * c];
        for (int i = 0; i < c; i++)
        {
            for (int j = 0; j < r; j++)
            {
                exp[i * r + j] = (int)x[j * c + i];
            }
        }

        Assert.Equal(exp, Kit.OutI(m, "y", p));
    }

    /// <summary>A Fill large enough for parallel element ranges that cross rows (each row's value is start + row · delta).</summary>
    [Fact]
    public void Fill_parallel_ranges()
    {
        var tg = new TestGraph();
        var fill = tg.B.Emit1("Fill", [], GeneralKit.A(("shape", new long[] { 64, 3, 700 }), ("outer_symbol", "T"), ("start", 1.5), ("delta", 0.25)));
        tg.B.Output("y", tg.B.Add(fill, fill));
        using var m = Kit.Compile(tg.B.Build());
        var p = Kit.P(40);
        m.Run(p);
        var y = Kit.Out(m, "y", p);
        Assert.Equal(40 * 2100, y.Length);
        Kit.AssertClose(Enumerable.Range(0, y.Length).Select(i => 2 * (1.5f + i / 2100 * 0.25f)).ToArray(), y, 0, 0);
    }
}
