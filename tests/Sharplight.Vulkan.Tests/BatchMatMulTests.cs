using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

public sealed class BatchMatMulTests
{
    private static void Run(string label, int[] aShape, int[] bShape, bool ta, bool tb, float alpha = 1f, int sym = 0, int[]? tvals = null,
        MatrixPrecision precision = MatrixPrecision.Strict, double tol = 2e-4, float scale = 1f, string? expectLaunch = null, double? atol = null)
    {
        Gpu.Require();
        var tg = new TG();
        Dim[] Dims(int[] s) => [.. s.Select((d, i) => i == 0 && sym == 1 ? TG.T : (Dim)d)];
        var a = tg.InF("a", Dims(aShape));
        Dim[] bd = bShape.Select((d, i) => (Dim)d).ToArray();
        if (sym == 2)
        {
            bd[0] = TG.T;
        }

        var b = tg.InF("b", bd);
        tg.B.Output("y", tg.B.Emit1("BatchMatMul", [a, b], Attributes.From(("trans_a", ta), ("trans_b", tb), ("alpha", alpha))));
        var g = tg.B.Build();
        var steps = new List<Step>();
        foreach (var t in tvals ?? [aShape[0]])
        {
            long na = aShape.Select((d, i) => i == 0 && sym == 1 ? t : d).Aggregate(1L, (p, q) => p * q);
            long nb = bShape.Select((d, i) => i == 0 && sym == 2 ? t : d).Aggregate(1L, (p, q) => p * q);
            steps.Add(new Step(t, 0, (a, Rnd.F(na, 1 + (int)t, scale)), (b, Rnd.F(nb, 2 + (int)t, scale))));
        }

        ICompiledSegment? segment = null;
        Diff.Check("BatchMatMul", g, steps, atol: atol ?? tol, rtol: tol, maxTokens: 32, what: label, precision: precision, inspect: m =>
        {
            segment = m.Segments[0];
            // Every provider's segment (Vulkan, CUDA, Metal) records its launches by name while profiling.
            if (segment is IProfiledSegment profiled)
            {
                profiled.Profile = true;
            }
        });
        var features = Gpu.Device!.Info.Features;
        // Apple GPUs (8x8 fragments only, #1000): the split form only under fast precision unless SHARPLIGHT_GEMM_SPLIT_FRAG8 says otherwise.
        string? frag8 = Environment.GetEnvironmentVariable("SHARPLIGHT_GEMM_SPLIT_FRAG8");
        bool splitDevice = features.Contains(DeviceFeatures.MatrixF16)
            || (TestSwitches.Provider == "metal" && features.Contains(DeviceFeatures.MatrixF16Small) && frag8 != "0" && (precision == MatrixPrecision.Fast || frag8 == "1"));
        if (expectLaunch is not null && splitDevice && features.Contains(DeviceFeatures.Float16)
            && segment is IProfiledSegment { ProfileData.Keys: { } names })
        {
            Assert.True(names.Any(n => n.Contains(expectLaunch, StringComparison.Ordinal)), $"no '{expectLaunch}' launch among: {string.Join("; ", names)}");
        }
    }

    [Fact] public void Plain3D() => Run("3d", [4, 17, 33], [4, 33, 21], false, false);
    [Fact] public void TransB() => Run("transB", [4, 17, 33], [4, 21, 33], false, true);
    [Fact] public void TransA() => Run("transA", [4, 33, 17], [4, 33, 21], true, false);
    [Fact] public void TransBoth() => Run("transAB", [4, 33, 17], [4, 21, 33], true, true, alpha: 0.125f);
    [Fact] public void Rank2() => Run("2d", [37, 29], [29, 41], false, false);
    [Fact] public void BroadcastBatchB() => Run("bcast b", [5, 12, 16], [16, 20], false, false);
    [Fact] public void BroadcastBatchA() => Run("bcast a", [12, 16], [5, 16, 20], false, false);
    [Fact] public void Rank4Attention() => Run("attn qk", [2, 4, 25, 16], [2, 4, 25, 16], false, true, alpha: 0.25f);
    [Fact] public void Rank4BroadcastMiddle() => Run("bcast mid", [2, 4, 9, 8], [2, 1, 8, 11], false, false);
    [Fact] public void Rank4BroadcastOuter() => Run("bcast outer", [1, 4, 9, 8], [3, 4, 8, 11], false, false);
    [Fact] public void BigTileCount() => Run("big", [3, 130, 70], [3, 70, 150], false, false);
    [Fact] public void SmallK() => Run("k=1", [6, 8, 1], [6, 1, 9], false, false);
    [Fact] public void SymbolicBatchDim() => Run("sym batch", [1, 12, 20], [1, 20, 14], false, false, sym: 1, tvals: [1, 3, 7]);
    [Fact] public void SymbolicBatchDim4D() => Run("sym batch 4d", [1, 4, 11, 8], [1, 4, 13, 8], false, true, sym: 1, tvals: [2, 5]);
    [Fact] public void SymbolicRowsRank2() => Run("sym M", [1, 24], [24, 17], false, false, sym: 1, tvals: [1, 9, 31]);
    [Fact] public void SymbolicBBroadcastA() => Run("sym b", [4, 6], [1, 6, 5], false, false, sym: 2, tvals: [3]);

    // Grids of at least two waves of 128 x 128 tiles (RAFT's correlation volume, #425): 8 x 8 outputs per thread in runs of 4
    // columns; a transposed A as in RAFT, edges that are not tile multiples, and an odd N (scalar stores).
    [Fact] public void LargeTiles() => Run("large tiles", [2, 40, 2900], [2, 40, 2900], true, false, alpha: 0.0625f);
    [Fact] public void LargeTilesOddN() => Run("large tiles odd n", [2, 2900, 24], [2, 24, 2899], false, false);

    // Long K over few output tiles: K split across workgroups (partials summed by bmm_reduce, alpha applied there).
    [Fact] public void SplitK() => Run("split-k", [2, 70, 1100], [2, 1100, 40], false, false, alpha: 0.5f);
    [Fact] public void SplitKSymbolicBatch() => Run("split-k sym", [1, 30, 600], [1, 20, 600], false, true, sym: 1, tvals: [1, 3]);
    [Fact] public void SplitKSymbolicRows() => Run("split-k sym M", [1, 700], [700, 9], false, false, sym: 1, tvals: [1, 5, 30]);

    // Products of two activations large enough for the tensor cores (#464): both operands split per call (split_strided), then the
    // split-f16 GEMM. RAFT's layout (A transposed: rows contiguous), rows of K values (A plain, B transposed), edges that are no tile
    // multiples, values beyond f16's range, and the single-product form of fast precision (11 significant bits per input).
    [Fact] public void SplitHalfTransposedA() => Run("split-f16 raft", [1, 64, 4100], [1, 64, 4100], true, false, alpha: 0.0625f, expectLaunch: "split-f16");
    [Fact] public void SplitHalfRowsOfK() => Run("split-f16 rows", [4001, 96], [3999, 96], false, true, expectLaunch: "split-f16");
    [Fact] public void SplitHalfPlain() => Run("split-f16 plain", [1, 4001, 64], [1, 64, 3999], false, false, alpha: 0.3f, expectLaunch: "split-f16");
    // Terms of ~1e11 cancel to sums of ~1e7 here, so the bound is absolute in the terms' size (f32 itself is ~6e4 off).
    [Fact] public void SplitHalfBeyondHalfRange() => Run("split-f16 range", [1, 64, 4100], [1, 64, 4100], true, false, scale: 3e5f, atol: 3e-6 * 3e5 * 3e5,
        expectLaunch: "split-f16");
    [Fact] public void SplitHalfFast() => Run("scaled-f16 raft", [1, 64, 4100], [1, 64, 4100], true, false, alpha: 0.0625f, precision: MatrixPrecision.Fast,
        tol: 5e-3, expectLaunch: "scaled-f16");
}
