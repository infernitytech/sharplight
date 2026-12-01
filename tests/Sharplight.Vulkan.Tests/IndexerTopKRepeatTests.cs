namespace Sharplight.Vulkan.Tests;

/// <summary>
/// TEMPORARY (#591, remove with the step "IndexerTopK candidate cases, repeated (MoltenVK)" of macos.yml once its run is read): the IndexerTopK
/// cases with candidate groups of <see cref="CompressedKvTests"/> and <see cref="SparseAttentionTests"/>, repeated
/// <c>SHARPLIGHT_TOPK_ROUNDS</c> times (the CI step sets 20; unset: once, so other runs list only 7 not-run cases) in one process to measure how often MoltenVK returns -1 in the second selection (#590).
/// Explicit: only <c>-explicit only</c> runs them. Two classes, so that the two halves run concurrently under <c>-maxThreads 2</c> as in the
/// "remaining" suite.
/// </summary>
public sealed class IndexerTopKRepeatCompressedTests
{
    public static TheoryData<int, string, int, bool, bool, string> Cases()
    {
        var data = new TheoryData<int, string, int, bool, bool, string>();
        for (int round = 0; round < IndexerTopKRepeat.Rounds; round++)
        {
            data.Add(round, "f32", 1, false, true, "single");
            data.Add(round, "f16", 2, true, true, "single");
            data.Add(round, "f32", 2, false, true, "multi");
            data.Add(round, "f16", 1, false, true, "paged");
        }

        return data;
    }

    [Theory(Explicit = true)]
    [MemberData(nameof(Cases))]
    public void CandidateCase(int round, string cacheType, int ratio, bool overlap, bool selection, string mode)
    {
        _ = round;
        new CompressedKvTests().CompressedAttentionMatchesCpu(cacheType, ratio, overlap, selection, mode, candidates: true);
    }
}

/// <summary>The <see cref="SparseAttentionTests.IndexerTopKPoolAndForcedAcrossSteps"/> half of <see cref="IndexerTopKRepeatCompressedTests"/> (#591).</summary>
public sealed class IndexerTopKRepeatSparseTests
{
    public static TheoryData<int, string, int, int, int, int, int, int, int, bool> Cases()
    {
        var data = new TheoryData<int, string, int, int, int, int, int, int, int, bool>();
        for (int round = 0; round < IndexerTopKRepeat.Rounds; round++)
        {
            data.Add(round, "f32", 2, 16, 4, 16, 10, 2, 4, true);
            data.Add(round, "f16", 4, 32, 4, 16, 12, 3, 5, true);
            data.Add(round, "f16", 12, 128, 16, 32, 24, 8, 16, true);
        }

        return data;
    }

    [Theory(Explicit = true)]
    [MemberData(nameof(Cases))]
    public void PoolAndForcedCase(int round, string cacheType, int heads, int dims, int block, int poolK, int k, int sink, int local, bool pooled)
    {
        _ = round;
        new SparseAttentionTests().IndexerTopKPoolAndForcedAcrossSteps(cacheType, heads, dims, block, poolK, k, sink, local, pooled);
    }
}

internal static class IndexerTopKRepeat
{
    public static int Rounds => int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_TOPK_ROUNDS"), out int n) && n > 0 ? n : 1;
}
