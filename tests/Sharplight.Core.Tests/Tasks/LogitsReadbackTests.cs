using Sharplight.Llm;
using Xunit;

namespace Sharplight.Core.Tests.Tasks;

/// <summary>Size arithmetic of multi-row logits read-backs (#2282): 2,048 rows of a 262,144-token vocabulary are 2^31 bytes.</summary>
public class LogitsReadbackTests
{
    [Fact]
    public void TwoGibibytesOfLogitsAreReadInRangesBelowTheSpanLimit()
    {
        const int Rows = 2048;
        const int Vocabulary = 262144;
        Assert.Equal(1L << 31, LogitsReadback.ByteCount(Rows, Vocabulary));
        Assert.Equal(2047, LogitsReadback.RowsPerRead(Vocabulary));

        var ranges = LogitsReadback.Ranges(Rows, Vocabulary).ToList();
        Assert.Equal([(0, 2047, 0L), (2047, 1, 2047L * Vocabulary * 4)], ranges);
        Assert.All(ranges, r => Assert.True(LogitsReadback.ByteCount(r.Rows, Vocabulary) <= int.MaxValue));
        Assert.True(ranges[1].ByteOffset > int.MaxValue - (long)Vocabulary * 4);
        Assert.Equal(Rows, ranges.Sum(r => r.Rows));
    }

    [Fact]
    public void SmallReadsAreOneRange()
    {
        Assert.Equal([(0, 1024, 0L)], LogitsReadback.Ranges(1024, 262144));
        Assert.Equal([(0, 2048, 0L)], LogitsReadback.Ranges(2048, 151936));
        Assert.Empty(LogitsReadback.Ranges(0, 151936));
    }

    [Fact]
    public void AVocabularyLargerThanASpanReadsOneRowAtATime()
    {
        // Rows of more than 2^29 floats do not occur, but the split never yields an empty range.
        Assert.Equal(1, LogitsReadback.RowsPerRead(int.MaxValue / 2));
    }

    [Fact]
    public void RowsBeyondOneFloatArrayAreRejectedWithTheLargestCount()
    {
        Assert.Equal(8191, LogitsReadback.MaxRows(262144));
        LogitsReadback.CheckRows(8191, 262144, "maxLogitsRows");
        var e = Assert.Throws<ArgumentOutOfRangeException>(() => LogitsReadback.CheckRows(8192, 262144, "maxLogitsRows"));
        Assert.Equal("maxLogitsRows", e.ParamName);
        Assert.Contains("8191", e.Message);
    }
}
