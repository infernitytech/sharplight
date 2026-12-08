namespace Sharplight.WebGpu.Tests;

/// <summary>
/// Where a WebGPU run is cut into submissions (#2461, <c>WebGpuSegment.NextSubmission</c>): a first piece, then pieces growing by a factor,
/// and no short last piece.
/// </summary>
public sealed class WebGpuSubmissionScheduleTests
{
    [Fact]
    public void PiecesGrowAfterTheFirst()
    {
        Assert.Equal([32, 80, 152, 260, 395], Points(395, 32, 1.5));
    }

    [Fact]
    public void EvenPiecesMergeAShortTail()
    {
        // 384 + 32 >= 395: the 11 launches after 384 go with the piece before them.
        Assert.Equal([64, 128, 192, 256, 320, 395], Points(395, 64, 1));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(40)]
    [InlineData(47)]
    public void ShortRunsAreOneSubmission(int count)
    {
        Assert.Equal([count], Points(count, 32, 1.5));
    }

    [Fact]
    public void EveryPieceHoldsALaunch()
    {
        Assert.Equal([1, 2, 3, 4], Points(4, 1, 1));
    }

    // The launch counts after which Run submits, the last one being the run's end.
    private static List<int> Points(int count, int first, double growth)
    {
        var points = new List<int>();
        double piece = first;
        int at = WebGpuSegment.NextSubmission(0, piece, count);
        points.Add(at);
        while (at < count)
        {
            piece *= growth;
            at = WebGpuSegment.NextSubmission(at, piece, count);
            points.Add(at);
        }

        return points;
    }
}
