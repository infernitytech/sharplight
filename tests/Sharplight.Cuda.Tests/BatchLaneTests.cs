namespace Sharplight.Cuda.Tests;

/// <summary>
/// Streams of a barrier batch's launches in a captured graph (<see cref="CudaSegment.BatchLanes"/>, no device): the library GEMMs of a
/// batch share one stream, since they all use the device's one cuBLASLt workspace (#606); the other launches keep their own lanes.
/// </summary>
public sealed class BatchLaneTests
{
    [Fact]
    public void GeneratedLaunchesTakeTheSegmentStreamThenTheSideLanes()
        => Assert.Equal([-1, 0, 1, 2, 3], CudaSegment.BatchLanes([false, false, false, false, false]));

    [Fact]
    public void LibraryGemmsOfABatchShareTheFirstOnesStream()
    {
        // The first library GEMM on the segment's stream: the later ones follow it there.
        Assert.Equal([-1, -1, 0, -1], CudaSegment.BatchLanes([true, true, false, true]));

        // The first library GEMM on a side lane: the later ones queue behind it on that lane, the generated launches take the next lanes.
        Assert.Equal([-1, 0, 1, 0, 0, 2], CudaSegment.BatchLanes([false, true, false, true, true, false]));
    }

    [Fact]
    public void ASingleLibraryGemmKeepsItsLane()
        => Assert.Equal([-1, 0, 1], CudaSegment.BatchLanes([false, true, false]));
}
