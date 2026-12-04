namespace Sharplight.Runtime.Experts;

/// <summary>
/// A streamed compilation whose weights are all expert banks on disk (<see cref="IComputeDevice.StreamsFromExpertCache"/>), filled from the
/// expert cache: between prompt passes its streamed-weight memory can keep single experts for decode passes (<see cref="DeviceExpertTier"/>).
/// Implemented by the CUDA (device pointers) and Vulkan (buffer device addresses, #1309) segments; the GPU share of a decode pass gets id -1
/// for the slots the CPU computes, which the expert kernels must treat as "no expert" (a zero product).
/// </summary>
internal interface IDiskExpertBankSegment : IStreamedSegment
{
    /// <summary>
    /// Per expert bank: where it starts in the device's streamed-weight memory (an address, comparable between the streamed compilations of
    /// the graph on the device, which share that memory) and the bytes of one expert; expert <c>e</c> occupies
    /// [<c>Start + e * ExpertBytes</c>, <c>Start + (e + 1) * ExpertBytes</c>). Empty when the segment streams other weights too.
    /// </summary>
    public IReadOnlyList<(ulong Start, long ExpertBytes)> DiskBankRanges { get; }

    /// <summary>The experts of each bank.</summary>
    public int DiskBankExperts { get; }

    /// <summary>
    /// Copies <paramref name="experts"/> of every bank from the expert cache (reading those it lacks) to their places in the streamed-weight
    /// memory and returns once the copies completed; the rest of the memory keeps what it held.
    /// </summary>
    public void FillDiskExperts(ReadOnlySpan<int> experts);
}
