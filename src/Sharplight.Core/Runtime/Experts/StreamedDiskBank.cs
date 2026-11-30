namespace Sharplight.Runtime.Experts;

/// <summary>
/// A whole expert bank of a streamed compilation whose experts are on disk (<see cref="IComputeDevice.StreamsFromExpertCache"/>), filled by
/// <see cref="StreamedDiskBanks"/>.
/// </summary>
/// <typeparam name="TBuffer">What identifies the bank's buffer to the device.</typeparam>
/// <param name="buffer">The bank's buffer.</param>
/// <param name="tensor">The bank's weight in the expert cache.</param>
internal sealed class StreamedDiskBank<TBuffer>(TBuffer buffer, DiskExpertTensor tensor)
{
    /// <summary>The bank's buffer.</summary>
    public TBuffer Buffer { get; } = buffer;

    /// <summary>The bank's weight in the expert cache.</summary>
    public DiskExpertTensor Tensor { get; } = tensor;

    /// <summary>Per expert, the address of its cache slot while a chunk holds it.</summary>
    public nint[] Slots { get; } = new nint[tensor.Experts];
}
