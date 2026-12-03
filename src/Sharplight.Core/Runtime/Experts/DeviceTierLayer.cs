namespace Sharplight.Runtime.Experts;

/// <summary>A layer whose experts a <see cref="DeviceExpertTier"/> may hold: where its banks lie in the device's streamed-weight memory.</summary>
/// <param name="Ranges">
/// Per expert bank: its start in the memory (an address, comparable between the layers on one device) and the bytes of one expert;
/// expert <c>e</c> occupies [<c>Start + e * ExpertBytes</c>, <c>Start + (e + 1) * ExpertBytes</c>).
/// </param>
/// <param name="Experts">The experts of each bank.</param>
/// <param name="Device">The placement slot of the device (ranges compare only within one device).</param>
/// <param name="Buffer">The streamed-weight memory (<see cref="CompileOptions.StreamBuffer"/>).</param>
/// <param name="Tensors">The layer's weights in the expert cache.</param>
/// <param name="Fill">Copies the given experts of every bank to their places (<see cref="IDiskExpertBankSegment.FillDiskExperts"/>).</param>
internal sealed record DeviceTierLayer(IReadOnlyList<(ulong Start, long ExpertBytes)> Ranges, int Experts, int Device, int Buffer, DiskExpertTensor[] Tensors,
    Action<int[]> Fill);
