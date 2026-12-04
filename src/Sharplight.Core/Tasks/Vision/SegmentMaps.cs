namespace Sharplight.Vision;

/// <summary>Byte masks of label / segment-id maps (<see cref="SemanticSegmentationResult.Mask(int, Span{byte})"/>, <see cref="PanopticSegmentationResult.Mask(int, Span{byte})"/>).</summary>
internal static class SegmentMaps
{
    /// <summary>Writes 255 where <paramref name="ids"/> is <paramref name="id"/>, 0 elsewhere.</summary>
    /// <param name="ids">The map.</param>
    /// <param name="id">The id to select.</param>
    /// <param name="destination">At least as long as the map.</param>
    /// <returns>The number of bytes written.</returns>
    public static int Mask(ReadOnlySpan<int> ids, int id, Span<byte> destination)
    {
        if (destination.Length < ids.Length)
        {
            throw new ArgumentException($"Expected room for {ids.Length} bytes, got {destination.Length}.", nameof(destination));
        }

        for (int i = 0; i < ids.Length; i++)
        {
            destination[i] = ids[i] == id ? (byte)255 : (byte)0;
        }

        return ids.Length;
    }
}
