namespace Sharplight.Import.Gguf;

/// <summary>Counts repeated blocks of a GGUF file by probing for their tensors.</summary>
internal static class GgufBlockCount
{
    /// <summary>Blocks 0, 1, ... whose tensor <paramref name="name"/>(i) the file has (the view has no tensor list to search).</summary>
    public static int Count(GgufMetadataView g, Func<int, string> name)
    {
        int count = 0;
        while (g.Tensor(name(count)) is not null)
        {
            count++;
        }

        return count;
    }
}
