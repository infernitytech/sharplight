namespace Sharplight.Bench;

/// <summary>Raw f32 files (reference dumps, noise) for the bench tools (linked as a source file by the bench projects).</summary>
internal static class RawFloats
{
    /// <summary>Reads a raw little-endian f32 file (its length a multiple of 4 bytes).</summary>
    /// <param name="path">The file.</param>
    public static float[] Read(string path)
    {
        var bytes = File.ReadAllBytes(path);
        var values = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }
}
