namespace Sharplight.Import.Safetensors;

/// <summary>Tells checkpoint files apart by their extension: safetensors or PyTorch (#1532; one place instead of a check per importer).</summary>
internal static class CheckpointFiles
{
    /// <summary>The extension of safetensors files.</summary>
    public const string SafetensorsExtension = ".safetensors";

    /// <summary>Whether <paramref name="path"/> names a safetensors file (<c>.safetensors</c>, any case).</summary>
    /// <param name="path">A file path or name.</param>
    public static bool IsSafetensors(string path) => path.EndsWith(SafetensorsExtension, StringComparison.OrdinalIgnoreCase);

    /// <summary>Whether <paramref name="path"/> has the extension of a <c>torch.save</c> checkpoint (<c>.pt</c>, <c>.pth</c>, <c>.ckpt</c>, <c>.bin</c>; any case).</summary>
    /// <param name="path">A file path or name.</param>
    public static bool IsTorch(string path)
    {
        string extension = Path.GetExtension(path);
        return extension.Equals(".pt", StringComparison.OrdinalIgnoreCase) || extension.Equals(".pth", StringComparison.OrdinalIgnoreCase)
            || extension.Equals(".ckpt", StringComparison.OrdinalIgnoreCase) || extension.Equals(".bin", StringComparison.OrdinalIgnoreCase);
    }
}
