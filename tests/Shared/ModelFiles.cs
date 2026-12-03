namespace Sharplight.Tests;

/// <summary>
/// Availability checks for local model folders, shared (as a linked source file) by the test projects that load checkpoints from
/// <c>~/models</c>. A folder can hold only tokenizer files (tokenizer.json, vocab / merges, ...): the tiny-fixture generators
/// (<c>tests/Sharplight.Families.Tests/tools/mk_tiny_*.py</c>) and tokenizer tests read such folders, so a test that loads the model
/// must check for its weights, not for the folder (#1270).
/// </summary>
internal static class ModelFiles
{
    private static readonly HashSet<string> s_weightExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".npz", ".h5", ".msgpack", ".pdparams", ".pdiparams", ".slm",
    };

    /// <summary>True when <paramref name="path"/> is a file, or a directory that holds at least one weight file (in any subdirectory).</summary>
    public static bool HasWeights(string path)
        => File.Exists(path)
            || (Directory.Exists(path) && Directory.EnumerateFiles(path, "*", SearchOption.AllDirectories).Any(f => s_weightExtensions.Contains(Path.GetExtension(f))));

    /// <summary>True when <paramref name="path"/> is a Hugging Face checkpoint folder: config.json and at least one weight file.</summary>
    public static bool IsHfCheckpoint(string path) => File.Exists(Path.Combine(path, "config.json")) && HasWeights(path);
}
