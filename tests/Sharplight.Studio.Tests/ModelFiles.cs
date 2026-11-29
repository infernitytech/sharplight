namespace Sharplight.Studio.Tests;

/// <summary>Helpers for the model files the real-model tests read from <c>~/models</c>.</summary>
internal static class ModelFiles
{
    /// <summary>
    /// The length of a model file in bytes. Shared models are often symbolic links (e.g. <c>Qwen3-0.6B-Q8_0.gguf -&gt;
    /// ../Qwen3-0.6B-Q8_0.gguf</c>), and <see cref="FileInfo.Length"/> of a link is the length of the link itself, so the link
    /// is resolved to its final target first.
    /// </summary>
    public static long LengthOf(string path)
    {
        var file = new FileInfo(path);
        return (file.ResolveLinkTarget(returnFinalTarget: true) as FileInfo ?? file).Length;
    }
}
