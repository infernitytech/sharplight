namespace Sharplight.Models;

/// <summary>
/// The model format ids: one kebab-case vocabulary for <see cref="IModelImporter.Format"/>, <see cref="ModelSource.Format"/> (recorded in a package's
/// build record), the verified catalog's variant formats and the Hub's format filter. The container formats several components share are defined
/// here; an importer for one model family inside a container names its own id in the same style (e.g. <c>gliner</c>, <c>super-resolution</c>).
/// </summary>
public static class ModelFormats
{
    /// <summary>GGUF file(s) (llama.cpp, whisper.cpp / transcribe.cpp GGUF, stable-diffusion.cpp).</summary>
    public const string Gguf = "gguf";

    /// <summary>A Hugging Face checkpoint folder (<c>config.json</c>) with safetensors weights; the Hugging Face importer's id.</summary>
    public const string Safetensors = "safetensors";

    /// <summary>A checkpoint with PyTorch weights (<c>.bin</c>, <c>.pth</c>, <c>.pt</c>, <c>.ckpt</c>), read with the restricted unpickler.</summary>
    public const string PyTorch = "pytorch";

    /// <summary>A diffusers pipeline folder (<c>model_index.json</c>).</summary>
    public const string Diffusers = "diffusers";

    /// <summary>A single-file diffusion checkpoint (<c>.safetensors</c> / <c>.ckpt</c>).</summary>
    public const string SingleFile = "single-file";

    /// <summary>A whisper.cpp ggml <c>.bin</c> file.</summary>
    public const string WhisperCpp = "whisper-cpp";

    /// <summary>ONNX graph(s).</summary>
    public const string Onnx = "onnx";

    /// <summary>A Sharplight package (<c>.slm</c>).</summary>
    public const string Slm = "slm";

    /// <summary>The container formats above.</summary>
    public static IReadOnlyList<string> All { get; } = [Gguf, Safetensors, PyTorch, Diffusers, SingleFile, WhisperCpp, Onnx, Slm];

    /// <summary>
    /// The current id of a format id, mapping the ids versions before 0.6 used (<c>hf</c>, <c>whisper.cpp</c>, <c>sharplight</c>, <c>esrgan</c>,
    /// <c>acestep</c>, <c>f5tts</c>, <c>pockettts</c>, <c>ultralytics-onnx</c>, <c>minicpmo-token2wav-gguf</c>), which packages built by them still record;
    /// other ids are returned as they are.
    /// </summary>
    /// <param name="format">A format id.</param>
    public static string Normalize(string format) => format switch
    {
        "hf" => Safetensors,
        "whisper.cpp" => WhisperCpp,
        "sharplight" => Slm,
        "esrgan" => "super-resolution",
        "acestep" => "ace-step",
        "f5tts" => "f5-tts",
        "pockettts" => "pocket-tts",
        "ultralytics-onnx" => "ultralytics",
        "minicpmo-token2wav-gguf" => "minicpmo-token2wav",
        _ => format,
    };
}
