using Sharplight.Tensors;

namespace Sharplight.Convert;

/// <summary>Parsed <c>convert</c> options.</summary>
/// <param name="SourcePath">GGUF file, Hugging Face directory, ONNX file or package.</param>
/// <param name="DestinationPath">The package to write.</param>
/// <param name="Optimize">Run the device-independent graph optimization before saving.</param>
/// <param name="KvCacheType">KV cache element type baked into LLM graphs, or null for the default (f16; a package source keeps its own).</param>
/// <param name="ContextLength">Context length LLM graphs are built for (0 = the model's own).</param>
/// <param name="MmprojPath">Vision projector (GGUF mmproj) to build into the package, or null.</param>
/// <param name="InputShapes">Shapes of ONNX inputs with dynamic dimensions.</param>
/// <param name="KeepArtifacts">Store the artifact sets of an <c>.slm</c> source with the result.</param>
/// <param name="PairedModels">Also write the source's paired models (its own voice) as packages beside the destination.</param>
internal sealed record ConvertSettings(
    string SourcePath,
    string DestinationPath,
    bool Optimize,
    DataType? KvCacheType,
    int ContextLength,
    string? MmprojPath,
    IReadOnlyDictionary<string, long[]> InputShapes,
    bool KeepArtifacts,
    bool PairedModels);
