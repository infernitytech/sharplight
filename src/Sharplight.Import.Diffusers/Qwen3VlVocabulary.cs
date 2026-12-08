using System.IO.Compression;
using Sharplight.Import.HuggingFace;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// Qwen3-VL's byte-level BPE vocabulary (151 643 merges-based tokens and the 26 added control tokens of Qwen/Qwen3-VL-32B-Instruct's
/// <c>tokenizer.json</c>, minified; Apache-2.0), embedded for text-encoder files that come without a tokenizer (MiniMax H3's cut
/// Qwen3-VL-32B: <c>qwen3vl_32b_minimax_h3_*.safetensors</c> / <c>.gguf</c>). Every Qwen3-VL size shares it.
/// </summary>
internal static class Qwen3VlVocabulary
{
    private const string Resource = "Sharplight.Import.Diffusers.qwen3-vl-tokenizer.json.gz";

    /// <summary>
    /// A directory that cannot exist, given where the Hugging Face readers take a checkpoint folder, so they find no companion files
    /// (<c>tokenizer_config.json</c>, ...) for a configuration or vocabulary built in memory.
    /// </summary>
    public static string NoFolder { get; } = Path.Combine(AppContext.BaseDirectory, "embedded-qwen3-vl-vocabulary");

    /// <summary>Writes the canonical tokenizer keys of the embedded vocabulary.</summary>
    /// <param name="metadata">The canonical metadata.</param>
    /// <param name="config">The encoder's configuration (vocabulary size and special-token fallbacks).</param>
    public static void WriteTo(IDictionary<string, object> metadata, HfConfig config)
    {
        using var stream = typeof(Qwen3VlVocabulary).Assembly.GetManifestResourceStream(Resource)
            ?? throw new InvalidOperationException($"Missing embedded resource {Resource}.");
        using var gzip = new GZipStream(stream, CompressionMode.Decompress);
        using var buffer = new MemoryStream();
        gzip.CopyTo(buffer);
        HfTokenizerTranslator.AddFromJson(metadata, buffer.ToArray(), NoFolder, config);
    }
}
