using System.Globalization;
using System.Text.RegularExpressions;

namespace Sharplight.Hub;

/// <summary>
/// Reads what GGUF file names on the Hub encode: the quantization label (<c>Qwen3-0.6B-Q4_K_M.gguf</c> → <c>Q4_K_M</c>) and the
/// shard of a split model (<c>name-00002-of-00003.gguf</c>). Only the file name is used, never the file contents.
/// </summary>
internal static partial class GgufFileName
{
    public const string Extension = ".gguf";
    private const string ProjectorMarker = "mmproj";

    public static bool IsGguf(string path) => path.EndsWith(Extension, StringComparison.OrdinalIgnoreCase);

    /// <summary>A vision projector (llama.cpp's <c>mmproj</c>) rather than a language model.</summary>
    public static bool IsProjector(string path) => path.Contains(ProjectorMarker, StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// A chat audio tower (openbmb's MiniCPM-o <c>audio/MiniCPM-o-4_5-audio-F16.gguf</c>) rather than a language model: a file in an <c>audio/</c> directory or one with
    /// "audio" in its name, as the engine looks for it (<c>GgufImporter.FindCompanions</c>). A name alone is ambiguous (<c>Qwen2-Audio-7B-Q4_K_M.gguf</c> is a model), so
    /// <see cref="ModelFileSelector"/> applies the name rule only when the repository has other models.
    /// </summary>
    public static bool IsAudioTower(string path) => InAudioDirectory(path) || HasAudioName(path);

    /// <summary>Whether the file is in an <c>audio/</c> directory of the repository.</summary>
    public static bool InAudioDirectory(string path)
        => RepoPath.Directory(path).Split('/').Any(segment => string.Equals(segment, "audio", StringComparison.OrdinalIgnoreCase));

    /// <summary>
    /// Whether the file is in a speech-output directory of a chat model (openbmb's MiniCPM-o <c>tts/</c> TTS GGUF and <c>token2wav-gguf/</c> set, which the engine
    /// pairs with the model beside them, <c>GgufImporter.FindPairedModels</c>) rather than a language model.
    /// </summary>
    public static bool InSpeechDirectory(string path)
        => RepoPath.Directory(path).Split('/').Any(segment => string.Equals(segment, SpeechGeneratorDirectory, StringComparison.OrdinalIgnoreCase)
            || string.Equals(segment, SpeechDecoderDirectory, StringComparison.OrdinalIgnoreCase));

    /// <summary>MiniCPM-o's TTS directory beside the model GGUF.</summary>
    public const string SpeechGeneratorDirectory = "tts";

    /// <summary>MiniCPM-o 4.5's token2wav GGUF set directory beside the model GGUF.</summary>
    public const string SpeechDecoderDirectory = "token2wav-gguf";

    /// <summary>Whether the file name contains "audio".</summary>
    public static bool HasAudioName(string path) => RepoPath.Name(path).Contains("audio", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// An importance matrix (llama.cpp's <c>imatrix</c> calibration data, <c>imatrix_unsloth.gguf</c>, <c>model.imatrix.gguf</c>) rather than a model.
    /// </summary>
    public static bool IsImportanceMatrix(string path)
    {
        string name = RepoPath.Name(path);
        return name.StartsWith("imatrix", StringComparison.OrdinalIgnoreCase) || name.EndsWith(".imatrix.gguf", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// A speculative-decoding drafter published next to the model it drafts for (<c>MTP/mtp-gemma-4-12b-it-Q8_0.gguf</c>,
    /// <c>lilicorr-*.gguf</c>, <c>*-DFlash2-Q8_0.gguf</c>) rather than a model of its own: a <c>mtp-</c> / <c>lilicorr-</c> / <c>dflash-</c> /
    /// <c>eagle3-</c> file name prefix, a <c>-DFlash</c> name part or a directory of that name. Models that carry their own multi-token prediction
    /// layers (<c>Qwen3.6-35B-A3B-MTP-Q8_0.gguf</c>) are not drafters.
    /// </summary>
    public static bool IsDraft(string path)
    {
        string name = RepoPath.Name(path);
        if (DraftPrefix().IsMatch(name) || name.Contains("-dflash", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        return RepoPath.Directory(path).Split('/').Any(segment => DraftDirectory().IsMatch(segment));
    }

    /// <summary>The path without <c>.gguf</c> and without the split suffix: the same for every shard of one model.</summary>
    public static string ModelKey(string path)
    {
        var stem = path[..^Extension.Length];
        var split = SplitSuffix().Match(stem);
        return split.Success ? stem[..split.Index] : stem;
    }

    /// <summary>The shard index and count of a split file (1-based), or null for an unsplit file.</summary>
    public static (int Index, int Count)? Shard(string path)
    {
        var split = SplitSuffix().Match(path[..^Extension.Length]);
        if (!split.Success)
        {
            return null;
        }

        int index = int.Parse(split.Groups["index"].Value, CultureInfo.InvariantCulture);
        int count = int.Parse(split.Groups["count"].Value, CultureInfo.InvariantCulture);
        return (index, count);
    }

    /// <summary>The upper-case quantization label at the end of the file name (<c>Q4_K_M</c>, <c>UD-Q4_K_XL</c>, <c>BF16</c>), or null.</summary>
    public static string? QuantLabel(string path)
    {
        var key = ModelKey(path);
        var match = Quantization().Match(RepoPath.Name(key));
        return match.Success ? match.Groups["label"].Value.ToUpperInvariant() : null;
    }

    [GeneratedRegex(@"^(?:mtp|lilicorr|dflash\d*|eagle3?)[-_]", RegexOptions.IgnoreCase)]
    private static partial Regex DraftPrefix();

    [GeneratedRegex(@"^(?:mtp|lilicorr|dflash\d*|eagle3?)$", RegexOptions.IgnoreCase)]
    private static partial Regex DraftDirectory();

    [GeneratedRegex(@"-(?<index>\d{5})-of-(?<count>\d{5})$")]
    private static partial Regex SplitSuffix();

    [GeneratedRegex(@"(?:^|[-_.])(?<label>(?:UD-)?(?:I?Q[1-8](?:_[A-Z0-9]+)*|TQ[12]_0|MXFP4(?:_MOE)?|NVFP4|BF16|F16|F32|FP16|FP32))$", RegexOptions.IgnoreCase)]
    private static partial Regex Quantization();
}
