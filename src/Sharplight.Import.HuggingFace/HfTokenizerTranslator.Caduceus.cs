using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

// CaduceusTokenizer (tokenization_caduceus.py, remote code): a fixed character vocabulary without tokenizer files.
internal static partial class HfTokenizerTranslator
{
    private static readonly string[] s_caduceusSpecials = ["[CLS]", "[SEP]", "[BOS]", "[MASK]", "[PAD]", "[RESERVED]", "[UNK]"];

    /// <summary>Whether <paramref name="dir"/>'s tokenizer is the remote-code <c>CaduceusTokenizer</c> (tokenizer_config.json, no vocabulary file).</summary>
    private static bool IsCaduceusTokenizer(string dir)
        => ReadTokenizerConfig(dir)?.StringOrNull("tokenizer_class") == "CaduceusTokenizer";

    /// <summary>
    /// Canonical metadata of a <c>CaduceusTokenizer</c>: tokenizer model <c>greedy</c> over [CLS], [SEP], [BOS], [MASK], [PAD], [RESERVED], [UNK]
    /// (ids 0-6, control tokens) and one entry per character from id 7 (<c>characters</c> of tokenizer_config.json, default A, C, G, T, N); the text
    /// is upper-cased and every other character (whitespace included) is one [UNK], as <c>list(text.upper())</c> does; [SEP] ends every sequence
    /// and nothing goes in front.
    /// </summary>
    private static void AddCaduceusVocabulary(IDictionary<string, object> md, string dir)
    {
        var tokenizerConfig = ReadTokenizerConfig(dir);
        string[] characters = tokenizerConfig?.Property("characters") is { ValueKind: JsonValueKind.Array } list
            ? [.. list.EnumerateArray().Select(c => c.GetString() ?? "")]
            : ["A", "C", "G", "T", "N"];
        string[] tokens = [.. s_caduceusSpecials, .. characters];
        md[CanonicalKeys.TokenizerModel] = "greedy";
        md[CanonicalKeys.TokenizerTokens] = tokens;
        md[CanonicalKeys.TokenizerTokenTypes] = tokens.Select((_, i) => i < s_caduceusSpecials.Length ? TypeControl : TypeNormal).ToArray();
        md[CanonicalKeys.TokenizerUppercase] = true;
        md[CanonicalKeys.TokenizerUnknownPerCharacter] = true;
        md[CanonicalKeys.TokenizerAddBos] = false;
        md[CanonicalKeys.TokenizerAddEos] = true;
        md[CanonicalKeys.TokenizerClassifierId] = 0;
        md[CanonicalKeys.TokenizerEosId] = 1;
        md[CanonicalKeys.TokenizerSeparatorId] = 1;
        md[CanonicalKeys.TokenizerBosId] = 2;
        md[CanonicalKeys.TokenizerMaskId] = 3;
        md[CanonicalKeys.TokenizerPadId] = 4;
        md[CanonicalKeys.TokenizerUnkId] = 6;
        if (tokenizerConfig?.IntOrNull("model_max_length") is int maxLength and > 0)
        {
            md[CanonicalKeys.TokenizerMaxLength] = maxLength;
        }
    }
}
