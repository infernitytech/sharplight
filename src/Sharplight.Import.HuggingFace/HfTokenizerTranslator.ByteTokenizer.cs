using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

// ByteTokenizer (tokenizer.py of StripedHyena / Evo, remote code): one token per character, id = the code point, without tokenizer files.
internal static partial class HfTokenizerTranslator
{
    private const int ByteTokenizerVocabulary = 512;
    private const int ByteTokenizerFirstId = 32;

    /// <summary>
    /// Whether the checkpoint's tokenizer is the remote-code <c>ByteTokenizer</c> (<c>auto_map.AutoTokenizer</c> of tokenizer_config.json or, for
    /// checkpoints that ship only config.json and weights such as evo-1-8k-base, of config.json).
    /// </summary>
    internal static bool IsByteTokenizer(string dir, HfConfig config)
        => NamesByteTokenizer(ReadTokenizerConfig(dir)?.Property("auto_map")) || NamesByteTokenizer(config.Get("auto_map"));

    private static bool NamesByteTokenizer(JsonElement? autoMap)
        => autoMap is { ValueKind: JsonValueKind.Object } map && map.TryGetProperty("AutoTokenizer", out var entry)
            && (entry.ValueKind == JsonValueKind.Array ? entry.EnumerateArray().FirstOrDefault() : entry) is { ValueKind: JsonValueKind.String } name
            && name.GetString()!.EndsWith(".ByteTokenizer", StringComparison.Ordinal);

    /// <summary>
    /// Canonical metadata of a <c>ByteTokenizer</c>: tokenizer model <c>greedy</c> over the 512 characters U+0000-U+01FF (id = code point), every
    /// character one token (<c>list(text)</c>), nothing in front or at the end. The tokenizer clamps ids to [32, 512]: characters below U+0020
    /// are unused entries, so they (and characters past the vocabulary) become the unknown token, id 32.
    /// </summary>
    private static void AddByteTokenizerVocabulary(IDictionary<string, object> md)
    {
        var tokens = new string[ByteTokenizerVocabulary];
        var types = new int[ByteTokenizerVocabulary];
        for (int i = 0; i < tokens.Length; i++)
        {
            tokens[i] = ((char)i).ToString();
            types[i] = i < ByteTokenizerFirstId ? TypeUnused : TypeNormal;
        }

        md[CanonicalKeys.TokenizerModel] = "greedy";
        md[CanonicalKeys.TokenizerTokens] = tokens;
        md[CanonicalKeys.TokenizerTokenTypes] = types;
        md[CanonicalKeys.TokenizerUnknownPerCharacter] = true;
        md[CanonicalKeys.TokenizerAddBos] = false;
        md[CanonicalKeys.TokenizerAddEos] = false;
        md[CanonicalKeys.TokenizerUnkId] = ByteTokenizerFirstId;
    }
}
