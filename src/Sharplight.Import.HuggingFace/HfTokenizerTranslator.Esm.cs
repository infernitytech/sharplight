using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

// EsmTokenizer (ESM-2, Nucleotide Transformer): vocab.txt only, every entry a no-split token.
internal static partial class HfTokenizerTranslator
{
    private const string EsmVocabularyFile = "vocab.txt";

    /// <summary>Whether <paramref name="dir"/> holds an <c>EsmTokenizer</c> vocabulary (vocab.txt, no tokenizer.json) of an ESM model.</summary>
    /// <param name="dir">The checkpoint directory.</param>
    /// <param name="config">The checkpoint's configuration.</param>
    private static bool IsEsmVocabulary(string dir, HfConfig config)
    {
        if (!File.Exists(Path.Combine(dir, EsmVocabularyFile)))
        {
            return false;
        }

        if (config.ModelType == "esm")
        {
            return true;
        }

        var tokenizerConfig = ReadTokenizerConfig(dir);
        return tokenizerConfig is { } c && c.TryGetProperty("tokenizer_class", out var kind) && kind.GetString() == "EsmTokenizer";
    }

    /// <summary>
    /// Canonical metadata of an <c>EsmTokenizer</c>: tokenizer model <c>greedy</c> (leftmost-longest match over every vocabulary line, whitespace
    /// dropped — what the slow tokenizer's no-split trie does), the special tokens (<c>&lt;cls&gt;</c>, <c>&lt;pad&gt;</c>, <c>&lt;eos&gt;</c>,
    /// <c>&lt;unk&gt;</c>, <c>&lt;mask&gt;</c>, or the names in <c>special_tokens_map.json</c>) as control tokens, the classifier token in front
    /// and the EOS token at the end of every sequence (none when <c>tokenizer_config.json</c> sets <c>eos_token</c> to null: the Nucleotide Transformer).
    /// </summary>
    private static void AddEsmVocabulary(IDictionary<string, object> md, string dir, HfConfig config)
    {
        var tokens = File.ReadAllLines(Path.Combine(dir, EsmVocabularyFile)).Select(line => line.Trim()).ToArray();
        var specials = ReadSpecialTokenNames(dir);
        string cls = specials.GetValueOrDefault("cls_token", "<cls>");
        string eos = specials.GetValueOrDefault("eos_token", "<eos>");
        string pad = specials.GetValueOrDefault("pad_token", "<pad>");
        string unk = specials.GetValueOrDefault("unk_token", "<unk>");
        string mask = specials.GetValueOrDefault("mask_token", "<mask>");
        var types = new int[tokens.Length];
        for (int i = 0; i < tokens.Length; i++)
        {
            types[i] = tokens[i] == cls || tokens[i] == eos || tokens[i] == pad || tokens[i] == unk || tokens[i] == mask ? TypeControl : TypeNormal;
        }

        md[CanonicalKeys.TokenizerModel] = "greedy";
        md[CanonicalKeys.TokenizerTokens] = tokens;
        md[CanonicalKeys.TokenizerTokenTypes] = types;
        md[CanonicalKeys.TokenizerAddBos] = true;
        // The Nucleotide Transformer's tokenizer_config.json sets "eos_token": null: the slow tokenizer then writes only <cls> in front.
        bool noEos = ReadTokenizerConfig(dir) is { } tokenizerConfig && tokenizerConfig.TryGetProperty("eos_token", out var eosEntry)
            && eosEntry.ValueKind == JsonValueKind.Null;
        md[CanonicalKeys.TokenizerAddEos] = !noEos;
        AddId(CanonicalKeys.TokenizerBosId, cls);
        AddId(CanonicalKeys.TokenizerClassifierId, cls);
        AddId(CanonicalKeys.TokenizerEosId, eos);
        AddId(CanonicalKeys.TokenizerSeparatorId, eos);
        AddId(CanonicalKeys.TokenizerPadId, pad);
        AddId(CanonicalKeys.TokenizerUnkId, unk);
        if (Array.IndexOf(tokens, mask) is var maskId and >= 0)
        {
            md[CanonicalKeys.TokenizerMaskId] = maskId;
        }
        else if (config.GetInt("mask_token_id") is int configured)
        {
            md[CanonicalKeys.TokenizerMaskId] = configured;
        }

        void AddId(string key, string token)
        {
            if (Array.IndexOf(tokens, token) is var id and >= 0)
            {
                md[key] = id;
            }
        }
    }

    /// <summary>The string entries of <c>special_tokens_map.json</c> (plain strings or <c>{"content": ...}</c> objects), empty when absent.</summary>
    private static Dictionary<string, string> ReadSpecialTokenNames(string dir)
    {
        var names = new Dictionary<string, string>(StringComparer.Ordinal);
        string path = Path.Combine(dir, "special_tokens_map.json");
        if (!File.Exists(path))
        {
            return names;
        }

        using var document = JsonDocument.Parse(File.ReadAllBytes(path));
        foreach (var entry in document.RootElement.EnumerateObject())
        {
            string? value = entry.Value.ValueKind switch
            {
                JsonValueKind.String => entry.Value.GetString(),
                JsonValueKind.Object when entry.Value.TryGetProperty("content", out var content) => content.GetString(),
                _ => null,
            };
            if (value is not null)
            {
                names[entry.Name] = value;
            }
        }

        return names;
    }
}
