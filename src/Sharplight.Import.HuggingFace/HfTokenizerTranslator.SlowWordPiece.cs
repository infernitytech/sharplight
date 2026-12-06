using System.Text.Json.Nodes;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

// BERT checkpoints that ship only the slow BertTokenizer's vocab.txt (zhihan1996/DNA_bert_6: vocab.txt, no tokenizer.json).
internal static partial class HfTokenizerTranslator
{
    private const string WordPieceVocabularyFile = "vocab.txt";

    /// <summary>The special tokens of transformers' BertTokenizer: tokenizer_config.json / special_tokens_map.json key and default content.</summary>
    private static readonly (string Key, string Default)[] s_bertSpecials =
        [("pad_token", "[PAD]"), ("unk_token", "[UNK]"), ("cls_token", "[CLS]"), ("sep_token", "[SEP]"), ("mask_token", "[MASK]")];

    /// <summary>Whether <paramref name="dir"/> holds a slow BertTokenizer vocabulary (vocab.txt of a <c>bert</c> model, no tokenizer.json).</summary>
    private static bool IsSlowWordPiece(string dir, HfConfig config)
        => File.Exists(Path.Combine(dir, WordPieceVocabularyFile))
           && (config.ModelType == "bert" || TokenizerClass(dir) is "BertTokenizer" or "BertTokenizerFast");

    /// <summary>
    /// Builds the tokenizer.json transformers' BertTokenizerFast converter makes from <c>vocab.txt</c> and <c>tokenizer_config.json</c>: a WordPiece
    /// model (<c>##</c> continuations, at most 100 characters per word), the BertNormalizer (clean text, Chinese characters isolated, lowercase and
    /// accent stripping from <c>do_lower_case</c> — true by default — and <c>strip_accents</c>), the BertPreTokenizer, the special tokens as added tokens
    /// and the "[CLS] A [SEP] (B [SEP])" template.
    /// </summary>
    internal static byte[] ConvertSlowWordPiece(string dir)
    {
        var tokens = File.ReadAllLines(Path.Combine(dir, WordPieceVocabularyFile)).Select(line => line.TrimEnd('\r', '\n')).ToArray();
        var tokenizerConfig = ReadTokenizerConfig(dir);
        var names = BertSpecialNames(dir);
        bool lowercase = tokenizerConfig?.BoolOrNull("do_lower_case") ?? true;
        var vocab = new JsonObject();
        var index = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < tokens.Length; i++)
        {
            if (index.TryAdd(tokens[i], i))
            {
                vocab[tokens[i]] = i;
            }
        }

        var added = new JsonArray();
        foreach (var content in names.Values)
        {
            if (index.TryGetValue(content, out int id))
            {
                added.Add((JsonNode)new JsonObject
                {
                    ["id"] = id, ["content"] = content, ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false, ["normalized"] = false, ["special"] = true,
                });
            }
        }

        string cls = names["cls_token"];
        string sep = names["sep_token"];
        JsonObject Special(string id, int type) => new() { ["SpecialToken"] = new JsonObject { ["id"] = id, ["type_id"] = type } };
        JsonObject Sequence(string id, int type) => new() { ["Sequence"] = new JsonObject { ["id"] = id, ["type_id"] = type } };
        JsonNode? stripAccents = tokenizerConfig?.BoolOrNull("strip_accents") is bool strip ? JsonValue.Create(strip) : null;
        var root = new JsonObject
        {
            ["version"] = "1.0",
            ["added_tokens"] = added,
            ["normalizer"] = new JsonObject
            {
                ["type"] = "BertNormalizer", ["clean_text"] = true, ["handle_chinese_chars"] = tokenizerConfig?.BoolOrNull("tokenize_chinese_chars") ?? true,
                ["strip_accents"] = stripAccents, ["lowercase"] = lowercase,
            },
            ["pre_tokenizer"] = new JsonObject { ["type"] = "BertPreTokenizer" },
            ["post_processor"] = new JsonObject
            {
                ["type"] = "TemplateProcessing",
                ["single"] = new JsonArray(Special(cls, 0), Sequence("A", 0), Special(sep, 0)),
                ["pair"] = new JsonArray(Special(cls, 0), Sequence("A", 0), Special(sep, 0), Sequence("B", 1), Special(sep, 1)),
                ["special_tokens"] = new JsonObject
                {
                    [cls] = new JsonObject { ["id"] = cls, ["ids"] = new JsonArray(index[cls]), ["tokens"] = new JsonArray(cls) },
                    [sep] = new JsonObject { ["id"] = sep, ["ids"] = new JsonArray(index[sep]), ["tokens"] = new JsonArray(sep) },
                },
            },
            ["decoder"] = new JsonObject { ["type"] = "WordPiece", ["prefix"] = "##", ["cleanup"] = true },
            ["model"] = new JsonObject
            {
                ["type"] = "WordPiece", ["unk_token"] = names["unk_token"], ["continuing_subword_prefix"] = "##", ["max_input_chars_per_word"] = 100, ["vocab"] = vocab,
            },
        };
        return System.Text.Encoding.UTF8.GetBytes(root.ToJsonString());
    }

    /// <summary>
    /// The special token ids of a slow BertTokenizer that tokenizer_config.json does not name (DNA_bert_6 lists them only in special_tokens_map.json,
    /// which the tokenizer.json path does not read): mask, classifier, separator, padding and unknown token.
    /// </summary>
    private static void AddSlowWordPieceIds(IDictionary<string, object> md, string dir)
    {
        var tokens = File.ReadAllLines(Path.Combine(dir, WordPieceVocabularyFile)).Select(line => line.TrimEnd('\r', '\n')).ToList();
        var names = BertSpecialNames(dir);
        foreach (var (key, canonical) in new[]
        {
            ("mask_token", CanonicalKeys.TokenizerMaskId), ("cls_token", CanonicalKeys.TokenizerClassifierId), ("sep_token", CanonicalKeys.TokenizerSeparatorId),
            ("pad_token", CanonicalKeys.TokenizerPadId), ("unk_token", CanonicalKeys.TokenizerUnkId),
        })
        {
            if (!md.ContainsKey(canonical) && tokens.IndexOf(names[key]) is var id and >= 0)
            {
                md[canonical] = (uint)id;
            }
        }
    }

    /// <summary>The special token texts: tokenizer_config.json, else special_tokens_map.json, else BertTokenizer's defaults.</summary>
    private static Dictionary<string, string> BertSpecialNames(string dir)
    {
        var tokenizerConfig = ReadTokenizerConfig(dir);
        var specialNames = ReadSpecialTokenNames(dir);
        var names = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (key, fallback) in s_bertSpecials)
        {
            names[key] = SpecialTokenContent(tokenizerConfig, key) ?? specialNames.GetValueOrDefault(key, fallback);
        }

        return names;
    }
}
