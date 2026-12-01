using System.Text.Json;
using System.Text.Json.Nodes;

namespace Sharplight.Import.HuggingFace;

// DeBERTa-v2 / v3 checkpoints that ship only the SentencePiece model (microsoft/deberta-v3-base: spm.model, no tokenizer.json).
internal static partial class HfTokenizerTranslator
{
    private const string DebertaSpmFile = "spm.model";

    /// <summary>The special tokens of transformers' DebertaV2Tokenizer: tokenizer_config.json key and default content.</summary>
    private static readonly (string Key, string Default)[] s_debertaSpecials =
        [("pad_token", "[PAD]"), ("cls_token", "[CLS]"), ("sep_token", "[SEP]"), ("unk_token", "[UNK]"), ("mask_token", "[MASK]")];

    /// <summary>Whether <paramref name="dir"/> holds a DeBERTa-v2 SentencePiece model (spm.model) instead of tokenizer.json.</summary>
    private static bool IsDebertaSpm(string dir, HfConfig config)
        => File.Exists(Path.Combine(dir, DebertaSpmFile))
           && (config.ModelType == "deberta-v2" || TokenizerClass(dir) is "DebertaV2Tokenizer" or "DebertaV2TokenizerFast");

    private static string? TokenizerClass(string dir)
        => ReadTokenizerConfig(dir) is { ValueKind: JsonValueKind.Object } c && c.TryGetProperty("tokenizer_class", out var tc) && tc.ValueKind == JsonValueKind.String
            ? tc.GetString() : null;

    /// <summary>
    /// Builds the tokenizer.json that transformers 5's <c>DebertaV2Tokenizer</c> makes from <c>spm.model</c> and
    /// <c>tokenizer_config.json</c>: a unigram model over the SentencePiece pieces and scores (unknown pieces → the unk token, no byte
    /// fallback), the normalizer Lowercase (with <c>do_lower_case</c>), runs of whitespace and tabs / newlines → one space, NFC and a strip
    /// of trailing whitespace, a Metaspace pre-tokenizer (prepend scheme "always", "first" without <c>add_prefix_space</c>;
    /// <c>split_by_punct</c> is not supported), the special tokens as added tokens ([MASK] appended after the pieces
    /// when the model lacks it) and the "[CLS] A [SEP] (B [SEP])" template.
    /// </summary>
    internal static byte[] ConvertDebertaSpm(string dir)
    {
        var model = SentencePieceModelFile.Read(Path.Combine(dir, DebertaSpmFile));
        var tokenizerConfig = ReadTokenizerConfig(dir);
        bool lowercase = ConfigFlag(tokenizerConfig, "do_lower_case", false);
        bool splitByPunctuation = ConfigFlag(tokenizerConfig, "split_by_punct", false);
        bool addPrefixSpace = ConfigFlag(tokenizerConfig, "add_prefix_space", true);
        var index = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < model.Pieces.Length; i++)
        {
            index.TryAdd(model.Pieces[i], i);
        }

        var added = new JsonArray();
        var ids = new Dictionary<string, int>(StringComparer.Ordinal);
        int next = model.Pieces.Length;
        foreach (var (key, fallback) in s_debertaSpecials)
        {
            string content = SpecialTokenContent(tokenizerConfig, key) ?? fallback;
            if (ids.ContainsKey(content))
            {
                continue;
            }

            int id = index.TryGetValue(content, out int existing) ? existing : next++;
            ids[content] = id;
            added.Add((JsonNode)new JsonObject
            {
                ["id"] = id, ["content"] = content, ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false, ["normalized"] = false, ["special"] = true,
            });
        }

        var vocab = new JsonArray();
        for (int i = 0; i < model.Pieces.Length; i++)
        {
            vocab.Add((JsonNode)new JsonArray(model.Pieces[i], model.Scores[i]));
        }

        string unk = SpecialTokenContent(tokenizerConfig, "unk_token") ?? "[UNK]";
        int unkId = Array.IndexOf(model.Types, 2) is >= 0 and var u ? u : ids[unk];
        var normalizers = new JsonArray();
        if (lowercase)
        {
            normalizers.Add((JsonNode)new JsonObject { ["type"] = "Lowercase" });
        }

        normalizers.Add((JsonNode)new JsonObject { ["type"] = "Replace", ["pattern"] = new JsonObject { ["Regex"] = @"\s{2,}|[\n\r\t]" }, ["content"] = " " });
        normalizers.Add((JsonNode)new JsonObject { ["type"] = "NFC" });
        normalizers.Add((JsonNode)new JsonObject { ["type"] = "Strip", ["strip_left"] = false, ["strip_right"] = true });
        if (splitByPunctuation)
        {
            // The unigram tokenizer has no punctuation pre-split; tokenizing without it would silently differ.
            throw new NotSupportedException($"{dir}: DeBERTa-v2 tokenizers with split_by_punct are not supported.");
        }

        var preTokenizers = new JsonArray();
        string scheme = addPrefixSpace ? "always" : "first";
        preTokenizers.Add((JsonNode)new JsonObject { ["type"] = "Metaspace", ["replacement"] = "▁", ["prepend_scheme"] = scheme, ["split"] = true });
        string cls = SpecialTokenContent(tokenizerConfig, "cls_token") ?? "[CLS]";
        string sep = SpecialTokenContent(tokenizerConfig, "sep_token") ?? "[SEP]";
        JsonObject Special(string id, int type) => new() { ["SpecialToken"] = new JsonObject { ["id"] = id, ["type_id"] = type } };
        JsonObject Sequence(string id, int type) => new() { ["Sequence"] = new JsonObject { ["id"] = id, ["type_id"] = type } };
        var root = new JsonObject
        {
            ["version"] = "1.0",
            ["added_tokens"] = added,
            ["normalizer"] = new JsonObject { ["type"] = "Sequence", ["normalizers"] = normalizers },
            ["pre_tokenizer"] = new JsonObject { ["type"] = "Sequence", ["pretokenizers"] = preTokenizers },
            ["post_processor"] = new JsonObject
            {
                ["type"] = "TemplateProcessing",
                ["single"] = new JsonArray(Special(cls, 0), Sequence("A", 0), Special(sep, 0)),
                ["pair"] = new JsonArray(Special(cls, 0), Sequence("A", 0), Special(sep, 0), Sequence("B", 1), Special(sep, 1)),
                ["special_tokens"] = new JsonObject
                {
                    [cls] = new JsonObject { ["id"] = cls, ["ids"] = new JsonArray(ids[cls]), ["tokens"] = new JsonArray(cls) },
                    [sep] = new JsonObject { ["id"] = sep, ["ids"] = new JsonArray(ids[sep]), ["tokens"] = new JsonArray(sep) },
                },
            },
            ["decoder"] = new JsonObject { ["type"] = "Metaspace", ["replacement"] = "▁", ["prepend_scheme"] = scheme, ["split"] = true },
            ["model"] = new JsonObject { ["type"] = "Unigram", ["unk_id"] = unkId, ["vocab"] = vocab, ["byte_fallback"] = false },
        };
        return System.Text.Encoding.UTF8.GetBytes(root.ToJsonString());
    }

    private static bool ConfigFlag(JsonElement? tokenizerConfig, string key, bool fallback)
        => tokenizerConfig is { ValueKind: JsonValueKind.Object } c && c.TryGetProperty(key, out var v) && v.ValueKind is JsonValueKind.True or JsonValueKind.False
            ? v.ValueKind == JsonValueKind.True : fallback;
}
