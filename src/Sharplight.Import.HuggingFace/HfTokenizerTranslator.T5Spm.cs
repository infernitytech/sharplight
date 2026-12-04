using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Tokenizers.Spm;

namespace Sharplight.Import.HuggingFace;

// T5 tokenizers that ship only the SentencePiece model (spiece.model, no tokenizer.json: the CogVideoX pipelines' tokenizer/ folders).
internal static partial class HfTokenizerTranslator
{
    private const string T5SpmFile = "spiece.model";

    /// <summary>Whether <paramref name="dir"/> holds a T5 SentencePiece model (spiece.model) instead of tokenizer.json.</summary>
    private static bool IsT5Spm(string dir, HfConfig config)
        => File.Exists(Path.Combine(dir, T5SpmFile))
           && (config.ModelType is "t5" or "umt5" || TokenizerClass(dir) is "T5Tokenizer" or "T5TokenizerFast");

    /// <summary>
    /// Builds the tokenizer.json that transformers' <c>T5Tokenizer</c> makes from <c>spiece.model</c> (its <c>T5Converter</c>): a unigram
    /// model over the SentencePiece pieces and scores followed by the <c>extra_ids</c> sentinels (<c>&lt;extra_id_99&gt;</c> first, score 0),
    /// the precompiled (NFKC) normalizer, whitespace split + Metaspace (prepend scheme "always"), the special tokens as added tokens and
    /// the "A &lt;/s&gt;" template.
    /// </summary>
    internal static byte[] ConvertT5Spm(string dir)
    {
        var model = SentencePieceModelFile.Read(Path.Combine(dir, T5SpmFile));
        var tokenizerConfig = ReadTokenizerConfig(dir);
        int extraIds = tokenizerConfig is { ValueKind: JsonValueKind.Object } c && c.TryGetProperty("extra_ids", out var e) && e.ValueKind == JsonValueKind.Number
            ? e.GetInt32() : 100;
        string pad = SpecialTokenContent(tokenizerConfig, "pad_token") ?? "<pad>";
        string eos = SpecialTokenContent(tokenizerConfig, "eos_token") ?? "</s>";
        string unk = SpecialTokenContent(tokenizerConfig, "unk_token") ?? "<unk>";
        var vocab = new JsonArray();
        var index = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < model.Pieces.Length; i++)
        {
            // Control and unknown pieces carry score 0 in the converted vocabulary.
            float score = model.Types[i] is 2 or 3 ? 0f : model.Scores[i];
            vocab.Add((JsonNode)new JsonArray(model.Pieces[i], score));
            index.TryAdd(model.Pieces[i], i);
        }

        var added = new JsonArray();
        void Add(int id, string content, bool strip)
            => added.Add((JsonNode)new JsonObject
            {
                ["id"] = id, ["content"] = content, ["single_word"] = false, ["lstrip"] = strip, ["rstrip"] = strip, ["normalized"] = false, ["special"] = true,
            });
        foreach (string special in (string[])[pad, eos, unk])
        {
            if (index.TryGetValue(special, out int id))
            {
                Add(id, special, false);
            }
        }

        for (int i = 0; i < extraIds; i++)
        {
            string sentinel = $"<extra_id_{extraIds - 1 - i}>";
            vocab.Add((JsonNode)new JsonArray(sentinel, 0f));
            Add(model.Pieces.Length + i, sentinel, true);
        }

        if (!index.TryGetValue(eos, out int eosId))
        {
            throw new NotSupportedException($"{dir}: the SentencePiece model has no '{eos}' piece.");
        }

        int unkId = Array.IndexOf(model.Types, 2) is >= 0 and var u ? u : index.GetValueOrDefault(unk, 2);
        JsonObject Special(string id) => new() { ["SpecialToken"] = new JsonObject { ["id"] = id, ["type_id"] = 0 } };
        JsonObject Sequence(string id) => new() { ["Sequence"] = new JsonObject { ["id"] = id, ["type_id"] = 0 } };
        var root = new JsonObject
        {
            ["version"] = "1.0",
            ["added_tokens"] = added,
            // The engine's unigram tokenizer applies NFKC for a precompiled nmt_nfkc map; the map itself is not needed.
            ["normalizer"] = new JsonObject { ["type"] = "Precompiled", ["precompiled_charsmap"] = "" },
            ["pre_tokenizer"] = new JsonObject
            {
                ["type"] = "Sequence",
                ["pretokenizers"] = new JsonArray(
                    new JsonObject { ["type"] = "WhitespaceSplit" },
                    new JsonObject { ["type"] = "Metaspace", ["replacement"] = "▁", ["prepend_scheme"] = "always", ["split"] = true }),
            },
            ["post_processor"] = new JsonObject
            {
                ["type"] = "TemplateProcessing",
                ["single"] = new JsonArray(Sequence("A"), Special(eos)),
                ["pair"] = new JsonArray(Sequence("A"), Special(eos), Sequence("B"), Special(eos)),
                ["special_tokens"] = new JsonObject
                {
                    [eos] = new JsonObject { ["id"] = eos, ["ids"] = new JsonArray(eosId), ["tokens"] = new JsonArray(eos) },
                },
            },
            ["decoder"] = new JsonObject { ["type"] = "Metaspace", ["replacement"] = "▁", ["prepend_scheme"] = "always", ["split"] = true },
            ["model"] = new JsonObject { ["type"] = "Unigram", ["unk_id"] = unkId, ["vocab"] = vocab, ["byte_fallback"] = false },
        };
        return System.Text.Encoding.UTF8.GetBytes(root.ToJsonString());
    }
}
