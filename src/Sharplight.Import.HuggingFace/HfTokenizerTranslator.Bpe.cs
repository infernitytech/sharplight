using System.Globalization;
using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

// Byte-level BPE ("gpt2") and character-level BPE with byte fallback ("bpe") vocabularies.
internal static partial class HfTokenizerTranslator
{
    /// <summary>Known pre-tokenizer split regexes (as found in tokenizer.json) → Sharplight/llama.cpp preset names.</summary>
    private static readonly (string Preset, string Regex)[] s_knownRegexes =
    [
        ("raon", " ?[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+| ?(?:(?:(?![\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff])\\p{L})\\p{M}*)+(?: (?:(?:(?![\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff])\\p{L})\\p{M}*)+)*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"),
        ("qwen35", @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
        ("qwen2", @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
        ("llama-bpe", @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
        ("pixtral", @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
        ("llama4", @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
        ("gpt-2", @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"),
        // Ling / Ring 2.0 (bailing): possessive quantifiers.
        ("bailingmoe2", @"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"),
        // Seed-Coder / Seed-OSS write the CR and LF characters themselves into the regex (not as escapes).
        ("seed-coder", "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1}| ?[^\\s\\p{L}\\p{N}\r\n]+|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"),
    ];

    private static void AddByteLevelBpe(IDictionary<string, object> md, string dir, HfConfig config, JsonElement tok, JsonElement model)
    {
        var tokenizerConfig = ReadTokenizerConfig(dir);
        var addedTokens = tok.ArrayOrEmpty("added_tokens");

        // Gemma 4, ERNIE 4.5: character-level BPE with merge ranks and byte fallback over a space → ▁ normalizer (no pre-tokenizer
        // regex), optionally preceded by a Prepend("▁") normalizer (the SentencePiece dummy prefix).
        bool? prependsSpace = model.IsTrue("byte_fallback") && tok.TryGetProperty("normalizer", out var normalizer) ? SpaceNormalizer(normalizer) : null;
        // NeMo's SentencePiece BPE (Parakeet, Canary): the space → ▁ step is a Metaspace pre-tokenizer instead of a normalizer. A
        // ByteLevel step in the same pre-tokenizer (Mistral 3's tekken conversion) makes it a byte-level BPE, which stays on that path.
        if (prependsSpace is null && model.IsTrue("byte_fallback") && tok.TryGetProperty("pre_tokenizer", out var preTokenizer)
            && preTokenizer.ValueKind == JsonValueKind.Object && FindMetaspace(preTokenizer) is not null && !HasByteLevel(preTokenizer))
        {
            prependsSpace = AddsSpacePrefix(tok);
        }

        // Gemma-vocabulary encoders (hs-rerank-1's ModernBERT): a space → ▁ normalizer, then a Metaspace pre-tokenizer that adds the prefix
        // by its prepend_scheme and, with split (its default), cuts the text before every ▁.
        if (prependsSpace == false && tok.TryGetProperty("pre_tokenizer", out var metaspacePreTokenizer)
            && metaspacePreTokenizer.ValueKind == JsonValueKind.Object && FindMetaspace(metaspacePreTokenizer) is { } metaspace
            && !HasByteLevel(metaspacePreTokenizer))
        {
            prependsSpace = AddsSpacePrefix(tok);
            string? scheme = MetaspacePrependScheme(tok);
            if (prependsSpace == true && scheme is "first" or "always")
            {
                md[CanonicalKeys.TokenizerSpacePrefixScheme] = scheme;
            }

            md[CanonicalKeys.TokenizerSplitAtSpaceMarker] = !metaspace.TryGetProperty("split", out var split) || split.ValueKind != JsonValueKind.False;
        }

        bool spaceBpe = prependsSpace is not null;
        if (spaceBpe)
        {
            md[CanonicalKeys.TokenizerAddSpacePrefix] = prependsSpace == true;
        }

        // ---- tokens + types (llama.cpp get_vocab_base) ---------------------------------------
        var addedById = new Dictionary<int, JsonElement>();
        var vocab = ReadBpeVocabulary(model, addedTokens, tokenizerConfig, addedById);

        int maxId = vocab.Count == 0 ? -1 : vocab.Values.Max();
        int vocabSize = config.GetInt("text_vocab_size") ?? config.GetInt("vocab_size") ?? vocab.Count; // models with a separate audio vocabulary (CSM) size the text one apart
        // Tokens beyond the model's embedding table cannot be produced or fed (e.g. Gemma 3's extra added token): drop them.
        if (maxId >= vocabSize)
        {
            foreach (var token in vocab.Where(entry => entry.Value >= vocabSize).Select(entry => entry.Key).ToList())
            {
                vocab.Remove(token);
            }
        }

        var (tokens, types) = BuildBpeTokens(vocab, addedById, vocabSize, spaceBpe);

        // CLIP: byte-level BPE with an end-of-word marker on the last character of every piece.
        bool clip = model.TryGetProperty("end_of_word_suffix", out var suffix) && suffix.GetString() == "</w>";
        md[CanonicalKeys.TokenizerModel] = clip ? "clip" : spaceBpe ? "bpe" : "gpt2";
        md[CanonicalKeys.TokenizerPre] = spaceBpe || clip ? "default" : ConfiguredPreTokenizer(tokenizerConfig) ?? DetectPreTokenizer(tok);
        if (clip)
        {
            md[CanonicalKeys.TokenizerLowercase] = true;
        }
        else if (!spaceBpe && ByteLevelPrefixSpace(tok, tokenizerConfig))
        {
            md[CanonicalKeys.TokenizerByteLevelPrefixSpace] = true;
        }

        md[CanonicalKeys.TokenizerTokens] = tokens;
        md[CanonicalKeys.TokenizerTokenTypes] = types;
        if (ReadMerges(model) is { Length: > 0 } merges)
        {
            md[CanonicalKeys.TokenizerMerges] = merges;
        }

        // Cross-encoders on a BPE vocabulary (mmBERT rerankers: <bos> A <eos> B <eos>) take the pair layout from the post-processor.
        AddPairStyle(md, tok);
        HfSpecialVocab.AddTo(md, dir, config, tok, tokenizerConfig, addedTokens);
    }

    /// <summary>
    /// The token → id map transformers exposes: the model vocabulary plus tokenizer.json's added tokens, plus tokens only listed in
    /// tokenizer_config.json's <c>added_tokens_decoder</c>. <paramref name="addedById"/> receives the added-token entries by id.
    /// </summary>
    private static Dictionary<string, int> ReadBpeVocabulary(JsonElement model, JsonElement[] addedTokens, JsonElement? tokenizerConfig, Dictionary<int, JsonElement> addedById)
    {
        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var entry in model.GetProperty("vocab").EnumerateObject())
        {
            vocab[entry.Name] = entry.Value.GetInt32();
        }

        foreach (var added in addedTokens)
        {
            int id = added.GetProperty("id").GetInt32();
            vocab[added.GetProperty("content").GetString()!] = id; // transformers' vocab includes added tokens
            addedById[id] = added;
        }

        // transformers also merges tokenizer_config.json's added_tokens_decoder (it may list tokens tokenizer.json lacks).
        if (tokenizerConfig is { ValueKind: JsonValueKind.Object } config
            && config.TryGetProperty("added_tokens_decoder", out var decoder) && decoder.ValueKind == JsonValueKind.Object)
        {
            foreach (var entry in decoder.EnumerateObject())
            {
                if (!int.TryParse(entry.Name, NumberStyles.None, CultureInfo.InvariantCulture, out int id) || addedById.ContainsKey(id))
                {
                    continue;
                }

                if (entry.Value.TryGetProperty("content", out var content) && content.GetString() is { } contentText)
                {
                    vocab[contentText] = id;
                    addedById[id] = entry.Value;
                }
            }
        }

        return vocab;
    }

    /// <summary>Tokens and llama.cpp token types in id order; ids without a token become unused <c>[PAD{i}]</c> slots.</summary>
    private static (string[] Tokens, int[] Types) BuildBpeTokens(Dictionary<string, int> vocab, Dictionary<int, JsonElement> addedById, int vocabSize, bool spaceBpe)
    {
        var tokenById = new Dictionary<int, string>(vocab.Count);
        foreach (var (token, id) in vocab)
        {
            tokenById[id] = token;
        }

        var tokens = new string[vocabSize];
        var types = new int[vocabSize];
        var addedContents = new HashSet<string>(addedById.Values.Select(a => a.GetProperty("content").GetString()!), StringComparer.Ordinal);
        for (int i = 0; i < vocabSize; i++)
        {
            if (!tokenById.TryGetValue(i, out var token))
            {
                tokens[i] = $"[PAD{i}]";
                types[i] = TypeUnused;
                continue;
            }

            if (addedContents.Contains(token) && addedById.TryGetValue(i, out var added))
            {
                // TODO: llama.cpp re-normalizes non-"normalized" added tokens via decode(encode(tok)); identity for common vocabularies.
                if (added.IsTrue("special") || LooksSpecial(token))
                {
                    types[i] = TypeControl;
                }
                else
                {
                    if (!spaceBpe)
                    {
                        token = token.Replace("▁", " ");
                    }

                    types[i] = TypeUserDefined;
                }
            }
            else
            {
                types[i] = spaceBpe && IsByteToken(token) ? TypeByte : TypeNormal;
            }

            tokens[i] = token;
        }

        return (tokens, types);
    }

    /// <summary>
    /// For a space → ▁ normalizer (<c>Replace</c>, alone or after <c>Prepend("▁")</c> in a <c>Sequence</c>): whether it prepends
    /// the ▁; null for any other normalizer.
    /// </summary>
    private static bool? SpaceNormalizer(JsonElement normalizer)
    {
        static bool IsSpaceReplace(JsonElement n)
            => n.ValueKind == JsonValueKind.Object && n.TypeName() == "Replace"
               && n.TryGetProperty("content", out var content) && content.GetString() == "▁";

        if (IsSpaceReplace(normalizer))
        {
            return false;
        }

        if (normalizer.ValueKind != JsonValueKind.Object || normalizer.TypeName() != "Sequence"
            || !normalizer.TryGetProperty("normalizers", out var children) || children.GetArrayLength() != 2)
        {
            return null;
        }

        var prepend = children[0];
        bool prepends = prepend.TypeName() == "Prepend" && prepend.TryGetProperty("prepend", out var text) && text.GetString() == "▁";
        return prepends && IsSpaceReplace(children[1]) ? true : null;
    }

    private static bool IsByteToken(string token) => token.Length == 6 && token.StartsWith("<0x", StringComparison.Ordinal) && token[5] == '>';

    private static bool LooksSpecial(string token)
        => token is "<pad>" or "<mask>" or "<2mass>" or "[@BOS@]"
           || (token.StartsWith("<|", StringComparison.Ordinal) && token.EndsWith("|>", StringComparison.Ordinal))
           || (token.StartsWith("<｜", StringComparison.Ordinal) && token.EndsWith("｜>", StringComparison.Ordinal))
           || (token.StartsWith("<unused", StringComparison.Ordinal) && token.EndsWith('>'));

    // ---- pre-tokenizer ------------------------------------------------------------------------

    /// <summary>
    /// Whether transformers prepends a space to each text fragment that does not start with one (a ByteLevel <c>add_prefix_space</c>,
    /// the Ettin encoders). The generic fast tokenizer (<c>PreTrainedTokenizerFast</c> / <c>TokenizersBackend</c>, or no class) runs
    /// tokenizer.json as it is: its ByteLevel step decides when it comes first (alone or first in a <c>Sequence</c>). A ByteLevel step
    /// after a <c>Split</c> would prefix every split piece, which the byte-level BPE does not do: left off there. A named class
    /// (RobertaTokenizer, GPT2Tokenizer, Qwen2Tokenizer, ...) rebuilds its pre-tokenizer from tokenizer_config.json's
    /// <c>add_prefix_space</c> (default false) and ignores tokenizer.json's flag (checked with transformers 5.25).
    /// </summary>
    private static bool ByteLevelPrefixSpace(JsonElement tok, JsonElement? tokenizerConfig)
    {
        string? tokenizerClass = tokenizerConfig is { ValueKind: JsonValueKind.Object } c && c.TryGetProperty("tokenizer_class", out var tc)
            && tc.ValueKind == JsonValueKind.String ? tc.GetString() : null;
        if (tokenizerClass is not (null or "" or "PreTrainedTokenizerFast" or "PreTrainedTokenizer" or "TokenizersBackend"))
        {
            return tokenizerConfig is { } config && config.TryGetProperty("add_prefix_space", out var add) && add.ValueKind == JsonValueKind.True;
        }

        if (!tok.TryGetProperty("pre_tokenizer", out var preTokenizer) || preTokenizer.ValueKind != JsonValueKind.Object)
        {
            return false;
        }

        var first = preTokenizer;
        while (first.TypeName() == "Sequence" && first.TryGetProperty("pretokenizers", out var children)
               && children.ValueKind == JsonValueKind.Array && children.GetArrayLength() > 0)
        {
            first = children[0];
        }

        return first.ValueKind == JsonValueKind.Object && first.TypeName() == "ByteLevel" && first.IsTrue("add_prefix_space");
    }

    /// <summary>
    /// The preset of the split regex that tokenizer_config.json's <c>pretokenize_regex</c> sets (transformers 5 applies it over
    /// tokenizer.json's own Split step: Qwen3.5 derivatives ship the Qwen2 regex in tokenizer.json and the mark-aware one here), or null when it is absent or not a known preset.
    /// </summary>
    private static string? ConfiguredPreTokenizer(JsonElement? tokenizerConfig)
    {
        if (tokenizerConfig is not { } config || !config.TryGetProperty("pretokenize_regex", out var regex) || regex.ValueKind != JsonValueKind.String)
        {
            return null;
        }

        string pattern = regex.GetString() ?? "";
        foreach (var (preset, known) in s_knownRegexes)
        {
            if (pattern == known)
            {
                return preset;
            }
        }

        return null;   // unknown: tokenizer.json's own split decides
    }

    /// <summary>The llama.cpp pre-tokenizer preset matching tokenizer.json's pre-tokenizer.</summary>
    /// <exception cref="NotSupportedException">The split regexes match no known preset.</exception>
    private static string DetectPreTokenizer(JsonElement tok)
    {
        var regexes = new List<string>();
        bool byteLevelRegex = false;
        if (tok.TryGetProperty("pre_tokenizer", out var preTokenizer) && preTokenizer.ValueKind == JsonValueKind.Object)
        {
            CollectSplitRegexes(preTokenizer, regexes, ref byteLevelRegex);
        }

        if (byteLevelRegex && regexes.Count == 0)
        {
            return "gpt-2";
        }

        // Flint: three successive splits (digit groups, CJK runs, case-aware words).
        if (regexes.Count == 3 && regexes[0] == @"\p{N}{1,3}" && regexes[1].StartsWith("[一", StringComparison.Ordinal))
        {
            return "flint";
        }

        // MiniCPM 5: digit groups, then the Llama 3 word expression with digit runs.
        if (regexes.Count == 2 && regexes[0] == @"\p{N}{1,3}"
            && regexes[1] == @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
        {
            return "minicpm5";
        }

        foreach (var regex in regexes)
        {
            foreach (var (preset, known) in s_knownRegexes)
            {
                if (regex == known)
                {
                    return preset;
                }
            }
        }

        throw new NotSupportedException(
            "Unknown BPE pre-tokenizer; add its split regex to HfTokenizerTranslator.s_knownRegexes. Regexes found: " +
            (regexes.Count == 0 ? "(none)" : string.Join(" || ", regexes)));
    }

    /// <summary>Collects the <c>Split</c> regexes of a (possibly nested) pre-tokenizer and whether a ByteLevel step splits with its own regex.</summary>
    private static void CollectSplitRegexes(JsonElement preTokenizer, List<string> regexes, ref bool byteLevelRegex)
    {
        string type = preTokenizer.TypeName();
        if (type == "Sequence" && preTokenizer.TryGetProperty("pretokenizers", out var children))
        {
            foreach (var child in children.EnumerateArray())
            {
                CollectSplitRegexes(child, regexes, ref byteLevelRegex);
            }
        }
        else if (type == "Split" && preTokenizer.TryGetProperty("pattern", out var pattern) && pattern.TryGetProperty("Regex", out var regex))
        {
            regexes.Add(regex.GetString() ?? "");
        }
        else if (type == "ByteLevel" && (!preTokenizer.TryGetProperty("use_regex", out var useRegex) || useRegex.ValueKind != JsonValueKind.False))
        {
            byteLevelRegex = true;
        }
    }

    // ---- merges ---------------------------------------------------------------------------------
    private static string[]? ReadMerges(JsonElement model)
    {
        if (!model.TryGetProperty("merges", out var merges) || merges.ValueKind != JsonValueKind.Array)
        {
            return null;
        }

        var list = new string[merges.GetArrayLength()];
        int i = 0;
        foreach (var merge in merges.EnumerateArray())
        {
            if (merge.ValueKind == JsonValueKind.String)
            {
                list[i++] = merge.GetString()!;
            }
            else if (merge.ValueKind == JsonValueKind.Array && merge.GetArrayLength() == 2)
            {
                // transformers >= 4.45 pair format; spaces inside a part are encoded as U+0120 (chr(ord(' ') + 256))
                list[i++] = EncodeSpaces(merge[0].GetString()!) + " " + EncodeSpaces(merge[1].GetString()!);
            }
            else
            {
                throw new InvalidDataException("Unknown tokenizer merges format.");
            }
        }

        return LastOccurrences(list);
    }

    // tokenizers maps each pair to its rank in a dictionary filled in list order, so a pair listed twice (XTTS's vocabulary) ranks at its last
    // occurrence: drop the earlier ones, keeping the order of the rest.
    private static string[] LastOccurrences(string[] merges)
    {
        var last = new Dictionary<string, int>(merges.Length, StringComparer.Ordinal);
        for (int i = 0; i < merges.Length; i++)
        {
            last[merges[i]] = i;
        }

        if (last.Count == merges.Length)
        {
            return merges;
        }

        return [.. merges.Where((merge, i) => last[merge] == i)];
    }

    private static string EncodeSpaces(string part) => part.Contains(' ') ? part.Replace(' ', 'Ġ') : part;
}
