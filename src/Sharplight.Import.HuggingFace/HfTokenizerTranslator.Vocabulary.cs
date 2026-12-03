using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

// WordPiece (BERT family) and Unigram (SentencePiece unigram, XLM-RoBERTa family) vocabularies.
internal static partial class HfTokenizerTranslator
{
    /// <summary>Exclusive upper bound of a plausible <c>model_max_length</c>; transformers uses huge sentinels for "unlimited".</summary>
    private const long MaxPlausibleModelLength = 1_000_000;

    /// <summary>
    /// WordPiece (BERT family) and Unigram (SentencePiece unigram, XLM-RoBERTa family) vocabularies: tokens in id order (Hugging
    /// Face form: WordPiece continuations keep their <c>##</c>, unigram pieces their ▁), unigram scores, normalizer flags and the
    /// pair layout of cross-encoders.
    /// </summary>
    private static void AddVocabularyModel(IDictionary<string, object> md, string dir, HfConfig config, JsonElement tok, JsonElement model, string modelType)
    {
        bool isWordPiece = modelType == "WordPiece";
        var addedTokens = tok.ArrayOrEmpty("added_tokens");
        var pieces = new List<string>();
        var pieceScores = new List<float>();
        if (isWordPiece)
        {
            ReadWordPieceVocabulary(model, pieces);
        }
        else
        {
            foreach (var entry in model.GetProperty("vocab").EnumerateArray())
            {
                pieces.Add(entry[0].GetString()!);
                pieceScores.Add(entry[1].GetSingle());
            }

            if (model.TryGetProperty("unk_id", out var unkId) && unkId.ValueKind == JsonValueKind.Number)
            {
                md[CanonicalKeys.TokenizerUnkId] = (uint)unkId.GetInt32();
            }
        }

        // Added tokens past the vocabulary extend it, as the tokenizers library encodes them (ChatTTS' [Stts] / [spk_emb] ... after its 21128 WordPiece entries, #995).
        int addedEnd = addedTokens.Select(a => a.GetProperty("id").GetInt32() + 1).DefaultIfEmpty(0).Max();
        int vocabSize = Math.Max(Math.Max(config.GetInt("vocab_size") ?? pieces.Count, pieces.Count), addedEnd);
        var tokens = new string[vocabSize];
        var types = new int[vocabSize];
        var scores = new float[vocabSize];
        for (int i = 0; i < vocabSize; i++)
        {
            if (i < pieces.Count && pieces[i].Length > 0)
            {
                tokens[i] = pieces[i];
                types[i] = TypeNormal;
                scores[i] = i < pieceScores.Count ? pieceScores[i] : 0;
            }
            else
            {
                tokens[i] = $"[PAD{i}]";
                types[i] = TypeUnused;
                scores[i] = PlaceholderScore;
            }
        }

        foreach (var added in addedTokens)
        {
            int id = added.GetProperty("id").GetInt32();
            tokens[id] = added.GetProperty("content").GetString()!;
            types[id] = added.IsTrue("special") ? TypeControl : TypeUserDefined;
        }

        md[CanonicalKeys.TokenizerModel] = isWordPiece ? "wordpiece" : "unigram";
        md[CanonicalKeys.TokenizerPre] = "default";
        md[CanonicalKeys.TokenizerTokens] = tokens;
        md[CanonicalKeys.TokenizerTokenTypes] = types;
        if (!isWordPiece)
        {
            md[CanonicalKeys.TokenizerScores] = scores;
        }

        if (isWordPiece)
        {
            AddNormalizerFlags(md, tok);
        }
        else
        {
            md[CanonicalKeys.TokenizerAddSpacePrefix] = AddsSpacePrefix(tok);
            AddTextCanonicalization(md, tok, dir);
            AddUnigramNormalization(md, tok);
            AddUnigramPunctuationSplit(md, tok);
        }

        AddPairStyle(md, tok);

        var tokenizerConfig = ReadTokenizerConfig(dir);
        if (tokenizerConfig is { ValueKind: JsonValueKind.Object } configRoot
            && configRoot.TryGetProperty("model_max_length", out var maxLength) && maxLength.ValueKind == JsonValueKind.Number
            && maxLength.TryGetInt64(out long maxLengthValue) && maxLengthValue is > 0 and < MaxPlausibleModelLength)
        {
            md[CanonicalKeys.TokenizerMaxLength] = (int)maxLengthValue;
        }

        HfSpecialVocab.AddTo(md, dir, config, tok, tokenizerConfig, addedTokens);
    }

    /// <summary>WordPiece stores a token → id map; this lays the tokens out in id order (gaps stay empty).</summary>
    private static void ReadWordPieceVocabulary(JsonElement model, List<string> pieces)
    {
        var vocab = model.GetProperty("vocab").EnumerateObject().Select(p => (p.Name, Id: p.Value.GetInt32())).ToList();
        int count = vocab.Count == 0 ? 0 : vocab.Max(v => v.Id) + 1;
        pieces.AddRange(Enumerable.Repeat("", count));
        foreach (var (name, id) in vocab)
        {
            pieces[id] = name;
        }
    }

    /// <summary>Normalizer flags (BertNormalizer: lowercase / strip_accents; a Lowercase step in a sequence).</summary>
    private static void AddNormalizerFlags(IDictionary<string, object> md, JsonElement tok)
    {
        bool lowercase = false;
        bool? stripAccents = null;
        if (tok.TryGetProperty("normalizer", out var normalizer) && normalizer.ValueKind == JsonValueKind.Object)
        {
            VisitNormalizer(normalizer, ref lowercase, ref stripAccents);
        }

        md[CanonicalKeys.TokenizerLowercase] = lowercase;
        if (stripAccents is { } strip)
        {
            md[CanonicalKeys.TokenizerStripAccents] = strip;
        }
    }

    // SigLIP canonicalizes the text before SentencePiece: lower case and a Replace step that deletes punctuation.
    private static void AddTextCanonicalization(IDictionary<string, object> md, JsonElement tok, string dir)
    {
        if (!tok.TryGetProperty("normalizer", out var normalizer) || normalizer.ValueKind != JsonValueKind.Object || normalizer.TypeName() != "Sequence"
            || !normalizer.TryGetProperty("normalizers", out var steps))
        {
            return;
        }

        bool lowercase = false;
        string removed = "";
        foreach (var step in steps.EnumerateArray())
        {
            string type = step.TypeName();
            if (type == "Lowercase")
            {
                lowercase = true;
            }
            else if (type == "Replace" && step.TryGetProperty("content", out var content) && content.GetString() == ""
                && step.TryGetProperty("pattern", out var pattern) && pattern.TryGetProperty("Regex", out var regex))
            {
                var expression = new System.Text.RegularExpressions.Regex(regex.GetString()!);
                removed += string.Concat(Enumerable.Range(0x21, 0x5E).Select(c => (char)c).Where(c => expression.IsMatch(c.ToString())));
            }
        }

        if (lowercase)
        {
            md[CanonicalKeys.TokenizerLowercase] = true;
        }

        // transformers' SiglipTokenizer removes all of string.punctuation (tokenizer.json's regex leaves out / < >).
        if (removed.Length > 0 && ReadTokenizerConfig(dir) is { ValueKind: JsonValueKind.Object } config
            && config.TryGetProperty("tokenizer_class", out var tokenizerClass) && tokenizerClass.GetString() == "SiglipTokenizer")
        {
            removed = string.Concat(Enumerable.Range(0x21, 0x5E).Select(c => (char)c).Where(c => !char.IsLetterOrDigit(c)));
        }

        if (removed.Length > 0)
        {
            md[CanonicalKeys.TokenizerStripChars] = removed;
        }
    }

    /// <summary>
    /// A unigram normalizer's whitespace <c>Strip</c> step (DeBERTa-v3) and Unicode form: NFKC (the approximation of a <c>Precompiled</c>
    /// nmt_nfkc map, the default) unless the steps name NFC without a precompiled map (transformers 5's spm-only DeBERTa-v2 tokenizer).
    /// </summary>
    private static void AddUnigramNormalization(IDictionary<string, object> md, JsonElement tok)
    {
        if (!tok.TryGetProperty("normalizer", out var normalizer) || normalizer.ValueKind != JsonValueKind.Object)
        {
            return;
        }

        var steps = normalizer.TypeName() == "Sequence" && normalizer.TryGetProperty("normalizers", out var children)
            ? [.. children.EnumerateArray()] : new List<JsonElement> { normalizer };
        bool left = false;
        bool right = false;
        bool precompiled = false;
        bool nfc = false;
        foreach (var step in steps)
        {
            switch (step.TypeName())
            {
                case "Strip":
                    left |= !step.TryGetProperty("strip_left", out var l) || l.ValueKind == JsonValueKind.True;
                    right |= !step.TryGetProperty("strip_right", out var r) || r.ValueKind == JsonValueKind.True;
                    break;
                case "Precompiled" or "NFKC":
                    precompiled = true;
                    break;
                case "NFC":
                    nfc = true;
                    break;
            }
        }

        if (left || right)
        {
            md[CanonicalKeys.TokenizerStripWhitespace] = left && right ? "both" : left ? "left" : "right";
        }

        if (nfc && !precompiled)
        {
            md[CanonicalKeys.TokenizerUnicodeNormalization] = "nfc";
        }
    }

    private static void VisitNormalizer(JsonElement normalizer, ref bool lowercase, ref bool? stripAccents)
    {
        string type = normalizer.TypeName();
        if (type == "Sequence" && normalizer.TryGetProperty("normalizers", out var children))
        {
            foreach (var child in children.EnumerateArray())
            {
                VisitNormalizer(child, ref lowercase, ref stripAccents);
            }
        }
        else if (type == "BertNormalizer")
        {
            lowercase |= normalizer.IsTrue("lowercase");
            if (normalizer.TryGetProperty("strip_accents", out var strip) && strip.ValueKind is JsonValueKind.True or JsonValueKind.False)
            {
                stripAccents = strip.ValueKind == JsonValueKind.True;
            }
        }
        else if (type == "Lowercase")
        {
            lowercase = true;
        }
        else if (type == "StripAccents")
        {
            stripAccents = true;
        }
    }

    /// <summary>
    /// A unigram pre-tokenizer's <c>Punctuation</c> step (DeBERTa-v2 with <c>split_by_punct</c>): isolated punctuation, and the Metaspace
    /// prepend scheme "first" (only the first piece of a segment prefixed), which then matters.
    /// </summary>
    private static void AddUnigramPunctuationSplit(IDictionary<string, object> md, JsonElement tok)
    {
        if (!tok.TryGetProperty("pre_tokenizer", out var preTokenizer) || preTokenizer.ValueKind != JsonValueKind.Object)
        {
            return;
        }

        var steps = preTokenizer.TypeName() == "Sequence" && preTokenizer.TryGetProperty("pretokenizers", out var children)
            ? [.. children.EnumerateArray()] : new List<JsonElement> { preTokenizer };
        int punctuation = steps.FindIndex(step => step.TypeName() == "Punctuation");
        if (punctuation < 0)
        {
            return;
        }

        string behavior = steps[punctuation].TryGetProperty("behavior", out var b) && b.ValueKind == JsonValueKind.String ? b.GetString()! : "Isolated";
        int metaspace = steps.FindIndex(step => step.TypeName() == "Metaspace");
        if (!behavior.Equals("Isolated", StringComparison.OrdinalIgnoreCase) || metaspace >= 0 && metaspace < punctuation)
        {
            throw new NotSupportedException($"tokenizer.json: a unigram Punctuation pre-tokenizer with behavior '{behavior}'{(metaspace >= 0 && metaspace < punctuation ? " after Metaspace" : "")} is not supported (isolated, before Metaspace).");
        }

        md[CanonicalKeys.TokenizerSplitPunctuation] = true;
        if (MetaspacePrependScheme(tok) == "first")
        {
            md[CanonicalKeys.TokenizerSpacePrefixScheme] = "first";
        }
    }

    /// <summary>Whether the Metaspace pre-tokenizer prepends a space to the text (default true).</summary>
    private static bool AddsSpacePrefix(JsonElement tok)
    {
        if (!tok.TryGetProperty("pre_tokenizer", out var preTokenizer) || preTokenizer.ValueKind != JsonValueKind.Object
            || FindMetaspace(preTokenizer) is not { } metaspace)
        {
            return true;
        }

        return metaspace.TryGetProperty("prepend_scheme", out var scheme)
            ? scheme.GetString() != "never"
            : !metaspace.TryGetProperty("add_prefix_space", out var addPrefixSpace) || addPrefixSpace.ValueKind != JsonValueKind.False;
    }

    /// <summary>Whether a (possibly nested) pre-tokenizer has a ByteLevel step.</summary>
    private static bool HasByteLevel(JsonElement preTokenizer)
    {
        string type = preTokenizer.TypeName();
        if (type == "ByteLevel")
        {
            return true;
        }

        if (type == "Sequence" && preTokenizer.TryGetProperty("pretokenizers", out var children))
        {
            foreach (var child in children.EnumerateArray())
            {
                if (HasByteLevel(child))
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static JsonElement? FindMetaspace(JsonElement preTokenizer)
    {
        string type = preTokenizer.TypeName();
        if (type == "Metaspace")
        {
            return preTokenizer;
        }

        if (type == "Sequence" && preTokenizer.TryGetProperty("pretokenizers", out var children))
        {
            foreach (var child in children.EnumerateArray())
            {
                if (FindMetaspace(child) is { } metaspace)
                {
                    return metaspace;
                }
            }
        }

        return null;
    }

    /// <summary>Pair layout: two separators between the texts (RoBERTa) or one with token type 1 for the second text (BERT).</summary>
    private static void AddPairStyle(IDictionary<string, object> md, JsonElement tok)
    {
        if (!tok.TryGetProperty("post_processor", out var processor) || processor.ValueKind != JsonValueKind.Object)
        {
            return;
        }

        string type = processor.TypeName();
        if (type == "RobertaProcessing")
        {
            md[CanonicalKeys.TokenizerPairStyle] = "roberta";
        }
        else if (type == "TemplateProcessing" && processor.TryGetProperty("pair", out var pair) && pair.ValueKind == JsonValueKind.Array)
        {
            var items = pair.EnumerateArray().ToList();
            int first = items.FindIndex(e => e.TryGetProperty("Sequence", out var sequence) && sequence.GetProperty("id").GetString() == "A");
            int second = items.FindIndex(e => e.TryGetProperty("Sequence", out var sequence) && sequence.GetProperty("id").GetString() == "B");
            if (first >= 0 && second > first)
            {
                md[CanonicalKeys.TokenizerPairStyle] = second - first - 1 >= 2 ? "roberta" : "bert";
            }
        }
    }
}
