using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Tokenizers;

/// <summary>
/// Format-agnostic description of a tokenizer: vocabulary, merges or scores, special-token ids and behaviour flags.
/// Build it by hand or via <see cref="FromMetadata"/> from canonical model metadata (<see cref="CanonicalKeys"/>).
/// Instances are immutable records; the arrays they hold are shared with the tokenizers built from them and must not be modified.
/// </summary>
public sealed record TokenizerData
{
    /// <summary>
    /// Tokenizer algorithm: "gpt2" (byte-level BPE), "spm" or "llama" (SentencePiece-style: scored merges, ▁ for spaces, byte fallback),
    /// "bpe" (character-level ranked BPE with byte fallback), "wordpiece" (BERT: greedy longest match, ## continuations) or
    /// "unigram" (SentencePiece unigram: Viterbi over piece scores).
    /// </summary>
    public required string Model { get; init; }

    /// <summary>Pre-tokenizer preset name of byte-level BPE, e.g. "qwen35", "qwen2", "llama-bpe", "gpt-2", "default". Null or empty means "default".</summary>
    public string? PreTokenizer { get; init; }

    /// <summary>The vocabulary: token string per id (ids are indices).</summary>
    public required string[] Tokens { get; init; }

    /// <summary>Per-token <see cref="TokenType"/> as ints. Null means all tokens are normal.</summary>
    public int[]? TokenTypes { get; init; }

    /// <summary>BPE merges, "left right" per entry, in rank order.</summary>
    public string[]? Merges { get; init; }

    /// <summary>Per-token scores of a SentencePiece ("spm") or unigram tokenizer; higher is better.</summary>
    public float[]? Scores { get; init; }

    /// <summary>SentencePiece and unigram: prepend a space to the text (default depends on the tokenizer model).</summary>
    public bool? AddSpacePrefix { get; init; }

    /// <summary>Byte-level BPE: prepend a space to every text fragment that does not start with one (<see cref="CanonicalKeys.TokenizerByteLevelPrefixSpace"/>).</summary>
    public bool? ByteLevelPrefixSpace { get; init; }

    /// <summary>BPE: what a character without a vocabulary entry becomes (<see cref="CanonicalKeys.TokenizerBpeUnknown"/>: null = dropped, "unk", "fused_unk").</summary>
    public string? BpeUnknown { get; init; }

    /// <summary>SentencePiece-style: where the space prefix goes (<see cref="CanonicalKeys.TokenizerSpacePrefixScheme"/>); null = llama.cpp's placement.</summary>
    public string? SpacePrefixScheme { get; init; }

    /// <summary>Ranked BPE: cut the text before every ▁ and merge each piece on its own (<see cref="CanonicalKeys.TokenizerSplitAtSpaceMarker"/>).</summary>
    public bool? SplitAtSpaceMarker { get; init; }

    /// <summary>WordPiece: lowercase the text (default true).</summary>
    public bool? Lowercase { get; init; }

    /// <summary>Greedy match: upper-case the text before matching (<see cref="CanonicalKeys.TokenizerUppercase"/>; default false).</summary>
    public bool? Uppercase { get; init; }

    /// <summary>
    /// Greedy match: one unknown token per unmatched character instead of one per unmatched run (<see cref="CanonicalKeys.TokenizerUnknownPerCharacter"/>;
    /// default false).
    /// </summary>
    public bool? UnknownPerCharacter { get; init; }

    /// <summary>Unigram: characters removed from the text before tokenizing (SigLIP's canonicalization drops ASCII punctuation), or <see langword="null"/> for none.</summary>
    public string? StripChars { get; init; }

    /// <summary>Unigram: whitespace stripped from each text segment ("left", "right", "both"), or <see langword="null"/> for none (<see cref="CanonicalKeys.TokenizerStripWhitespace"/>).</summary>
    public string? StripWhitespace { get; init; }

    /// <summary>Unigram: Unicode normalization ("nfkc" default, "nfc", "none"; <see cref="CanonicalKeys.TokenizerUnicodeNormalization"/>).</summary>
    public string? UnicodeNormalization { get; init; }

    /// <summary>Unigram: isolate punctuation characters as words of their own (<see cref="CanonicalKeys.TokenizerSplitPunctuation"/>).</summary>
    public bool? SplitPunctuation { get; init; }

    /// <summary>WordPiece: strip accents (default: same as <see cref="Lowercase"/>).</summary>
    public bool? StripAccents { get; init; }

    /// <summary>
    /// Ids of special / added tokens that absorb the whitespace to their left when matched in text (<see cref="CanonicalKeys.TokenizerLstripIds"/>),
    /// or <see langword="null"/> for none.
    /// </summary>
    public int[]? LstripIds { get; init; }

    /// <summary>Ids of special / added tokens that absorb the whitespace to their right (<see cref="CanonicalKeys.TokenizerRstripIds"/>), or <see langword="null"/> for none.</summary>
    public int[]? RstripIds { get; init; }

    /// <summary>Ids of added tokens that only match as a whole word (<see cref="CanonicalKeys.TokenizerSingleWordIds"/>), or <see langword="null"/> for none.</summary>
    public int[]? SingleWordIds { get; init; }

    /// <summary>Id of the beginning-of-sequence token, if any.</summary>
    public int? BosId { get; init; }

    /// <summary>The primary EOS id (used when <see cref="AddEos"/> is on).</summary>
    public int? EosId { get; init; }

    /// <summary>All ids that the metadata declares as end-of-generation (eos, eot, eom). Additional EOG tokens are detected by name.</summary>
    public int[] EosIds { get; init; } = [];

    /// <summary>Id of the padding token, if any.</summary>
    public int? PadId { get; init; }

    /// <summary>Id of the unknown token, if any (WordPiece and unigram fall back to a named or first token).</summary>
    public int? UnkId { get; init; }

    /// <summary>Whether to prepend BOS. Null = use the tokenizer model's default.</summary>
    public bool? AddBos { get; init; }

    /// <summary>Whether to append EOS. Null = the tokenizer model's default (false except for WordPiece).</summary>
    public bool? AddEos { get; init; }

    /// <summary>Canonical metadata key of <see cref="Model"/>.</summary>
    public const string KeyModel = CanonicalKeys.TokenizerModel;

    /// <summary>Canonical metadata key of <see cref="PreTokenizer"/>.</summary>
    public const string KeyPre = CanonicalKeys.TokenizerPre;

    /// <summary>Canonical metadata key of <see cref="Tokens"/>.</summary>
    public const string KeyTokens = CanonicalKeys.TokenizerTokens;

    /// <summary>Canonical metadata key of <see cref="TokenTypes"/>.</summary>
    public const string KeyTokenType = CanonicalKeys.TokenizerTokenTypes;

    /// <summary>Canonical metadata key of <see cref="Merges"/>.</summary>
    public const string KeyMerges = CanonicalKeys.TokenizerMerges;

    /// <summary>
    /// The description as UTF-8 JSON (camelCase property names): the canonical stored form of a tokenizer that a model keeps as an
    /// attachment (<see cref="ModelComponentAttachments.Tokenizer"/>) instead of metadata keys.
    /// </summary>
    public byte[] ToJson() => JsonSerializer.SerializeToUtf8Bytes(this, TokenizerDataJsonContext.Default.TokenizerData);

    /// <summary>Reads a description written by <see cref="ToJson"/>.</summary>
    /// <param name="json">UTF-8 JSON.</param>
    /// <exception cref="InvalidDataException">The JSON is not a tokenizer description.</exception>
    public static TokenizerData FromJson(ReadOnlySpan<byte> json)
    {
        try
        {
            return JsonSerializer.Deserialize(json, TokenizerDataJsonContext.Default.TokenizerData)
                ?? throw new InvalidDataException("Invalid tokenizer description: null.");
        }
        catch (JsonException error)
        {
            throw new InvalidDataException($"Invalid tokenizer description: {error.Message}", error);
        }
    }

    /// <summary>Reads the canonical tokenizer keys (<see cref="CanonicalKeys"/>). Lenient about numeric widths and array element types.</summary>
    /// <param name="md">Canonical model metadata.</param>
    /// <returns>The tokenizer description; the model defaults to "gpt2" when the metadata names none.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="md"/> is null.</exception>
    /// <exception cref="InvalidDataException">The token list is missing or a numeric value cannot be interpreted.</exception>
    public static TokenizerData FromMetadata(IReadOnlyDictionary<string, object> md)
    {
        ArgumentNullException.ThrowIfNull(md);
        string model = TokenizerMetadataReader.GetString(md, KeyModel) ?? "gpt2";
        string[] tokens = TokenizerMetadataReader.GetStringArray(md, KeyTokens)
            ?? throw new InvalidDataException($"Metadata key '{KeyTokens}' is missing or not a string array.");

        int? eos = TokenizerMetadataReader.GetInt(md, CanonicalKeys.TokenizerEosId);
        int? eot = TokenizerMetadataReader.GetInt(md, CanonicalKeys.TokenizerEotId);
        int? eom = TokenizerMetadataReader.GetInt(md, CanonicalKeys.TokenizerEomId);
        var eosIds = new List<int>(3);
        foreach (int? id in new[] { eos, eot, eom })
        {
            if (id is int v && !eosIds.Contains(v))
            {
                eosIds.Add(v);
            }
        }

        return new TokenizerData
        {
            Model = model,
            PreTokenizer = TokenizerMetadataReader.GetString(md, KeyPre),
            Tokens = tokens,
            TokenTypes = TokenizerMetadataReader.GetIntArray(md, KeyTokenType),
            Merges = TokenizerMetadataReader.GetStringArray(md, KeyMerges),
            Scores = TokenizerMetadataReader.GetFloatArray(md, CanonicalKeys.TokenizerScores),
            AddSpacePrefix = TokenizerMetadataReader.GetBool(md, CanonicalKeys.TokenizerAddSpacePrefix),
            ByteLevelPrefixSpace = TokenizerMetadataReader.GetBool(md, CanonicalKeys.TokenizerByteLevelPrefixSpace),
            BpeUnknown = TokenizerMetadataReader.GetString(md, CanonicalKeys.TokenizerBpeUnknown),
            SpacePrefixScheme = TokenizerMetadataReader.GetString(md, CanonicalKeys.TokenizerSpacePrefixScheme),
            SplitAtSpaceMarker = TokenizerMetadataReader.GetBool(md, CanonicalKeys.TokenizerSplitAtSpaceMarker),
            Lowercase = TokenizerMetadataReader.GetBool(md, CanonicalKeys.TokenizerLowercase),
            Uppercase = TokenizerMetadataReader.GetBool(md, CanonicalKeys.TokenizerUppercase),
            UnknownPerCharacter = TokenizerMetadataReader.GetBool(md, CanonicalKeys.TokenizerUnknownPerCharacter),
            StripChars = TokenizerMetadataReader.GetString(md, CanonicalKeys.TokenizerStripChars),
            StripWhitespace = TokenizerMetadataReader.GetString(md, CanonicalKeys.TokenizerStripWhitespace),
            UnicodeNormalization = TokenizerMetadataReader.GetString(md, CanonicalKeys.TokenizerUnicodeNormalization),
            SplitPunctuation = TokenizerMetadataReader.GetBool(md, CanonicalKeys.TokenizerSplitPunctuation),
            StripAccents = TokenizerMetadataReader.GetBool(md, CanonicalKeys.TokenizerStripAccents),
            LstripIds = TokenizerMetadataReader.GetIntArray(md, CanonicalKeys.TokenizerLstripIds),
            RstripIds = TokenizerMetadataReader.GetIntArray(md, CanonicalKeys.TokenizerRstripIds),
            SingleWordIds = TokenizerMetadataReader.GetIntArray(md, CanonicalKeys.TokenizerSingleWordIds),
            BosId = TokenizerMetadataReader.GetInt(md, CanonicalKeys.TokenizerBosId),
            EosId = eos,
            EosIds = eosIds.ToArray(),
            PadId = TokenizerMetadataReader.GetInt(md, CanonicalKeys.TokenizerPadId),
            UnkId = TokenizerMetadataReader.GetInt(md, CanonicalKeys.TokenizerUnkId),
            AddBos = TokenizerMetadataReader.GetBool(md, CanonicalKeys.TokenizerAddBos),
            AddEos = TokenizerMetadataReader.GetBool(md, CanonicalKeys.TokenizerAddEos),
        };
    }
}
