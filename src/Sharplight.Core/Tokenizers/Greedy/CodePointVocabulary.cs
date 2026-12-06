using Sharplight.Models;

namespace Sharplight.Tokenizers.Greedy;

/// <summary>
/// Canonical tokenizer metadata of character-level tokenizers whose token id is the character's code point (Evo's <c>ByteTokenizer</c>, Evo 2's
/// <c>CharLevelTokenizer</c>): tokenizer model <c>greedy</c> over the characters U+0000 to U+(size−1), every character one token, nothing in front
/// or at the end. Format-neutral, shared by the importers that read such checkpoints (#1528).
/// </summary>
internal static class CodePointVocabulary
{
    /// <summary>Writes the vocabulary into <paramref name="metadata"/>.</summary>
    /// <param name="metadata">The canonical metadata.</param>
    /// <param name="size">Vocabulary size: ids 0 to size − 1.</param>
    /// <param name="firstUsed">The first id the tokenizer produces.</param>
    /// <param name="endUsed">One past the last id the tokenizer produces; the ids outside [firstUsed, endUsed) are unused entries.</param>
    /// <param name="unknownId">The id of characters outside the used range (one per character).</param>
    internal static void Add(IDictionary<string, object> metadata, int size, int firstUsed, int endUsed, int unknownId)
    {
        var tokens = new string[size];
        var types = new int[size];
        for (int i = 0; i < size; i++)
        {
            tokens[i] = ((char)i).ToString();
            types[i] = (int)(i >= firstUsed && i < endUsed ? TokenType.Normal : TokenType.Unused);
        }

        metadata[CanonicalKeys.TokenizerModel] = "greedy";
        metadata[CanonicalKeys.TokenizerTokens] = tokens;
        metadata[CanonicalKeys.TokenizerTokenTypes] = types;
        metadata[CanonicalKeys.TokenizerUnknownPerCharacter] = true;
        metadata[CanonicalKeys.TokenizerAddBos] = false;
        metadata[CanonicalKeys.TokenizerAddEos] = false;
        metadata[CanonicalKeys.TokenizerUnkId] = unknownId;
    }
}
