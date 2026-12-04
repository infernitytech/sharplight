using System.Text;
using Sharplight.Tokenizers;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// A word tokenizer for the retrieval fakes: one token per word (split like the fakes split their texts), BOS (id 0) first with special
/// tokens; a word's id is its position in the vocabulary plus 2, or 1 (unknown).
/// </summary>
/// <param name="vocabulary">The known words (token ids 2, 3, ...).</param>
internal sealed class FakeWordTokenizer(IReadOnlyList<string>? vocabulary = null) : ITokenizer
{
    private const int Bos = 0;
    private const int Unknown = 1;
    private readonly IReadOnlyList<string> _vocabulary = vocabulary ?? [];

    public int VocabSize => _vocabulary.Count + 2;

    public int? BosId => Bos;

    public int? EosId => null;

    public int? PadId => null;

    public bool AddBos => true;

    public bool AddEos => false;

    public IReadOnlyList<int> EndOfGenerationIds { get; } = [];

    public static IEnumerable<string> Words(string text) => text.Split([' ', '\n', '\t', '.', ',', '?'], StringSplitOptions.RemoveEmptyEntries);

    public int[] Encode(string text, bool addSpecial = true, bool parseSpecial = true)
        => [.. (addSpecial ? [Bos] : Array.Empty<int>()), .. Words(text).Select(word => TokenId(word) ?? Unknown)];

    public string Decode(ReadOnlySpan<int> ids, bool skipSpecial = false) => Encoding.UTF8.GetString(DecodeBytes(ids, skipSpecial));

    public byte[] DecodeBytes(ReadOnlySpan<int> ids, bool skipSpecial = false)
    {
        var words = new List<string>();
        foreach (int id in ids)
        {
            if (!(skipSpecial && IsSpecial(id)) && TokenString(id) is { } word)
            {
                words.Add(word);
            }
        }

        return Encoding.UTF8.GetBytes(string.Join(' ', words));
    }

    public ReadOnlySpan<byte> TokenBytes(int id) => TokenString(id) is { } word ? Encoding.UTF8.GetBytes(word) : [];

    public string? TokenString(int id) => id switch
    {
        Bos => "<s>",
        Unknown => "<unk>",
        _ when id >= 2 && id - 2 < _vocabulary.Count => _vocabulary[id - 2],
        _ => null,
    };

    public TokenType GetTokenType(int id) => IsSpecial(id) ? TokenType.Control : TokenType.Normal;

    public bool IsSpecial(int id) => id is Bos or Unknown;

    public bool IsEndOfGeneration(int id) => false;

    public int? TokenId(string piece)
    {
        for (int i = 0; i < _vocabulary.Count; i++)
        {
            if (string.Equals(_vocabulary[i], piece, StringComparison.OrdinalIgnoreCase))
            {
                return i + 2;
            }
        }

        return null;
    }
}
