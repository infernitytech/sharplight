using System.Buffers;
using System.Text;

namespace Sharplight.Tokenizers.Greedy;

/// <summary>
/// Tokenizer model <c>greedy</c>: the vocabulary entries are matched leftmost-longest (a character trie) and whitespace between them is dropped;
/// a run of characters no entry matches up to the next whitespace or match becomes one unknown token. This is how transformers' slow tokenizers
/// that declare every vocabulary entry a no-split token encode (<c>EsmTokenizer</c>: ESM-2 amino acids, Nucleotide Transformer k-mers). With
/// <c>parseSpecial</c> false, control tokens (<c>&lt;cls&gt;</c>, <c>&lt;mask&gt;</c>, ...) are not matched in the text. <c>addSpecial</c> puts
/// the BOS (classifier) token in front and the EOS token at the end when <see cref="TokenizerData.AddBos"/> / <see cref="TokenizerData.AddEos"/>
/// say so. Character tokenizers (Caduceus) set <see cref="TokenizerData.Uppercase"/> (the text is upper-cased before it is matched against the
/// normal entries; control tokens still match only as written) and <see cref="TokenizerData.UnknownPerCharacter"/> (every unmatched character, whitespace included, is one unknown token).
/// </summary>
internal sealed partial class GreedyMatchTokenizer : ITokenizer
{
    private readonly string[] _tokens;
    private readonly byte[][] _bytes;
    private readonly TokenType[] _types;
    private readonly Dictionary<(int Node, char Next), int> _children = [];
    private readonly List<int> _terminal = [-1];          // token id ending at each node, or -1
    private readonly List<bool> _terminalSpecial = [false]; // whether that token is a control token (matched only with parseSpecial)
    private readonly Dictionary<string, int> _byString = new(StringComparer.Ordinal);
    private readonly int[] _endOfGeneration;
    private readonly int _unknownId;
    private readonly bool _uppercase;
    private readonly bool _unknownPerCharacter;

    /// <summary>Builds the trie of the vocabulary.</summary>
    /// <param name="data">The tokenizer description (model <c>greedy</c>).</param>
    public GreedyMatchTokenizer(TokenizerData data)
    {
        ArgumentNullException.ThrowIfNull(data);
        _tokens = data.Tokens;
        _types = TokenizerSetup.ResolveTypes(data);
        _bytes = new byte[_tokens.Length][];
        for (int id = 0; id < _tokens.Length; id++)
        {
            _bytes[id] = Encoding.UTF8.GetBytes(_tokens[id]);
            _byString.TryAdd(_tokens[id], id);
            if (_tokens[id].Length > 0 && _types[id] is not (TokenType.Unused or TokenType.Undefined))
            {
                Insert(_tokens[id], id, _types[id] is TokenType.Control or TokenType.Unknown);
            }
        }

        BosId = TokenizerSetup.ValidId(data.BosId, _tokens.Length);
        EosId = TokenizerSetup.ValidId(data.EosId, _tokens.Length);
        PadId = TokenizerSetup.ValidId(data.PadId, _tokens.Length);
        AddBos = (data.AddBos ?? false) && BosId is not null;
        AddEos = (data.AddEos ?? false) && EosId is not null;
        _unknownId = TokenizerSetup.ValidId(data.UnkId, _tokens.Length) ?? 0;
        _uppercase = data.Uppercase ?? false;
        _unknownPerCharacter = data.UnknownPerCharacter ?? false;
        _endOfGeneration = TokenizerSetup.ResolveEndOfGeneration(data, EosId, _types, [], _ => null);
    }

    /// <inheritdoc/>
    public int VocabSize => _tokens.Length;

    /// <inheritdoc/>
    public int? BosId { get; }

    /// <inheritdoc/>
    public int? EosId { get; }

    /// <inheritdoc/>
    public int? PadId { get; }

    /// <inheritdoc/>
    public bool AddBos { get; }

    /// <inheritdoc/>
    public bool AddEos { get; }

    /// <inheritdoc/>
    public IReadOnlyList<int> EndOfGenerationIds => _endOfGeneration;

    private void Insert(string token, int id, bool special)
    {
        int node = 0;
        foreach (char c in token)
        {
            if (!_children.TryGetValue((node, c), out int child))
            {
                child = _terminal.Count;
                _terminal.Add(-1);
                _terminalSpecial.Add(false);
                _children[(node, c)] = child;
            }

            node = child;
        }

        if (_terminal[node] < 0)
        {
            _terminal[node] = id;
            _terminalSpecial[node] = special;
        }
    }

    /// <inheritdoc/>
    public int[] Encode(string text, bool addSpecial = true, bool parseSpecial = true)
    {
        ArgumentNullException.ThrowIfNull(text);
        var ids = new List<int>(text.Length + 2);
        if (addSpecial && AddBos)
        {
            ids.Add(BosId!.Value);
        }

        // Simple (per-character) case mapping keeps the length, so positions are the same in both strings.
        string folded = _uppercase ? text.ToUpperInvariant() : text;
        bool inUnknown = false;
        int position = 0;
        while (position < text.Length)
        {
            if (char.IsWhiteSpace(text[position]) && !_unknownPerCharacter)
            {
                inUnknown = false;
                position++;
                continue;
            }

            var (best, end) = LongestMatch(text, folded, position, parseSpecial);
            if (best >= 0)
            {
                ids.Add(best);
                inUnknown = false;
                position = end;
                continue;
            }

            // An unmatched run up to the next whitespace or match is one word for the vocabulary lookup, hence one unknown token.
            if (!inUnknown || _unknownPerCharacter)
            {
                ids.Add(_unknownId);
                inUnknown = true;
            }

            position++;
        }

        if (addSpecial && AddEos)
        {
            ids.Add(EosId!.Value);
        }

        return [.. ids];
    }

    // The longest entry at start: control tokens as written in text, normal entries in folded (text upper-cased with Uppercase).
    private (int Id, int End) LongestMatch(string text, string folded, int start, bool parseSpecial)
    {
        var (best, bestEnd) = Walk(text, start, parseSpecial ? Match.Any : Match.Normal);
        if (!ReferenceEquals(text, folded))
        {
            var (normal, normalEnd) = Walk(folded, start, Match.Normal);
            var (special, specialEnd) = parseSpecial ? Walk(text, start, Match.Special) : (-1, start);
            (best, bestEnd) = special >= 0 && specialEnd >= normalEnd ? (special, specialEnd) : (normal, normalEnd);
        }

        return (best, bestEnd);
    }

    private (int Id, int End) Walk(string text, int start, Match match)
    {
        int node = 0;
        int best = -1;
        int bestEnd = start;
        for (int i = start; i < text.Length && _children.TryGetValue((node, text[i]), out int child); i++)
        {
            node = child;
            if (_terminal[node] >= 0 && (match == Match.Any || _terminalSpecial[node] == (match == Match.Special)))
            {
                best = _terminal[node];
                bestEnd = i + 1;
            }
        }

        return (best, bestEnd);
    }

    /// <inheritdoc/>
    /// <remarks>The tokens joined without separators (transformers' <c>EsmTokenizer.decode</c> puts spaces between them).</remarks>
    public string Decode(ReadOnlySpan<int> ids, bool skipSpecial = false) => Encoding.UTF8.GetString(DecodeBytes(ids, skipSpecial));

    /// <inheritdoc/>
    public byte[] DecodeBytes(ReadOnlySpan<int> ids, bool skipSpecial = false)
    {
        using var writer = new PooledBufferWriter<byte>(initialCapacity: ids.Length * 2);
        DecodeBytes(ids, writer, skipSpecial);
        return writer.WrittenSpan.ToArray();
    }

    /// <inheritdoc/>
    public int DecodeBytes(ReadOnlySpan<int> ids, IBufferWriter<byte> destination, bool skipSpecial = false)
    {
        ArgumentNullException.ThrowIfNull(destination);
        int written = 0;
        foreach (int id in ids)
        {
            if ((uint)id < (uint)_bytes.Length && !(skipSpecial && IsSpecial(id)))
            {
                destination.Write(_bytes[id]);
                written += _bytes[id].Length;
            }
        }

        return written;
    }

    /// <inheritdoc/>
    public ReadOnlySpan<byte> TokenBytes(int id) => (uint)id < (uint)_bytes.Length ? _bytes[id] : default;

    /// <inheritdoc/>
    public string? TokenString(int id) => (uint)id < (uint)_tokens.Length ? _tokens[id] : null;

    /// <inheritdoc/>
    public TokenType GetTokenType(int id) => (uint)id < (uint)_types.Length ? _types[id] : TokenType.Undefined;

    /// <inheritdoc/>
    public bool IsSpecial(int id) => GetTokenType(id) is TokenType.Control or TokenType.Unknown;

    /// <inheritdoc/>
    public bool IsEndOfGeneration(int id) => Array.BinarySearch(_endOfGeneration, id) >= 0;

    /// <inheritdoc/>
    public int? TokenId(string piece) => _byString.TryGetValue(piece, out int id) ? id : null;
}
