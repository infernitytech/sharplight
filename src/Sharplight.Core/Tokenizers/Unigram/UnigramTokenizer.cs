using System.Buffers;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using Sharplight.Text;

namespace Sharplight.Tokenizers.Unigram;

/// <summary>
/// Unigram language-model tokenizer ("unigram"; SentencePiece unigram models such as XLM-RoBERTa, bge-m3, multilingual-e5),
/// following Hugging Face's <c>Unigram</c> model with a <c>Metaspace</c> pre-tokenizer: text is normalized (NFKC, runs of
/// spaces collapsed), spaces become ▁ and a ▁ is prepended, the text is split before every ▁ and each word is segmented by
/// Viterbi search for the most probable sequence of vocabulary pieces (sum of piece log-probabilities, <c>tokenizer.scores</c>).
/// Characters no piece covers become the unknown token (consecutive unknowns fused into one).
/// </summary>
/// <remarks>The model's precompiled normalization map (SentencePiece "nmt_nfkc") is approximated by Unicode NFKC plus removal of
/// control characters, which agrees for ordinary text.</remarks>
internal sealed partial class UnigramTokenizer : ITokenizer
{
    private const char Space = '▁';
    private const float UnkPenalty = 10f;

    private readonly string[] _tokens;
    private readonly float[] _scores;
    private readonly TokenType[] _types;
    private readonly byte[]?[] _rendered;   // TokenBytes of each token, computed on first use (a benign race computes equal arrays)
    private readonly Dictionary<string, int> _toId = new(StringComparer.Ordinal);
    private readonly UnigramTrieNode _root = new();
    private readonly SpecialTokens _specials;
    private readonly int _unk;
    private readonly float _unkScore;
    private readonly bool _addSpacePrefix;
    private readonly int[] _eog;
    private readonly bool _lowercase;
    private readonly string? _stripChars;
    private readonly bool _stripLeft;
    private readonly bool _stripRight;
    private readonly NormalizationForm? _form;
    private readonly bool _splitPunctuation;
    private readonly bool _prefixFirstPieceOnly;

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
    public IReadOnlyList<int> EndOfGenerationIds => _eog;

    /// <summary>Creates the tokenizer from a "unigram" description (pieces with scores).</summary>
    public UnigramTokenizer(TokenizerData data)
    {
        ArgumentNullException.ThrowIfNull(data);
        _tokens = data.Tokens;
        int n = _tokens.Length;
        _scores = data.Scores is { } sc && sc.Length >= n ? sc : throw new InvalidDataException("Unigram tokenizer needs a score per token (tokenizer.scores).");
        _types = TokenizerSetup.ResolveTypes(data);
        _rendered = new byte[_tokens.Length][];
        float min = float.MaxValue;
        for (int i = 0; i < n; i++)
        {
            _toId.TryAdd(_tokens[i], i);
            if (_types[i] is TokenType.Normal or TokenType.UserDefined)
            {
                Insert(_tokens[i], i);
                min = Math.Min(min, _scores[i]);
            }
        }
        _unk = TokenizerSetup.ValidId(data.UnkId, n) ?? (_toId.TryGetValue("<unk>", out int u) ? u : 0);
        _unkScore = (min == float.MaxValue ? 0 : min) - UnkPenalty;
        BosId = TokenizerSetup.ValidId(data.BosId, n);
        EosId = TokenizerSetup.ValidId(data.EosId, n);
        PadId = TokenizerSetup.ValidId(data.PadId, n);
        AddBos = data.AddBos ?? BosId is not null;
        AddEos = data.AddEos ?? EosId is not null;
        _addSpacePrefix = data.AddSpacePrefix ?? true;
        _lowercase = data.Lowercase ?? false;
        _stripChars = string.IsNullOrEmpty(data.StripChars) ? null : data.StripChars;
        _stripLeft = data.StripWhitespace is "left" or "both";
        _stripRight = data.StripWhitespace is "right" or "both";
        _form = data.UnicodeNormalization switch
        {
            null or "nfkc" => NormalizationForm.FormKC,
            "nfc" => NormalizationForm.FormC,
            "none" => null,
            var other => throw new InvalidDataException($"Unknown {Models.CanonicalKeys.TokenizerUnicodeNormalization} '{other}' (nfkc, nfc, none)."),
        };
        _splitPunctuation = data.SplitPunctuation ?? false;
        _prefixFirstPieceOnly = data.SpacePrefixScheme == "first";
        _eog = EosId is int e ? [e] : [];
        _specials = new SpecialTokens(_tokens, i => _types[i], lstripIds: data.LstripIds, rstripIds: data.RstripIds, singleWordIds: data.SingleWordIds);
    }

    private void Insert(string piece, int id)
    {
        var node = _root;
        foreach (char c in piece)
        {
            node.Next ??= [];
            if (!node.Next.TryGetValue(c, out var nx))
            {
                node.Next[c] = nx = new UnigramTrieNode();
            }

            node = nx;
        }
        if (node.Id < 0)
        {
            node.Id = id;
        }
    }

    /// <inheritdoc/>
    public string? TokenString(int id) => (uint)id < (uint)_tokens.Length ? _tokens[id] : null;
    /// <inheritdoc/>
    public TokenType GetTokenType(int id) => (uint)id < (uint)_types.Length ? _types[id] : TokenType.Undefined;
    /// <inheritdoc/>
    public bool IsSpecial(int id) => GetTokenType(id) is TokenType.Control or TokenType.Unknown;
    /// <inheritdoc/>
    public bool IsEndOfGeneration(int id) => Array.IndexOf(_eog, id) >= 0;
    /// <inheritdoc/>
    public int? TokenId(string piece) => _toId.TryGetValue(piece, out int id) ? id : null;

    /// <inheritdoc/>
    public ReadOnlySpan<byte> TokenBytes(int id)
        => (uint)id >= (uint)_tokens.Length ? default
            : _rendered[id] ??= Encoding.UTF8.GetBytes(_types[id] == TokenType.Normal ? _tokens[id].Replace(Space, ' ') : _tokens[id]);

    /// <inheritdoc/>
    public byte[] DecodeBytes(ReadOnlySpan<int> ids, bool skipSpecial = false) => Encoding.UTF8.GetBytes(Decode(ids, skipSpecial));

    /// <inheritdoc/>
    public int DecodeBytes(ReadOnlySpan<int> ids, IBufferWriter<byte> destination, bool skipSpecial = false)
    {
        ArgumentNullException.ThrowIfNull(destination);
        return (int)Encoding.UTF8.GetBytes(Decode(ids, skipSpecial), destination);
    }

    /// <inheritdoc/>
    public string Decode(ReadOnlySpan<int> ids, bool skipSpecial = false)
    {
        var sb = new StringBuilder();
        foreach (int id in ids)
        {
            if ((uint)id >= (uint)_tokens.Length || skipSpecial && IsSpecial(id))
            {
                continue;
            }

            sb.Append(_types[id] == TokenType.Normal ? _tokens[id].Replace(Space, ' ') : _tokens[id]);
        }
        string s = sb.ToString();
        return _addSpacePrefix && s.StartsWith(' ') ? s[1..] : s;
    }

    /// <inheritdoc/>
    public int[] Encode(string text, bool addSpecial = true, bool parseSpecial = true)
    {
        ArgumentNullException.ThrowIfNull(text);
        var output = new List<int>(text.Length / 3 + 4);
        if (addSpecial && AddBos && BosId is int bos)
        {
            output.Add(bos);
        }

        foreach (var (frag, id) in _specials.Split(text, parseSpecial))
        {
            if (id >= 0)
            {
                output.Add(id);
                continue;
            }
            string s = Normalize(Canonicalize(frag), _form);
            if (_stripLeft || _stripRight)
            {
                // The Strip normalizer after the whitespace collapse: at most one space is left at either end.
                s = _stripLeft && _stripRight ? s.Trim(' ') : _stripLeft ? s.TrimStart(' ') : s.TrimEnd(' ');
            }

            if (s.Length == 0)
            {
                continue;
            }

            if (!_splitPunctuation)
            {
                EncodePiece(s, _addSpacePrefix, output);
                continue;
            }

            // The Punctuation pre-tokenizer (behavior "isolated") runs before Metaspace, which prefixes every resulting piece.
            int pieceStart = 0;
            bool firstPiece = true;
            for (int i = 0; i < s.Length;)
            {
                var rune = Rune.GetRuneAt(s, i);
                int next = i + rune.Utf16SequenceLength;
                if (IsPunctuation(rune))
                {
                    if (i > pieceStart)
                    {
                        EncodePiece(s[pieceStart..i], _addSpacePrefix && (firstPiece || !_prefixFirstPieceOnly), output);
                        firstPiece = false;
                    }

                    EncodePiece(s[i..next], _addSpacePrefix && (firstPiece || !_prefixFirstPieceOnly), output);
                    firstPiece = false;
                    pieceStart = next;
                }

                i = next;
            }

            if (pieceStart < s.Length)
            {
                EncodePiece(s[pieceStart..], _addSpacePrefix && (firstPiece || !_prefixFirstPieceOnly), output);
            }
        }
        if (addSpecial && AddEos && EosId is int eos)
        {
            output.Add(eos);
        }

        return [.. output];
    }

    // One pre-tokenized piece: spaces become ▁, the optional ▁ prefix, then a word per ▁.
    private void EncodePiece(string s, bool prefix, List<int> output)
    {
        s = s.Replace(' ', Space);
        if (prefix && s[0] != Space)
        {
            s = Space + s;
        }

        int start = 0;
        for (int i = 1; i <= s.Length; i++)
        {
            if (i == s.Length || s[i] == Space)
            {
                EncodeWord(s.AsSpan(start, i - start), output);
                start = i;
            }
        }
    }

    /// <summary>Hugging Face tokenizers' punctuation test: ASCII punctuation (symbols such as $ + &lt; included) or a Unicode P* category.</summary>
    private static bool IsPunctuation(Rune r)
        => r.IsAscii && char.IsAsciiLetterOrDigit((char)r.Value) is false && r.Value is > 0x20 and < 0x7F
           || Rune.GetUnicodeCategory(r) is UnicodeCategory.ConnectorPunctuation or UnicodeCategory.DashPunctuation or UnicodeCategory.OpenPunctuation
               or UnicodeCategory.ClosePunctuation or UnicodeCategory.InitialQuotePunctuation or UnicodeCategory.FinalQuotePunctuation
               or UnicodeCategory.OtherPunctuation;

    [GeneratedRegex(" {2,}")]
    private static partial Regex MultiSpace();

    // The text canonicalization of SigLIP: lower case, listed characters removed, whitespace collapsed and trimmed.
    private string Canonicalize(string text)
    {
        if (!_lowercase && _stripChars is null)
        {
            return text;
        }

        if (_lowercase)
        {
            text = text.ToLowerInvariant();
        }

        if (_stripChars is not null)
        {
            text = string.Concat(text.Where(c => _stripChars.IndexOf(c, StringComparison.Ordinal) < 0));
            text = MultiSpace().Replace(text, " ").Trim();
        }

        return text;
    }

    private static string Normalize(string text, NormalizationForm? form)
    {
        var sb = new StringBuilder(text.Length);
        foreach (var r in (form is { } f ? UnicodeNormalizer.Normalize(text, f) : text).EnumerateRunes())
        {
            if (r.Value is '\t' or '\n' or '\r' || Rune.IsWhiteSpace(r))
            {
                sb.Append(' ');
                continue;
            }
            if (Rune.IsControl(r))
            {
                continue;
            }

            sb.Append(r.ToString());
        }
        return MultiSpace().Replace(sb.ToString(), " ");
    }

    /// <summary>Viterbi segmentation of one word (best total score; uncovered characters become a fused unknown token).</summary>
    private void EncodeWord(ReadOnlySpan<char> w, List<int> output)
    {
        int n = w.Length;
        var best = new float[n + 1];
        var from = new int[n + 1];
        var piece = new int[n + 1];
        Array.Fill(best, float.NegativeInfinity);
        best[0] = 0;
        for (int i = 0; i < n; i++)
        {
            if (float.IsNegativeInfinity(best[i]))
            {
                continue;
            }

            if (char.IsLowSurrogate(w[i]))
            {
                continue;
            }

            int charLen = char.IsHighSurrogate(w[i]) && i + 1 < n ? 2 : 1;
            bool single = false;
            var node = _root;
            for (int j = i; j < n && node.Next is not null && node.Next.TryGetValue(w[j], out node); j++)
            {
                if (node.Id < 0)
                {
                    continue;
                }

                if (j + 1 == i + charLen)
                {
                    single = true;
                }

                float s = best[i] + _scores[node.Id];
                if (s > best[j + 1])
                {
                    best[j + 1] = s;
                    from[j + 1] = i;
                    piece[j + 1] = node.Id;
                }
            }
            if (!single)
            {
                float s = best[i] + _unkScore;
                if (s > best[i + charLen])
                {
                    best[i + charLen] = s;
                    from[i + charLen] = i;
                    piece[i + charLen] = -1;
                }
            }
        }
        var ids = new List<int>();
        for (int e = n; e > 0; e = from[e])
        {
            ids.Add(piece[e]);
        }

        ids.Reverse();
        bool prevUnk = false;
        foreach (int id in ids)
        {
            if (id < 0)
            {
                if (!prevUnk)
                {
                    output.Add(_unk);
                }
                prevUnk = true;
                continue;
            }
            output.Add(id);
            prevUnk = false;
        }
    }
}
