using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Sharplight.Llm.Serving;

/// <summary>
/// How a sequence's rows differ from plain tokens at their own positions: media embedding rows in the prompt
/// (<see cref="GenerationRequest.PromptMedia"/>), explicit M-RoPE positions of the prompt and the position offset of the rows after it,
/// and media weight flags. The engine builds one per image or audio request and turns every input of the sequence (prompt chunks,
/// recomputation after preemption, decode and verification rows) into the decoder's form with <see cref="Apply"/> (also the prompt's explicit
/// lookahead, <see cref="GenerationRequest.PromptLookahead"/>); a draft head that
/// mirrors the target's rows (<see cref="Speculative.ISpeculator.SetLayout"/>) does the same for its own inputs.
/// </summary>
public sealed class PromptLayout
{
    private readonly int[]? _positions;
    private readonly bool[]? _mediaWeights;
    private readonly int[]? _lookahead;
    private readonly int _axes;
    private readonly int _textAxes;
    private readonly PromptMedia[] _media;
    private readonly float[]?[] _rows;

    /// <summary>Creates the layout of a validated request.</summary>
    /// <param name="request">The request (its prompt, media, positions and media weights).</param>
    /// <param name="axes">The decoder's <see cref="IBatchDecoder.PositionAxes"/>.</param>
    /// <param name="textAxes">Leading position axes that carry a text row's position (the rest are 0).</param>
    internal PromptLayout(GenerationRequest request, int axes, int textAxes)
    {
        PromptLength = request.PromptTokens.Length;
        _positions = request.PromptPositions.IsEmpty ? null : request.PromptPositions.AsArray();
        _mediaWeights = request.PromptMediaWeights.IsEmpty ? null : request.PromptMediaWeights.AsArray();
        _lookahead = request.PromptLookahead.IsEmpty ? null : request.PromptLookahead.AsArray();
        _axes = Math.Max(1, axes);
        _textAxes = textAxes;
        _media = [.. request.PromptMedia.OrderBy(m => m.Start)];
        _rows = new float[]?[_media.Length];
        PositionDelta = _positions is null ? 0 : (request.NextPosition ?? PromptLength) - PromptLength;
        BidirectionalSpans = _lookahead is null ? [.. _media.Select(m => (m.Start, m.End))] : Blocks(_lookahead);
        Content = MergeContent(request, _media, _lookahead is null ? [] : BidirectionalSpans);
    }

    /// <summary>Rows of the prompt.</summary>
    public int PromptLength { get; }

    /// <summary>Rope position minus cache position of every row after the prompt (0 unless M-RoPE image spans compressed the prompt's positions).</summary>
    public int PositionDelta { get; }

    /// <summary>The media of the prompt, by start position.</summary>
    public IReadOnlyList<PromptMedia> Media => _media;

    /// <summary>
    /// The prompt's spans [Start, End) whose rows attend to each other on a decoder with bidirectional media rows: the blocks of the explicit
    /// <see cref="GenerationRequest.PromptLookahead"/> (maximal runs of rows that see each other), else the media spans; by start.
    /// </summary>
    internal IReadOnlyList<(int Start, int End)> BidirectionalSpans { get; }

    /// <summary>The prefix-cache keys of the prompt's non-text content: <see cref="GenerationRequest.PromptContent"/> plus one per media content.</summary>
    internal IReadOnlyList<PromptContentKey> Content { get; }

    /// <summary>The encoded rows of media <paramref name="index"/>, or null while not encoded.</summary>
    internal float[]? Rows(int index) => _rows[index];

    /// <summary>Sets the encoded rows of media <paramref name="index"/>.</summary>
    internal void SetRows(int index, float[] rows) => _rows[index] = rows;

    /// <summary>
    /// The first media overlapping context rows [<paramref name="start"/>, <paramref name="start"/> + <paramref name="count"/>) whose rows are not
    /// encoded yet, as an index into <see cref="Media"/>, or -1.
    /// </summary>
    internal int FirstMissing(int start, int count)
    {
        for (int i = 0; i < _media.Length; i++)
        {
            if (_media[i].End > start && _media[i].Start < start + count && _rows[i] is null)
            {
                return i;
            }
        }

        return -1;
    }

    /// <summary>
    /// The input with its rows' positions, embedding rows and media weights. Its rows are the context rows starting at <paramref name="start"/>
    /// (cache positions). Row <c>j</c> takes the embedding of context row <paramref name="embeddingStart"/> + <c>j</c> where that is a media row
    /// (default <paramref name="start"/>; a draft head whose row <c>i</c> embeds the token after <c>i</c> passes <paramref name="start"/> + 1). Media
    /// not encoded yet leave their rows' token embeddings in place.
    /// </summary>
    /// <param name="input">The input (its slot, tokens and logits settings are kept).</param>
    /// <param name="start">Cache position of the input's first row.</param>
    /// <param name="embeddingStart">Context row whose embedding the input's first row takes; null for <paramref name="start"/>.</param>
    public SequenceInput Apply(SequenceInput input, int start, int? embeddingStart = null)
    {
        int n = input.Tokens.Length;
        int from = embeddingStart ?? start;
        List<EmbeddingRun>? runs = null;
        for (int i = 0; i < _media.Length; i++)
        {
            var m = _media[i];
            int first = Math.Max(from, m.Start);
            int end = Math.Min(from + n, m.End);
            if (first >= end || _rows[i] is not { } rows)
            {
                continue;
            }

            int width = rows.Length / m.Content.Rows;
            (runs ??= []).Add(new EmbeddingRun(first - from, rows.AsMemory((first - m.Start) * width, (end - first) * width)));
        }

        var result = input with { Embeddings = runs };
        if (start >= PromptLength)
        {
            return result with { PositionOffset = PositionDelta };
        }

        if (_positions is not null)
        {
            result = result with { Positions = PositionsOf(start, n) };
        }

        if (_mediaWeights is not null)
        {
            result = result with { MediaWeights = MediaWeightsOf(start, n) };
        }

        if (_lookahead is not null)
        {
            result = result with { Lookahead = LookaheadOf(start, n) };
        }

        return result;
    }

    /// <summary>Lookahead entries of context rows [start, start + n): the prompt's own, then 0 (causal rows after the prompt).</summary>
    private ReadOnlyMemory<int> LookaheadOf(int start, int n)
    {
        int inPrompt = Math.Min(n, PromptLength - start);
        if (inPrompt == n)
        {
            return _lookahead.AsMemory(start, n);
        }

        var look = new int[n];
        _lookahead.AsSpan(start, inPrompt).CopyTo(look);
        return look;
    }

    /// <summary>The blocks of a per-row lookahead: maximal spans of rows whose reach (row + lookahead) overlaps, rows that look ahead only.</summary>
    private static (int Start, int End)[] Blocks(int[] lookahead)
    {
        var blocks = new List<(int Start, int End)>();
        int r = 0;
        while (r < lookahead.Length)
        {
            if (lookahead[r] <= 0)
            {
                r++;
                continue;
            }

            int start = r;
            int end = r + lookahead[r] + 1;
            while (++r < end && r < lookahead.Length)
            {
                end = Math.Max(end, r + Math.Max(0, lookahead[r]) + 1);
            }

            blocks.Add((start, Math.Min(end, lookahead.Length)));
            r = Math.Min(end, lookahead.Length);
        }

        return [.. blocks];
    }

    /// <summary>Positions of context rows [start, start + n): the prompt's own, then cache position plus <see cref="PositionDelta"/>.</summary>
    private ReadOnlyMemory<int> PositionsOf(int start, int n)
    {
        int inPrompt = Math.Min(n, PromptLength - start);
        if (inPrompt == n)
        {
            return _positions.AsMemory(start * _axes, n * _axes);
        }

        var positions = new int[n * _axes];
        _positions.AsSpan(start * _axes, inPrompt * _axes).CopyTo(positions);
        for (int j = inPrompt; j < n; j++)
        {
            for (int a = 0; a < _textAxes && a < _axes; a++)
            {
                positions[j * _axes + a] = start + j + PositionDelta;
            }
        }

        return positions;
    }

    /// <summary>Media weight flags of context rows [start, start + n): the prompt's own, then false.</summary>
    private ReadOnlyMemory<bool> MediaWeightsOf(int start, int n)
    {
        int inPrompt = Math.Min(n, PromptLength - start);
        if (inPrompt == n)
        {
            return _mediaWeights.AsMemory(start, n);
        }

        var flags = new bool[n];
        _mediaWeights.AsSpan(start, inPrompt).CopyTo(flags);
        return flags;
    }

    /// <summary>
    /// The prompt's content keys, its media's and, per bidirectional block of an explicit lookahead, one over the block: every row of the block
    /// depends on all of its rows (tokens and media), so a cached KV block inside it is reused only for the same whole block.
    /// </summary>
    private static PromptContentKey[] MergeContent(GenerationRequest request, PromptMedia[] media, IReadOnlyList<(int Start, int End)> blocks)
        => [.. request.PromptContent.Concat(media.Select(m => new PromptContentKey(m.Start, m.Content.Rows, m.Content.Hash)))
            .Concat(blocks.Select(b => new PromptContentKey(b.Start, b.End - b.Start, BlockHash(request, media, b.Start, b.End)))).OrderBy(k => k.Start)];

    /// <summary>128 bits of SHA-256 over a block's tokens and the hashes of the media and content keys inside it.</summary>
    private static UInt128 BlockHash(GenerationRequest request, PromptMedia[] media, int start, int end)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        sha.AppendData(MemoryMarshal.AsBytes(request.PromptTokens.Span.Slice(start, end - start)));
        foreach (var m in media)
        {
            if (m.Start < end && m.End > start)
            {
                Span<UInt128> h = [m.Content.Hash];
                sha.AppendData(MemoryMarshal.AsBytes(h));
            }
        }

        foreach (var k in request.PromptContent)
        {
            if (k.Start < end && k.Start + k.Length > start)
            {
                Span<UInt128> h = [k.Hash];
                sha.AppendData(MemoryMarshal.AsBytes(h));
            }
        }

        Span<byte> digest = stackalloc byte[32];
        sha.GetHashAndReset(digest);
        return MemoryMarshal.Read<UInt128>(digest);
    }
}
