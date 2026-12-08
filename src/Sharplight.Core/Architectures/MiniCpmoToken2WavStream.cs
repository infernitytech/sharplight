using System.Runtime.InteropServices;

namespace Sharplight.Architectures;

/// <summary>
/// The state of one token2wav stream (<see cref="MiniCpmoToken2Wav.OpenStream(string)"/>), what MiniCPM-o keeps between <c>Token2wav.stream</c> calls: the flow's
/// cache (the voice's prompt cache plus what the chunks added, trimmed as the reference trims it) and HiFT's overlap (the last mel frames, their source
/// and the held-back samples). Independent of other streams; one chunk of a stream runs at a time.
/// </summary>
/// <remarks>
/// Cache trimming (after every chunk): the estimator's keys and values keep the prompt's frame count of leading rows and the last
/// <see cref="HistoryFrames"/> rows once they exceed both (the estimator puts a chunk's rows in front of the cached ones, so the leading rows are the
/// newest); the conformer's keep the prompt and the last <see cref="HistoryFrames"/> frames (half as many token-rate rows), each scale trimmed on its
/// own (minicpmo-utils 1.0.7's fix of the conformer trim).
/// </remarks>
internal sealed class MiniCpmoToken2WavStream
{
    /// <summary>The newest frames kept after the prompt when a cache is trimmed.</summary>
    public const int HistoryFrames = 100;

    private const int RowWidth = MiniCpmoToken2WavGraphs.Heads * 2 * MiniCpmoToken2WavGraphs.HeadDim;
    private readonly MiniCpmoToken2WavVoice _voice;
    private readonly int _layers;
    // Per block: its keys | values [rows, heads, 128] in a native buffer of _blockCapacity floats with room for a chunk's rows (rows in _blockRows),
    // updated in place, so a chunk allocates nothing (#1566: new arrays per chunk were ~0.8 GB of large-object garbage per chunk). Native, so that
    // the ~390 MB go back to the system when the stream ends (ReleaseBuffers, else the finalizer) instead of waiting for a GC.
    private readonly nint[] _blockKv;
    private readonly int[] _blockCapacity;
    private readonly int[] _blockRows;
    private readonly float[]?[] _blockConv;
    private bool _released;
    // Device-resident flow caches (#1575): the rows of one evaluation's region, the first row of the cache in it, the most frames a chunk may have and
    // the cache's first row after the running chunk (DeviceChunk).
    private int _regionRows;
    private int _deviceStart;
    private int _deviceMaxFrames;
    private int _pendingStart = -1;

    /// <summary>Starts a stream at a voice's prompt cache.</summary>
    /// <param name="voice">The voice.</param>
    /// <param name="layers">Conformer layers at the token rate.</param>
    /// <param name="upLayers">Conformer layers at the frame rate.</param>
    /// <param name="steps">Euler steps.</param>
    /// <param name="blocks">Estimator blocks.</param>
    public MiniCpmoToken2WavStream(MiniCpmoToken2WavVoice voice, int layers, int upLayers, int steps, int blocks)
    {
        _voice = voice;
        _layers = layers;
        Steps = steps;
        Blocks = blocks;
        ConformerTokens = voice.PromptTokens;
        EstimatorFrames = voice.PromptFrames;
        LookaheadCache = voice.LookaheadCache;
        UpsampleCache = voice.UpsampleCache;
        LayerCaches = [.. Enumerable.Range(0, layers + upLayers).Select(voice.LayerCache)];
        _blockKv = new nint[2 * steps * blocks];
        _blockCapacity = new int[2 * steps * blocks];
        _blockRows = new int[2 * steps * blocks];
        _blockConv = new float[]?[2 * steps * blocks];
    }

    /// <summary>The voice's prompt cache.</summary>
    public MiniCpmoToken2WavVoice Voice => _voice;

    /// <summary>
    /// Whether the flow's caches live in the device states of <see cref="MiniCpmoToken2WavFlowGraph"/> (#1575) instead of this stream's buffers: the
    /// stream then only tracks where the cache sits in each region (<see cref="DeviceChunk"/>).
    /// </summary>
    public bool DeviceFlow { get; private set; }

    /// <summary>The voice's x-vector.</summary>
    public float[] Speaker => _voice.Speaker;

    /// <summary>Euler steps (one estimator cache per step).</summary>
    public int Steps { get; }

    /// <summary>Estimator blocks.</summary>
    public int Blocks { get; }

    /// <summary>Rows of the token-rate conformer caches (the frame-rate ones have twice as many).</summary>
    public int ConformerTokens { get; private set; }

    /// <summary>Rows of the estimator caches.</summary>
    public int EstimatorFrames { get; private set; }

    /// <summary>The chunks decoded so far.</summary>
    public int Chunks { get; private set; }

    /// <summary>Whether the last chunk was decoded (the stream takes no more).</summary>
    public bool Finished { get; private set; }

    /// <summary>The last two pre-lookahead rows [2, 512].</summary>
    public float[] LookaheadCache { get; private set; }

    /// <summary>The last four upsampled rows [4, 512].</summary>
    public float[] UpsampleCache { get; private set; }

    /// <summary>
    /// The conformer layers' keys | values [rows, heads, 128] (token-rate layers first). A stream with device caches (<see cref="DeviceFlow"/>) keeps them
    /// in the device states instead (#1583) and leaves these at the voice's.
    /// </summary>
    public float[][] LayerCaches { get; }

    /// <summary>HiFT's cached mel frames [≤ 8, 80] (vocoded again in front of the next chunk).</summary>
    public float[] VocoderMel { get; private set; } = [];

    /// <summary>HiFT's merged source over the cached frames' samples.</summary>
    public float[] VocoderSource { get; private set; } = [];

    /// <summary>The last samples of the previous chunk, the next chunk's cross-fade partner (held back from its output unless it was the last chunk).</summary>
    public float[] VocoderSpeech { get; private set; } = [];

    /// <summary>
    /// The keys | values [C, heads, 128] of a block's cache (the voice's until a chunk was put in front), a view of the stream's buffer that stays valid
    /// until the block's next <see cref="PrependBlockRows"/> or <see cref="CompleteChunk"/>.
    /// </summary>
    /// <param name="batch">0 for the conditional evaluation, 1 for the unconditional one.</param>
    /// <param name="step">The Euler step.</param>
    /// <param name="block">The block.</param>
    /// <param name="reserveRows">Rows to make room for when the block's buffer is created (a chunk's rows and the trimmed history).</param>
    public ReadOnlySpan<float> BlockKv(int batch, int step, int block, int reserveRows = 0)
    {
        int index = Index(batch, step, block);
        ObjectDisposedException.ThrowIf(_released, this);
        if (DeviceFlow)
        {
            throw new InvalidOperationException("The stream's flow caches live on the device.");
        }

        if (_blockKv[index] == 0)
        {
            int rows = _voice.PromptFrames;
            Allocate(index, (rows + reserveRows) * RowWidth);
            _blockConv[index] = _voice.ReadBlockCache(batch, step, block, Buffer(index)[..(rows * RowWidth)]);
            _blockRows[index] = rows;
        }

        return Buffer(index)[..(_blockRows[index] * RowWidth)];
    }

    /// <summary>
    /// Reads every block's cache that still comes from the voice into the stream's buffers, with room for <paramref name="reserveRows"/> more rows: a
    /// stream's first chunk then reads nothing (#1566: the voice's ~200 MB of estimator keys and values, read from the mapped model file, took
    /// 0.4-1.6 s of the first chunk on a 16 GB Mac under memory pressure). Not concurrent with the stream's chunks.
    /// </summary>
    /// <param name="reserveRows">Rows to make room for (a chunk's rows and the trimmed history).</param>
    /// <param name="cancellationToken">Stops between blocks.</param>
    public void Prefetch(int reserveRows, CancellationToken cancellationToken)
    {
        for (int batch = 0; batch < 2; batch++)
        {
            for (int step = 0; step < Steps; step++)
            {
                for (int block = 0; block < Blocks; block++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    BlockKv(batch, step, block, reserveRows);
                }
            }
        }
    }

    /// <summary>
    /// Frees the block buffers (~390 MB for MiniCPM-o's default voice); the stream is unusable afterwards. Called when a streaming decode ends; streams
    /// nobody releases free them in their finalizer.
    /// </summary>
    public void ReleaseBuffers()
    {
        _released = true;
        Finished = true;
        Free();
        GC.SuppressFinalize(this);
    }

    /// <summary>The convolution rows [2, 1024] of a block's cache (after <see cref="BlockKv"/>).</summary>
    /// <param name="batch">0 for the conditional evaluation, 1 for the unconditional one.</param>
    /// <param name="step">The Euler step.</param>
    /// <param name="block">The block.</param>
    public float[] BlockConv(int batch, int step, int block) => _blockConv[Index(batch, step, block)]
        ?? throw new InvalidOperationException("The block's cache was not read yet.");

    /// <summary>
    /// Makes room for a chunk's keys | values [F, heads, 128] in front of a block's cache (the cached rows move back) and returns it for the caller to
    /// fill; replaces the block's convolution rows. The cache's row count is settled in <see cref="CompleteChunk"/>.
    /// </summary>
    /// <param name="batch">0 for the conditional evaluation, 1 for the unconditional one.</param>
    /// <param name="step">The Euler step.</param>
    /// <param name="block">The block.</param>
    /// <param name="frames">The chunk's rows F.</param>
    /// <param name="conv">The next convolution rows.</param>
    public Span<float> PrependBlockRows(int batch, int step, int block, int frames, float[] conv)
    {
        BlockKv(batch, step, block);
        int index = Index(batch, step, block);
        int rows = _blockRows[index];
        if ((rows + frames) * RowWidth > _blockCapacity[index])
        {
            unsafe
            {
                _blockKv[index] = (nint)NativeMemory.Realloc((void*)_blockKv[index], (nuint)((rows + frames + HistoryFrames) * RowWidth) * sizeof(float));
            }

            _blockCapacity[index] = (rows + frames + HistoryFrames) * RowWidth;
        }

        var kv = Buffer(index);
        kv[..(rows * RowWidth)].CopyTo(kv[(frames * RowWidth)..]);
        _blockRows[index] = rows + frames;
        _blockConv[index] = conv;
        return kv[..(frames * RowWidth)];
    }

    /// <summary>Switches the stream to device-resident flow caches whose prompt cache was loaded at the end of each region (rows R − P … R − 1).</summary>
    /// <param name="regionRows">The rows R of one evaluation's region.</param>
    /// <param name="maxFrames">The most frames a chunk may have (the cache keeps that many rows of room in front).</param>
    public void UseDeviceFlow(int regionRows, int maxFrames)
    {
        if (Chunks > 0 || _blockKv.Any(p => p != 0))
        {
            throw new InvalidOperationException("The stream already holds its flow caches on the host.");
        }

        if (regionRows < maxFrames + maxFrames + _voice.PromptFrames + HistoryFrames)
        {
            throw new ArgumentOutOfRangeException(nameof(regionRows), $"A region of {regionRows} rows has no room for chunks of {maxFrames} frames after {_voice.PromptFrames} prompt frames.");
        }

        DeviceFlow = true;
        _regionRows = regionRows;
        _deviceMaxFrames = maxFrames;
        _deviceStart = regionRows - _voice.PromptFrames;
    }

    /// <summary>
    /// Where a chunk of <paramref name="frames"/> rows goes in each region of the device caches and which rows stay afterwards (the same trim as the host
    /// caches': the first P rows and the last <see cref="HistoryFrames"/> once the cache exceeds P + <see cref="HistoryFrames"/>). Region-relative rows;
    /// the unconditional region adds <c>R</c>. <see cref="CompleteChunk"/> then moves the cache's start.
    /// </summary>
    /// <param name="frames">The chunk's frames.</param>
    /// <param name="last">Whether it is the last chunk (nothing needs to stay).</param>
    /// <returns>The chunk's first row (its keys are attended with the C cached rows after it), the rows to keep in order and their new first row.</returns>
    public (int Start, int[] Keep, int KeepTo) DeviceChunk(int frames, bool last)
    {
        if (!DeviceFlow)
        {
            throw new InvalidOperationException("The stream keeps its flow caches on the host.");
        }

        if (frames <= 0 || frames > _deviceMaxFrames)
        {
            throw new ArgumentOutOfRangeException(nameof(frames), $"A chunk of the device flow has 1 to {_deviceMaxFrames} frames, got {frames}.");
        }

        int start = _deviceStart - frames;
        int rows = frames + EstimatorFrames;
        int prompt = _voice.PromptFrames;
        int kept = prompt + HistoryFrames;
        _pendingStart = start;
        if (last)
        {
            // Nothing stays: rewrite one row with itself.
            return (start, [start], start);
        }

        if (rows <= kept)
        {
            if (start >= _deviceMaxFrames)
            {
                return (start, [start], start);
            }

            // Too close to the region's start for the next chunk: the whole cache moves to the region's end.
            _pendingStart = _regionRows - rows;
            return (start, Range(start, rows), _pendingStart);
        }

        if (start >= _deviceMaxFrames)
        {
            // The first P rows stay where they are, the last HistoryFrames move behind them.
            return (start, Range(start + rows - HistoryFrames, HistoryFrames), start + prompt);
        }

        _pendingStart = _regionRows - kept;
        return (start, [.. Range(start, prompt), .. Range(start + rows - HistoryFrames, HistoryFrames)], _pendingStart);

        static int[] Range(int from, int count) => [.. Enumerable.Range(from, count)];
    }

    /// <summary>
    /// Which rows of [cache, chunk] a chunk of <paramref name="tokens"/> tokens writes back into the device conformer caches (#1583) and from which row on,
    /// the token-rate layers' and the frame-rate layers': the chunk's rows after the cache, or, when the cache then exceeds the prompt and
    /// <see cref="HistoryFrames"/> frames, the last <see cref="HistoryFrames"/> frames behind the prompt's (the trim of <see cref="CompleteChunk"/>, each scale
    /// on its own). The last chunk keeps nothing (it rewrites one row with itself).
    /// </summary>
    /// <param name="tokens">The chunk's fresh tokens T.</param>
    /// <param name="last">Whether it is the last chunk.</param>
    public (int[] Keep, int KeepTo, int[] UpKeep, int UpKeepTo) DeviceConformer(int tokens, bool last)
    {
        if (!DeviceFlow)
        {
            throw new InvalidOperationException("The stream keeps its conformer caches on the host.");
        }

        if (tokens <= 0 || 2 * tokens > _deviceMaxFrames)
        {
            throw new ArgumentOutOfRangeException(nameof(tokens), $"A chunk of the device flow has 1 to {_deviceMaxFrames / 2} tokens, got {tokens}.");
        }

        if (last)
        {
            return ([0], 0, [0], 0);
        }

        int cached = ConformerTokens;
        int rows = cached + tokens;
        int prompt = _voice.PromptFrames;
        if (2 * rows > prompt + HistoryFrames)
        {
            return (Range(rows - (HistoryFrames / 2), HistoryFrames / 2), prompt / 2, Range((2 * rows) - HistoryFrames, HistoryFrames), prompt);
        }

        return (Range(cached, tokens), cached, Range(2 * cached, 2 * tokens), 2 * cached);

        static int[] Range(int from, int count) => [.. Enumerable.Range(from, count)];
    }

    /// <summary>
    /// Appends a chunk's conformer rows after the cached ones and replaces the convolution rows (with device caches the encoder wrote the rows into its
    /// states, <see cref="DeviceConformer"/>).
    /// </summary>
    /// <param name="tokens">The chunk's tokens (T).</param>
    /// <param name="lookahead">The next pre-lookahead cache [2, 512].</param>
    /// <param name="upsample">The next upsampling cache [4, 512].</param>
    /// <param name="layers">Each layer's keys | values of the chunk ([T or 2T, heads, 128]); <see langword="null"/> with device caches.</param>
    public void AppendConformer(int tokens, float[] lookahead, float[] upsample, float[][]? layers)
    {
        if (!DeviceFlow)
        {
            ArgumentNullException.ThrowIfNull(layers);
            for (int l = 0; l < LayerCaches.Length; l++)
            {
                LayerCaches[l] = [.. LayerCaches[l], .. layers[l]];
            }
        }

        LookaheadCache = lookahead;
        UpsampleCache = upsample;
        ConformerTokens += tokens;
    }

    /// <summary>Ends a chunk: counts its frames into the estimator caches, trims the caches, and marks the stream finished after the last chunk.</summary>
    /// <param name="frames">The chunk's mel frames (0 for the last chunk, which adds nothing).</param>
    /// <param name="last">Whether it was the last chunk.</param>
    public void CompleteChunk(int frames, bool last)
    {
        Chunks++;
        Finished = last;
        if (last)
        {
            return;
        }

        EstimatorFrames += frames;
        int prompt = _voice.PromptFrames;
        if (DeviceFlow)
        {
            _deviceStart = _pendingStart >= 0 ? _pendingStart : throw new InvalidOperationException("No device chunk was laid out (DeviceChunk).");
            _pendingStart = -1;
            EstimatorFrames = Math.Min(EstimatorFrames, prompt + HistoryFrames);
        }
        else if (EstimatorFrames > prompt + HistoryFrames)
        {
            for (int i = 0; i < _blockKv.Length; i++)
            {
                // The first `prompt` and the last HistoryFrames rows, in place.
                var kv = Buffer(i);
                int rows = _blockRows[i];
                kv.Slice((rows - HistoryFrames) * RowWidth, HistoryFrames * RowWidth).CopyTo(kv[(prompt * RowWidth)..]);
                _blockRows[i] = prompt + HistoryFrames;
            }

            EstimatorFrames = prompt + HistoryFrames;
        }

        if (2 * ConformerTokens > prompt + HistoryFrames)
        {
            for (int l = 0; l < LayerCaches.Length && !DeviceFlow; l++)
            {
                LayerCaches[l] = l < _layers
                    ? KeepEnds(LayerCaches[l], ConformerTokens, prompt / 2, HistoryFrames / 2)
                    : KeepEnds(LayerCaches[l], 2 * ConformerTokens, prompt, HistoryFrames);
            }

            ConformerTokens = (prompt / 2) + (HistoryFrames / 2);
        }
    }

    /// <summary>Replaces HiFT's overlap state after a chunk.</summary>
    /// <param name="mel">The cached mel frames.</param>
    /// <param name="source">Their merged source.</param>
    /// <param name="speech">The held-back samples.</param>
    public void SetVocoderCache(float[] mel, float[] source, float[] speech)
    {
        VocoderMel = mel;
        VocoderSource = source;
        VocoderSpeech = speech;
    }

    /// <summary>Frees the block buffers nobody released.</summary>
    ~MiniCpmoToken2WavStream() => Free();

    // A block's whole native buffer.
    private unsafe Span<float> Buffer(int index) => new((void*)_blockKv[index], _blockCapacity[index]);

    private unsafe void Allocate(int index, int floats)
    {
        _blockKv[index] = (nint)NativeMemory.Alloc((nuint)floats, sizeof(float));
        _blockCapacity[index] = floats;
    }

    private unsafe void Free()
    {
        for (int i = 0; i < _blockKv.Length; i++)
        {
            NativeMemory.Free((void*)_blockKv[i]);
            _blockKv[i] = 0;
            _blockCapacity[i] = 0;
        }
    }

    // The first `head` and the last `tail` of `rows` rows.
    private static float[] KeepEnds(float[] cache, int rows, int head, int tail)
        => [.. cache.AsSpan(0, head * RowWidth), .. cache.AsSpan((rows - tail) * RowWidth, tail * RowWidth)];

    private int Index(int batch, int step, int block) => (((batch * Steps) + step) * Blocks) + block;
}
