using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Vision;

namespace Sharplight.Llm;

/// <summary>
/// One sequence of autoregressive inference over a compiled decoder graph. Owns the position
/// counter; persistent state (KV cache, recurrent state) lives inside the compiled model.
/// Not thread-safe: use one session per sequence and drive it from one thread at a time. Create with
/// <see cref="LlmModel.CreateSession(string, long?, int)"/>; most callers use it through a <see cref="Generator"/>.
/// <para>Encoder-decoder models (<see cref="IsEncoderDecoder"/>): the first <see cref="Process(ReadOnlySpan{int})"/> of a context takes
/// the source sequence, runs the encoder over it and starts the decoder with the model's start token; later calls continue the
/// decoder (generated tokens). <see cref="Position"/> counts decoder rows.</para>
/// </summary>
internal sealed class InferenceSession : IDisposable
{
    private readonly CompiledModel _compiled;
    private readonly ComputeGraph _graph;
    private readonly int _sourceRows;   // the encoder's token-id bound (encoder-decoder models)
    private readonly Value _tokens;
    private readonly Value? _positions;
    private readonly Value? _outputRows;
    private readonly PrunedRowInputs? _prunedRows;    // a graph that computes only the output rows in its last layers (#1317)
    private readonly int[] _outRow, _prunedRun = new int[4];
    private readonly int _maxLogitsRows;
    private float[] _rowLogits = [];             // ProcessRows: the logits of the rows it returns
    private readonly Value? _embeddings;
    private readonly Value? _embeddingMask;
    private readonly Value? _mediaWeightMask;   // layers with a media weight set (visual experts): which rows use it
    private readonly Value? _samplingParams;
    private readonly Value? _lookahead;         // image rows that attend to their whole image (Gemma 3): rows of the pass each row also sees
    private int[] _lookBuf = [];
    private bool _lookSet;                      // whether this pass's lookahead entries are in _lookBuf
    private int[] _paramBuf = new int[SamplingRow.Width];
    private readonly int[] _sampledToken = new int[1];
    private readonly float[] _sampledLogprob = new float[1];
    private SamplingRow? _sampleRow;
    private readonly int _hidden;
    private float[] _lastHidden = [];
    private int _lastHiddenLength;
    private float[] _embBuf = [];
    private float[] _maskBuf = [];
    private float[] _mediaBuf = [];
    private readonly Value? _steering;          // layers steered by reasoning effort (Raon-1): every row's factor
    private float[] _steeringBuf = [];
    private readonly int _posAxes;
    private readonly int _textPositionAxes;   // leading position axes that carry a text token's position (the rest are 0)
    private readonly int _maxTokens;
    private readonly float[] _logits;
    private readonly RunParameters _run = new();
    private int[] _posBuf = [];

    // The token ids of a multimodal pass, reused across passes (#1563: live speech feeds one row per pass).
    private int[] _tokBuf = [];
    private readonly CompiledModel? _encoder;
    private readonly Value? _encoderOutputInput;
    private readonly int[] _decoderStart;
    private readonly List<int> _pendingSource = [];
    private float[] _encoded = [];
    private int _encodedRows;
    private readonly Value? _sequenceRows;     // one-slot paged form (window-sized caches, SessionKvLayout): per-row (slot, position, run rows, run)
    private readonly Value? _sequenceRuns;
    private readonly Value? _runEndRows;
    private int[] _rowBuf = [];
    private int[] _runEndRowBuf = [];
    private readonly int[] _runBuf = new int[4];
    private readonly int _wrapRows;            // window-only ring layout with wrapping: cache positions move back by multiples of this
    private readonly int _window;
    private readonly bool _truncates;          // every state is a KV cache addressed by position (TruncatesExactly)
    private readonly int _ringRows;            // rows of the window-sized caches' ring (0: every cache has a row per position)
    private readonly int _ringWindow;          // keys a query of a window layer sees
    private int _highWater;                    // rows written since the last reset (the ring holds the last _ringRows positions below it)

    /// <summary>Number of logits per step (the model's vocabulary size).</summary>
    public int VocabSize { get; }
    /// <summary>
    /// Capacity of the context in rows (prompt plus generated tokens); with <see cref="WrapsCachePositions"/> the rows of the block table, which
    /// the cache positions cycle through.
    /// </summary>
    public int ContextLength { get; }

    /// <summary>
    /// Whether the session has no context limit: every cache is a window-sized ring (<see cref="SessionKvLayout.WindowOnly"/>), and when a pass would
    /// run past <see cref="ContextLength"/> the cache positions (<see cref="Position"/>) move back by whole rings, which address the same rows, while
    /// <see cref="RopePosition"/> goes on. Created by <see cref="LlmModel.CreateUnboundedSession"/>.
    /// </summary>
    internal bool WrapsCachePositions => _wrapRows > 0;
    /// <summary>
    /// The most rows one forward pass takes: longer prompts run in several passes, and <see cref="LastHidden"/> then holds the last pass's rows only.
    /// </summary>
    public int MaxBatchTokens => _maxTokens;
    /// <summary>Number of rows already in the context (cache positions; image rows count individually).</summary>
    public int Position { get; private set; }
    /// <summary>
    /// Rope position of the next text token. Equals <see cref="Position"/> for text; M-RoPE image spans advance it
    /// by less than their row count.
    /// </summary>
    public int RopePosition { get; private set; }
    /// <summary>
    /// Keep the final hidden states (the graph's <c>hidden</c> output, after the output norms) of the rows of every forward pass in
    /// <see cref="LastHidden"/> (models whose next stage reads them, such as XTTS's waveform decoder). Off by default.
    /// </summary>
    public bool CaptureHidden { get; set; }

    /// <summary>The hidden states of the last forward pass's rows ([rows, width] row-major) when <see cref="CaptureHidden"/> is on, else empty.</summary>
    public ReadOnlySpan<float> LastHidden => _lastHidden.AsSpan(0, _lastHiddenLength);

    /// <summary>Width of the media embedding rows the session's graph takes (0 without a multimodal graph).</summary>
    internal int EmbeddingWidth => SupportsEmbeddings ? _hidden : 0;
    /// <summary>Rope position axes per row (0 when the graph has no positions input).</summary>
    internal int PositionAxes => _posAxes;
    /// <summary>Leading position axes that carry a text row's position.</summary>
    internal int TextPositionAxes => _textPositionAxes;
    /// <summary>Whether the session's graph accepts media embeddings (a <see cref="WellKnown.DecodeMultimodalGraph"/>).</summary>
    public bool SupportsEmbeddings => _embeddings is not null && _embeddingMask is not null;
    /// <summary>
    /// Whether the rows of one image attend to each other (the graph takes <see cref="InputRole.AttentionLookahead"/>, Gemma 3): a multimodal
    /// prompt's passes then end before an image that would not fit whole.
    /// </summary>
    public bool BidirectionalImageRows => _lookahead is not null;
    /// <summary>The compiled graph (placement plan, profiling and device state).</summary>
    public CompiledModel Compiled => _compiled;
    /// <summary>
    /// The reasoning efforts the graph steers by (its <see cref="InputRole.SteeringScale"/> input, Raon-1); null for a graph without the input.
    /// </summary>
    public ReasoningEffortSteering? ReasoningEfforts { get; }
    /// <summary>
    /// The steering factor every row of the following passes carries (<see cref="ReasoningEffortSteering.TryGetScale"/> of the sequence's effort);
    /// starts at the default effort's. Ignored by graphs without <see cref="InputRole.SteeringScale"/>.
    /// </summary>
    public float SteeringScale { get; set; }
    /// <summary>
    /// Whether the session runs an encoder-decoder model: the first <see cref="Process(ReadOnlySpan{int})"/> of a context encodes the
    /// source sequence (see the class remarks).
    /// </summary>
    public bool IsEncoderDecoder => _encoder is not null;
    /// <summary>
    /// Token ids the session accepts are 0 to <c>EmbeddingRows - 1</c>: the rows of the graph's token embedding table (usually
    /// <see cref="VocabSize"/>; <see cref="int.MaxValue"/> when the graph gathers no table by token id). <see cref="Process(ReadOnlySpan{int})"/>
    /// rejects other ids, which the embedding kernels would read out of bounds.
    /// </summary>
    public int EmbeddingRows { get; }
    /// <summary>The token-id bound of a new context's tokens: the encoder's (source) for encoder-decoder models, else <see cref="EmbeddingRows"/>.</summary>
    internal int PromptTokenRows => _encoder is null ? EmbeddingRows : _sourceRows;

    /// <summary>Longest source sequence an encoder-decoder session can encode (0 for decoder-only models).</summary>
    public int MaxSourceTokens => _encoder is null ? 0 : (int)_encoder.Options.MaxTokens;

    /// <param name="compiled">The compiled decoder graph.</param>
    /// <param name="encoder">The encoder of an encoder-decoder model.</param>
    /// <param name="decoderStartToken">The decoder's first token of an encoder-decoder model.</param>
    /// <param name="textPositionAxes">Leading position axes that carry a text row's position.</param>
    /// <param name="kvLayout">
    /// The window-sized cache layout when <paramref name="compiled"/> is the one-slot paged form of the decode graph (<see cref="SessionKvLayout"/>):
    /// the session fills its sequence tables and fixed block tables; null for the plain graph.
    /// </param>
    /// <param name="contextLength">Rows of the context (default: the compiled context length).</param>
    /// <param name="efforts">The model's reasoning efforts (<see cref="ReasoningEffortSteering.Read"/>), used when the graph takes <see cref="InputRole.SteeringScale"/>.</param>
    /// <param name="wrapCachePositions">Whether the session runs without a context limit (<see cref="WrapsCachePositions"/>; needs a <see cref="SessionKvLayout.WindowOnly"/> layout).</param>
    /// <param name="maxLogitsRows">
    /// The most rows of one pass whose logits <see cref="ProcessRows"/> returns (the graph compiled with the <c>R</c> symbol bounded by it, #1972); 1: the last row only.
    /// </param>
    /// <param name="truncates">
    /// Whether the end of the context can be dropped exactly (<see cref="TruncatesExactly"/> of the model's graph, before its paged form): see <see cref="CanTruncate"/>.
    /// </param>
    internal InferenceSession(CompiledModel compiled, CompiledModel? encoder = null, int decoderStartToken = 0, int textPositionAxes = WellKnown.DefaultTextPositionAxes,
        SessionKvLayout? kvLayout = null, int? contextLength = null, ReasoningEffortSteering? efforts = null, bool wrapCachePositions = false, int maxLogitsRows = 1,
        bool truncates = false)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxLogitsRows, 1);
        _maxLogitsRows = maxLogitsRows;
        _truncates = truncates;
        _ringRows = kvLayout?.WindowRows ?? 0;
        _ringWindow = kvLayout?.Window ?? 0;
        _outRow = new int[maxLogitsRows];
        if (wrapCachePositions)
        {
            if (kvLayout is not { WindowOnly: true })
            {
                throw new ArgumentException("Only a session whose caches are all window-sized rings can wrap its cache positions.", nameof(wrapCachePositions));
            }

            _wrapRows = kvLayout.WindowRows;
            _window = kvLayout.Window;
        }

        _encoder = encoder;
        _textPositionAxes = textPositionAxes;
        _decoderStart = [decoderStartToken];
        _compiled = compiled;
        _graph = compiled.Graph;
        _tokens = _graph.Input(InputRole.TokenIds);
        _positions = _graph.TryInput(InputRole.Positions);
        _outputRows = _graph.TryInput(InputRole.OutputRows);
        _prunedRows = PrunedRowInputs.For(_graph);
        _embeddings = _graph.TryInput(InputRole.Embeddings);
        _embeddingMask = _graph.TryInput(InputRole.EmbeddingMask);
        _mediaWeightMask = _graph.TryInput(InputRole.MediaWeightMask);
        _samplingParams = _graph.TryInput(InputRole.SamplingParameters);
        _lookahead = _graph.TryInput(InputRole.AttentionLookahead);
        _steering = _graph.TryInput(InputRole.SteeringScale);
        if (_steering is not null)
        {
            ReasoningEfforts = efforts ?? throw new ArgumentException("The graph takes reasoning-effort steering factors, but the model lists no reasoning efforts.", nameof(efforts));
            SteeringScale = efforts.DefaultScale;
        }

        _hidden = _embeddings is null ? 0 : (int)_embeddings.Shape[-1].Fixed;
        _posAxes = _positions is null ? 0 : (int)_positions.Shape[-1].Fixed;
        if (_positions is not null && _positions.Rank == 1)
        {
            _posAxes = 1;
        }

        _maxTokens = (int)compiled.Options.MaxTokens;
        ContextLength = contextLength ?? (int)compiled.Options.ContextLength;
        if (kvLayout is not null)
        {
            _sequenceRows = _graph.Input(InputRole.SequenceRows);
            _sequenceRuns = _graph.Input(InputRole.SequenceRuns);
            _runEndRows = _graph.TryInput(InputRole.SequenceRunEndRows);
            compiled.SetInput<int>(_graph.Input(InputRole.KvBlockTable), kvLayout.BlockTable());
            if (_graph.TryInput(InputRole.KvWindowBlockTable) is { } windowTable)
            {
                compiled.SetInput<int>(windowTable, kvLayout.WindowBlockTable());
            }
        }

        VocabSize = (int)_graph.Outputs["logits"].Shape[-1].Fixed;
        EmbeddingRows = TokenEmbeddingRows.Of(_graph);
        _sourceRows = encoder is null ? int.MaxValue : TokenEmbeddingRows.Of(encoder.Graph);
        _logits = new float[VocabSize];
        _encoderOutputInput = _graph.TryInput(InputRole.EncoderOutput);
        if ((_encoder is null) != (_encoderOutputInput is null))
        {
            throw new ArgumentException("An encoder-decoder session needs both the encoder and a decoder graph with an encoder-output input.");
        }
    }

    /// <summary>Clears the context (KV cache / recurrent state).</summary>
    public void Reset()
    {
        _compiled.ResetState();
        Position = 0;
        RopePosition = 0;
        _highWater = 0;
        _pendingSource.Clear();
        _encodedRows = 0;
    }

    /// <summary>
    /// Whether <paramref name="graph"/> (a model's decode graph, before its paged form) keeps nothing but KV caches addressed by position: every
    /// state is a cache with a row per position, written by <c>CacheWrite</c> at <see cref="WellKnown.PastScalar"/> and read by causal
    /// <c>CachedAttention</c> only, which sees the rows below the pass's positions. Rows after a position then never change what the rows before it
    /// hold, so a context ends where its position counter says. Not for recurrent state (Mamba, RWKV, gated delta nets, causal convolutions),
    /// compressed or pooled caches, chunked or selecting attention, key indexers and bidirectional runs, whose earlier rows depend on later ones
    /// or on a running state.
    /// </summary>
    internal static bool TruncatesExactly(ComputeGraph graph)
    {
        foreach (var n in graph.Nodes)
        {
            bool stateful = n.Writes.Length > 0;
            foreach (var v in n.Inputs)
            {
                if (v.Kind != ValueKind.State)
                {
                    continue;
                }

                stateful = true;
                if (!MultiSequence.IsKvState(v.State!) || v.State!.Compression > 1)
                {
                    return false;
                }
            }

            if (!stateful)
            {
                continue;
            }

            var a = n.Attributes;
            string offset = a.Get("offset", WellKnown.PastScalar);
            bool exact = n.Op.Name switch
            {
                "CacheWrite" => offset == WellKnown.PastScalar && !a.Has("compression"),
                // The layers that compute only the pruned rows (#1317) write no state and read the caches below their rows' positions.
                "CachedAttention" => (offset == WellKnown.PastScalar || offset == WellKnown.PrunedPastScalar) && a.Get("causal", true) && a.Get("chunk", 0) == 0
                    && !a.Get("selection", false) && !a.Has("compression"),
                _ => false,
            };
            if (!exact)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Whether <see cref="Truncate"/> can keep the start of a context: the graph's state is position-addressed KV caches only
    /// (<see cref="TruncatesExactly"/>), the model is not encoder-decoder (its context starts with the encoded source) and the session does not
    /// wrap its cache positions (<see cref="WrapsCachePositions"/>). Otherwise a context can only be reset.
    /// </summary>
    public bool CanTruncate => _truncates && _encoder is null && _wrapRows == 0;

    /// <summary>
    /// Shortens the context to its first <paramref name="length"/> rows, so the next pass continues after them and computes what a context that
    /// never held the dropped rows computes. Nothing is copied or cleared: the caches are addressed by position, and a pass overwrites the rows
    /// from its first position on before any query reads them. Where that is not exact the context is reset instead (read the result):
    /// without <see cref="CanTruncate"/>; when <see cref="RopePosition"/> differs from <see cref="Position"/> (image spans fed with their own
    /// positions through <see cref="Process(MultimodalPrompt, IReadOnlyList{float[]})"/>, whose rope position per row the session does not record;
    /// prompts of <see cref="Serving.SessionBatchDecoder"/> keep both equal); and with window-sized caches (<see cref="SessionKvLayout"/>) when a
    /// key the window before <paramref name="length"/> sees has been overwritten: the ring holds the last <see cref="SessionKvLayout.WindowRows"/>
    /// positions written since the last reset.
    /// </summary>
    /// <param name="length">Rows to keep: 0 .. <see cref="Position"/>.</param>
    /// <returns>The rows kept: <paramref name="length"/>, or 0 after a reset.</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="length"/> is negative or above <see cref="Position"/>.</exception>
    public int Truncate(int length)
    {
        if ((uint)length > (uint)Position)
        {
            throw new ArgumentOutOfRangeException(nameof(length), length, $"0 .. {Position} rows.");
        }

        if (length == Position)
        {
            return length;
        }

        // Position q's ring row is intact while position q + ring was never written; the next query (at `length`) sees the keys from
        // length - window + 1 on (one more is checked, whichever end the window counts).
        bool held = _ringRows == 0 || Math.Max(0, length - _ringWindow) + _ringRows >= _highWater;
        if (length == 0 || !CanTruncate || RopePosition != Position || !held)
        {
            Reset();
            return 0;
        }

        Position = length;
        RopePosition = length;
        return length;
    }

    /// <summary>
    /// Feeds tokens (prompt or generated) and returns the logits of the last one.
    /// Long inputs are processed in chunks of the compiled maximum batch size.
    /// The returned array is reused by the next call.
    /// </summary>
    /// <exception cref="ArgumentException"><paramref name="tokens"/> is empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A token id is negative or not below <see cref="EmbeddingRows"/>.</exception>
    /// <exception cref="InvalidOperationException">The tokens do not fit the remaining context.</exception>
    public float[] Process(ReadOnlySpan<int> tokens)
    {
        if (tokens.Length == 0)
        {
            throw new ArgumentException("No tokens.");
        }

        bool source = _encoder is not null && Position == 0;
        TokenEmbeddingRows.Check(tokens, source ? _sourceRows : EmbeddingRows, nameof(tokens));
        if (source)
        {
            // A new context of an encoder-decoder model: the tokens are the source sequence; the decoder starts from its start token.
            Encode(tokens);
            tokens = _decoderStart;
        }

        if (_wrapRows == 0 && Position + tokens.Length > ContextLength)
        {
            throw new InvalidOperationException($"Context full ({Position} + {tokens.Length} > {ContextLength}).");
        }

        while (tokens.Length > 0)
        {
            int n = Math.Min(tokens.Length, _maxTokens);
            MakeRoom(n);
            RunChunk(tokens[..n], n == tokens.Length ? 1 : 0, _logits);
            tokens = tokens[n..];
        }
        return _logits;
    }

    /// <summary>The most rows whose logits one <see cref="ProcessRows"/> call returns (1: the last row only, as <see cref="Process(ReadOnlySpan{int})"/>).</summary>
    public int MaxLogitsRows => _maxLogitsRows;

    /// <summary>
    /// Feeds tokens like <see cref="Process(ReadOnlySpan{int})"/> and returns the logits of its last <paramref name="logitsRows"/> rows, row-major
    /// ([<paramref name="logitsRows"/>, <see cref="VocabSize"/>]): every row computed as a prompt row of the pass it runs in (#1972, perplexity and
    /// logits parity through the prompt path). The returned memory is reused by the next call.
    /// </summary>
    /// <param name="tokens">The tokens to append.</param>
    /// <param name="logitsRows">Rows at the end of <paramref name="tokens"/> whose logits are returned: 1 .. <see cref="MaxLogitsRows"/>, at most the token count.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="logitsRows"/> is out of range.</exception>
    /// <exception cref="NotSupportedException">An encoder-decoder session (its first call takes the source sequence).</exception>
    /// <exception cref="InvalidOperationException">The tokens do not fit the remaining context.</exception>
    public ReadOnlyMemory<float> ProcessRows(ReadOnlySpan<int> tokens, int logitsRows)
    {
        if (logitsRows < 1 || logitsRows > _maxLogitsRows || logitsRows > tokens.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(logitsRows), logitsRows, $"1 .. {Math.Min(_maxLogitsRows, tokens.Length)} rows of logits.");
        }

        if (_encoder is not null)
        {
            throw new NotSupportedException("An encoder-decoder session returns the logits of its last row only.");
        }

        if (logitsRows == 1)
        {
            return Process(tokens);
        }

        if (_outputRows is null)
        {
            throw new NotSupportedException("The session's graph has no output-rows input: it returns the logits of the last row only.");
        }

        TokenEmbeddingRows.Check(tokens, EmbeddingRows, nameof(tokens));
        if (_wrapRows == 0 && Position + tokens.Length > ContextLength)
        {
            throw new InvalidOperationException($"Context full ({Position} + {tokens.Length} > {ContextLength}).");
        }

        if (_rowLogits.Length < logitsRows * VocabSize)
        {
            _rowLogits = new float[_maxLogitsRows * VocabSize];
        }

        // Passes of up to MaxBatchTokens rows; each returns the logits of its rows among the last logitsRows of the tokens.
        int firstRow = tokens.Length - logitsRows;
        int at = 0;
        while (at < tokens.Length)
        {
            int n = Math.Min(tokens.Length - at, _maxTokens);
            int rows = Math.Max(0, at + n - Math.Max(at, firstRow));
            MakeRoom(n);
            RunChunk(tokens.Slice(at, n), rows, rows == 0 ? default : _rowLogits.AsSpan((at + n - rows - firstRow) * VocabSize, rows * VocabSize));
            at += n;
        }

        return _rowLogits.AsMemory(0, logitsRows * VocabSize);
    }

    /// <summary>
    /// Encoder-decoder sessions: buffers part of the source sequence of a new context; the next <see cref="Process(ReadOnlySpan{int})"/>
    /// encodes the buffered tokens followed by its own (prompts fed in chunks).
    /// </summary>
    /// <exception cref="InvalidOperationException">The session is not encoder-decoder or its decoder has already started.</exception>
    internal void AppendSource(ReadOnlySpan<int> tokens)
    {
        if (_encoder is null || Position != 0)
        {
            throw new InvalidOperationException("Source tokens can only be added to a new context of an encoder-decoder model.");
        }

        TokenEmbeddingRows.Check(tokens, _sourceRows, nameof(tokens));
        _pendingSource.AddRange(tokens);
    }

    /// <summary>Runs the encoder over the buffered source tokens plus <paramref name="tokens"/> and keeps its output for the decoder.</summary>
    private void Encode(ReadOnlySpan<int> tokens)
    {
        var encoder = _encoder!;
        int[] source = [.. _pendingSource, .. tokens];
        _pendingSource.Clear();
        if (source.Length > MaxSourceTokens)
        {
            throw new InvalidOperationException($"Source sequence too long ({source.Length} > {MaxSourceTokens} tokens).");
        }

        var graph = encoder.Graph;
        encoder.SetInput(graph.Input(InputRole.TokenIds), source.AsSpan());
        if (graph.TryInput(InputRole.Positions) is { } positions)
        {
            encoder.SetInput<int>(positions, Enumerable.Range(0, source.Length).ToArray());
        }

        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = source.Length;
        encoder.Run(run);
        int hidden = (int)_encoderOutputInput!.Shape[-1].Fixed;
        if (_encoded.Length < source.Length * hidden)
        {
            _encoded = new float[MaxSourceTokens * hidden];
        }

        encoder.GetOutput<float>(WellKnown.EncoderOutput, _encoded.AsSpan(0, source.Length * hidden));
        _encodedRows = source.Length;
    }

    /// <summary>The logits of the last processed row (the buffer returned by <see cref="Process(ReadOnlySpan{int})"/>).</summary>
    public float[] Logits => _logits;

    /// <summary>True when the compiled graph has a device sampling head (see <see cref="ProcessSampled(ReadOnlySpan{int}, SamplingRow)"/>).</summary>
    internal bool SamplesOnDevice => _samplingParams is not null;

    /// <summary>
    /// Like <see cref="Process(ReadOnlySpan{int})"/>, but chooses the next token on the device with <paramref name="sampling"/> and
    /// downloads only it (and its log-probability when asked for) instead of the logits; <see cref="Logits"/> is not updated.
    /// </summary>
    internal (int Token, float Logprob) ProcessSampled(ReadOnlySpan<int> tokens, SamplingRow sampling)
    {
        _sampleRow = sampling;
        try
        {
            Process(tokens);
        }
        finally
        {
            _sampleRow = null;
        }

        return Sampled();
    }

    /// <summary>Multimodal form of <see cref="ProcessSampled(ReadOnlySpan{int}, SamplingRow)"/>.</summary>
    internal (int Token, float Logprob) ProcessSampled(MultimodalPrompt prompt, IReadOnlyList<float[]> imageEmbeddings, SamplingRow sampling)
    {
        _sampleRow = sampling;
        try
        {
            Process(prompt, imageEmbeddings);
        }
        finally
        {
            _sampleRow = null;
        }

        return Sampled();
    }

    /// <summary>The token the device chose for the last row and its log-probability.</summary>
    /// <exception cref="InvalidLogitsException">The row had no finite logit (the device reports -1).</exception>
    private (int Token, float Logprob) Sampled()
        => _sampledToken[0] >= 0 ? (_sampledToken[0], _sampledLogprob[0]) : throw new InvalidLogitsException();

    /// <summary>One pass over <paramref name="tokens"/>; the logits of its last <paramref name="logitsRows"/> rows (0: none) go to <paramref name="logits"/>.</summary>
    private void RunChunk(ReadOnlySpan<int> tokens, int logitsRows, Span<float> logits)
    {
        int T = tokens.Length;
        _compiled.SetInput(_tokens, tokens);
        if (_positions is not null)
        {
            if (_posBuf.Length < T * _posAxes)
            {
                _posBuf = new int[_maxTokens * _posAxes];
            }

            for (int t = 0; t < T; t++)
            {
                for (int a = 0; a < _posAxes; a++)
                {
                    // Text tokens use the same position on the leading axes (M-RoPE: temporal/height/width), extra axes 0.
                    _posBuf[t * _posAxes + a] = a < _textPositionAxes ? RopePosition + t : 0;
                }
            }

            _compiled.SetInput<int>(_positions, _posBuf.AsSpan(0, T * _posAxes));
        }
        if (SupportsEmbeddings)
        {
            // Pure text rows: no media embeddings selected.
            EnsureEmbeddingBuffers();
            _embBuf.AsSpan(0, T * _hidden).Clear();
            _maskBuf.AsSpan(0, T).Clear();
            _compiled.SetInput<float>(_embeddings!, _embBuf.AsSpan(0, T * _hidden));
            _compiled.SetInput<float>(_embeddingMask!, _maskBuf.AsSpan(0, T));
        }

        if (_mediaWeightMask is not null)
        {
            // Text rows use the text weights.
            EnsureEmbeddingBuffers();
            _mediaBuf.AsSpan(0, T).Clear();
            _compiled.SetInput<float>(_mediaWeightMask, _mediaBuf.AsSpan(0, T));
        }
        Execute(T, logitsRows, logits);
        RopePosition += T;
    }

    private void EnsureEmbeddingBuffers()
    {
        if (_embBuf.Length < _maxTokens * _hidden)
        {
            _embBuf = new float[_maxTokens * _hidden];
        }

        if (_maskBuf.Length < _maxTokens)
        {
            _maskBuf = new float[_maxTokens];
        }

        if (_mediaBuf.Length < _maxTokens)
        {
            _mediaBuf = new float[_maxTokens];
        }
    }

    private void Execute(int T, bool wantLogits) => Execute(T, wantLogits ? 1 : 0, _logits);

    /// <summary>Runs one pass of <paramref name="T"/> rows; the logits of its last <paramref name="logitsRows"/> rows (0: none) go to <paramref name="logits"/>.</summary>
    private void Execute(int T, int logitsRows, Span<float> logits)
    {
        bool wantLogits = logitsRows > 0;
        int outRows = Math.Max(1, logitsRows);
        if (_steering is not null)
        {
            if (_steeringBuf.Length < T)
            {
                _steeringBuf = new float[_maxTokens];
            }

            _steeringBuf.AsSpan(0, T).Fill(SteeringScale);
            _compiled.SetInput<float>(_steering, _steeringBuf.AsSpan(0, T));
        }

        if (_outputRows is not null)
        {
            for (int r = 0; r < outRows; r++)
            {
                _outRow[r] = T - outRows + r;
            }

            if (_prunedRows is not null)
            {
                // The pruned layers compute the output rows (the last row, or the rows ProcessRows returns), or every row when the hidden states are read.
                _prunedRun[0] = 0;
                _prunedRun[1] = 0;
                _prunedRun[2] = T;
                _prunedRun[3] = Position;
                // A multimodal pass's lookahead entries (set by FillLookahead, cleared by SetLookahead below) select those of the pruned rows (#1326).
                _prunedRows.Set(_compiled, _run, _prunedRun, 1, _outRow.AsSpan(0, outRows), _positions is null ? [] : _posBuf.AsSpan(0, T * _posAxes), CaptureHidden,
                    lookahead: _lookahead is not null && _lookSet ? _lookBuf.AsSpan(0, T) : default);
            }

            _compiled.SetInput<int>(_outputRows, _outRow.AsSpan(0, outRows));
        }

        bool sample = wantLogits && _sampleRow is not null;
        if (_samplingParams is not null)
        {
            if (sample)
            {
                _sampleRow!.Value.WriteTo(_paramBuf);
            }
            else
            {
                // One skipped row per logits row (the parameters are [R, width]).
                if (_paramBuf.Length < outRows * SamplingRow.Width)
                {
                    _paramBuf = new int[_maxLogitsRows * SamplingRow.Width];
                }

                _paramBuf.AsSpan(0, outRows * SamplingRow.Width).Clear();
            }

            _compiled.SetInput<int>(_samplingParams, _paramBuf.AsSpan(0, (sample ? 1 : outRows) * SamplingRow.Width));
        }
        else if (sample)
        {
            throw new InvalidOperationException("This session was compiled without a device sampling head.");
        }

        _run.Symbols[WellKnown.TokenSymbol] = T;
        _run.Symbols["R"] = outRows;
        if (_lookahead is not null)
        {
            SetLookahead(T);
        }

        if (_sequenceRows is not null)
        {
            SetSequenceTables(T);
        }

        if (_encoderOutputInput is not null)
        {
            _compiled.SetInput<float>(_encoderOutputInput, _encoded.AsSpan(0, _encodedRows * (int)_encoderOutputInput.Shape[-1].Fixed));
            _run.Symbols[WellKnown.EncoderSymbol] = _encodedRows;
        }

        _run.Scalars[WellKnown.PastScalar] = Position;
        _run.SkipOutputs.Clear();
        if (sample || !wantLogits)
        {
            _run.SkipOutputs.Add("logits");
        }

        _compiled.Run(_run);
        Position += T;
        _highWater = Math.Max(_highWater, Position);
        if (sample)
        {
            _compiled.GetOutput<int>(SamplingHead.TokensOutput, _sampledToken);
            _compiled.GetOutput<float>(SamplingHead.LogprobsOutput, _sampledLogprob);
        }
        else if (wantLogits)
        {
            // 2,048 rows of a 262,144-token vocabulary are 2 GiB: more than one byte span holds (#2282).
            LogitsReadback.Read(_compiled, "logits", outRows, VocabSize, logits);
        }

        _lastHiddenLength = 0;
        if (CaptureHidden && _compiled.Graph.Outputs.TryGetValue("hidden", out var hidden))
        {
            int length = T * (int)hidden.Shape[-1].Fixed;
            if (_lastHidden.Length < length)
            {
                _lastHidden = new float[length];
            }

            _compiled.GetOutput<float>("hidden", _lastHidden.AsSpan(0, length));
            _lastHiddenLength = length;
        }
    }

    /// <summary>
    /// The <see cref="InputRole.AttentionLookahead"/> input: this pass's entries when <see cref="Process(MultimodalPrompt, IReadOnlyList{float[]})"/>
    /// set some (one per row), else a single ignored entry (no row looks ahead).
    /// </summary>
    private void SetLookahead(int T)
    {
        bool any = _lookSet && _lookBuf.AsSpan(0, T).ContainsAnyExcept(0);
        if (!any && _lookBuf.Length == 0)
        {
            _lookBuf = new int[1];
        }

        if (!any)
        {
            _lookBuf[0] = 0;
        }

        _compiled.SetInput<int>(_lookahead!, _lookBuf.AsSpan(0, any ? T : 1));
        _run.Symbols[WellKnown.LookaheadSymbol] = any ? T : 1;
        _lookSet = false;
    }

    /// <summary>
    /// The pass's rows of the image spans of <paramref name="prompt"/> see the rest of their span within the pass, or, with an explicit
    /// <see cref="MultimodalPrompt.Lookahead"/>, the rows it gives (clipped to the pass) (<see cref="InputRole.AttentionLookahead"/>; rows
    /// [<paramref name="start"/>, <paramref name="start"/> + <paramref name="T"/>)).
    /// </summary>
    private void FillLookahead(MultimodalPrompt prompt, int start, int T)
    {
        if (_lookBuf.Length < _maxTokens)
        {
            _lookBuf = new int[_maxTokens];
        }

        int end = start + T;
        for (int row = start; row < end; row++)
        {
            if (prompt.Lookahead is { } explicitRows)
            {
                _lookBuf[row - start] = Math.Clamp(explicitRows[row], 0, end - 1 - row);
                continue;
            }

            int img = prompt.ImageIndex[row];
            int last = row;
            while (img >= 0 && last + 1 < end && prompt.ImageIndex[last + 1] == img)
            {
                last++;
            }

            _lookBuf[row - start] = last - row;
        }

        _lookSet = true;
    }

    /// <summary>
    /// Rows of the multimodal pass starting at <paramref name="start"/>: up to the compiled maximum, ending before an image span (or a block of
    /// an explicit <see cref="MultimodalPrompt.Lookahead"/>) that would not fit whole when its rows attend to each other (an image span longer than a
    /// pass is split, its parts seeing within themselves).
    /// </summary>
    /// <exception cref="InvalidOperationException">A block of the explicit lookahead is longer than a pass.</exception>
    private int MultimodalPassRows(MultimodalPrompt prompt, int start)
    {
        int end = Math.Min(prompt.Length, start + _maxTokens);
        if (_lookahead is null || end == prompt.Length)
        {
            return end - start;
        }

        if (prompt.Lookahead is { } explicitRows)
        {
            // The first row of the pass whose block reaches past its end starts the block that does not fit.
            for (int row = start; row < end; row++)
            {
                if (row + explicitRows[row] >= end)
                {
                    int first = row;
                    while (first > start && first - 1 + explicitRows[first - 1] >= row)
                    {
                        first--;
                    }

                    if (first == start)
                    {
                        throw new InvalidOperationException(
                            $"The prompt's bidirectional block of rows [{start}, {row + explicitRows[row]}] does not fit a pass of {_maxTokens} rows; load the model with a larger MaxBatchTokens.");
                    }

                    return first - start;
                }
            }

            return end - start;
        }

        int img = prompt.ImageIndex[end - 1];
        if (img < 0 || prompt.ImageIndex[end] != img)
        {
            return end - start;
        }

        int firstRow = end - 1;
        while (firstRow > start && prompt.ImageIndex[firstRow - 1] == img)
        {
            firstRow--;
        }

        return firstRow > start ? firstRow - start : end - start;
    }

    /// <summary>
    /// One-slot paged form: the pass's rows are one run of slot 0 at cache positions [<see cref="Position"/>, <see cref="Position"/> + T)
    /// (<see cref="InputRole.SequenceRows"/>, <see cref="InputRole.SequenceRuns"/>; bidirectional attention sees up to the run's last row).
    /// </summary>
    private void SetSequenceTables(int T)
    {
        if (_rowBuf.Length < T * 4)
        {
            _rowBuf = new int[_maxTokens * 4];
        }

        for (int t = 0; t < T; t++)
        {
            _rowBuf[t * 4] = 0;
            _rowBuf[t * 4 + 1] = Position + t;
            _rowBuf[t * 4 + 2] = T;
            _rowBuf[t * 4 + 3] = 0;
        }

        _compiled.SetInput<int>(_sequenceRows!, _rowBuf.AsSpan(0, T * 4));
        _runBuf[0] = 0;
        _runBuf[1] = 0;
        _runBuf[2] = T;
        _runBuf[3] = Position;
        _compiled.SetInput<int>(_sequenceRuns!, _runBuf);
        if (_runEndRows is not null)
        {
            if (_runEndRowBuf.Length < T * 4)
            {
                _runEndRowBuf = new int[_maxTokens * 4];
            }

            _rowBuf.AsSpan(0, T * 4).CopyTo(_runEndRowBuf);
            for (int t = 0; t < T; t++)
            {
                _runEndRowBuf[t * 4 + 1] = Position + T - 1;
            }

            _compiled.SetInput<int>(_runEndRows, _runEndRowBuf.AsSpan(0, T * 4));
        }

        _run.Symbols[WellKnown.RunSymbol] = 1;
    }

    /// <summary>
    /// Feeds an assembled multimodal prompt (see <see cref="IMultimodalArchitecture"/>): text rows by token id, image rows
    /// from <paramref name="imageEmbeddings"/> (per image, [tokens, hidden] row-major, as produced by <see cref="VisionEncoder"/>).
    /// Requires a session on the <see cref="WellKnown.DecodeMultimodalGraph"/>. Returns the logits of the last row.
    /// </summary>
    internal float[] Process(MultimodalPrompt prompt, IReadOnlyList<float[]> imageEmbeddings)
    {
        if (!SupportsEmbeddings)
        {
            throw new InvalidOperationException($"This session's graph takes no embeddings; create it with CreateSession(\"{WellKnown.DecodeMultimodalGraph}\").");
        }

        if (prompt.Length == 0)
        {
            throw new ArgumentException("Empty prompt.");
        }

        if (prompt.PositionAxes != _posAxes)
        {
            throw new ArgumentException($"Prompt has {prompt.PositionAxes} position axes, the model uses {_posAxes}.");
        }

        // Image rows keep their placeholder id, which the graph gathers too (its embedding is then replaced).
        TokenEmbeddingRows.Check(prompt.Tokens, EmbeddingRows, nameof(prompt));

        if (_wrapRows == 0 && Position + prompt.Length > ContextLength)
        {
            throw new InvalidOperationException($"Context full ({Position} + {prompt.Length} > {ContextLength}).");
        }

        EnsureEmbeddingBuffers();
        if (_posBuf.Length < _maxTokens * _posAxes)
        {
            _posBuf = new int[_maxTokens * _posAxes];
        }

        if (_tokBuf.Length < _maxTokens)
        {
            _tokBuf = new int[_maxTokens];
        }

        var toks = _tokBuf;
        for (int start = 0, T; start < prompt.Length; start += T)
        {
            T = MultimodalPassRows(prompt, start);
            MakeRoom(T);
            for (int t = 0; t < T; t++)
            {
                int row = start + t;
                int img = prompt.ImageIndex[row];
                toks[t] = prompt.Tokens[row];
                var dst = _embBuf.AsSpan(t * _hidden, _hidden);
                if (img < 0)
                {
                    dst.Clear();
                    _maskBuf[t] = 0;
                    _mediaBuf[t] = prompt.MediaWeights?[row] == true ? 1 : 0;
                }
                else
                {
                    imageEmbeddings[img].AsSpan(prompt.ImageRow[row] * _hidden, _hidden).CopyTo(dst);
                    _maskBuf[t] = 1;
                    _mediaBuf[t] = prompt.MediaWeights?[row] ?? true ? 1 : 0;
                }
            }
            _compiled.SetInput(_tokens, toks.AsSpan(0, T));
            prompt.Positions.AsSpan(start * _posAxes, T * _posAxes).CopyTo(_posBuf);
            if (_positions is not null)
            {
                _compiled.SetInput<int>(_positions, _posBuf.AsSpan(0, T * _posAxes));
            }

            _compiled.SetInput<float>(_embeddings!, _embBuf.AsSpan(0, T * _hidden));
            _compiled.SetInput<float>(_embeddingMask!, _maskBuf.AsSpan(0, T));
            if (_mediaWeightMask is not null)
            {
                _compiled.SetInput<float>(_mediaWeightMask, _mediaBuf.AsSpan(0, T));
            }

            if (_lookahead is not null)
            {
                FillLookahead(prompt, start, T);
            }

            Execute(T, wantLogits: start + T == prompt.Length);
        }
        RopePosition = prompt.NextPosition;
        return _logits;
    }

    /// <summary>
    /// With <see cref="WrapsCachePositions"/>, moves the cache positions back by whole rings when a pass of <paramref name="rows"/> rows would run past
    /// the block table: position <c>p</c> and <c>p − k · ring</c> address the same ring rows, and the new position stays at least the window above 0,
    /// so every key a query of the pass sees keeps its row and its distance to the query.
    /// </summary>
    private void MakeRoom(int rows)
    {
        if (_wrapRows == 0 || Position + rows <= ContextLength)
        {
            return;
        }

        int back = (Position - _window) / _wrapRows * _wrapRows;
        if (back <= 0 || Position - back + rows > ContextLength)
        {
            throw new InvalidOperationException($"Context full ({Position} + {rows} > {ContextLength}, ring of {_wrapRows} rows).");
        }

        Position -= back;
    }

    /// <summary>Releases the device memory of the compiled graph.</summary>
    public void Dispose()
    {
        _compiled.Dispose();
        _encoder?.Dispose();
    }
}
