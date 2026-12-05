using System.Numerics;
using System.Runtime.InteropServices;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// MiniCPM-o 4.5's speech token generator (<see cref="MiniCpmoTtsAdapter"/>), following <c>MiniCPMO._generate_speech_non_streaming</c> and
/// <c>MiniCPMTTS.generate</c>: the condition rows of the spoken text's LLM tokens and the LLM's final hidden states at their positions (<see cref="Condition"/>),
/// then S3 tokens one by one until the end token (<see cref="SpeechTokens(ReadOnlySpan{int}, ReadOnlySpan{float}, SamplingOptions?, int?, CancellationToken, Action{float[]}?, IReadOnlyList{int}?)"/>,
/// sampled by <see cref="MiniCpmoTtsSampler"/>). Token2wav (<see cref="MiniCpmoToken2Wav"/>) turns <see cref="WithSilence"/> of the tokens into audio. The
/// streaming mode (<see cref="StreamSpeechTokens"/>, #1158) takes the text in chunks while the language model still generates it. One request runs at a time.
/// </summary>
internal sealed class MiniCpmoTts : ITaskClient
{
    private readonly TaskModel _model;
    private readonly LlmModel _llm;
    private readonly ITokenizer _tokenizer;
    private readonly int _audioBos;
    private readonly int _textEos;
    private readonly int _minTokens;
    private readonly int _maxTokens;
    private readonly bool _normalize;
    private readonly Lazy<Tables> _tables;
    private readonly Lock _gate = new();
    private InferenceSession? _session;

    /// <summary>The text tokens per chunk of the streaming mode (<c>MiniCPMO.streaming_generate</c>'s <c>generate_chunk_size</c>).</summary>
    public const int StreamingTextChunk = 10;

    /// <summary>The most speech tokens one text chunk generates in the streaming mode (<c>TTSStreamingGenerator.generate_with_buffer</c>'s <c>max_new_token</c>).</summary>
    public const int StreamingChunkMaxTokens = 500;

    /// <summary>
    /// The speech tokens a streaming chunk may generate per text token (0.64 s of speech) before <see cref="StreamingChunkAllowance"/>; see
    /// <see cref="StreamingChunkLimit"/>.
    /// </summary>
    public const int StreamingTokensPerTextToken = 16;

    /// <summary>The speech tokens a streaming chunk may generate beyond <see cref="StreamingTokensPerTextToken"/> per text token (4 s: the catch-up and tail of the last chunk).</summary>
    public const int StreamingChunkAllowance = 100;
    private bool _disposed;

    /// <summary>Creates the generator; nothing is compiled until the first request.</summary>
    /// <param name="model">A loaded MiniCPM-o TTS model.</param>
    public MiniCpmoTts(TaskModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        _model = model;
        _llm = new LlmModel(model, leaveOpen: true);
        _tokenizer = _llm.Tokenizer;
        var text = model.Description.Component(MiniCpmoTtsAdapter.TextModelRole);
        _audioBos = text.ConfigValue("audioBos", 151687);
        _textEos = text.ConfigValue("textEos", 151692);
        EndToken = text.ConfigValue("endToken", 6561);
        LlmHiddenSize = text.ConfigValue("llmHidden", 4096);
        _normalize = text.ConfigValue("normalizeHidden", true);
        _minTokens = text.ConfigValue("minTokens", 50);
        _maxTokens = text.ConfigValue("maxTokens", 2048);
        SilenceToken = text.ConfigValue("silenceToken", 4218);
        SilenceTokens = text.ConfigValue("silenceTokens", 3);
        DefaultSampling = new SamplingOptions
        {
            Temperature = (float)text.ConfigValue("temperature", 0.8), TopP = (float)text.ConfigValue("topP", 0.85), TopK = text.ConfigValue("topK", 25),
            RepetitionPenalty = (float)text.ConfigValue("repetitionPenalty", 1.05), RepetitionWindow = text.ConfigValue("repetitionWindow", 16),
        };
        Width = model.Definition.Property(WellKnown.EmbeddingLength, 768);
        _tables = new Lazy<Tables>(() => new Tables(model.Definition, Width, LlmHiddenSize));
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <summary>The release's sampling settings (<c>TTSSamplingParams</c>: temperature 0.8, top-p 0.85, top-k 25, repetition penalty 1.05 over 16 tokens).</summary>
    public SamplingOptions DefaultSampling { get; }

    /// <summary>The end token (the last code; generation stops on it and does not return it).</summary>
    public int EndToken { get; }

    /// <summary>The silence token MiniCPM-o puts before each turn's tokens for token2wav.</summary>
    public int SilenceToken { get; }

    /// <summary>How many silence tokens precede each turn's tokens.</summary>
    public int SilenceTokens { get; }

    /// <summary>The width of the LLM hidden states the projector takes.</summary>
    public int LlmHiddenSize { get; }

    /// <summary>The generator's width (one condition row).</summary>
    public int Width { get; }

    /// <summary>Whether <paramref name="model"/> is a MiniCPM-o TTS model.</summary>
    /// <param name="model">A loaded model.</param>
    public static bool Handles(TaskModel model)
        => model.Description.TryGetComponent(MiniCpmoTtsAdapter.TextModelRole, out var text) && text.ConfigValue("family", "") == MiniCpmoTtsAdapter.Family;

    /// <summary>The LLM tokens of a piece of text (no special tokens added; the TTS GGUF carries the LLM's tokenizer).</summary>
    /// <param name="text">The text.</param>
    public int[] TextTokens(string text) => _tokenizer.Encode(text, addSpecial: false, parseSpecial: true);

    /// <summary>
    /// The condition rows [T + 2, <see cref="Width"/>]: for each spoken token its text-embedding row plus the L2-normalized projection of the LLM's hidden state
    /// at its position (linear, ReLU, linear), then the text end row and the audio start row. A text chunk of the streaming mode that does not end the text has
    /// no text end row [T + 1, <see cref="Width"/>] (<c>TTSStreamingGenerator.generate_with_buffer</c>).
    /// </summary>
    /// <param name="textTokens">The spoken text's LLM tokens (T).</param>
    /// <param name="hidden">The LLM's final hidden states at those tokens' positions [T, <see cref="LlmHiddenSize"/>] (after the final norm).</param>
    /// <param name="textEnd">Whether the rows end the text (the text end row).</param>
    public float[] Condition(ReadOnlySpan<int> textTokens, ReadOnlySpan<float> hidden, bool textEnd = true)
    {
        if (hidden.Length != textTokens.Length * LlmHiddenSize)
        {
            throw new ArgumentException($"Expected {textTokens.Length} hidden states of width {LlmHiddenSize}, got {hidden.Length} values.", nameof(hidden));
        }

        var tables = _tables.Value;
        int t = textTokens.Length;
        int end = textEnd ? 1 : 0;
        var rows = new float[(t + end + 1) * Width];
        for (int i = 0; i < t; i++)
        {
            var row = rows.AsSpan(i * Width, Width);
            tables.TextEmbedding(textTokens[i], row);
            var projected = tables.Project(hidden.Slice(i * LlmHiddenSize, LlmHiddenSize));
            if (_normalize)
            {
                float norm = MathF.Sqrt(Dot(projected, projected));
                float scale = 1f / MathF.Max(norm, 1e-12f);
                for (int j = 0; j < projected.Length; j++)
                {
                    projected[j] *= scale;
                }
            }

            for (int j = 0; j < Width; j++)
            {
                row[j] += projected[j];
            }
        }

        if (textEnd)
        {
            tables.TextEmbedding(_textEos, rows.AsSpan(t * Width, Width));
        }

        tables.TextEmbedding(_audioBos, rows.AsSpan((t + end) * Width, Width));
        return rows;
    }

    /// <summary>The speech tokens of a spoken text (up to and excluding the end token): <see cref="Condition"/>, then <see cref="SpeechTokens(float[], SamplingOptions?, int?, CancellationToken, Action{float[]}?, IReadOnlyList{int}?, Action{int}?)"/>.</summary>
    /// <param name="textTokens">The spoken text's LLM tokens.</param>
    /// <param name="hidden">The LLM's final hidden states at those tokens' positions.</param>
    /// <param name="sampling">The sampling settings (default <see cref="DefaultSampling"/>; a temperature of zero is greedy).</param>
    /// <param name="maxTokens">The reference's <c>max_new_token</c> (default the release's 2048, bounded by the context).</param>
    /// <param name="cancellationToken">Stops generation between tokens.</param>
    /// <param name="observe">Receives each step's logits (before any processing), or <see langword="null"/>.</param>
    /// <param name="forced">Feeds these tokens instead of the chosen ones (teacher forcing), or <see langword="null"/>.</param>
    public int[] SpeechTokens(ReadOnlySpan<int> textTokens, ReadOnlySpan<float> hidden, SamplingOptions? sampling = null, int? maxTokens = null,
        CancellationToken cancellationToken = default, Action<float[]>? observe = null, IReadOnlyList<int>? forced = null)
        => SpeechTokens(Condition(textTokens, hidden), sampling, maxTokens, cancellationToken, observe, forced);

    /// <summary>
    /// The speech tokens of condition rows (up to and excluding the end token), as <c>MiniCPMTTS.generate</c>: the end token masked for the first
    /// <c>min_new_token</c> (50) steps; without an end token within <paramref name="maxTokens"/> steps the last step's token is dropped as the reference does.
    /// </summary>
    /// <param name="condition">The condition rows (<see cref="Condition"/>).</param>
    /// <param name="sampling">The sampling settings (default <see cref="DefaultSampling"/>; a temperature of zero is greedy).</param>
    /// <param name="maxTokens">The reference's <c>max_new_token</c> (default the release's 2048, bounded by the context).</param>
    /// <param name="cancellationToken">Stops generation between tokens.</param>
    /// <param name="observe">Receives each step's logits (before any processing), or <see langword="null"/>.</param>
    /// <param name="forced">Feeds these tokens instead of the chosen ones (teacher forcing; generation ends after them), or <see langword="null"/>.</param>
    /// <param name="produced">
    /// Receives the returned tokens as they are generated, for streaming (each one a step late: the last step's token is only certain once the next step is known),
    /// or <see langword="null"/>.
    /// </param>
    public int[] SpeechTokens(float[] condition, SamplingOptions? sampling = null, int? maxTokens = null, CancellationToken cancellationToken = default,
        Action<float[]>? observe = null, IReadOnlyList<int>? forced = null, Action<int>? produced = null)
    {
        ArgumentNullException.ThrowIfNull(condition);
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (condition.Length == 0 || condition.Length % Width != 0)
        {
            throw new ArgumentException($"The condition must be whole rows of width {Width}.", nameof(condition));
        }

        sampling ??= DefaultSampling;
        int rows = condition.Length / Width;
        lock (_gate)
        {
            var tables = _tables.Value;
            var session = _session ??= _llm.CreateSession(WellKnown.DecodeMultimodalGraph);
            session.Reset();
            int steps = Math.Min(maxTokens ?? _maxTokens, session.ContextLength - rows + 1);
            var sampler = new MiniCpmoTtsSampler(sampling, EndToken + 1);
            var logits = Process(session, condition, rows);
            var tokens = new List<int>();
            for (int step = 0; step < steps; step++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (forced is not null && step >= forced.Count)
                {
                    EmitLast(tokens, produced);
                    break;
                }

                observe?.Invoke((float[])logits.Clone());
                int token = sampler.Next(logits, tokens, EndToken, maskEnd: step < _minTokens);
                if (forced is not null)
                {
                    token = forced[step];
                }

                if (token == EndToken)
                {
                    EmitLast(tokens, produced);
                    return [.. tokens];
                }

                tokens.Add(token);
                if (tokens.Count >= 2)
                {
                    produced?.Invoke(tokens[^2]);
                }

                if (step + 1 < steps)
                {
                    logits = Process(session, tables.CodeEmbedding(token).ToArray(), 1);
                }
            }

            if (forced is null && tokens.Count == steps && tokens.Count > 0)
            {
                tokens.RemoveAt(tokens.Count - 1);   // generate returns new_tokens[:, 0:t] when it runs out of steps
            }
            else if (forced is null || tokens.Count < forced.Count)
            {
                EmitLast(tokens, produced);
            }

            return [.. tokens];
        }
    }

    /// <summary>
    /// The speech tokens of a text that arrives in chunks (MiniCPM-o's streaming mode, <c>TTSStreamingGenerator.generate_with_buffer</c> with the release's
    /// <c>full_attention</c>, #1158): each chunk's condition rows (<see cref="Condition"/>: the text end row on the last
    /// chunk, the audio start row on every one) continue the same context after the previous chunk's speech tokens, then tokens are generated until the end token
    /// (which is not fed: the next chunk follows the last speech token) or <paramref name="chunkMaxTokens"/>. No minimum length; the repetition penalty and the
    /// warpers look at the turn's tokens across chunks, and the turn's first token is drawn from the plain softmax, as the reference does. <paramref name="chunks"/>
    /// may block until the language model produced the next chunk; generation ends after the last chunk, when the chunks end, or when the context is full.
    /// </summary>
    /// <param name="chunks">The text chunks: the LLM tokens, their hidden states [T, <see cref="LlmHiddenSize"/>] and whether the chunk is the text's last.</param>
    /// <param name="sampling">The sampling settings (default <see cref="DefaultSampling"/>; a temperature of zero is greedy).</param>
    /// <param name="chunkMaxTokens">The most tokens per chunk (default <see cref="StreamingChunkLimit"/> of the chunk's text tokens).</param>
    /// <param name="cancellationToken">Stops generation between tokens.</param>
    /// <param name="observe">Receives each step's logits (before any processing), or <see langword="null"/>.</param>
    /// <param name="forced">Per chunk, feeds these tokens instead of the chosen ones and then ends the chunk (teacher forcing), or <see langword="null"/>.</param>
    /// <param name="produced">Receives each token as it is generated (each one is final at once), or <see langword="null"/>.</param>
    public int[] StreamSpeechTokens(IEnumerable<(int[] Tokens, float[] Hidden, bool Last)> chunks, SamplingOptions? sampling = null, int? chunkMaxTokens = null,
        CancellationToken cancellationToken = default, Action<float[]>? observe = null, IReadOnlyList<IReadOnlyList<int>>? forced = null, Action<int>? produced = null)
    {
        ArgumentNullException.ThrowIfNull(chunks);
        ObjectDisposedException.ThrowIf(_disposed, this);
        sampling ??= DefaultSampling;
        lock (_gate)
        {
            var tables = _tables.Value;
            var session = _session ??= _llm.CreateSession(WellKnown.DecodeMultimodalGraph);
            session.Reset();
            var sampler = new MiniCpmoTtsSampler(sampling, EndToken + 1);
            var tokens = new List<int>();
            int position = 0;   // the reference's text_start_pos
            int index = 0;
            foreach (var (text, hidden, last) in chunks)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var condition = Condition(text, hidden, textEnd: last);
                int rows = condition.Length / Width;
                if (session.Position + rows > session.ContextLength)
                {
                    break;
                }

                int maxPerChunk = chunkMaxTokens ?? StreamingChunkLimit(text.Length);
                var logits = Process(session, condition, rows, position);
                var chunkForced = forced is not null && index < forced.Count ? forced[index] : null;
                int generated = 0;
                for (int t = 0; t < maxPerChunk; t++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (t > 0)
                    {
                        if (session.Position >= session.ContextLength)
                        {
                            break;
                        }

                        logits = Process(session, tables.CodeEmbedding(tokens[^1]).ToArray(), 1, position + rows + t - 1);
                    }

                    observe?.Invoke((float[])logits.Clone());
                    int token = forced is not null
                        ? (chunkForced is not null && t < chunkForced.Count ? chunkForced[t] : EndToken)
                        : sampler.Next(logits, tokens, EndToken, maskEnd: false);
                    if (token == EndToken)
                    {
                        break;
                    }

                    tokens.Add(token);
                    generated++;
                    produced?.Invoke(token);
                }

                // As the reference counts it: a chunk that ran out of steps leaves its last token unfed, and the positions skip it.
                position += rows + generated;
                index++;
                if (last)
                {
                    break;
                }
            }

            return [.. tokens];
        }
    }

    /// <summary>
    /// The most speech tokens a streaming chunk of <paramref name="textTokens"/> text tokens generates by default (#1577): <see cref="StreamingTokensPerTextToken"/>
    /// per text token plus <see cref="StreamingChunkAllowance"/>, at most the reference's <see cref="StreamingChunkMaxTokens"/>. The reference bounds a chunk only by
    /// its 500 steps, so a sampled turn that misses its end token speaks up to 20 s of babble per chunk; the release's voice speaks about 4-13 tokens per text
    /// token (a 10-token chunk 41-131 tokens), so the bound (260 for 10 tokens) leaves the turn's speech alone and cuts such a chunk at about 10 s.
    /// </summary>
    /// <param name="textTokens">The chunk's text tokens (0 for a last chunk without text).</param>
    public static int StreamingChunkLimit(int textTokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(textTokens);
        return (int)Math.Min(StreamingChunkMaxTokens, (long)StreamingTokensPerTextToken * textTokens + StreamingChunkAllowance);
    }

    /// <summary>A turn's tokens as token2wav takes them: <see cref="SilenceTokens"/> silence tokens (0.04 s each) before the generated ones.</summary>
    /// <param name="tokens">The generated speech tokens.</param>
    public int[] WithSilence(IReadOnlyList<int> tokens)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        var all = new int[SilenceTokens + tokens.Count];
        all.AsSpan(0, SilenceTokens).Fill(SilenceToken);
        for (int i = 0; i < tokens.Count; i++)
        {
            all[SilenceTokens + i] = tokens[i];
        }

        return all;
    }

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null)
        {
            return null;
        }

        return serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : serviceType.IsInstanceOfType(_llm) ? _llm : null;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _session?.Dispose();
        }
    }

    private static void EmitLast(List<int> tokens, Action<int>? produced)
    {
        if (tokens.Count > 0)
        {
            produced?.Invoke(tokens[^1]);
        }
    }

    private static float[] Process(InferenceSession session, float[] rows, int count) => Process(session, rows, count, session.RopePosition);

    private static float[] Process(InferenceSession session, float[] rows, int count, int start)
    {
        var prompt = new MultimodalPrompt
        {
            Tokens = new int[count],
            ImageIndex = new int[count],
            ImageRow = [.. Enumerable.Range(0, count)],
            Positions = [.. Enumerable.Range(start, count)],
            PositionAxes = 1,
            NextPosition = start + count,
        };
        return session.Process(prompt, [rows]);
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var sum = Vector<float>.Zero;
        int i = 0;
        for (; i <= a.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            sum += new Vector<float>(a[i..]) * new Vector<float>(b[i..]);
        }

        float total = Vector.Sum(sum);
        for (; i < a.Length; i++)
        {
            total += a[i] * b[i];
        }

        return total;
    }

    /// <summary>The host-side tables: the code embedding (read once), the text embedding (rows read on demand) and the projector.</summary>
    private sealed class Tables
    {
        private readonly float[] _code;
        private readonly WeightInfo _text;
        private readonly float[] _w1;
        private readonly float[] _b1;
        private readonly float[] _w2;
        private readonly float[] _b2;
        private readonly int _width;
        private readonly int _llmWidth;
        private float[]? _textAll;

        public Tables(ModelDefinition definition, int width, int llmWidth)
        {
            var w = definition.Weights;
            _width = width;
            _llmWidth = llmWidth;
            _code = WeightValues.ReadFloats(w["token_embedding.weight"]);
            _text = w[MiniCpmoTtsAdapter.TextEmbeddingWeight];
            string p = MiniCpmoTtsAdapter.ProjectorPrefix;
            _w1 = WeightValues.ReadFloats(w[p + "linear1.weight"]);
            _b1 = WeightValues.ReadFloats(w[p + "linear1.bias"]);
            _w2 = WeightValues.ReadFloats(w[p + "linear2.weight"]);
            _b2 = WeightValues.ReadFloats(w[p + "linear2.bias"]);
        }

        public ReadOnlySpan<float> CodeEmbedding(int token) => _code.AsSpan(token * _width, _width);

        public void TextEmbedding(int token, Span<float> target)
        {
            if (_text.Type == Tensors.DataType.F32)
            {
                _text.Source.Read((long)token * _width * sizeof(float), MemoryMarshal.AsBytes(target));
                return;
            }

            _textAll ??= WeightValues.ReadFloats(_text);
            _textAll.AsSpan(token * _width, _width).CopyTo(target);
        }

        // projector_semantic: linear1 (LLM width → width), ReLU, linear2.
        public float[] Project(ReadOnlySpan<float> hidden)
        {
            var inner = Linear(_w1, _b1, hidden, _llmWidth);
            for (int i = 0; i < inner.Length; i++)
            {
                inner[i] = MathF.Max(inner[i], 0f);
            }

            return Linear(_w2, _b2, inner, _width);
        }

        private static float[] Linear(float[] weight, float[] bias, ReadOnlySpan<float> x, int inputs)
        {
            int outputs = weight.Length / inputs;
            var y = new float[outputs];
            for (int o = 0; o < outputs; o++)
            {
                y[o] = Dot(weight.AsSpan(o * inputs, inputs), x) + bias[o];
            }

            return y;
        }
    }
}
