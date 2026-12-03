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
/// sampled by <see cref="MiniCpmoTtsSampler"/>). Token2wav (<see cref="MiniCpmoToken2Wav"/>) turns <see cref="WithSilence"/> of the tokens into audio. One
/// request runs at a time.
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
    /// at its position (linear, ReLU, linear), then the text end row and the audio start row.
    /// </summary>
    /// <param name="textTokens">The spoken text's LLM tokens (T).</param>
    /// <param name="hidden">The LLM's final hidden states at those tokens' positions [T, <see cref="LlmHiddenSize"/>] (after the final norm).</param>
    public float[] Condition(ReadOnlySpan<int> textTokens, ReadOnlySpan<float> hidden)
    {
        if (hidden.Length != textTokens.Length * LlmHiddenSize)
        {
            throw new ArgumentException($"Expected {textTokens.Length} hidden states of width {LlmHiddenSize}, got {hidden.Length} values.", nameof(hidden));
        }

        var tables = _tables.Value;
        int t = textTokens.Length;
        var rows = new float[(t + 2) * Width];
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

        tables.TextEmbedding(_textEos, rows.AsSpan(t * Width, Width));
        tables.TextEmbedding(_audioBos, rows.AsSpan((t + 1) * Width, Width));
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

    private static float[] Process(InferenceSession session, float[] rows, int count)
    {
        var prompt = new MultimodalPrompt
        {
            Tokens = new int[count],
            ImageIndex = new int[count],
            ImageRow = [.. Enumerable.Range(0, count)],
            Positions = [.. Enumerable.Range(session.RopePosition, count)],
            PositionAxes = 1,
            NextPosition = session.RopePosition + count,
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
            _code = WeightConversions.ReadFloats(w["token_embedding.weight"]);
            _text = w[MiniCpmoTtsAdapter.TextEmbeddingWeight];
            string p = MiniCpmoTtsAdapter.ProjectorPrefix;
            _w1 = WeightConversions.ReadFloats(w[p + "linear1.weight"]);
            _b1 = WeightConversions.ReadFloats(w[p + "linear1.bias"]);
            _w2 = WeightConversions.ReadFloats(w[p + "linear2.weight"]);
            _b2 = WeightConversions.ReadFloats(w[p + "linear2.bias"]);
        }

        public ReadOnlySpan<float> CodeEmbedding(int token) => _code.AsSpan(token * _width, _width);

        public void TextEmbedding(int token, Span<float> target)
        {
            if (_text.Type == Tensors.DataType.F32)
            {
                _text.Source.Read((long)token * _width * sizeof(float), MemoryMarshal.AsBytes(target));
                return;
            }

            _textAll ??= WeightConversions.ReadFloats(_text);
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
