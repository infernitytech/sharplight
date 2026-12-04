using System.Numerics;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Qwen2.5-Omni's talker (<see cref="Qwen25OmniTalkerAdapter"/>), following <c>Qwen2_5OmniForConditionalGeneration.generate</c> and
/// <c>Qwen2_5OmniTalkerForConditionalGeneration</c>: <see cref="Input"/> lays out the thinker's hidden states and input embeddings as the talker's prompt and
/// reply rows; <see cref="Codes(Qwen25OmniTalkerInput, ReadOnlySpan{int}, int, SamplingOptions?, int?, CancellationToken, Action{float[]}?, IReadOnlyList{int}?, Action{int}?)"/> runs the prompt (the <c>codec_pad</c> / <c>codec_bos</c> embeddings added to its last two rows, the thinker's M-RoPE
/// positions) and then one step per code (the previous code's codec embedding plus the next reply row, positions continuing after the prompt's largest),
/// every row through <c>thinker_to_talker_proj</c> on the host, until <c>codec_pad</c> or <c>codec_end</c>. The codes go to token2wav
/// (<see cref="Qwen25OmniToken2Wav"/>). One request runs at a time.
/// </summary>
internal sealed class Qwen25OmniTalker : ITaskClient
{
    private readonly TaskModel _model;
    private readonly LlmModel _llm;
    private readonly int _codecMask;
    private readonly int _codecBos;
    private readonly int[] _textRows;
    private readonly Dictionary<string, int> _voiceBos;
    private readonly Lazy<Tables> _tables;
    private readonly Lock _gate = new();
    private InferenceSession? _session;
    private bool _disposed;

    /// <summary>Creates the talker; nothing is compiled until the first request.</summary>
    /// <param name="model">A loaded Qwen2.5-Omni talker.</param>
    public Qwen25OmniTalker(TaskModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        _model = model;
        _llm = new LlmModel(model, leaveOpen: true);
        var text = model.Description.Component(Qwen25OmniTalkerAdapter.TextModelRole);
        EmbeddingSize = text.ConfigValue("embeddingSize", 2048);
        CodecPad = text.ConfigValue("codecPad", 8292);
        _codecBos = text.ConfigValue("codecBos", 8293);
        CodecEnd = text.ConfigValue("codecEos", 8294);
        _codecMask = text.ConfigValue("codecMask", 8296);
        TextEos = text.ConfigValue("textEos", 151861);
        TextPad = text.ConfigValue("textPad", 151859);
        _textRows = Ints(text.ConfigValue("textRows", ""));
        var voices = text.ConfigValue("voices", "").Split(',', StringSplitOptions.RemoveEmptyEntries);
        var bos = Ints(text.ConfigValue("voiceBos", ""));
        if (voices.Length != bos.Length)
        {
            throw new InvalidDataException($"The talker lists {voices.Length} voices and {bos.Length} text bos ids.");
        }

        Voices = voices;
        _voiceBos = voices.Zip(bos).ToDictionary(p => p.First, p => p.Second, StringComparer.Ordinal);
        MaxCodes = text.ConfigValue("maxCodes", 4096);
        DefaultSampling = new SamplingOptions
        {
            Temperature = (float)text.ConfigValue("temperature", 0.9), TopK = text.ConfigValue("topK", 40), TopP = (float)text.ConfigValue("topP", 0.8),
            MinP = 0f, RepetitionPenalty = (float)text.ConfigValue("repetitionPenalty", 1.05),
        };
        Width = model.Definition.Property(WellKnown.EmbeddingLength, 896);
        _tables = new Lazy<Tables>(() => new Tables(model.Definition, Width, EmbeddingSize, _textRows));
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <summary>The release's sampling settings (<c>generate</c>'s talker defaults: temperature 0.9, top-k 40, top-p 0.8, repetition penalty 1.05).</summary>
    public SamplingOptions DefaultSampling { get; }

    /// <summary>The voices of <c>spk_dict.pt</c> (Chelsie, Ethan in the releases); each has its own text bos row.</summary>
    public IReadOnlyList<string> Voices { get; }

    /// <summary><c>codec_pad</c>: an end of the codes (generate's eos ids are <c>codec_pad</c> and <see cref="CodecEnd"/>).</summary>
    public int CodecPad { get; }

    /// <summary><c>codec_end</c>: the other end of the codes.</summary>
    public int CodecEnd { get; }

    /// <summary>The thinker's text eos id (its embedding is the reply row after the last reply token).</summary>
    public int TextEos { get; }

    /// <summary>The thinker's text pad id (its embedding is every later reply row).</summary>
    public int TextPad { get; }

    /// <summary>The most codes of one generation (generate's <c>talker_max_new_tokens</c>, 4096).</summary>
    public int MaxCodes { get; }

    /// <summary>The width of the input rows (the thinker's hidden size, <c>embedding_size</c>).</summary>
    public int EmbeddingSize { get; }

    /// <summary>The talker decoder's width.</summary>
    public int Width { get; }

    /// <summary>
    /// <paramref name="sampling"/> restricted to the codes a decoder with <paramref name="codebookSize"/> codes takes, plus the ends (<see cref="CodecPad"/>,
    /// <see cref="CodecEnd"/>): the talker's head is wider than token2wav's codebook (8448 vs 8192 in the releases), and a code in between would fail the
    /// decoder (#1503: random-weight models pick them; the releases' own talkers practically never do).
    /// </summary>
    /// <param name="sampling">The sampling settings.</param>
    /// <param name="codebookSize">The decoder's codebook size (<see cref="Qwen25OmniToken2Wav.CodebookSize"/>).</param>
    public SamplingOptions DecodableOnly(SamplingOptions sampling, int codebookSize)
    {
        ArgumentNullException.ThrowIfNull(sampling);
        long vocabulary = _model.Definition.Weights[Qwen25OmniTalkerAdapter.Prefix + "codec_embedding.weight"].Shape[0].Fixed;
        if (codebookSize >= vocabulary)
        {
            return sampling;
        }

        var bias = new Dictionary<int, float>(sampling.LogitBias ?? new Dictionary<int, float>());
        for (int code = Math.Max(codebookSize, 0); code < vocabulary; code++)
        {
            if (code != CodecPad && code != CodecEnd)
            {
                bias[code] = float.NegativeInfinity;
            }
        }

        return sampling with { LogitBias = bias };
    }

    /// <summary>Whether <paramref name="model"/> is a Qwen2.5-Omni talker.</summary>
    /// <param name="model">A loaded model.</param>
    public static bool Handles(TaskModel model)
        => model.Description.TryGetComponent(Qwen25OmniTalkerAdapter.TextModelRole, out var text) && text.ConfigValue("family", "") == Qwen25OmniTalkerAdapter.Family;

    /// <summary>The text bos id of a voice (<c>spk_dict.pt</c>'s <c>bos_token</c>).</summary>
    /// <param name="voice">One of <see cref="Voices"/>.</param>
    /// <exception cref="ArgumentException">The voice is unknown.</exception>
    public int VoiceBos(string voice)
        => _voiceBos.TryGetValue(voice, out int id) ? id : throw new ArgumentException($"Unknown voice '{voice}' (the talker has {string.Join(", ", Voices)}).", nameof(voice));

    /// <summary>The thinker's input embedding row of one of the talker's text ids (a voice's bos, <see cref="TextEos"/>, <see cref="TextPad"/>).</summary>
    /// <param name="id">The text id.</param>
    /// <exception cref="ArgumentException">The talker carries no row for <paramref name="id"/>.</exception>
    public float[] TextRow(int id)
    {
        int index = Array.IndexOf(_textRows, id);
        if (index < 0)
        {
            throw new ArgumentException($"The talker carries no text row for id {id} (it has {string.Join(", ", _textRows)}).", nameof(id));
        }

        return _tables.Value.TextRow(index).ToArray();
    }

    /// <summary>
    /// The talker's rows for a thinker turn, as <c>generate</c> builds them: prompt row i = hidden[i] + embeddings[i] for the P prompt tokens, the voice's
    /// text bos embedding, then reply row 0; the reply rows after it, the text eos and the text pad embeddings follow as the decode steps' rows.
    /// </summary>
    /// <param name="hidden">
    /// The thinker's final hidden states (after its final norm) [P + N, <see cref="EmbeddingSize"/>]: the P prompt rows, then one row per reply token the thinker
    /// was fed (its generated tokens except the last one, which is usually its end token), N ≥ 1.
    /// </param>
    /// <param name="embeddings">The thinker's input embeddings of the same rows, with the audio / image / video rows zeroed.</param>
    /// <param name="promptRows">P.</param>
    /// <param name="voice">One of <see cref="Voices"/>.</param>
    public Qwen25OmniTalkerInput Input(ReadOnlySpan<float> hidden, ReadOnlySpan<float> embeddings, int promptRows, string voice)
    {
        int e = EmbeddingSize;
        if (hidden.Length != embeddings.Length || hidden.Length % e != 0)
        {
            throw new ArgumentException($"The hidden states and embeddings must be the same whole rows of width {e}.", nameof(embeddings));
        }

        int rows = hidden.Length / e;
        int reply = rows - promptRows;
        if (promptRows < 1 || reply < 1)
        {
            throw new ArgumentException($"Expected {promptRows} prompt rows and at least one reply row, got {rows} rows.", nameof(promptRows));
        }

        var prompt = new float[(promptRows + 2) * e];
        for (int i = 0; i < promptRows; i++)
        {
            AddRows(prompt.AsSpan(i * e, e), hidden.Slice(i * e, e), embeddings.Slice(i * e, e));
        }

        TextRow(VoiceBos(voice)).CopyTo(prompt.AsSpan(promptRows * e, e));
        AddRows(prompt.AsSpan((promptRows + 1) * e, e), hidden.Slice(promptRows * e, e), embeddings.Slice(promptRows * e, e));
        var steps = new float[(reply + 1) * e];
        for (int i = 1; i < reply; i++)
        {
            AddRows(steps.AsSpan((i - 1) * e, e), hidden.Slice((promptRows + i) * e, e), embeddings.Slice((promptRows + i) * e, e));
        }

        TextRow(TextEos).CopyTo(steps.AsSpan((reply - 1) * e, e));
        TextRow(TextPad).CopyTo(steps.AsSpan(reply * e, e));
        return new Qwen25OmniTalkerInput(prompt, steps);
    }

    /// <summary>
    /// The codec codes of a turn (up to and excluding the first <see cref="CodecPad"/> / <see cref="CodecEnd"/>), as <c>generate</c> runs the talker: transformers'
    /// repetition penalty over the prompt's codec ids (<c>codec_mask</c> per prompt row, then <c>codec_pad</c>, <c>codec_bos</c>) and the codes so far,
    /// <c>codec_bos</c> suppressed, then temperature, top-k and top-p.
    /// </summary>
    /// <param name="input">The prompt and reply rows (<see cref="Input"/>).</param>
    /// <param name="positions">
    /// The prompt rows' M-RoPE positions [P + 2, axes] (axes 3: temporal, height, width as <c>get_rope_index</c> gives them for the thinker's prompt ids, the
    /// bos and the first reply id; or 4), or empty for 0 .. P + 1 on every axis (a text-only prompt).
    /// </param>
    /// <param name="positionAxes">The columns of <paramref name="positions"/> (1, 3 or 4).</param>
    /// <param name="sampling">The sampling settings (default <see cref="DefaultSampling"/>; a temperature of zero is greedy).</param>
    /// <param name="maxCodes">The most codes (default <see cref="MaxCodes"/>, bounded by the context).</param>
    /// <param name="cancellationToken">Stops generation between codes.</param>
    /// <param name="observe">Receives each step's logits (before any processing), or <see langword="null"/>.</param>
    /// <param name="forced">Feeds these codes instead of the chosen ones (teacher forcing; generation ends after them, the step after the last is still
    /// observed), or <see langword="null"/>.</param>
    /// <param name="produced">Receives each code as soon as it is chosen (a streamed token2wav decode), or <see langword="null"/>.</param>
    public int[] Codes(Qwen25OmniTalkerInput input, ReadOnlySpan<int> positions = default, int positionAxes = 3, SamplingOptions? sampling = null, int? maxCodes = null,
        CancellationToken cancellationToken = default, Action<float[]>? observe = null, IReadOnlyList<int>? forced = null, Action<int>? produced = null)
    {
        ArgumentNullException.ThrowIfNull(input);
        int e = EmbeddingSize;
        if (input.Reply.Length == 0 || input.Reply.Length % e != 0)
        {
            throw new ArgumentException($"The prompt and reply rows must be whole, non-empty rows of width {e}.", nameof(input));
        }

        int replyRows = input.Reply.Length / e;
        return Codes(input.Prompt, step => input.Reply.AsMemory(Math.Min(step, replyRows - 1) * e, e), positions, positionAxes, sampling, maxCodes,
            cancellationToken, observe, forced, produced);
    }

    /// <summary>
    /// The codec codes of a turn whose reply rows come one per decode step (#1194: the talker follows the thinker while it still generates); otherwise as
    /// <see cref="Codes(Qwen25OmniTalkerInput, ReadOnlySpan{int}, int, SamplingOptions?, int?, CancellationToken, Action{float[]}?, IReadOnlyList{int}?, Action{int}?)"/>.
    /// </summary>
    /// <param name="prompt">The prompt rows [P + 2, <see cref="EmbeddingSize"/>] (<see cref="Qwen25OmniTalkerInput.Prompt"/>).</param>
    /// <param name="reply">
    /// The reply row of decode step k (k = 0, 1, ... in order, each asked once; <see cref="Qwen25OmniTalkerInput.Reply"/>'s row k, the pad row once they run out);
    /// may block until the row is there.
    /// </param>
    /// <param name="positions">The prompt rows' M-RoPE positions, or empty.</param>
    /// <param name="positionAxes">The columns of <paramref name="positions"/>.</param>
    /// <param name="sampling">The sampling settings.</param>
    /// <param name="maxCodes">The most codes.</param>
    /// <param name="cancellationToken">Stops generation between codes.</param>
    /// <param name="observe">Receives each step's logits, or <see langword="null"/>.</param>
    /// <param name="forced">Feeds these codes instead of the chosen ones, or <see langword="null"/>.</param>
    /// <param name="produced">Receives each code as soon as it is chosen, or <see langword="null"/>.</param>
    public int[] Codes(float[] prompt, Func<int, ReadOnlyMemory<float>> reply, ReadOnlySpan<int> positions = default, int positionAxes = 3, SamplingOptions? sampling = null,
        int? maxCodes = null, CancellationToken cancellationToken = default, Action<float[]>? observe = null, IReadOnlyList<int>? forced = null, Action<int>? produced = null)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(reply);
        ObjectDisposedException.ThrowIf(_disposed, this);
        int e = EmbeddingSize;
        if (prompt.Length == 0 || prompt.Length % e != 0)
        {
            throw new ArgumentException($"The prompt rows must be whole, non-empty rows of width {e}.", nameof(prompt));
        }

        int rows = prompt.Length / e;
        if (rows < 2)
        {
            throw new ArgumentException("The prompt needs at least its bos and first reply rows.", nameof(prompt));
        }

        var axes = PromptPositions(positions, positionAxes, rows);
        sampling ??= DefaultSampling;
        lock (_gate)
        {
            var tables = _tables.Value;
            var session = _session ??= _llm.CreateSession(WellKnown.DecodeMultimodalGraph);
            session.Reset();
            int steps = Math.Min(maxCodes ?? MaxCodes, session.ContextLength - rows);
            var sampler = new Sampler(sampling with
            {
                RepetitionWindow = rows + steps + 2,
                LogitBias = new Dictionary<int, float>(sampling.LogitBias ?? new Dictionary<int, float>()) { [_codecBos] = float.NegativeInfinity },
            });
            sampler.Accept(_codecMask);
            sampler.Accept(CodecPad);
            sampler.Accept(_codecBos);

            // generate: inputs_embeds[:, -2] += codec_pad embedding, inputs_embeds[:, -1] += codec_bos embedding, then thinker_to_talker_proj.
            var first = (float[])prompt.Clone();
            AddInPlace(first.AsSpan((rows - 2) * e, e), tables.CodecRow(CodecPad));
            AddInPlace(first.AsSpan((rows - 1) * e, e), tables.CodecRow(_codecBos));
            int next = axes.Max() + 1;
            var logits = Process(session, tables.Project(first, rows), rows, axes, next);
            var codes = new List<int>();
            var row = new float[e];
            for (int step = 0; step < steps; step++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                observe?.Invoke((float[])logits.Clone());
                if (forced is not null && step >= forced.Count)
                {
                    break;
                }

                int code = forced is not null ? forced[step] : sampler.Sample(logits);
                if (code == CodecPad || code == CodecEnd)
                {
                    break;
                }

                codes.Add(code);
                produced?.Invoke(code);
                sampler.Accept(code);
                if (step + 1 < steps)
                {
                    var replyRow = reply(step);
                    if (replyRow.Length != e)
                    {
                        throw new InvalidOperationException($"Reply row {step} has {replyRow.Length} values; the talker takes {e}.");
                    }

                    replyRow.Span.CopyTo(row);
                    AddInPlace(row, tables.CodecRow(code));
                    int position = session.RopePosition;
                    logits = Process(session, tables.Project(row, 1), 1, [position, position, position, position], position + 1);
                }
            }

            return [.. codes];
        }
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

    // The prompt positions as the decoder takes them (four axes; the fourth section is empty in the releases and gets the temporal position).
    private static int[] PromptPositions(ReadOnlySpan<int> positions, int axes, int rows)
    {
        const int Axes = DecoderHyperParameters.MRopeAxes;
        var result = new int[rows * Axes];
        if (positions.IsEmpty)
        {
            for (int r = 0; r < rows; r++)
            {
                result.AsSpan(r * Axes, Axes).Fill(r);
            }

            return result;
        }

        if (axes is not (1 or 3 or 4) || positions.Length != rows * axes)
        {
            throw new ArgumentException($"Expected [{rows}, 1 | 3 | 4] positions, got {positions.Length} values with {axes} axes.", nameof(positions));
        }

        for (int r = 0; r < rows; r++)
        {
            for (int a = 0; a < Axes; a++)
            {
                result[r * Axes + a] = positions[r * axes + (axes == 1 ? 0 : a < axes ? a : 0)];
            }
        }

        return result;
    }

    private static float[] Process(InferenceSession session, float[] rows, int count, int[] positions, int next)
    {
        var prompt = new MultimodalPrompt
        {
            Tokens = new int[count],
            ImageIndex = new int[count],
            ImageRow = [.. Enumerable.Range(0, count)],
            Positions = positions,
            PositionAxes = DecoderHyperParameters.MRopeAxes,
            NextPosition = next,
        };
        return session.Process(prompt, [rows]);
    }

    private static void AddRows(Span<float> target, ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        for (int i = 0; i < target.Length; i++)
        {
            target[i] = a[i] + b[i];
        }
    }

    private static void AddInPlace(Span<float> target, ReadOnlySpan<float> values)
    {
        for (int i = 0; i < target.Length; i++)
        {
            target[i] += values[i];
        }
    }

    private static int[] Ints(string list) => [.. list.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse)];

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

    /// <summary>The host-side tables: the projection (read once), the codec embedding (rows read on demand) and the text rows.</summary>
    private sealed class Tables
    {
        private readonly float[] _weight;
        private readonly float[] _bias;
        private readonly float[] _text;
        private readonly WeightInfo _codec;
        private readonly Dictionary<int, float[]> _codecRows = [];
        private readonly int _width;
        private readonly int _inputs;

        public Tables(ModelDefinition definition, int width, int inputs, int[] textRows)
        {
            var w = definition.Weights;
            string p = Qwen25OmniTalkerAdapter.Prefix;
            _width = width;
            _inputs = inputs;
            _weight = WeightConversions.ReadFloats(w[p + "projection.weight"]);
            _bias = WeightConversions.ReadFloats(w[p + "projection.bias"]);
            _text = WeightConversions.ReadFloats(w[p + "text_rows.weight"]);
            _codec = w[p + "codec_embedding.weight"];
            if (_weight.Length != width * inputs || _bias.Length != width || _text.Length != textRows.Length * inputs || _codec.Shape[1].Fixed != inputs)
            {
                throw new InvalidDataException($"The talker's host tables do not match its widths ({inputs} → {width}).");
            }
        }

        public ReadOnlySpan<float> TextRow(int index) => _text.AsSpan(index * _inputs, _inputs);

        public float[] CodecRow(int code)
        {
            lock (_codecRows)
            {
                if (!_codecRows.TryGetValue(code, out var row))
                {
                    row = WeightConversions.ReadFloats(_codec, (long)code * _inputs, _inputs);
                    _codecRows[code] = row;
                }

                return row;
            }
        }

        // thinker_to_talker_proj on every row: [rows, inputs] → [rows, width].
        public float[] Project(float[] x, int rows)
        {
            var y = new float[rows * _width];
            Parallel.For(0, rows * _width / 64 + 1, block =>
            {
                int end = Math.Min(rows * _width, (block + 1) * 64);
                for (int k = block * 64; k < end; k++)
                {
                    int r = k / _width;
                    int o = k % _width;
                    y[k] = Dot(_weight.AsSpan(o * _inputs, _inputs), x.AsSpan(r * _inputs, _inputs)) + _bias[o];
                }
            });
            return y;
        }
    }
}
