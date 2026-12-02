using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// The <see cref="ISpeechConversation"/> of a Moshi model (<see cref="MoshiAdapter"/>), as the <c>moshi</c> package's <c>LMGen</c>: every 80 ms frame the user's 8 Mimi codes go into
/// the delayed token streams; the temporal transformer reads the sum of the embeddings of the 17 streams' current tokens (text, Moshi's 8 codebooks, the user's 8 codebooks; a stream
/// reads its initial token until its delay has passed) and predicts Moshi's text token; the depformer predicts Moshi's 8 codes from the transformer's output, each step from the
/// previous token (the text token first). The streams are read back undelayed, one frame behind: Moshi's frame <c>f</c> (text, semantic code, acoustic codes) is complete after step
/// <c>f + 1</c>. The user's audio is encoded with up to <see cref="EncodeContextFrames"/> frames of context before the new frames, Moshi's frames are decoded with up to
/// <see cref="DecodeContextFrames"/> (the codec graphs see whole windows, not streaming state).
/// </summary>
internal sealed class MoshiConversation : ISpeechConversation
{
    /// <summary>Frames of earlier audio the encoder sees before the frames it encodes.</summary>
    public const int EncodeContextFrames = 128;

    /// <summary>Frames of earlier codes the decoder sees before the frames it decodes (their audio is dropped).</summary>
    public const int DecodeContextFrames = 32;

    private readonly TaskModel _model;
    private readonly LlmModel _llm;
    private readonly int _textCard;
    private readonly int _card;
    private readonly int _audioStreams;
    private readonly int[] _delays;
    private readonly int _maxDelay;
    private readonly int _steps;
    private readonly int _textPadding;
    private readonly int _endOfTextPadding;
    private readonly SamplingOptions _audioDefaults;
    private readonly SamplingOptions _textDefaults;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly Lazy<Tables> _tables;
    private InferenceSession? _temporal;
    private CompiledModel[]? _depth;
    private CompiledModel? _encoder;
    private CompiledModel? _decoder;
    private bool _disposed;

    /// <summary>Creates the client; nothing is compiled until the first request.</summary>
    /// <param name="model">A loaded Moshi model.</param>
    public MoshiConversation(TaskModel model)
    {
        _model = model;
        _llm = LlmModel.FromTaskModel(model);
        var text = model.Description.Component(MoshiAdapter.TextModelRole);
        _textCard = text.ConfigValue("textCard", 32000);
        _card = text.ConfigValue("card", 2048);
        _audioStreams = text.ConfigValue("audioStreams", 16);
        _delays = [.. text.ConfigValue("delays", "").Split(',', StringSplitOptions.RemoveEmptyEntries).Select(v => int.Parse(v, System.Globalization.CultureInfo.InvariantCulture))];
        if (_delays.Length != _audioStreams + 1)
        {
            throw new InvalidDataException($"Moshi: {_delays.Length} stream delays for {_audioStreams + 1} streams.");
        }

        _maxDelay = _delays.Max();
        _textPadding = text.ConfigValue("textPaddingId", 3);
        _endOfTextPadding = text.ConfigValue("endOfTextPaddingId", 0);
        _steps = model.Description.Component(MoshiAdapter.DepthRole).ConfigValue("steps", 8);
        _audioDefaults = new SamplingOptions
        {
            Temperature = (float)text.ConfigValue("sampling.temperature", 0.8), TopK = (int)text.ConfigValue("sampling.top_k", 250.0), TopP = 1f, MinP = 0f, RepetitionPenalty = 1f,
        };
        _textDefaults = new SamplingOptions
        {
            Temperature = (float)text.ConfigValue("sampling.text_temperature", 0.7), TopK = (int)text.ConfigValue("sampling.text_top_k", 25.0), TopP = 1f, MinP = 0f,
            RepetitionPenalty = 1f,
        };
        var codec = model.Description.Component(MoshiAdapter.CodecDecoderRole);
        SampleRate = codec.ConfigValue(AudioCodecGraphs.SampleRateKey, 24000);
        FrameSamples = codec.ConfigValue(AudioCodecGraphs.SamplesPerFrameKey, 1920);
        _tables = new Lazy<Tables>(() => new Tables(model.Definition, _audioStreams));
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public int SampleRate { get; }

    /// <inheritdoc/>
    public int FrameSamples { get; }

    /// <summary>Whether <paramref name="model"/> is a Moshi model (<see cref="MoshiAdapter"/>).</summary>
    /// <param name="model">A loaded speech-to-speech model.</param>
    public static bool Handles(TaskModel model)
        => model.Description.TryGetComponent(MoshiAdapter.TextModelRole, out var text) && text.ConfigValue("family", "") == MoshiAdapter.Family
           && model.Description.TryGetComponent(MoshiAdapter.DepthRole, out _);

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
    public Task<SpeechConversationResult> RespondAsync(AudioBuffer input, SpeechConversationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(input);
        ObjectDisposedException.ThrowIf(_disposed, this);
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var samples = input.ToModelInput(SampleRate).Samples.ToArray();
            int frames = ((samples.Length + FrameSamples - 1) / FrameSamples) + ListenFrames(options);
            Array.Resize(ref samples, frames * FrameSamples);
            var conversation = Start(options);
            var codes = Encode(samples, 0, frames, cancellationToken);
            for (int f = 0; f < frames; f++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                conversation.Step(codes[f]);
            }

            var audio = new float[frames * FrameSamples];
            for (int start = 0; start < conversation.Frames.Count; start += MoshiAdapter.CodecMaxFrames - DecodeContextFrames)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int end = Math.Min(conversation.Frames.Count, start + MoshiAdapter.CodecMaxFrames - DecodeContextFrames);
                Decode(conversation.Frames, start, end).CopyTo(audio, start * FrameSamples);
            }

            var words = conversation.TakeWords();
            return new SpeechConversationResult(new AudioBuffer(audio, SampleRate), string.Concat(words.Select(w => w.Text)).Trim(), words);
        }, cancellationToken);
    }

    /// <inheritdoc/>
    public IAsyncEnumerable<SpeechConversationUpdate> ConverseAsync(IAsyncEnumerable<AudioBuffer> input, SpeechConversationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(input);
        ObjectDisposedException.ThrowIf(_disposed, this);
        return BackgroundCompute.StreamAsync(token => ConverseCoreAsync(input, options, token), cancellationToken);
    }

    private async IAsyncEnumerable<SpeechConversationUpdate> ConverseCoreAsync(IAsyncEnumerable<AudioBuffer> input, SpeechConversationOptions? options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            int chunk = Math.Max(1, options?.ChunkFrames ?? SpeechConversationOptions.Default.ChunkFrames);
            var conversation = Start(options);
            var samples = new List<float>();
            int stepped = 0;
            await foreach (var buffer in input.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                samples.AddRange(buffer.ToModelInput(SampleRate).Samples.Span);
                while (samples.Count / FrameSamples - stepped >= chunk)
                {
                    int count = samples.Count / FrameSamples - stepped;
                    var update = await Task.Run(() => Advance(conversation, samples, stepped, count, cancellationToken), cancellationToken).ConfigureAwait(false);
                    stepped += count;
                    if (update is not null)
                    {
                        yield return update;
                    }
                }
            }

            // The rest of the last frame and the silence the model listens to after the user.
            int total = ((samples.Count + FrameSamples - 1) / FrameSamples) + ListenFrames(options);
            samples.AddRange(new float[(total * FrameSamples) - samples.Count]);
            while (stepped < total)
            {
                int count = Math.Min(chunk, total - stepped);
                var update = await Task.Run(() => Advance(conversation, samples, stepped, count, cancellationToken), cancellationToken).ConfigureAwait(false);
                stepped += count;
                if (update is not null)
                {
                    yield return update;
                }
            }
        }
        finally
        {
            _gate.Release();
        }
    }

    // Encodes and steps frames [first, first + count) and decodes the frames Moshi completed since the last update.
    private SpeechConversationUpdate? Advance(Conversation conversation, List<float> samples, int first, int count, CancellationToken cancellationToken)
    {
        int context = Math.Min(EncodeContextFrames, first);
        var window = samples.GetRange((first - context) * FrameSamples, (context + count) * FrameSamples).ToArray();
        var codes = Encode(window, context, count, cancellationToken);
        foreach (var frame in codes)
        {
            cancellationToken.ThrowIfCancellationRequested();
            conversation.Step(frame);
        }

        int decoded = conversation.Decoded;
        int end = conversation.Frames.Count;
        if (end == decoded)
        {
            return null;
        }

        var audio = Decode(conversation.Frames, decoded, end);
        var time = FrameTime(decoded);
        conversation.Decoded = end;
        return new SpeechConversationUpdate(new AudioBuffer(audio, SampleRate), conversation.TakeWords(), time);
    }

    // The start of frame <paramref name="frame"/> on the conversation's timeline.
    private TimeSpan FrameTime(int frame) => TimeSpan.FromTicks((long)frame * FrameSamples * TimeSpan.TicksPerSecond / SampleRate);

    private int ListenFrames(SpeechConversationOptions? options)
        => (int)Math.Ceiling(Math.Max(0, (options ?? SpeechConversationOptions.Default).ListenAfter.TotalSeconds) * SampleRate / FrameSamples);

    /// <summary>Starts a conversation: a fresh temporal transformer state and the request's samplers.</summary>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="observe">Receives every step's text logits, the temporal transformer's output and the depformer's logits of each codebook, or <see langword="null"/>.</param>
    public Conversation Start(SpeechConversationOptions? options, Action<float[], float[], IReadOnlyList<float[]>>? observe = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var audio = Resolve(options?.AudioSampling, _audioDefaults, null);
        var text = Resolve(options?.TextSampling, _textDefaults, audio.Seed);
        _temporal ??= CreateSession();
        _temporal.Reset();
        _depth ??= [.. Enumerable.Range(0, _steps).Select(k => _model.CompileComponent(MoshiAdapter.DepthRole, MoshiDepformerGraph.GraphName(k)))];
        return new Conversation(this, new Sampler(text), new Sampler(audio), observe);
    }

    private static SamplingOptions Resolve(SamplingOptions? requested, SamplingOptions defaults, long? seed)
    {
        if (requested is null || requested with { Seed = null } == new SamplingOptions())
        {
            return defaults with { Seed = requested?.Seed ?? seed ?? defaults.Seed };
        }

        return requested with { RepetitionPenalty = 1f };
    }

    /// <summary>The Mimi codes of frames <c>[context, context + count)</c> of <paramref name="samples"/> (the frames before them are the encoder's context).</summary>
    /// <param name="samples">24 kHz samples, a whole number of frames.</param>
    /// <param name="context">The leading frames that are context only.</param>
    /// <param name="count">The frames to encode.</param>
    /// <param name="cancellationToken">Stops between encoder runs.</param>
    /// <returns>Per frame, the codes of the model's codebooks.</returns>
    public int[][] Encode(float[] samples, int context, int count, CancellationToken cancellationToken = default)
    {
        _encoder ??= _model.CompileComponent(MoshiAdapter.CodecEncoderRole, AudioCodecGraphs.EncodeGraph, null, cancellationToken);
        var result = new int[count][];
        int maxNew = MoshiAdapter.CodecMaxFrames - EncodeContextFrames;
        for (int done = 0; done < count; done += maxNew)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int first = context + done;
            int n = Math.Min(maxNew, count - done);
            int lead = Math.Min(EncodeContextFrames, first);
            int frames = lead + n;
            var segment = samples.AsSpan((first - lead) * FrameSamples, frames * FrameSamples).ToArray();
            _encoder.SetInput<float>(Input(_encoder, AudioCodecGraphs.AudioInput), segment);
            var encoder = _model.Description.Component(MoshiAdapter.CodecEncoderRole);
            int rows = segment.Length / encoder.ConfigValue(AudioCodecGraphs.PositionsDenominatorKey, 960);
            SetPositions(_encoder, rows);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = segment.Length;
            _encoder.Run(parameters);
            var codes = new int[frames];
            for (int f = 0; f < n; f++)
            {
                result[done + f] = new int[_steps];
            }

            for (int q = 0; q < _steps; q++)
            {
                _encoder.GetOutput<int>(AudioCodecGraphs.CodesName(q), codes);
                for (int f = 0; f < n; f++)
                {
                    result[done + f][q] = codes[lead + f];
                }
            }
        }

        return result;
    }

    /// <summary>Decodes Moshi's frames <c>[first, end)</c> (with up to <see cref="DecodeContextFrames"/> frames of context before them) to audio.</summary>
    /// <param name="frames">Moshi's frames (codes of its codebooks).</param>
    /// <param name="first">The first frame to decode.</param>
    /// <param name="end">The frame after the last.</param>
    public float[] Decode(IReadOnlyList<int[]> frames, int first, int end)
    {
        ArgumentNullException.ThrowIfNull(frames);
        _decoder ??= _model.CompileComponent(MoshiAdapter.CodecDecoderRole, AudioCodecGraphs.DecodeGraph);
        var component = _model.Description.Component(MoshiAdapter.CodecDecoderRole);
        int codebooks = component.ConfigValue(AudioCodecGraphs.CodebooksKey, 32);
        int context = Math.Min(DecodeContextFrames, first);
        int start = first - context;
        int count = end - start;
        var mask = new float[codebooks];
        mask.AsSpan(0, _steps).Fill(1f);
        _decoder.SetInput<float>(Input(_decoder, AudioCodecGraphs.MaskInput), mask);
        for (int q = 0; q < codebooks; q++)
        {
            var codes = new int[count];
            if (q < _steps)
            {
                for (int f = 0; f < count; f++)
                {
                    codes[f] = Math.Clamp(frames[start + f][q], 0, _card - 1);
                }
            }

            _decoder.SetInput<int>(Input(_decoder, AudioCodecGraphs.CodesName(q)), codes);
        }

        SetPositions(_decoder, count * component.ConfigValue(AudioCodecGraphs.PositionsNumeratorKey, 2));
        var parameters = new RunParameters();
        parameters.Symbols[WellKnown.TokenSymbol] = count;
        _decoder.Run(parameters);
        var samples = new float[count * FrameSamples];
        _decoder.GetOutput<float>(AudioCodecGraphs.AudioOutput, samples);
        return samples[(context * FrameSamples)..];
    }

    // The row positions and the single-sequence attention spans of the codec's transformer.
    private static void SetPositions(CompiledModel compiled, int rows)
    {
        var positions = new int[rows];
        var spans = new int[2 * rows];
        for (int i = 0; i < rows; i++)
        {
            positions[i] = i;
            spans[(2 * i) + 1] = rows;
        }

        compiled.SetInput<int>(Input(compiled, AudioCodecGraphs.PositionsInput), positions);
        compiled.SetInput<int>(Input(compiled, AudioCodecGraphs.SpansInput), spans);
    }

    private static Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.First(i => i.Input!.Name == name);

    private InferenceSession CreateSession()
    {
        var session = _llm.CreateSession(WellKnown.DecodeMultimodalGraph);
        session.CaptureHidden = true;
        return session;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _temporal?.Dispose();
        foreach (var depth in _depth ?? [])
        {
            depth.Dispose();
        }

        _encoder?.Dispose();
        _decoder?.Dispose();
        _gate.Dispose();
    }

    /// <summary>
    /// The state of one conversation: the delayed token streams (by position, as LMGen's cache), Moshi's completed frames and the text produced since the last
    /// <see cref="TakeWords"/>.
    /// </summary>
    internal sealed class Conversation
    {
        private const int Ungenerated = -2;
        private readonly MoshiConversation _owner;
        private readonly Sampler _text;
        private readonly Sampler _audio;
        private readonly Action<float[], float[], IReadOnlyList<float[]>>? _observe;
        private readonly List<int>[] _streams;
        private readonly List<int[]> _frames = [];
        private readonly List<SpeechConversationText> _words = [];
        private readonly StreamingDecoder _decoder;
        private int _offset;

        public Conversation(MoshiConversation owner, Sampler text, Sampler audio, Action<float[], float[], IReadOnlyList<float[]>>? observe)
        {
            _owner = owner;
            _text = text;
            _audio = audio;
            _observe = observe;
            _streams = [.. Enumerable.Range(0, owner._audioStreams + 1).Select(_ => new List<int>())];
            _decoder = new StreamingDecoder(owner._llm.Tokenizer, skipSpecial: true);
        }

        /// <summary>Moshi's completed frames: its codes of the frame (the text token is in <see cref="TextTokens"/>).</summary>
        public IReadOnlyList<int[]> Frames => _frames;

        /// <summary>Moshi's text token of each completed frame.</summary>
        public List<int> TextTokens { get; } = [];

        /// <summary>Forces the tokens of the next step instead of sampling them (teacher forcing in tests): the text token and Moshi's codes.</summary>
        public (int Text, int[] Audio)? Force { get; set; }

        /// <summary>The 17 input tokens of the last step.</summary>
        public int[]? LastInput { get; private set; }

        /// <summary>The frames of <see cref="Frames"/> already decoded to audio by a stream.</summary>
        public int Decoded { get; set; }

        /// <summary>The steps run so far.</summary>
        public int Offset => _offset;

        /// <summary>The text produced since the last call.</summary>
        public List<SpeechConversationText> TakeWords()
        {
            var words = _words.ToList();
            _words.Clear();
            return words;
        }

        /// <summary>The 17 input tokens of the next step (stream order: text, Moshi's codebooks, the user's) once the user's codes of the step are written.</summary>
        public int[] NextInput()
        {
            var input = new int[_streams.Length];
            for (int s = 0; s < _streams.Length; s++)
            {
                input[s] = _offset <= _owner._delays[s] ? (s == 0 ? _owner._textCard : _owner._card) : Read(s, _offset);
            }

            return input;
        }

        /// <summary>One step: writes the user's codes of the frame, runs the temporal transformer and the depformer, and completes Moshi's previous frame.</summary>
        /// <param name="user">The user's codes of the frame (one per Moshi codebook).</param>
        public void Step(int[] user)
        {
            var o = _owner;
            int moshiStreams = o._steps;
            for (int q = 0; q < moshiStreams; q++)
            {
                int s = 1 + moshiStreams + q;
                Write(s, _offset + o._delays[s], user[q]);
            }

            var input = NextInput();
            LastInput = input;
            var tables = o._tables.Value;
            int h = tables.Hidden;
            var row = new float[h];
            Add(row, tables.TextRow(input[0]));
            for (int s = 1; s < input.Length; s++)
            {
                Add(row, tables.AudioRow(s - 1, input[s]));
            }

            if (o._temporal!.RopePosition >= o._temporal.ContextLength)
            {
                throw new InvalidOperationException($"Moshi: the conversation reached the model's context of {o._temporal.ContextLength} frames.");
            }

            var textLogits = Process(o._temporal, row);
            var hidden = o._temporal.LastHidden[^h..].ToArray();
            var forced = Force;
            Force = null;
            int text = forced?.Text ?? Sample(_text, textLogits);
            var audio = new int[moshiStreams];
            var depthLogits = _observe is null ? null : new List<float[]>();
            var past = new float[o._depth![0].Graph.Outputs.Keys.Count(n => n.StartsWith("key.", StringComparison.Ordinal))][][];
            int previous = text;
            for (int k = 0; k < moshiStreams; k++)
            {
                var logits = Depth(k, hidden, previous, past);
                depthLogits?.Add(logits);
                audio[k] = forced?.Audio[k] ?? Sample(_audio, logits);
                previous = audio[k];
            }

            _observe?.Invoke(textLogits, hidden, depthLogits!);
            _offset++;
            Write(0, _offset, text);
            for (int k = 0; k < moshiStreams; k++)
            {
                Write(1 + k, _offset, audio[k]);
            }

            if (_offset <= o._maxDelay)
            {
                return;
            }

            int position = _offset - o._maxDelay;
            int token = Read(0, position + o._delays[0]);
            var codes = new int[moshiStreams];
            for (int k = 0; k < moshiStreams; k++)
            {
                codes[k] = Read(1 + k, position + o._delays[1 + k]);
            }

            var time = o.FrameTime(_frames.Count);
            _frames.Add(codes);
            TextTokens.Add(token);
            if (token != o._textPadding && token != o._endOfTextPadding && token < o._textCard)
            {
                string piece = _decoder.Push(token);
                if (piece.Length > 0)
                {
                    _words.Add(new SpeechConversationText(piece, time));
                }
            }
        }

        // The logits of depformer step k; past holds the keys and values of the frame's earlier steps per layer.
        private float[] Depth(int k, float[] hidden, int previous, float[][][] past)
        {
            var o = _owner;
            var graph = o._depth![k];
            graph.SetInput<float>(Input(graph, MoshiDepformerGraph.HiddenInput), hidden);
            graph.SetInput<int>(Input(graph, MoshiDepformerGraph.TokenInput), [previous]);
            graph.SetInput<int>(Input(graph, MoshiDepformerGraph.SpansInput), [0, k + 1]);
            for (int il = 0; il < past.Length; il++)
            {
                past[il] ??= new float[2][];
                if (k > 0)
                {
                    graph.SetInput<float>(Input(graph, MoshiDepformerGraph.PastKeys(il)), past[il][0]);
                    graph.SetInput<float>(Input(graph, MoshiDepformerGraph.PastValues(il)), past[il][1]);
                }
            }

            graph.Run(new RunParameters());
            var logits = new float[o._card];
            graph.GetOutput<float>(MoshiDepformerGraph.LogitsOutput, logits);
            for (int il = 0; il < past.Length; il++)
            {
                int width = (int)graph.Graph.Outputs[MoshiDepformerGraph.Keys(il)].Shape.Elements();
                var key = new float[width];
                var value = new float[width];
                graph.GetOutput<float>(MoshiDepformerGraph.Keys(il), key);
                graph.GetOutput<float>(MoshiDepformerGraph.Values(il), value);
                past[il][0] = [.. past[il][0] ?? [], .. key];
                past[il][1] = [.. past[il][1] ?? [], .. value];
            }

            return logits;
        }

        private static int Sample(Sampler sampler, float[] logits)
        {
            int token = sampler.Sample(logits);
            sampler.Accept(token);
            return token;
        }

        private int Read(int stream, int position)
        {
            var values = _streams[stream];
            return position < values.Count ? values[position] : Ungenerated;
        }

        private void Write(int stream, int position, int token)
        {
            var values = _streams[stream];
            while (values.Count <= position)
            {
                values.Add(Ungenerated);
            }

            values[position] = token;
        }

        private static float[] Process(InferenceSession session, float[] row)
        {
            var prompt = new MultimodalPrompt
            {
                Tokens = new int[1],
                ImageIndex = new int[1],
                ImageRow = [0],
                Positions = [session.RopePosition],
                PositionAxes = 1,
                NextPosition = session.RopePosition + 1,
            };
            return session.Process(prompt, [row]);
        }

        private static void Add(Span<float> target, ReadOnlySpan<float> values)
        {
            for (int i = 0; i < target.Length; i++)
            {
                target[i] += values[i];
            }
        }
    }

    /// <summary>The host-side embedding tables (rows read on demand from the model's weights).</summary>
    private sealed class Tables
    {
        private const string Prefix = MoshiAdapter.Architecture + ".";
        private readonly WeightInfo _text;
        private readonly WeightInfo[] _audio;

        public Tables(ModelDefinition definition, int streams)
        {
            var w = definition.Weights;
            _text = w[Prefix + "text_embedding.weight"];
            _audio = [.. Enumerable.Range(0, streams).Select(s => w[$"{Prefix}audio_embedding.{s}.weight"])];
            Hidden = (int)_text.Shape[1].Fixed;
        }

        public int Hidden { get; }

        public float[] TextRow(int token) => WeightConversions.ReadFloats(_text, (long)token * Hidden, Hidden);

        public float[] AudioRow(int stream, int token) => WeightConversions.ReadFloats(_audio[stream], (long)token * Hidden, Hidden);
    }
}
