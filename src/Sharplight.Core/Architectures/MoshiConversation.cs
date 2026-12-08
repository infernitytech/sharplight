using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Architectures;

/// <summary>
/// The <see cref="ISpeechConversation"/> of a Moshi model (<see cref="MoshiAdapter"/>), as the <c>moshi</c> package's <c>LMGen</c>: every 80 ms frame the user's 8 Mimi codes go into
/// the delayed token streams; the temporal transformer reads the sum of the embeddings of the 17 streams' current tokens (text, Moshi's 8 codebooks, the user's 8 codebooks; a stream
/// reads its initial token until its delay has passed) and predicts Moshi's text token; the depformer predicts Moshi's 8 codes from the transformer's output, each step from the
/// previous token (the text token first). The streams are read back undelayed, one frame behind: Moshi's frame <c>f</c> (text, semantic code, acoustic codes) is complete after step
/// <c>f + 1</c>. The user's audio is encoded and Moshi's frames are decoded frame by frame by the streaming Mimi graphs (<see cref="MimiGraph.EncodeStepGraph"/>,
/// <see cref="MimiGraph.DecodeStepGraph"/>, the package's <c>mimi.streaming()</c>; #955); packages from before them encode with up to <see cref="EncodeContextFrames"/> frames of
/// context before the new frames and decode with up to <see cref="DecodeContextFrames"/>.
/// </summary>
internal sealed class MoshiConversation : ISpeechConversation
{
    /// <summary>Frames of earlier audio the encoder sees before the frames it encodes.</summary>
    public const int EncodeContextFrames = MoshiStreams.EncodeContextFrames;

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
    private readonly Lazy<MoshiStreams.Tables> _tables;
    private InferenceSession? _temporal;
    private CompiledModel[]? _depth;
    private CompiledModel? _encoder;
    private CompiledModel? _decoder;
    private MimiStepper? _encodeStep;
    private MimiStepper? _decodeStep;
    private bool _streamsCompiled;
    private bool _windowed;
    private bool _disposed;

    /// <summary>Creates the client; nothing is compiled until the first request.</summary>
    /// <param name="model">A loaded Moshi model.</param>
    public MoshiConversation(TaskModel model)
    {
        _model = model;
        _llm = new LlmModel(model, leaveOpen: true);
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
        _tables = new Lazy<MoshiStreams.Tables>(() => new MoshiStreams.Tables(model.Definition, _audioStreams));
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
            using var converted = input.ConvertTo(SampleRate, 1);
            var samples = converted.Samples.ToArray();
            int frames = ((samples.Length + FrameSamples - 1) / FrameSamples) + ListenFrames(options);
            Array.Resize(ref samples, frames * FrameSamples);
            var conversation = Start(options);
            var audio = new float[frames * FrameSamples];
            if (Streams(cancellationToken) is var (encoder, decoder))
            {
                for (int f = 0; f < frames; f++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    conversation.Step(encoder.Encode(samples.AsSpan(f * FrameSamples, FrameSamples), _steps));
                    for (; conversation.Decoded < conversation.Frames.Count; conversation.Decoded++)
                    {
                        decoder.Decode(conversation.Frames[conversation.Decoded], _card).CopyTo(audio, conversation.Decoded * FrameSamples);
                    }
                }
            }
            else
            {
                var codes = Encode(samples, 0, frames, cancellationToken);
                for (int f = 0; f < frames; f++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    conversation.Step(codes[f]);
                }

                for (int start = 0; start < conversation.Frames.Count; start += MoshiAdapter.CodecMaxFrames - DecodeContextFrames)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int end = Math.Min(conversation.Frames.Count, start + MoshiAdapter.CodecMaxFrames - DecodeContextFrames);
                    Decode(conversation.Frames, start, end).CopyTo(audio, start * FrameSamples);
                }
            }

            var words = conversation.TakeWords();
            return new SpeechConversationResult(AudioBuffer.CopyOf(audio, SampleRate, 1, _model.BufferPool), string.Concat(words.Select(w => w.Text)).Trim(), words);
        }, cancellationToken);
    }

    /// <inheritdoc/>
    public IAsyncEnumerable<SpeechConversationUpdate> RespondStreamingAsync(IAsyncEnumerable<AudioBuffer> input, SpeechConversationOptions? options = null,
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
            int chunk = Math.Max(1, options?.ChunkFrames ?? new SpeechConversationOptions().ChunkFrames);
            var conversation = Start(options);
            var samples = new List<float>();
            int stepped = 0;
            await foreach (var buffer in input.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                using (var converted = buffer.ConvertTo(SampleRate, 1))
                {
                    samples.AddRange(converted.Samples.Span);
                }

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
        var streams = Streams(cancellationToken);
        if (streams is var (encoder, _))
        {
            var frame = new float[FrameSamples];
            for (int f = first; f < first + count; f++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                samples.CopyTo(f * FrameSamples, frame, 0, FrameSamples);
                conversation.Step(encoder.Encode(frame, _steps));
            }
        }
        else
        {
            int context = Math.Min(EncodeContextFrames, first);
            var window = samples.GetRange((first - context) * FrameSamples, (context + count) * FrameSamples).ToArray();
            foreach (var frame in Encode(window, context, count, cancellationToken))
            {
                cancellationToken.ThrowIfCancellationRequested();
                conversation.Step(frame);
            }
        }

        int decoded = conversation.Decoded;
        int end = conversation.Frames.Count;
        if (end == decoded)
        {
            return null;
        }

        float[] audio;
        if (streams is var (_, decoder))
        {
            audio = new float[(end - decoded) * FrameSamples];
            for (int f = decoded; f < end; f++)
            {
                decoder.Decode(conversation.Frames[f], _card).CopyTo(audio, (f - decoded) * FrameSamples);
            }
        }
        else
        {
            audio = Decode(conversation.Frames, decoded, end);
        }

        var time = FrameTime(decoded);
        conversation.Decoded = end;
        return new SpeechConversationUpdate(AudioBuffer.CopyOf(audio, SampleRate, 1, _model.BufferPool), conversation.TakeWords(), time);
    }

    // The start of frame <paramref name="frame"/> on the conversation's timeline.
    private TimeSpan FrameTime(int frame) => TimeSpan.FromTicks((long)frame * FrameSamples * TimeSpan.TicksPerSecond / SampleRate);

    private int ListenFrames(SpeechConversationOptions? options)
        => (int)Math.Ceiling(Math.Max(0, (options ?? new SpeechConversationOptions()).ListenAfter.TotalSeconds) * SampleRate / FrameSamples);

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
        _windowed = WindowedCodec ?? DiagnosticSwitches.MoshiWindowedCodec;
        if (Streams(CancellationToken.None) is var (encoder, decoder))
        {
            encoder.Reset();
            decoder.Reset();
        }

        return new Conversation(this, new Sampler(text), new Sampler(audio), observe);
    }

    /// <summary>
    /// Whether this client uses the windowed Mimi graphs instead of the streaming ones; <see langword="null"/> (the default) follows <c>SHARPLIGHT_MOSHI_WINDOWED_CODEC</c>.
    /// Tests set it to measure both without changing the process-wide switch.
    /// </summary>
    internal bool? WindowedCodec { get; set; }

    /// <summary>
    /// The streaming Mimi encoder and decoder (compiled on first use), or <see langword="null"/> for packages from before them (or when
    /// <c>SHARPLIGHT_MOSHI_WINDOWED_CODEC</c> asked for the windowed codec runs when the conversation started).
    /// </summary>
    /// <param name="cancellationToken">Stops the first compilation.</param>
    internal (MimiStepper Encoder, MimiStepper Decoder)? Streams(CancellationToken cancellationToken)
    {
        if (_windowed)
        {
            return null;
        }

        if (!_streamsCompiled)
        {
            _encodeStep ??= MimiStepper.TryCreate(_model, MoshiAdapter.CodecEncoderRole, encoder: true, cancellationToken);
            _decodeStep ??= MimiStepper.TryCreate(_model, MoshiAdapter.CodecDecoderRole, encoder: false, cancellationToken);
            _streamsCompiled = true;
        }

        return _encodeStep is { } encoder && _decodeStep is { } decoder ? (encoder, decoder) : null;
    }

    /// <summary>The Mimi codes of <paramref name="frames"/> frames of <paramref name="samples"/> encoded as a new stream, frame by frame (<see cref="MimiGraph.EncodeStepGraph"/>).</summary>
    /// <param name="samples">24 kHz samples, at least <paramref name="frames"/> whole frames.</param>
    /// <param name="frames">The frames to encode.</param>
    /// <param name="cancellationToken">Stops between frames.</param>
    public int[][] EncodeStream(float[] samples, int frames, CancellationToken cancellationToken = default)
    {
        var (encoder, _) = Streams(cancellationToken) ?? throw new NotSupportedException("Moshi: the model has no streaming Mimi graphs.");
        encoder.Reset();
        var codes = new int[frames][];
        for (int f = 0; f < frames; f++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            codes[f] = encoder.Encode(samples.AsSpan(f * FrameSamples, FrameSamples), _steps);
        }

        return codes;
    }

    /// <summary>The audio of <paramref name="frames"/> decoded as a new stream, frame by frame (<see cref="MimiGraph.DecodeStepGraph"/>).</summary>
    /// <param name="frames">Codes per frame (of the model's codebooks).</param>
    public float[] DecodeStream(IReadOnlyList<int[]> frames)
    {
        ArgumentNullException.ThrowIfNull(frames);
        var (_, decoder) = Streams(CancellationToken.None) ?? throw new NotSupportedException("Moshi: the model has no streaming Mimi graphs.");
        decoder.Reset();
        var audio = new float[frames.Count * FrameSamples];
        for (int f = 0; f < frames.Count; f++)
        {
            decoder.Decode(frames[f], _card).CopyTo(audio, f * FrameSamples);
        }

        return audio;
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
        => MoshiStreams.Encode(_model, ref _encoder, samples, context, count, _steps, cancellationToken);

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
        _decoder.SetInput<float>(MoshiStreams.Input(_decoder, AudioCodecGraphs.MaskInput), mask);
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

            _decoder.SetInput<int>(MoshiStreams.Input(_decoder, AudioCodecGraphs.CodesName(q)), codes);
        }

        MoshiStreams.SetPositions(_decoder, count * component.ConfigValue(AudioCodecGraphs.PositionsNumeratorKey, 2));
        var parameters = new RunParameters();
        parameters.Symbols[WellKnown.TokenSymbol] = count;
        _decoder.Run(parameters);
        var samples = new float[count * FrameSamples];
        _decoder.GetOutput<float>(AudioCodecGraphs.AudioOutput, samples);
        return samples[(context * FrameSamples)..];
    }

    // The temporal transformer attends to the last `context` frames (the package's RingKVCache; decoder attention.sliding_window): a session with
    // window-sized rings runs without a frame limit; without them (window caches disabled, or a package from before #872 without the window) the
    // conversation ends at the session's context.
    private InferenceSession CreateSession()
    {
        var session = _llm.CreateUnboundedSession(WellKnown.DecodeMultimodalGraph, rows: 1) ?? _llm.CreateSession(WellKnown.DecodeMultimodalGraph);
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
        _encodeStep?.Dispose();
        _decodeStep?.Dispose();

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
            var row = MoshiStreams.Compose(tables, input);

            if (!o._temporal!.WrapsCachePositions && o._temporal.RopePosition >= o._temporal.ContextLength)
            {
                throw new InvalidOperationException($"Moshi: the conversation reached the session's context of {o._temporal.ContextLength} frames.");
            }

            var textLogits = MoshiStreams.Process(o._temporal, row);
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
            graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.HiddenInput), hidden);
            graph.SetInput<int>(MoshiStreams.Input(graph, MoshiDepformerGraph.TokenInput), [previous]);
            if (k == 0 && MoshiStreams.HasInput(graph, MoshiDepformerGraph.TokenScaleInput))
            {
                graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.TokenScaleInput), [1f]);
            }
            graph.SetInput<int>(MoshiStreams.Input(graph, MoshiDepformerGraph.SpansInput), [0, k + 1]);
            for (int il = 0; il < past.Length; il++)
            {
                past[il] ??= new float[2][];
                if (k > 0)
                {
                    graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.PastKeys(il)), past[il][0]);
                    graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.PastValues(il)), past[il][1]);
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
    }
}
