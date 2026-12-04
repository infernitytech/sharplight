using System.Globalization;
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
/// The <see cref="ISpeechRecognizer"/> of Kyutai's delayed-streams STT models (<c>kyutai/stt-1b-en_fr</c>, <c>kyutai/stt-2.6b-en</c>; <see cref="MoshiAdapter"/> without a
/// depformer), as delayed-streams-modeling's <c>stt_from_file_pytorch.py</c> runs them on the <c>moshi</c> package: the recording gets <c>audio_silence_prefix_seconds</c> of
/// silence before it and <c>audio_delay_seconds</c> after it (the text trails the audio by that delay), Mimi encodes it into 32 codebooks per 80 ms frame, and the temporal
/// transformer steps once per frame over the sum of the embeddings of the text stream and the 32 audio streams (as <c>LMGen</c>: a stream reads its initial token until its delay
/// has passed), emitting one text token per frame. Tokens 0 (end of padding, a word boundary) and 3 (padding) carry no text; words and their times come from the end-of-padding
/// positions (the script's <c>tokens_to_timestamped_text</c>). Recordings longer than the session (<see cref="InferenceSession.ContextLength"/> frames less the padding) are cut
/// into consecutive windows; <see cref="TranscribeStreamingAsync"/> yields one segment per window.
/// </summary>
internal sealed class MoshiSpeechRecognizer : ISpeechRecognizer
{
    private readonly TaskModel _model;
    private readonly LlmModel _llm;
    private readonly ITokenizer _tokenizer;
    private readonly IServiceProvider? _services;
    private readonly int _textCard;
    private readonly int _card;
    private readonly int _audioStreams;
    private readonly int[] _delays;
    private readonly int _maxDelay;
    private readonly int _textPadding;
    private readonly int _endOfTextPadding;
    private readonly int _prefixFrames;
    private readonly int _delayFrames;
    private readonly double _offsetSeconds;
    private readonly double _frameRate;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly Lazy<MoshiStreams.Tables> _tables;
    private CompiledModel? _encoder;
    private MimiStepper? _encodeStep;
    private bool _encodeStepCompiled;
    private InferenceSession? _session;
    private bool _disposed;

    /// <summary>Creates the recognizer; nothing is compiled until the first request.</summary>
    /// <param name="model">A loaded delayed-streams STT model.</param>
    /// <param name="services">The container a voice activity detector is resolved from, or <see langword="null"/>.</param>
    public MoshiSpeechRecognizer(TaskModel model, IServiceProvider? services = null)
    {
        _model = model;
        _services = services;
        _llm = new LlmModel(model, leaveOpen: true);
        _tokenizer = _llm.Tokenizer;
        var text = model.Description.Component(MoshiAdapter.TextModelRole);
        _textCard = text.ConfigValue("textCard", 8000);
        _card = text.ConfigValue("card", 2048);
        _audioStreams = text.ConfigValue("audioStreams", 32);
        _delays = [.. text.ConfigValue("delays", "").Split(',', StringSplitOptions.RemoveEmptyEntries).Select(v => int.Parse(v, CultureInfo.InvariantCulture))];
        if (_delays.Length != _audioStreams + 1)
        {
            throw new InvalidDataException($"Moshi STT: {_delays.Length} stream delays for {_audioStreams + 1} streams.");
        }

        _maxDelay = _delays.Max();
        _textPadding = text.ConfigValue("textPaddingId", 3);
        _endOfTextPadding = text.ConfigValue("endOfTextPaddingId", 0);
        var codec = model.Description.Component(MoshiAdapter.CodecEncoderRole);
        SampleRate = codec.ConfigValue(AudioCodecGraphs.SampleRateKey, 24000);
        FrameSamples = codec.ConfigValue(AudioCodecGraphs.SamplesPerFrameKey, 1920);
        _frameRate = (double)SampleRate / FrameSamples;
        double delay = text.ConfigValue(MoshiAdapter.SttDelayKey, 5.0);
        double prefix = text.ConfigValue(MoshiAdapter.SttPrefixKey, 1.0);
        _prefixFrames = (int)Math.Ceiling(prefix * _frameRate);
        _delayFrames = (int)Math.Ceiling(delay * _frameRate);

        // The script's offset: whole seconds of the prefix (int()) plus the delay.
        _offsetSeconds = Math.Truncate(_prefixFrames / _frameRate) + delay;
        _tables = new Lazy<MoshiStreams.Tables>(() => new MoshiStreams.Tables(model.Definition, _audioStreams));
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public int SampleRate { get; }

    /// <summary>Samples per 80 ms frame.</summary>
    public int FrameSamples { get; }

    /// <summary>Frames of silence before the recording.</summary>
    public int PrefixFrames => _prefixFrames;

    /// <summary>Frames of silence after the recording (the text delay).</summary>
    public int DelayFrames => _delayFrames;

    /// <summary>Whether <paramref name="model"/> is a delayed-streams STT model (<see cref="MoshiAdapter"/> without a depformer).</summary>
    /// <param name="model">A loaded speech-recognition model.</param>
    public static bool Handles(TaskModel model)
        => model.Description.TryGetComponent(MoshiAdapter.TextModelRole, out var text) && text.ConfigValue("family", "") == MoshiAdapter.Family
           && !model.Description.TryGetComponent(MoshiAdapter.DepthRole, out _) && model.Description.TryGetComponent(MoshiAdapter.CodecEncoderRole, out _);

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
    public async Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        options = SpeechLanguages.ResolveFor(this, options ?? new SpeechRecognitionOptions());
        var segments = new List<TranscriptionSegment>();
        await foreach (var segment in TranscribeStreamingAsync(audio, options, cancellationToken).ConfigureAwait(false))
        {
            segments.Add(segment);
        }

        string text = string.Join(" ", segments.Select(s => s.Text.Trim()).Where(t => t.Length > 0));
        return new SpeechRecognitionResult(text, options?.Language, segments, audio.Duration);
    }

    /// <inheritdoc/>
    public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options = SpeechLanguages.ResolveFor(this, options ?? new SpeechRecognitionOptions());
        if (options.Translate)
        {
            throw new NotSupportedException("This model transcribes only; it does not translate.");
        }

        if (options.VoiceActivity is not null)
        {
            await foreach (var segment in VoiceActivityPresegmentation.TranscribeAsync(this, _services, audio, options, cancellationToken).ConfigureAwait(false))
            {
                yield return segment;
            }

            yield break;
        }

        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            using var converted = audio.ConvertTo(SampleRate, 1);
            var samples = converted.Samples;
            var session = await Task.Run(Session, cancellationToken).ConfigureAwait(false);
            int window = (session.ContextLength - _prefixFrames - _delayFrames) * FrameSamples;
            if (window <= 0)
            {
                throw new InvalidOperationException($"Moshi STT: the session's {session.ContextLength} frames do not cover the {_prefixFrames + _delayFrames} frames of padding.");
            }

            for (int start = 0; start < samples.Length; start += window)
            {
                int first = start;
                int length = Math.Min(window, samples.Length - first);
                var segment = await Task.Run(() => RecognizeWindow(samples.Span.Slice(first, length).ToArray(), first, options, cancellationToken), cancellationToken)
                    .ConfigureAwait(false);
                if (segment is not null)
                {
                    yield return segment;
                }
            }
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// Transcribes live audio frame by frame, as the model was trained to run: each <see cref="LiveTranscriptionOptions.UpdateInterval"/> of new audio is encoded (with
    /// the encoder's context of earlier frames) and stepped through the temporal transformer, whose text trails the audio by the model's delay
    /// (<see cref="DelayFrames"/>). A word is final once the next one starts (or the audio ends); the word being spoken is the partial text. Windows are cut as in
    /// <see cref="TranscribeStreamingAsync"/> (the session's frames less the padding), so the text equals the whole recording's.
    /// </summary>
    /// <param name="audio">The audio, in order (any rate and channel count).</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops between steps; the enumeration ends.</param>
    public IAsyncEnumerable<SpeechRecognitionUpdate> TranscribeLiveAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options = SpeechLanguages.ResolveFor(this, options ?? new SpeechRecognitionOptions());
        if (options.Translate)
        {
            throw new NotSupportedException("This model transcribes only; it does not translate.");
        }

        return BackgroundCompute.StreamAsync(token => LiveCoreAsync(audio, options, token), cancellationToken);
    }

    private async IAsyncEnumerable<SpeechRecognitionUpdate> LiveCoreAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var settings = options.Live ?? new LiveTranscriptionOptions();
        long chunk = Math.Max(1, (int)Math.Round(settings.UpdateInterval.TotalSeconds * _frameRate)) * (long)FrameSamples;
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var session = await Task.Run(Session, cancellationToken).ConfigureAwait(false);
            int capacity = session.ContextLength - _prefixFrames - _delayFrames;
            if (capacity <= 0)
            {
                throw new InvalidOperationException($"Moshi STT: the session's {session.ContextLength} frames do not cover the {_prefixFrames + _delayFrames} frames of padding.");
            }

            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var (reader, reading) = LiveTranscription.Read(audio, SampleRate, stop.Token, _model.BufferPool);
            try
            {
                var encoder = await Task.Run(() => EncodeStepper(cancellationToken), cancellationToken).ConfigureAwait(false);
                var stream = new LiveStream(this, session, options, capacity, encoder);
                long stepped = 0;
                bool running = true;
                while (running)
                {
                    running = await LiveTranscription.ReceiveAsync(reader, stream.Append, () => stream.Received, stepped, chunk, cancellationToken).ConfigureAwait(false);
                    stepped = stream.Received;
                    bool end = !running;
                    var updates = await Task.Run(() => stream.Advance(end, cancellationToken), cancellationToken).ConfigureAwait(false);
                    foreach (var update in updates)
                    {
                        yield return update;
                    }
                }
            }
            finally
            {
                await stop.CancelAsync().ConfigureAwait(false);
                await reading.ConfigureAwait(false);
            }
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// Whether this client uses the windowed Mimi graphs instead of the streaming ones; <see langword="null"/> (the default) follows <c>SHARPLIGHT_MOSHI_WINDOWED_CODEC</c>.
    /// Tests set it to measure both without changing the process-wide switch.
    /// </summary>
    internal bool? WindowedCodec { get; set; }

    /// <summary>Receives every step of a live transcription: the frames encoded and stepped, and the time it took (tests measure the codec with it).</summary>
    internal Action<int, TimeSpan>? ObserveLiveStep { get; set; }

    // The streaming Mimi encoder (compiled on first use; one live transcription at a time uses it, under _gate), or null for packages from before it or when
    // SHARPLIGHT_MOSHI_WINDOWED_CODEC asks for the windowed encode.
    private MimiStepper? EncodeStepper(CancellationToken cancellationToken)
    {
        if (WindowedCodec ?? DiagnosticSwitches.MoshiWindowedCodec)
        {
            return null;
        }

        if (!_encodeStepCompiled)
        {
            _encodeStep = MimiStepper.TryCreate(_model, MoshiAdapter.CodecEncoderRole, encoder: true, cancellationToken);
            _encodeStepCompiled = true;
        }

        return _encodeStep;
    }

    /// <summary>
    /// A live transcription: the received audio not yet in a window and the current window (its padded audio not encoded yet — with the windowed encode from the encoder's
    /// context on —, its stepper and how many of its words were yielded). With the streaming encoder (<see cref="MimiStepper"/>, #1429) every frame is encoded once, continuing
    /// the window's stream; each window starts a new stream.
    /// </summary>
    private sealed class LiveStream
    {
        private readonly MoshiSpeechRecognizer _owner;
        private readonly InferenceSession _session;
        private readonly SpeechRecognitionOptions _options;
        private readonly bool _partials;
        private readonly int _capacity;
        private readonly List<float> _received = [];
        private readonly List<float> _window = [];
        private readonly MimiStepper? _encoder;
        private Stepper? _stepper;
        private int _windowBase;
        private int _audioFrames;
        private int _closed;
        private long _windowStart;
        private bool _anyFinal;
        private string _partial = "";

        public LiveStream(MoshiSpeechRecognizer owner, InferenceSession session, SpeechRecognitionOptions options, int capacity, MimiStepper? encoder)
        {
            _owner = owner;
            _encoder = encoder;
            _session = session;
            _options = options;
            _partials = (options.Live ?? new LiveTranscriptionOptions()).PartialResults;
            _capacity = capacity;
        }

        /// <summary>Samples received so far.</summary>
        public long Received { get; private set; }

        public void Append(ReadOnlySpan<float> samples)
        {
            _received.AddRange(samples);
            Received += samples.Length;
        }

        /// <summary>Steps every whole frame received (all of them, the last one zero-padded, when <paramref name="end"/>) and returns the updates.</summary>
        public List<SpeechRecognitionUpdate> Advance(bool end, CancellationToken cancellationToken)
        {
            int frameSamples = _owner.FrameSamples;
            var updates = new List<SpeechRecognitionUpdate>();
            if (end && _received.Count % frameSamples != 0)
            {
                _received.AddRange(new float[frameSamples - (_received.Count % frameSamples)]);
            }

            while (_received.Count >= frameSamples)
            {
                if (_stepper is null)
                {
                    Open();
                }

                int take = Math.Min(_received.Count / frameSamples, _capacity - _audioFrames);
                _window.AddRange(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_received)[..(take * frameSamples)]);
                _received.RemoveRange(0, take * frameSamples);
                _audioFrames += take;
                Step(cancellationToken);
                if (_audioFrames == _capacity)
                {
                    Close(updates, cancellationToken);
                }
                else
                {
                    Collect(updates, last: false);
                }
            }

            if (end && _stepper is not null)
            {
                Close(updates, cancellationToken);
            }

            return updates;
        }

        // Starts a window at the received audio: a fresh session state and the silent prefix.
        private void Open()
        {
            _stepper = new Stepper(_owner, _session, _options.Sampling);
            _encoder?.Reset();
            _window.Clear();
            _window.AddRange(new float[_owner._prefixFrames * _owner.FrameSamples]);
            _windowBase = 0;
            _audioFrames = 0;
            _closed = 0;
        }

        // Steps the window's silent delay and yields the rest of its words.
        private void Close(List<SpeechRecognitionUpdate> updates, CancellationToken cancellationToken)
        {
            _window.AddRange(new float[_owner._delayFrames * _owner.FrameSamples]);
            Step(cancellationToken);
            Collect(updates, last: true);
            _windowStart += (long)_audioFrames * _owner.FrameSamples;
            _stepper = null;
        }

        // Encodes and steps the window's frames not stepped yet.
        private void Step(CancellationToken cancellationToken)
        {
            int frameSamples = _owner.FrameSamples;
            int first = _stepper!.Steps - _windowBase;
            int count = (_window.Count / frameSamples) - first;
            if (count <= 0)
            {
                return;
            }

            long started = System.Diagnostics.Stopwatch.GetTimestamp();
            try
            {
                Encode(first, count, cancellationToken);
            }
            finally
            {
                _owner.ObserveLiveStep?.Invoke(count, System.Diagnostics.Stopwatch.GetElapsedTime(started));
            }
        }

        // Encodes and steps frames [first, first + count) of the window: with the streaming encoder one frame per run, continuing the window's stream, then drops them;
        // windowed with up to the encoder's context of earlier frames, then drops the audio no context needs.
        private void Encode(int first, int count, CancellationToken cancellationToken)
        {
            int frameSamples = _owner.FrameSamples;
            var stepper = _stepper!;
            if (_encoder is not null)
            {
                for (int f = 0; f < count; f++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var frame = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_window).Slice((first + f) * frameSamples, frameSamples);
                    stepper.Step(_encoder.Encode(frame, _owner._audioStreams));
                }

                _window.RemoveRange(0, (first + count) * frameSamples);
                _windowBase += first + count;
                return;
            }

            int context = Math.Min(MoshiStreams.EncodeContextFrames, first);
            var samples = _window.GetRange((first - context) * frameSamples, (context + count) * frameSamples).ToArray();
            foreach (var frame in MoshiStreams.Encode(_owner._model, ref _owner._encoder, samples, context, count, _owner._audioStreams, cancellationToken))
            {
                cancellationToken.ThrowIfCancellationRequested();
                stepper.Step(frame);
            }

            int drop = stepper.Steps - _windowBase - MoshiStreams.EncodeContextFrames;
            if (drop > 0)
            {
                _window.RemoveRange(0, drop * frameSamples);
                _windowBase += drop;
            }
        }

        // Yields the words completed since the last call (all of them when the window ends) and the word in progress.
        private void Collect(List<SpeechRecognitionUpdate> updates, bool last)
        {
            var tokens = _stepper!.Output;
            var bounds = new List<int>();
            for (int i = 0; i < tokens.Count; i++)
            {
                if (tokens[i] == _owner._endOfTextPadding)
                {
                    bounds.Add(i);
                }
            }

            var words = new List<WordTiming>();
            for (; _closed + 1 < bounds.Count; _closed++)
            {
                _owner.Segment(tokens, bounds[_closed] + 1, bounds[_closed + 1], words);
            }

            if (last && _closed < bounds.Count)
            {
                int start = bounds[_closed] + 1;
                _owner.Segment(tokens, start, _owner.LastWordEnd(tokens, start), words);
                _closed = bounds.Count;
            }

            var offset = Time(_windowStart);
            var received = Time(Received);
            if (words.Count > 0)
            {
                var shifted = words.Select(w => w with { Start = w.Start + offset, End = w.End + offset }).ToList();
                string text = (_anyFinal ? " " : "") + string.Join(" ", shifted.Select(w => w.Text));
                _anyFinal = true;
                updates.Add(new SpeechRecognitionUpdate
                {
                    Kind = SpeechRecognitionUpdateKind.Final,
                    Text = text,
                    Start = shifted[0].Start,
                    End = shifted[^1].End,
                    Words = shifted,
                    Language = _options.Language,
                    Received = received,
                });
            }

            if (!_partials)
            {
                return;
            }

            string partial = "";
            var at = Time(_windowStart + ((long)_audioFrames * _owner.FrameSamples));
            var from = at;
            if (!last && _closed < bounds.Count)
            {
                partial = _owner.Decode(tokens.Skip(bounds[_closed] + 1));
                from = TimeSpan.FromTicks(Math.Min(at.Ticks, (_owner.Timing(partial, bounds[_closed] + 1, tokens.Count).Start + offset).Ticks));
                if (partial.Length > 0 && _anyFinal)
                {
                    partial = " " + partial;
                }
            }

            if (partial != _partial || words.Count > 0)
            {
                _partial = partial;
                updates.Add(new SpeechRecognitionUpdate
                {
                    Kind = SpeechRecognitionUpdateKind.Partial,
                    Text = partial,
                    Start = from,
                    End = at,
                    Language = _options.Language,
                    Received = received,
                });
            }
        }

        private TimeSpan Time(long samples) => TimeSpan.FromTicks(samples * TimeSpan.TicksPerSecond / _owner.SampleRate);
    }

    /// <summary>The recording as the model sees it: the silent prefix, the audio rounded up to whole frames and the silent delay.</summary>
    /// <param name="samples">The recording at <see cref="SampleRate"/>.</param>
    public float[] Pad(ReadOnlySpan<float> samples)
    {
        int frames = (samples.Length + FrameSamples - 1) / FrameSamples;
        var padded = new float[(_prefixFrames + frames + _delayFrames) * FrameSamples];
        samples.CopyTo(padded.AsSpan(_prefixFrames * FrameSamples));
        return padded;
    }

    /// <summary>The Mimi codes (all of the model's audio streams) of every frame of a padded recording.</summary>
    /// <param name="padded">The padded recording (<see cref="Pad"/>), a whole number of frames.</param>
    /// <param name="cancellationToken">Stops between encoder runs.</param>
    public int[][] Encode(float[] padded, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(padded);
        return MoshiStreams.Encode(_model, ref _encoder, padded, 0, padded.Length / FrameSamples, _audioStreams, cancellationToken);
    }

    /// <summary>
    /// Runs the language model over the frames' codes as <c>LMGen.step</c> does and returns the text token of each step it returns (from step <c>max delay</c> on).
    /// </summary>
    /// <param name="codes">Per frame, the codes of the audio streams.</param>
    /// <param name="sampling">The text sampling settings (greedy by default).</param>
    /// <param name="observe">Receives each step's input tokens (text first), text logits and transformer output (after the output norm), or <see langword="null"/>.</param>
    /// <param name="force">The text token of each step instead of sampling it (teacher forcing in tests), or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Stops between steps.</param>
    public List<int> Run(IReadOnlyList<int[]> codes, SamplingOptions? sampling = null, Action<int[], float[], float[]>? observe = null, IReadOnlyList<int>? force = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codes);
        var session = Session();
        var stepper = new Stepper(this, session, sampling, observe is not null);
        for (int offset = 0; offset < codes.Count; offset++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            stepper.Step(codes[offset], observe, force);
        }

        return stepper.Output;
    }

    /// <summary>
    /// The words of a run's text tokens and their times in seconds (delayed-streams-modeling's <c>tokens_to_timestamped_text</c>): end-of-padding tokens bound words, a
    /// word spans the frames between two of them less the offset (the prefix's whole seconds plus the delay); several words between two bounds share the frames by their
    /// token counts; the last word ends at the end-of-sequence token or one second after its start.
    /// </summary>
    /// <param name="tokens">The text token of every step.</param>
    public List<WordTiming> Words(IReadOnlyList<int> tokens)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        var words = new List<WordTiming>();
        var bounds = Enumerable.Range(0, tokens.Count).Where(i => tokens[i] == _endOfTextPadding).ToList();
        if (bounds.Count == 0)
        {
            return words;
        }

        for (int i = 0; i + 1 < bounds.Count; i++)
        {
            Segment(tokens, bounds[i] + 1, bounds[i + 1], words);
        }

        int last = bounds[^1] + 1;
        Segment(tokens, last, LastWordEnd(tokens, last), words);
        return words;
    }

    // The end of the last word (starting at token <paramref name="last"/>): the end-of-sequence token or one second after its start.
    private int LastWordEnd(IReadOnlyList<int> tokens, int last)
    {
        int? eos = _tokenizer.TokenId("</s>");
        int end = (int)Math.Min(tokens.Count, last + _frameRate);
        for (int i = last; eos is not null && i < tokens.Count; i++)
        {
            if (tokens[i] == eos)
            {
                return i;
            }
        }

        return end;
    }

    /// <summary>The text of a run's tokens (padding and the special tokens below it dropped).</summary>
    /// <param name="tokens">Text tokens.</param>
    public string Decode(IEnumerable<int> tokens) => _tokenizer.Decode([.. tokens.Where(t => t > _textPadding && t < _textCard)], skipSpecial: true).Trim();

    private void Segment(IReadOnlyList<int> tokens, int start, int end, List<WordTiming> words)
    {
        var ids = new List<int>();
        for (int i = start; i < end && i < tokens.Count; i++)
        {
            ids.Add(tokens[i]);
        }

        string text = Decode(ids);
        var inside = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        if (inside.Length == 0)
        {
            return;
        }

        if (inside.Length == 1)
        {
            words.Add(Timing(text, start, end));
            return;
        }

        for (int w = 0; w + 1 < inside.Length; w++)
        {
            int n = _tokenizer.Encode(inside[w], addSpecial: false, parseSpecial: false).Length;
            words.Add(Timing(inside[w], start, start + n));
            start += n;
        }

        words.Add(Timing(inside[^1], start, end));
    }

    private WordTiming Timing(string text, int start, int end)
        => new(text, TimeSpan.FromSeconds(Math.Max(0, (start / _frameRate) - _offsetSeconds)), TimeSpan.FromSeconds(Math.Max(0, (end / _frameRate) - _offsetSeconds)));

    private TranscriptionSegment? RecognizeWindow(float[] samples, int firstSample, SpeechRecognitionOptions options, CancellationToken cancellationToken)
    {
        var codes = Encode(Pad(samples), cancellationToken);
        var tokens = Run(codes, options.Sampling, cancellationToken: cancellationToken);
        string text = Decode(tokens);
        if (text.Length == 0)
        {
            return null;
        }

        var start = TimeSpan.FromSeconds((double)firstSample / SampleRate);
        IReadOnlyList<WordTiming> words = options.Timestamps == TimestampGranularity.Word
            ? [.. Words(tokens).Select(w => w with { Start = w.Start + start, End = w.End + start })]
            : [];
        return new TranscriptionSegment
        {
            Start = start,
            End = start + TimeSpan.FromSeconds(samples.Length / (double)SampleRate),
            Text = text,
            Tokens = [.. tokens.Where(t => t > _textPadding && t < _textCard)],
            Language = options.Language,
            Words = words,
        };
    }

    private InferenceSession Session() => _session ??= _llm.CreateSession(WellKnown.DecodeMultimodalGraph);

    private static int Read(List<int> values, int position) => position < values.Count ? values[position] : -2;

    private static void Write(List<int> values, int position, int token)
    {
        while (values.Count <= position)
        {
            values.Add(-2);
        }

        values[position] = token;
    }

    /// <summary>
    /// The temporal transformer's run over one window, a frame at a time (<c>LMGen.step</c>): the delayed token streams, the text sampler and the text tokens returned
    /// so far (from step <c>max delay</c> on).
    /// </summary>
    private sealed class Stepper
    {
        private readonly MoshiSpeechRecognizer _owner;
        private readonly InferenceSession _session;
        private readonly Sampler _sampler;
        private readonly MoshiStreams.Tables _tables;
        private readonly List<int>[] _streams;
        private int _offset;

        /// <summary>Resets <paramref name="session"/> and starts a window.</summary>
        public Stepper(MoshiSpeechRecognizer owner, InferenceSession session, SamplingOptions? sampling, bool captureHidden = false)
        {
            _owner = owner;
            _session = session;
            session.Reset();
            session.CaptureHidden = captureHidden;
            _sampler = new Sampler(sampling ?? SamplingOptions.Greedy);
            _tables = owner._tables.Value;
            _streams = [.. Enumerable.Range(0, owner._audioStreams + 1).Select(_ => new List<int>())];
        }

        /// <summary>The text token of every step returned so far.</summary>
        public List<int> Output { get; } = [];

        /// <summary>Steps stepped so far.</summary>
        public int Steps => _offset;

        /// <summary>Steps one frame.</summary>
        /// <param name="codes">The frame's codes of the audio streams.</param>
        /// <param name="observe">Receives the step's input tokens, text logits and transformer output, or <see langword="null"/>.</param>
        /// <param name="force">The text token of each step instead of sampling it, or <see langword="null"/>.</param>
        public void Step(int[] codes, Action<int[], float[], float[]>? observe = null, IReadOnlyList<int>? force = null)
        {
            int offset = _offset++;
            var delays = _owner._delays;
            for (int q = 0; q < _owner._audioStreams; q++)
            {
                Write(_streams[1 + q], offset + delays[1 + q], codes[q]);
            }

            var input = new int[_owner._audioStreams + 1];
            for (int s = 0; s < input.Length; s++)
            {
                input[s] = offset <= delays[s] ? (s == 0 ? _owner._textCard : _owner._card) : Read(_streams[s], offset);
            }

            if (_session.RopePosition >= _session.ContextLength)
            {
                throw new InvalidOperationException($"Moshi STT: the recording reached the session's {_session.ContextLength} frames.");
            }

            var logits = MoshiStreams.Process(_session, MoshiStreams.Compose(_tables, input));
            observe?.Invoke(input, logits, _session.LastHidden[^_tables.Hidden..].ToArray());
            int token;
            if (force is not null)
            {
                token = force[offset];
            }
            else
            {
                token = _sampler.Sample(logits);
                _sampler.Accept(token);
            }

            Write(_streams[0], offset + 1, token);
            if (offset + 1 > _owner._maxDelay)
            {
                Output.Add(Read(_streams[0], offset + 1 - _owner._maxDelay + delays[0]));
            }
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _session?.Dispose();
        _encoder?.Dispose();
        _encodeStep?.Dispose();
        _gate.Dispose();
    }
}
