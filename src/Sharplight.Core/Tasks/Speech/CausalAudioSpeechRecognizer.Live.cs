using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Speech;

internal sealed partial class CausalAudioSpeechRecognizer
{
    /// <summary>Stem rows per pass of the incremental tower (<see cref="CausalAudioTowerGraph.StreamGraph"/>): 64 steps, 5.12 s at 80 ms.</summary>
    internal const int StreamRowsPerPass = 256;

    // Feature frames of left context before the first new frame of a stem pass: both convolutions look back, conv 0 by two frames and conv 1 by one of its rows.
    private const int StemContextFrames = 4;

    private readonly int _fftSize;
    private CompiledModel? _stem;
    private CompiledModel? _stream;

    /// <summary>Receives the bytes each live step allocated on its thread (tests, #1547), or <see langword="null"/>.</summary>
    internal Action<long>? LiveStepAllocated { get; set; }

    /// <summary>
    /// Whether live transcription runs incrementally: the model has the causal tower's stem and stream graphs (packages written before #1043 do not) and a
    /// frame-local front end (centered frames of a fixed log peak, no pre-emphasis, trailing padding or per-channel normalization), whose frames of a piece
    /// of the recording equal the whole recording's.
    /// </summary>
    internal bool StreamsNatively
    {
        get
        {
            var encoder = _model.Description.Component(ModelComponentRoles.Encoder);
            var features = _model.Description.Component(ModelComponentRoles.FeatureExtractor);
            return encoder.Graphs.Contains(CausalAudioTowerGraph.StemGraph) && encoder.Graphs.Contains(CausalAudioTowerGraph.StreamGraph)
                && _fftSize > 0 && features.ConfigValue("center", true) && features.ConfigValue("preemphasis", 0.0) == 0
                && features.ConfigValue("trailingPadding", 0) == 0 && features.ConfigValue("edgePadding", 0) == 0
                && features.ConfigValue("normalize", "none") == "none"
                && (features.ConfigValue("dynamicRange", 0.0) == 0 || !double.IsNaN(features.ConfigValue("logPeak", double.NaN)));
        }
    }

    /// <summary>
    /// Transcribes live audio as the model was trained to run: every whole 80 ms step of new audio is turned into log-mel frames (exactly the whole
    /// recording's: the frames are local and the window's start is the same silent prefix), through the stem (with four frames of left context) and the
    /// incremental tower (per-layer key / value states over the window's rows), and the decoder steps once per new row. A word is final once the next word
    /// marker arrives (or the window ends); the word in progress is the partial text. Windows are cut as in <see cref="TranscribeStreamingAsync"/> (each ends
    /// with the delay and the right padding), so the words and their times equal the whole recording's. Models without the stream graphs (older packages)
    /// re-decode (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>'s default).
    /// </summary>
    /// <param name="audio">The audio, in order (any rate and channel count).</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults (voice activity detection does not apply).</param>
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

        if (!StreamsNatively)
        {
            return LiveTranscription.ReDecodeAsync(this, audio, options, cancellationToken);
        }

        return BackgroundCompute.StreamAsync(token => LiveCoreAsync(audio, options, token), cancellationToken);
    }

    private async IAsyncEnumerable<SpeechRecognitionUpdate> LiveCoreAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var settings = options.Live ?? new LiveTranscriptionOptions();
        int step = _framesPerToken * _features.HopLength;
        long chunk = Math.Max(1, (int)Math.Round(settings.UpdateInterval.TotalSeconds * SampleRate / step)) * (long)step;
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await Task.Run(() => PrepareStreaming(cancellationToken), cancellationToken).ConfigureAwait(false);
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var (reader, reading) = LiveTranscription.Read(audio, SampleRate, stop.Token, _model.BufferPool);
            try
            {
                var stream = new LiveStream(this, options);
                long stepped = 0;
                bool running = true;
                while (running)
                {
                    running = await LiveTranscription.ReceiveAsync(reader, stream.Append, () => stream.Received, stepped, chunk, cancellationToken).ConfigureAwait(false);
                    stepped = stream.Received;
                    bool end = !running;
                    var updates = await Task.Run(() => LiveTranscription.Step(() => stream.Advance(end, cancellationToken), LiveStepAllocated), cancellationToken)
                        .ConfigureAwait(false);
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

    // Compiles the decoder session and the stem / stream graphs (once).
    private void PrepareStreaming(CancellationToken cancellationToken)
    {
        _session ??= _llm.CreateSession(WellKnown.DecodeMultimodalGraph);
        int rows = StreamRowsPerPass;
        _stem ??= _model.CompileComponent(ModelComponentRoles.Encoder, CausalAudioTowerGraph.StemGraph,
            new Dictionary<string, long>(StringComparer.Ordinal) { [WellKnown.AudioFrameSymbol] = (2 * rows) + StemContextFrames }, cancellationToken: cancellationToken);
        _stream ??= _model.CompileComponent(ModelComponentRoles.Encoder, CausalAudioTowerGraph.StreamGraph,
            new Dictionary<string, long>(StringComparer.Ordinal)
            {
                [WellKnown.AudioFrameSymbol] = rows,
                [WellKnown.EncoderSymbol] = rows / Downsample,
            }, cancellationToken: cancellationToken);
    }

    private int Downsample => _model.Description.Component(ModelComponentRoles.Encoder).ConfigValue("downsample", 4);

    /// <summary>
    /// The audio embedding rows of a padded recording computed the way <see cref="TranscribeLiveAsync"/> does, piece by piece (tests: they must equal
    /// <see cref="Encode"/>'s).
    /// </summary>
    /// <param name="samples">The recording (unpadded, one window).</param>
    /// <param name="piece">Samples per piece.</param>
    /// <param name="cancellationToken">Cancels the compilation and the passes.</param>
    internal float[] EncodeIncrementally(ReadOnlySpan<float> samples, int piece, CancellationToken cancellationToken = default)
    {
        PrepareStreaming(cancellationToken);
        var tower = new TowerStream(this);
        var rows = new List<float>();
        int step = _framesPerToken * _features.HopLength;
        tower.AppendSilence(_leftPad * step);
        for (int at = 0; at < samples.Length; at += piece)
        {
            tower.Append(samples.Slice(at, Math.Min(piece, samples.Length - at)));
            Collect(tower.Advance(closed: false, cancellationToken));
        }

        int audio = (samples.Length + step - 1) / step * step;
        tower.AppendSilence(audio - samples.Length + (_rightPad * step));
        Collect(tower.Advance(closed: true, cancellationToken));
        return [.. rows];

        void Collect(List<(PooledBuffer<float> Block, int Rows)> blocks)
        {
            foreach (var (block, _) in blocks)
            {
                using (block)
                {
                    rows.AddRange(block.Span);
                }
            }
        }
    }

    /// <summary>
    /// The causal tower over a growing window: the window's padded samples since the frames still to compute, the feature frames the stem still needs, and the
    /// rows written to the stream graph's states.
    /// </summary>
    private sealed class TowerStream
    {
        private readonly CausalAudioSpeechRecognizer _owner;
        private readonly int _hop;
        private readonly int _mel;
        private readonly int _frameContext;
        private readonly int _framesPerStep;
        private readonly int _window;
        private readonly List<float> _signal = [];
        private readonly List<float> _frames = [];

        // Per-pass scratch reused across passes (#1563): the run parameters of the stem and stream graphs, the stream's position and span tables.
        private readonly RunParameters _run = new();
        private int[] _positions = [];
        private int[] _spans = [];
        private long _signalBase;
        private long _signalEnd;
        private int _frameBase;
        private int _framesDone;
        private int _rowsDone;

        public TowerStream(CausalAudioSpeechRecognizer owner)
        {
            _owner = owner;
            _hop = owner._features.HopLength;
            _mel = owner._features.Channels;
            _frameContext = ((owner._fftSize / 2) + _hop - 1) / _hop;
            _framesPerStep = owner._framesPerToken;
            _window = owner._model.Description.Component(ModelComponentRoles.Encoder).ConfigValue("slidingWindow", 0);
        }

        /// <summary>Appends padded window samples.</summary>
        public void Append(ReadOnlySpan<float> samples)
        {
            _signal.AddRange(samples);
            _signalEnd += samples.Length;
        }

        /// <summary>Appends <paramref name="count"/> samples of silence (the window's padding) in place.</summary>
        public void AppendSilence(int count)
        {
            int at = _signal.Count;
            CollectionsMarshal.SetCount(_signal, at + count);
            CollectionsMarshal.AsSpan(_signal)[at..].Clear();
            _signalEnd += count;
        }

        /// <summary>
        /// Computes the frames the samples allow (all of them when <paramref name="closed"/>: the window's padded samples are complete), encodes the whole steps
        /// among them and returns their embedding rows: one block per tower pass ([rows, width] row-major, rented from the model's pool; the caller owns them).
        /// </summary>
        public List<(PooledBuffer<float> Block, int Rows)> Advance(bool closed, CancellationToken cancellationToken)
        {
            Frames(closed);
            var rows = new List<(PooledBuffer<float> Block, int Rows)>();
            int steps = _framesDone / _framesPerStep;
            int stepsDone = _rowsDone * 2 / _framesPerStep;
            int stepsPerPass = StreamRowsPerPass * 2 / _framesPerStep;
            while (stepsDone < steps)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int count = Math.Min(stepsPerPass, steps - stepsDone);
                rows.Add(Encode(stepsDone * _framesPerStep, (stepsDone + count) * _framesPerStep));
                stepsDone += count;
            }

            return rows;
        }

        // Computes the frames whose samples are all in (centered frames: up to fftSize / 2 after the frame's position), or all frames when closed.
        private void Frames(bool closed)
        {
            long first = Math.Max(0, (long)(_framesDone - _frameContext) * _hop);
            int available = closed ? (int)(_signalEnd / _hop) : _signalEnd < _owner._fftSize / 2 ? 0 : (int)(((_signalEnd - (_owner._fftSize / 2)) / _hop) + 1);
            if (available <= _framesDone)
            {
                return;
            }

            var slice = CollectionsMarshal.AsSpan(_signal)[(int)(first - _signalBase)..];
            using var features = _owner._features.Extract(slice);
            int sliceFirst = (int)(first / _hop);
            var values = features.Values;
            for (int t = _framesDone; t < available; t++)
            {
                int local = t - sliceFirst;
                for (int m = 0; m < _mel; m++)
                {
                    _frames.Add(values[(m * features.Frames) + local]);
                }
            }

            _framesDone = available;
            long keep = Math.Max(0, (long)(_framesDone - _frameContext) * _hop);
            if (keep > _signalBase)
            {
                _signal.RemoveRange(0, (int)(keep - _signalBase));
                _signalBase = keep;
            }
        }

        // Runs the stem over frames [from, to) (with the left context) and the stream graph over their rows; returns one embedding row per step.
        private (PooledBuffer<float> Block, int Rows) Encode(int from, int to)
        {
            int context = Math.Min(StemContextFrames, from);
            int frames = to - from + context;
            var stem = _owner._stem!;
            Value StemInput(string name) => stem.Graph.Inputs.First(v => v.Input!.Name == name);
            stem.SetInput<float>(StemInput(ChunkedAudioTowerGraph.FeaturesInput),
                (ReadOnlySpan<float>)CollectionsMarshal.AsSpan(_frames).Slice((from - context - _frameBase) * _mel, frames * _mel));
            var run = Run();
            run.Symbols[WellKnown.AudioFrameSymbol] = frames;
            stem.Run(run);
            int hidden = (int)stem.Graph.Outputs[CausalAudioTowerGraph.StemOutput].Shape[1].Fixed;
            int stemLength = (frames / 2) * hidden;
            float[] stemRows = ArrayPool<float>.Shared.Rent(stemLength);
            try
            {
                stem.GetOutput<float>(CausalAudioTowerGraph.StemOutput, stemRows.AsSpan(0, stemLength));
                return EncodeRows(stemRows, hidden, from, to, context);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(stemRows);
            }
        }

        // The reused run parameters, cleared for the next graph run.
        private RunParameters Run()
        {
            _run.Symbols.Clear();
            _run.Scalars.Clear();
            return _run;
        }

        // The stream graph over the stem rows of frames [from, to) (after the context's rows); returns one embedding row per step.
        private (PooledBuffer<float> Block, int Rows) EncodeRows(float[] stemRows, int hidden, int from, int to, int context)
        {
            int skip = context / 2;
            int rows = (to - from) / 2;
            int firstRow = from / 2;
            var stream = _owner._stream!;
            Value Input(string name) => stream.Graph.Inputs.First(v => v.Input!.Name == name);
            stream.SetInput<float>(Input(CausalAudioTowerGraph.StreamRowsInput), stemRows.AsSpan(skip * hidden, rows * hidden));
            if (_positions.Length < rows)
            {
                _positions = new int[rows];
                _spans = new int[rows * 2];
            }

            var positions = _positions.AsSpan(0, rows);
            var spans = _spans.AsSpan(0, rows * 2);
            for (int i = 0; i < rows; i++)
            {
                int row = firstRow + i;
                positions[i] = row;
                int start = _window > 0 ? Math.Max(0, row - _window + 1) : 0;
                spans[2 * i] = start;
                spans[(2 * i) + 1] = row + 1 - start;
            }

            stream.SetInput<int>(Input(ChunkedAudioTowerGraph.PositionsInput), positions);
            stream.SetInput<int>(Input(ChunkedAudioTowerGraph.SpansInput), spans);
            int outRows = rows / _owner.Downsample;
            var run = Run();
            run.Symbols[WellKnown.AudioFrameSymbol] = rows;
            run.Symbols[WellKnown.EncoderSymbol] = outRows;
            run.Scalars[WellKnown.PastScalar] = firstRow;
            stream.Run(run);
            int width = (int)stream.Graph.Outputs[ChunkedAudioTowerGraph.EmbeddingsOutput].Shape[1].Fixed;
            var embeddings = _owner._model.BufferPool.Rent<float>(outRows * width);
            stream.GetOutput<float>(ChunkedAudioTowerGraph.EmbeddingsOutput, embeddings.Span);
            _rowsDone = firstRow + rows;

            // The stem's next pass needs only the last frames as context.
            int drop = to - StemContextFrames - _frameBase;
            if (drop > 0)
            {
                _frames.RemoveRange(0, drop * _mel);
                _frameBase += drop;
            }

            return (embeddings, outRows);
        }
    }

    /// <summary>
    /// A live transcription: the received audio not yet in a window, the current window (its tower, its decoder and the words yielded so far) and the
    /// partial text.
    /// </summary>
    private sealed class LiveStream
    {
        private readonly CausalAudioSpeechRecognizer _owner;
        private readonly SpeechRecognitionOptions _options;
        private readonly bool _partials;
        private readonly int _step;
        private readonly int _capacity;
        private readonly List<float> _received = [];
        private TowerStream? _tower;
        private WindowDecoder? _decoder;
        private int _windowAudio;
        private int _wordStart;
        private int _textStart;
        private long _windowStart;
        private bool _anyWindow;
        private bool _anyFinal;
        private string _partial = "";

        public LiveStream(CausalAudioSpeechRecognizer owner, SpeechRecognitionOptions options)
        {
            _owner = owner;
            _options = options;
            _partials = (options.Live ?? new LiveTranscriptionOptions()).PartialResults;
            _step = owner._framesPerToken * owner._features.HopLength;
            int padding = (owner._leftPad + owner._rightPad) * _step;
            int window = (owner._maxFrames * owner._features.HopLength) - padding;
            _capacity = window - (window % _step);
        }

        /// <summary>Samples received so far.</summary>
        public long Received { get; private set; }

        public void Append(ReadOnlySpan<float> samples)
        {
            _received.AddRange(samples);
            Received += samples.Length;
        }

        /// <summary>Feeds the received audio into windows (closing every full one, and the last one when <paramref name="end"/>) and returns the updates.</summary>
        public List<SpeechRecognitionUpdate> Advance(bool end, CancellationToken cancellationToken)
        {
            var updates = new List<SpeechRecognitionUpdate>();
            while (_received.Count > 0)
            {
                if (_tower is null)
                {
                    Open();
                }

                int take = Math.Min(_received.Count, _capacity - _windowAudio);
                _tower!.Append(CollectionsMarshal.AsSpan(_received)[..take]);
                _received.RemoveRange(0, take);
                _windowAudio += take;
                if (_windowAudio == _capacity)
                {
                    Close(updates, cancellationToken);
                }
                else
                {
                    Step(closed: false, cancellationToken);
                    Collect(updates, last: false);
                }
            }

            if (end && (_tower is not null || !_anyWindow))
            {
                if (_tower is null)
                {
                    Open();
                }

                Close(updates, cancellationToken);
            }

            return updates;
        }

        // Starts a window at the received audio: a fresh decoder and the silent prefix (the stream states are overwritten row by row).
        private void Open()
        {
            _tower = new TowerStream(_owner);
            _tower.AppendSilence(_owner._leftPad * _step);
            _decoder = new WindowDecoder(_owner, _owner._session!, _options.Sampling);
            _windowAudio = 0;
            _wordStart = 0;
            _textStart = 0;
            _anyWindow = true;
        }

        // Pads the window's audio to whole steps, adds the right padding, runs the rest and yields the remaining words.
        private void Close(List<SpeechRecognitionUpdate> updates, CancellationToken cancellationToken)
        {
            int audio = (_windowAudio + _step - 1) / _step * _step;
            _tower!.AppendSilence(audio - _windowAudio + (_owner._rightPad * _step));
            Step(closed: true, cancellationToken);
            Collect(updates, last: true);
            _windowStart += _windowAudio;
            _tower = null;
            _decoder!.Dispose();
            _decoder = null;
        }

        private void Step(bool closed, CancellationToken cancellationToken)
        {
            foreach (var (block, rows) in _tower!.Advance(closed, cancellationToken))
            {
                _decoder!.AddRows(block, rows);
            }

            _decoder!.Advance(closed, cancellationToken);
        }

        // Yields the words completed since the last call (all of them when the window ends) and the word in progress.
        private void Collect(List<SpeechRecognitionUpdate> updates, bool last)
        {
            var tokens = _decoder!.Generated;
            var offset = _owner.SampleTime(_windowStart);
            bool close = last || _decoder.Ended;
            var (words, next, open, openStart) = _owner.WordTimings(tokens, _wordStart, tokens.Count, offset, closeLast: close);
            _wordStart = next;
            var received = _owner.SampleTime(Received);
            if (words.Count > 0)
            {
                // The text of the tokens up to the next word, as TranscribeAsync decodes the window (its text trimmed, windows joined by a space).
                string text = _owner._tokenizer.Decode(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(tokens)[_textStart..next], skipSpecial: true);
                if (_textStart == 0)
                {
                    text = (_anyFinal ? " " : "") + text.TrimStart();
                }

                if (close)
                {
                    text = text.TrimEnd();
                }

                _textStart = next;
                _anyFinal = true;
                updates.Add(new SpeechRecognitionUpdate
                {
                    Kind = SpeechRecognitionUpdateKind.Final,
                    Text = text,
                    Start = words[0].Start,
                    End = words[^1].End,
                    Words = words,
                    Language = _options.Language,
                    Received = received,
                });
            }

            if (!_partials)
            {
                return;
            }

            string partial = open.Length > 0 && _anyFinal ? " " + open : open;
            if (partial != _partial || words.Count > 0)
            {
                _partial = partial;
                var at = _owner.SampleTime(_windowStart + _windowAudio);
                updates.Add(new SpeechRecognitionUpdate
                {
                    Kind = SpeechRecognitionUpdateKind.Partial,
                    Text = partial,
                    Start = partial.Length > 0 ? TimeSpan.FromTicks(Math.Min(openStart.Ticks, at.Ticks)) : at,
                    End = at,
                    Language = _options.Language,
                    Received = received,
                });
            }
        }
    }
}
