using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Speech;

internal sealed partial class FrameSpeechRecognizer
{
    private ConformerStreamEncoder? _stream;
    private SpeechEncoder? _windowEncoder;
    private LiveFrontEnd? _frontEnd;

    /// <summary>The attention chunk (rows) of native cache-aware live streams (tests), or <see langword="null"/> for the one nearest the update interval.</summary>
    internal int? LiveChunkRows { get; set; }

    /// <summary>Receives the bytes each native live step allocated on its thread (tests, #1547), or <see langword="null"/>.</summary>
    internal Action<long>? LiveStepAllocated { get; set; }

    /// <summary>A live transcription in progress: takes the received samples and turns them into updates.</summary>
    private interface ILiveStream
    {
        /// <summary>Samples received so far.</summary>
        public long Received { get; }

        /// <summary>Takes newly received samples.</summary>
        public void Append(ReadOnlySpan<float> samples);

        /// <summary>Encodes and decodes what the received audio allows (everything when <paramref name="end"/>) and returns the updates.</summary>
        public List<SpeechRecognitionUpdate> Advance(bool end, CancellationToken cancellationToken);
    }

    /// <summary>
    /// Transcribes live audio. Transducers with a cache-aware streaming encoder (Nemotron ASR streaming, <see cref="ConformerStreamEncoder"/>) run as
    /// they were trained to: each <see cref="LiveTranscriptionOptions.UpdateInterval"/> of new audio adds its feature frames, the encoder adds the whole
    /// attention chunks those frames complete (the rows equal the offline encoder's), and the RNN-T decoding continues over them with its state. A word
    /// is final once the next one starts (or the audio ends); the word being spoken is the partial text. Nothing is revised, and the stream has no
    /// length limit. Transducers trained with limited attention context for buffered streaming (Parakeet Unified, <see cref="WellKnown.EncodeWindowGraph"/>)
    /// run NeMo's buffered streaming (<see cref="BufferedLiveStream"/>): each step encodes a sliding window of left context, chunk and right context with
    /// the attention limits they were trained with and decodes the chunk's rows. Every other model re-decodes
    /// (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>'s default).
    /// </summary>
    /// <param name="audio">The audio, in order (any rate and channel count).</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops between steps; the enumeration ends.</param>
    public IAsyncEnumerable<SpeechRecognitionUpdate> TranscribeLiveAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options = ResolveLanguage(options);
        if (!StreamsNatively)
        {
            return LiveTranscription.ReDecodeAsync(this, audio, options, cancellationToken);
        }

        return BackgroundCompute.StreamAsync(token => LiveCoreAsync(audio, options, token), cancellationToken);
    }

    /// <summary>
    /// Whether <see cref="TranscribeLiveAsync"/> streams natively: a transducer with the streaming encoder graph and a front end without recording-wide steps, or
    /// one with the window graph of buffered streaming (<see cref="StreamsBuffered"/>).
    /// </summary>
    internal bool StreamsNatively => !_settings.IsCtc && ((ConformerStreamEncoder.Supports(_model) && FrontEnd.Streamable) || StreamsBuffered);

    /// <summary>Whether <see cref="TranscribeLiveAsync"/> runs buffered streaming (a transducer whose encoder has <see cref="WellKnown.EncodeWindowGraph"/>).</summary>
    internal bool StreamsBuffered => !_settings.IsCtc && !ConformerStreamEncoder.Supports(_model)
        && _model.Description.Components.Any(c => c.Role == ModelComponentRoles.Encoder && c.Graphs.Contains(WellKnown.EncodeWindowGraph));

    private LiveFrontEnd FrontEnd => _frontEnd ??= LiveFrontEnd.From(_model.Description.Component(ModelComponentRoles.FeatureExtractor), _features.HopLength);

    private async IAsyncEnumerable<SpeechRecognitionUpdate> LiveCoreAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var settings = options.Live ?? new LiveTranscriptionOptions();
        long interval = Math.Max(1, (long)(settings.UpdateInterval.TotalSeconds * SampleRate));
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            _transducer ??= await Task.Run(() => new TransducerNetwork(_model), cancellationToken).ConfigureAwait(false);
            ILiveStream live;
            if (StreamsBuffered)
            {
                var geometry = BufferedLiveStream.Geometry.Choose(_model.Description.Component(ModelComponentRoles.Encoder), settings.UpdateInterval,
                    (double)_settings.RowFrames * _features.HopLength / SampleRate);
                _windowEncoder ??= await Task.Run(() => new SpeechEncoder(_model, WellKnown.EncoderOutput, WellKnown.EncodeWindowGraph,
                    BufferedLiveStream.FrameBound(_model.Description.Component(ModelComponentRoles.Encoder), _settings.RowFrames), cancellationToken), cancellationToken)
                    .ConfigureAwait(false);
                if (_windowEncoder.Channels != _features.Channels)
                {
                    throw new InvalidDataException($"The encoder takes {_windowEncoder.Channels} feature channels, the feature extractor makes {_features.Channels}.");
                }

                _windowEncoder.SelectLanguage(options.Language);
                live = new BufferedLiveStream(this, _windowEncoder, geometry, options);

                // A step takes a whole chunk: wake up per chunk.
                interval = (long)geometry.Chunk * _settings.RowFrames * _features.HopLength;
            }
            else
            {
                var encoder = _encoder ??= await Task.Run(() => new SpeechEncoder(_model, WellKnown.EncoderOutput), cancellationToken).ConfigureAwait(false);
                encoder.SelectLanguage(options.Language);
                _stream ??= await Task.Run(() => new ConformerStreamEncoder(_model, cancellationToken), cancellationToken).ConfigureAwait(false);
                if (_stream.Channels != _features.Channels)
                {
                    throw new InvalidDataException($"The encoder takes {_stream.Channels} feature channels, the feature extractor makes {_features.Channels}.");
                }

                live = new LiveStream(this, _stream, encoder.PromptVector() is { } prompt ? (float[])prompt.Clone() : null, options);
            }

            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var (reader, reading) = LiveTranscription.Read(audio, SampleRate, stop.Token, _model.BufferPool);
            try
            {
                long stepped = 0;
                bool running = true;
                while (running)
                {
                    running = await LiveTranscription.ReceiveAsync(reader, live.Append, () => live.Received, stepped, interval, cancellationToken).ConfigureAwait(false);
                    stepped = live.Received;
                    bool end = !running;
                    var updates = await Task.Run(() => LiveTranscription.Step(() => live.Advance(end, cancellationToken), LiveStepAllocated), cancellationToken)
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

    /// <summary>
    /// What the live path needs to know of the front end: how far a frame's samples reach (it is exact once they arrived, and a stretch of samples gives exact
    /// frames from <see cref="MarginFrames"/> on), and whether frames depend only on their own samples (no normalization or clamp over the recording).
    /// </summary>
    private sealed record LiveFrontEnd(bool Streamable, int Lead, int Span, int MarginFrames)
    {
        public static LiveFrontEnd From(ModelComponent component, int hop)
        {
            int fft = component.ConfigValue("fftSize", 0);
            bool center = component.ConfigValue("center", true);
            bool streamable = component.ConfigValue("type", "") == LogMelSpectrogram.Type
                && fft > 0
                && component.ConfigValue("normalize", "none") == "none"
                && component.ConfigValue("dynamicRange", 0.0) == 0
                && component.ConfigValue("trailingPadding", 0) == 0
                && component.ConfigValue("edgePadding", 0) == 0;
            return new LiveFrontEnd(streamable, center ? fft / 2 : 0, fft, ((fft + hop - 1) / hop) + 1);
        }
    }

    /// <summary>
    /// A live transcription: the received samples from the first one a later frame needs, the streaming encoder's progress, the decoder state and the tokens not
    /// yet final.
    /// </summary>
    private sealed class LiveStream : ILiveStream
    {
        private readonly FrameSpeechRecognizer _owner;
        private readonly ConformerStreamEncoder _encoder;
        private readonly float[]? _prompt;
        private readonly LiveWords _words;
        private readonly List<float> _samples = [];

        // The tokens one Advance decodes (LiveWords.Collect copies them), reused across steps (#1563).
        private readonly List<AlignedToken> _tokens = [];
        private long _sampleBase;
        private int _skip;

        public LiveStream(FrameSpeechRecognizer owner, ConformerStreamEncoder encoder, float[]? prompt, SpeechRecognitionOptions options)
        {
            _owner = owner;
            _encoder = encoder;
            _prompt = prompt;
            _words = new LiveWords(owner, options);
            encoder.Reset(owner.LiveChunkRows ?? ConformerStreamEncoder.ChooseChunkRows(encoder.ChunkChoices, (options.Live ?? new LiveTranscriptionOptions()).UpdateInterval,
                (double)owner._settings.RowFrames * owner._features.HopLength / owner.SampleRate));
            owner._transducer!.Reset(owner._settings.Blank);
        }

        /// <summary>Samples received so far.</summary>
        public long Received { get; private set; }

        public void Append(ReadOnlySpan<float> samples)
        {
            _samples.AddRange(samples);
            Received += samples.Length;
        }

        /// <summary>Encodes and decodes the rows the received audio completes (all of them when <paramref name="end"/>) and returns the updates.</summary>
        public List<SpeechRecognitionUpdate> Advance(bool end, CancellationToken cancellationToken)
        {
            var updates = new List<SpeechRecognitionUpdate>();
            var front = _owner.FrontEnd;
            int hop = _owner._features.HopLength;
            // The frames the offline recognizer encodes (the whole hops of the recording, at least one), or those whose samples all arrived.
            long reach = Received + front.Lead - front.Span;
            long frames = end ? Math.Max(1, Received / hop) : reach < 0 ? 0 : (reach / hop) + 1;
            int ready = _encoder.ReadyRows(frames, end);
            var tokens = _tokens;
            tokens.Clear();
            while (_encoder.Rows < ready)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int first = _encoder.Rows;
                int last = _encoder.RunEnd(ready);
                long windowStart = _encoder.WindowStart(first);
                long windowEnd = Math.Min(frames, _encoder.FramesFor(last));
                int count = (int)(windowEnd - windowStart);
                float[] window = Features(windowStart, count, end);
                try
                {
                    var rows = _encoder.Encode(window.AsSpan(0, _owner._features.Channels * count), count, last, _prompt);
                    TransducerDecoding.Continue(_owner._transducer!, _owner._settings, rows, first, ref _skip, tokens, cancellationToken);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(window);
                }

                Trim(_encoder.WindowStart(last));
            }

            _words.Collect(tokens, [], end, _encoder.Rows, Received, updates);
            return updates;
        }

        // Channel-major features [channels, count] of frames [start, start + count) in an array rented from ArrayPool<float>.Shared (the caller returns it;
        // it may be longer): the front end runs over the samples from MarginFrames before them, so
        // their pre-emphasis and padding at the stretch's start reach no frame used, and up to the samples the last frame needs (or the end of the stream).
        private float[] Features(long start, int count, bool end)
        {
            var front = _owner.FrontEnd;
            int hop = _owner._features.HopLength;
            long from = Math.Max(0, (start - front.MarginFrames) * hop);
            long to = Math.Min(Received, ((start + count) * hop) + front.Span);
            if (end && to + hop >= Received)
            {
                to = Received;
            }

            if (from < _sampleBase)
            {
                throw new InvalidOperationException($"Live transcription: samples from {from} were dropped (kept from {_sampleBase}).");
            }

            var samples = CollectionsMarshal.AsSpan(_samples)[(int)(from - _sampleBase)..(int)(to - _sampleBase)];
            using var features = _owner._features.Extract(samples);
            var window = ArrayPool<float>.Shared.Rent(features.Channels * count);
            features.CopyWindow((int)(start - (from / hop)), count, window.AsSpan(0, features.Channels * count));
            return window;
        }

        // Drops the samples no later run reads (runs start no earlier than the next window's margin).
        private void Trim(long nextWindowStart)
        {
            long keep = Math.Max(0, (nextWindowStart - _owner.FrontEnd.MarginFrames) * _owner._features.HopLength);
            int drop = (int)Math.Min(_samples.Count, keep - _sampleBase);
            if (drop > 0)
            {
                _samples.RemoveRange(0, drop);
                _sampleBase += drop;
            }
        }
    }
}
