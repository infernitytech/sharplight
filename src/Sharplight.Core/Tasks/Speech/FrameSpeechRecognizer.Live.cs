using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Speech;

internal sealed partial class FrameSpeechRecognizer
{
    private ConformerStreamEncoder? _stream;
    private LiveFrontEnd? _frontEnd;

    /// <summary>
    /// Transcribes live audio. Transducers with a cache-aware streaming encoder (Nemotron ASR streaming, <see cref="ConformerStreamEncoder"/>) run as
    /// they were trained to: each <see cref="LiveTranscriptionOptions.UpdateInterval"/> of new audio adds its feature frames, the encoder adds the whole
    /// attention chunks those frames complete (the rows equal the offline encoder's), and the RNN-T decoding continues over them with its state. A word
    /// is final once the next one starts (or the audio ends); the word being spoken is the partial text. Nothing is revised, and the stream has no
    /// length limit. Every other model re-decodes (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>'s default).
    /// </summary>
    /// <param name="audio">The audio, in order (any rate and channel count).</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops between steps; the enumeration ends.</param>
    public IAsyncEnumerable<SpeechRecognitionUpdate> TranscribeLiveAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= new SpeechRecognitionOptions();
        if (!StreamsNatively)
        {
            return LiveTranscription.ReDecodeAsync(this, audio, options, cancellationToken);
        }

        return BackgroundCompute.StreamAsync(token => LiveCoreAsync(audio, options, token), cancellationToken);
    }

    /// <summary>Whether <see cref="TranscribeLiveAsync"/> streams natively: a transducer with the streaming encoder graph and a front end without recording-wide steps.</summary>
    internal bool StreamsNatively => !_settings.IsCtc && ConformerStreamEncoder.Supports(_model) && FrontEnd.Streamable;

    private LiveFrontEnd FrontEnd => _frontEnd ??= LiveFrontEnd.From(_model.Description.Component(ModelComponentRoles.FeatureExtractor), _features.HopLength);

    private async IAsyncEnumerable<SpeechRecognitionUpdate> LiveCoreAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var settings = options.Live ?? new LiveTranscriptionOptions();
        long interval = Math.Max(1, (long)(settings.UpdateInterval.TotalSeconds * SampleRate));
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var encoder = _encoder ??= await Task.Run(() => new SpeechEncoder(_model, WellKnown.EncoderOutput), cancellationToken).ConfigureAwait(false);
            _transducer ??= await Task.Run(() => new TransducerNetwork(_model), cancellationToken).ConfigureAwait(false);
            _stream ??= await Task.Run(() => new ConformerStreamEncoder(_model, cancellationToken), cancellationToken).ConfigureAwait(false);
            encoder.SelectLanguage(options.Language);
            if (_stream.Channels != _features.Channels)
            {
                throw new InvalidDataException($"The encoder takes {_stream.Channels} feature channels, the feature extractor makes {_features.Channels}.");
            }

            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var (reader, reading) = LiveTranscription.Read(audio, SampleRate, stop.Token);
            try
            {
                var live = new LiveStream(this, _stream, encoder.PromptVector() is { } prompt ? (float[])prompt.Clone() : null, options);
                long stepped = 0;
                bool running = true;
                while (running)
                {
                    running = await LiveTranscription.WaitForAsync(reader, live.Append, () => live.Received, stepped, interval, cancellationToken).ConfigureAwait(false);
                    stepped = live.Received;
                    bool end = !running;
                    var updates = await Task.Run(() => live.Advance(end, cancellationToken), cancellationToken).ConfigureAwait(false);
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
    private sealed class LiveStream
    {
        private readonly FrameSpeechRecognizer _owner;
        private readonly ConformerStreamEncoder _encoder;
        private readonly float[]? _prompt;
        private readonly SpeechRecognitionOptions _options;
        private readonly bool _partials;
        private readonly List<float> _samples = [];
        private readonly List<AlignedToken> _pending = [];
        private long _sampleBase;
        private int _skip;
        private bool _anyFinal;
        private double _wordsEnd;
        private string _partial = "";

        public LiveStream(FrameSpeechRecognizer owner, ConformerStreamEncoder encoder, float[]? prompt, SpeechRecognitionOptions options)
        {
            _owner = owner;
            _encoder = encoder;
            _prompt = prompt;
            _options = options;
            _partials = (options.Live ?? new LiveTranscriptionOptions()).PartialResults;
            encoder.Reset();
            owner._transducer!.Reset(owner._settings.Blank);
        }

        /// <summary>Samples received so far.</summary>
        public long Received { get; private set; }

        public void Append(float[] samples)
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
            var tokens = new List<AlignedToken>();
            while (_encoder.Rows < ready)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int first = _encoder.Rows;
                int last = _encoder.RunEnd(ready);
                long windowStart = _encoder.WindowStart(first);
                long windowEnd = Math.Min(frames, _encoder.FramesFor(last));
                int count = (int)(windowEnd - windowStart);
                var window = Features(windowStart, count, end);
                var rows = _encoder.Encode(window, count, last, _prompt);
                tokens.AddRange(TransducerDecoding.Continue(_owner._transducer!, _owner._settings, rows, first, ref _skip, cancellationToken));
                Trim(_encoder.WindowStart(last));
            }

            Collect(tokens, end, updates);
            return updates;
        }

        // Channel-major features [channels, count] of frames [start, start + count): the front end runs over the samples from MarginFrames before them, so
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
            var features = _owner._features.Extract(samples);
            var window = new float[features.Channels * count];
            features.CopyWindow((int)(start - (from / hop)), count, window);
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

        // Words whose next word has started (all at the end) are final; the word being spoken is the partial text.
        private void Collect(List<AlignedToken> tokens, bool end, List<SpeechRecognitionUpdate> updates)
        {
            _pending.AddRange(tokens);
            int finished = end ? _pending.Count : 0;
            if (!end)
            {
                for (int i = _pending.Count - 1; i > 0; i--)
                {
                    if (_owner.IsWordStart(_pending[i].Token))
                    {
                        finished = i;
                        break;
                    }
                }
            }

            double frameSeconds = (double)_owner._features.HopLength / _owner.SampleRate;
            double rowSeconds = frameSeconds * _owner._settings.RowFrames;
            var received = TimeSpan.FromSeconds((double)Received / _owner.SampleRate);
            if (finished > 0)
            {
                var done = _pending.GetRange(0, finished);
                _pending.RemoveRange(0, finished);
                var words = _owner.Words(done, 0, rowSeconds, 0);
                if (words.Count > 0)
                {
                    string text = string.Join(" ", words.Select(w => w.Text.Trim()));
                    var timed = words.Select((w, i) => w with { Text = (i == 0 && !_anyFinal ? "" : " ") + w.Text.Trim() }).ToList();
                    updates.Add(new SpeechRecognitionUpdate
                    {
                        Kind = SpeechRecognitionUpdateKind.Final,
                        Text = (_anyFinal ? " " : "") + text,
                        Start = timed[0].Start,
                        End = timed[^1].End,
                        Words = timed,
                        Language = _options.Language,
                        Received = received,
                    });
                    _anyFinal = true;
                    _wordsEnd = timed[^1].End.TotalSeconds;
                }
            }

            if (!_partials)
            {
                return;
            }

            string partial = "";
            var at = TimeSpan.FromSeconds(_encoder.Rows * rowSeconds);
            var from = at;
            if (_pending.Count > 0)
            {
                partial = SingleSpaced(_owner._tokenizer.Decode([.. _pending.Select(t => t.Token)], skipSpecial: true)).Trim();
                from = TimeSpan.FromSeconds(Math.Min(at.TotalSeconds, Math.Max(_pending[0].Row * rowSeconds, _wordsEnd)));
                if (partial.Length > 0 && _anyFinal)
                {
                    partial = " " + partial;
                }
            }

            if (partial != _partial || finished > 0)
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
    }
}
