using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Speech;

/// <summary>
/// The <see cref="ISpeechRecognizer"/> of speech models with a frame-aligned decoder (CTC heads and transducers such as Parakeet): a recording
/// up to the encoder's bound (e.g. 30 s) is one window of features over the whole recording, without padding; longer recordings run in
/// overlapping windows cut at quiet points (<see cref="FrameWindowing"/>, each word kept by one window), each with the features of its own
/// audio. Per window the encoder runs and the decoding on the host — CTC greedy or prefix beam search
/// (<see cref="SpeechRecognitionOptions.BeamSize"/>), greedy RNN-T or TDT. Each window becomes one
/// segment whose times are those of its first and last kept token (the stretch between its cuts without timestamps); with
/// <see cref="TimestampGranularity.Word"/> the words carry the times of their tokens. The graphs compile on the first request. One request
/// runs at a time; concurrent requests wait.
/// </summary>
internal sealed partial class FrameSpeechRecognizer : ISpeechRecognizer
{
    /// <summary>The word-start marker of SentencePiece vocabularies.</summary>
    private const char WordStart = '▁';

    /// <summary>How far two windows' emissions of one word may lie apart (see <see cref="KeepWords"/>).</summary>
    private const double JitterSeconds = 0.25;

    private readonly TaskModel _model;
    private readonly IAudioFeatureExtractor _features;
    private readonly FrameDecodingSettings _settings;
    private readonly ITokenizer _tokenizer;
    private readonly IServiceProvider? _services;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private SpeechEncoder? _encoder;
    private TransducerNetwork? _transducer;
    private bool _disposed;

    /// <summary>Creates the recognizer; nothing is compiled until the first request.</summary>
    /// <param name="model">A speech-recognition model with encoder, decoder, tokenizer and feature-extractor components.</param>
    /// <param name="services">The container a voice activity detector is resolved from for <see cref="SpeechRecognitionOptions.VoiceActivity"/>, or <see langword="null"/>.</param>
    public FrameSpeechRecognizer(TaskModel model, IServiceProvider? services = null)
    {
        _model = model;
        _services = services;
        _features = AudioFeatureExtractors.CreateRecognizerFrontEnd(model);
        _settings = FrameDecodingSettings.From(model.Description.Component(ModelComponentRoles.Decoder));
        _tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <summary>How recordings longer than the encoder's bound are split into windows (<see cref="FrameWindowing.Default"/>).</summary>
    internal FrameWindowing Windowing { get; set; } = FrameWindowing.Default;

    /// <inheritdoc/>
    public int SampleRate => _features.SampleRate;

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null)
        {
            return null;
        }

        return serviceType.IsInstanceOfType(_model) ? _model : serviceType.IsInstanceOfType(this) ? this : null;
    }

    /// <inheritdoc/>
    public async Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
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
        options ??= new SpeechRecognitionOptions();
        if (options.VoiceActivity is not null)
        {
            await foreach (var segment in VoiceActivityPresegmentation.TranscribeAsync(this, _services, audio, options, cancellationToken).ConfigureAwait(false))
            {
                yield return segment;
            }

            yield break;
        }

        ArgumentOutOfRangeException.ThrowIfLessThan(options.BeamSize, 1, nameof(options));
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var encoder = _encoder ??= await Task.Run(() => new SpeechEncoder(_model, _settings.IsCtc ? WellKnown.LogitsOutput : WellKnown.EncoderOutput), cancellationToken)
                .ConfigureAwait(false);
            if (!_settings.IsCtc)
            {
                _transducer ??= await Task.Run(() => new TransducerNetwork(_model), cancellationToken).ConfigureAwait(false);
            }

            encoder.SelectLanguage(options.Language);
            if (encoder.Channels != _features.Channels)
            {
                throw new InvalidDataException($"The encoder takes {encoder.Channels} feature channels, the feature extractor makes {_features.Channels}.");
            }

            var samples = audio.ConvertTo(SampleRate, 1).Samples;
            int hop = _features.HopLength;
            var state = new WindowState();
            if (samples.Length / hop <= encoder.MaxFrames)
            {
                var features = await Task.Run(() => _features.Extract(samples.Span), cancellationToken).ConfigureAwait(false);
                int content = Math.Max(Math.Min(features.Frames, samples.Length / hop), 1);
                var segment = await Task.Run(() => RecognizeWindow(encoder, features, 0, new FrameWindow(0, content, int.MaxValue), state, options, cancellationToken),
                    cancellationToken).ConfigureAwait(false);
                if (segment is not null)
                {
                    yield return segment;
                }

                yield break;
            }

            // Each window gets the features of its own samples, as transformers and NeMo give each chunk: front ends that normalize over the
            // recording (NeMo's per-feature normalization, wav2vec2's waveform normalization) would otherwise give a window the statistics of
            // minutes of other audio. The window's audio runs a few hops past its last frame so that frame is whole.
            var windows = Windowing.Plan(samples.Span, SampleRate, hop, samples.Length / hop, encoder.MaxFrames);
            foreach (var window in windows)
            {
                int first = window.Start * hop;
                int end = (int)Math.Min(samples.Length, ((long)window.Start + window.Frames + 4) * hop);
                var segment = await Task.Run(() =>
                {
                    var features = _features.Extract(samples.Span[first..end]);
                    return RecognizeWindow(encoder, features, window.Start, window, state, options, cancellationToken);
                }, cancellationToken).ConfigureAwait(false);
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

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _stream?.Dispose();
        _transducer?.Dispose();
        _encoder?.Dispose();
        (_features as IDisposable)?.Dispose();
        _gate.Dispose();
    }

    // Encodes and decodes one window; featureStart is the frame of the recording the features' first frame stands for.
    private TranscriptionSegment? RecognizeWindow(SpeechEncoder encoder, AudioFeatures features, int featureStart, FrameWindow window, WindowState state,
        SpeechRecognitionOptions options, CancellationToken cancellationToken)
    {
        int seek = window.Start;
        int frames = window.Frames;
        int encoded = Math.Max(frames, encoder.MinFrames);
        var buffer = new float[encoder.Channels * encoded];
        features.CopyWindow(seek - featureStart, encoded, buffer);
        encoder.Encode(buffer, encoded);
        var decoded = _settings.IsCtc
            ? options.BeamSize > 1
                ? CtcDecoding.BeamSearch(encoder.Output, encoder.Width, _settings.Blank, options.BeamSize)
                : CtcDecoding.Greedy(encoder.Output, encoder.Width, _settings.Blank)
            : TransducerDecoding.Greedy(_transducer!, _settings, encoder.Output, cancellationToken);
        double frameSeconds = (double)_features.HopLength / SampleRate;
        double rowSeconds = frameSeconds * _settings.RowFrames;
        double offset = seek * frameSeconds;
        int from = state.Cut;
        var tokens = KeepWords(decoded, window, state);
        int[] ids = [.. tokens.Select(t => t.Token)];
        string text = _tokenizer.Decode(ids, skipSpecial: true);
        if (string.IsNullOrWhiteSpace(text))
        {
            return null;
        }

        // The window's own stretch: from the previous cut to its cut (or its end), so that segments without timestamps follow each other.
        double first = Math.Max(seek, from) * frameSeconds;
        double last = Math.Min((long)seek + frames, window.Cut) * frameSeconds;
        bool timestamps = options.Timestamps != TimestampGranularity.None;
        double start = timestamps ? Math.Max(offset + (tokens[0].Row * rowSeconds), state.End) : first;
        double end = timestamps ? offset + ((tokens[^1].Row + tokens[^1].Rows) * rowSeconds) : last;
        end = Math.Max(start, Math.Min(end, offset + (frames * frameSeconds)));
        var words = options.Timestamps == TimestampGranularity.Word ? Words(tokens, offset, rowSeconds, state.End) : [];
        state.End = end;
        return new TranscriptionSegment
        {
            Start = TimeSpan.FromSeconds(start),
            End = TimeSpan.FromSeconds(end),
            Text = text,
            Tokens = ids,
            Language = options.Language,
            Words = words,
            AverageLogProbability = tokens.Average(t => (double)t.LogProbability),
        };
    }

    // The tokens of the words this window keeps: those starting at or after the previous window's threshold and before the cut (whole words,
    // a word's later tokens may lie past the cut). The next window keeps words starting from the cut, or from JitterSeconds after the end of
    // this window's last kept word when that is earlier: a word the windows place on different sides of the cut appears once (the two
    // windows' emissions of one word differ by a few rows), and one this window places after the cut but the next one before it is not lost.
    // When the last kept word runs past the cut (a cut inside a word: a stop closure can be quieter than a noisy pause), the next window keeps
    // words from that word's end less one row, so the remainder it hears at its start is not a second copy.
    private List<AlignedToken> KeepWords(List<AlignedToken> tokens, FrameWindow window, WindowState state)
    {
        if (state.Threshold <= 0 && window.Cut == int.MaxValue)
        {
            return tokens;
        }

        var kept = new List<AlignedToken>(tokens.Count);
        long lastStart = -1;
        long lastEnd = -1;
        int first = 0;
        for (int i = 1; i <= tokens.Count; i++)
        {
            if (i < tokens.Count && !IsWordStart(tokens[i].Token))
            {
                continue;
            }

            long start = window.Start + ((long)tokens[first].Row * _settings.RowFrames);
            if (start >= state.Threshold && start < window.Cut)
            {
                kept.AddRange(tokens.GetRange(first, i - first));
                lastStart = start;
                lastEnd = window.Start + ((long)(tokens[i - 1].Row + tokens[i - 1].Rows) * _settings.RowFrames);
            }

            first = i;
        }

        state.Cut = window.Cut;
        long jitter = (long)Math.Round(JitterSeconds * SampleRate / _features.HopLength);
        state.Threshold = lastStart < 0 ? window.Cut
            : lastEnd > window.Cut ? (int)Math.Max(window.Cut, lastEnd - _settings.RowFrames)
            : (int)Math.Min(lastEnd + jitter, window.Cut);
        return kept;
    }

    // SentencePiece pieces start a word with their marker; character vocabularies have a space token.
    private bool IsWordStart(int token) => _tokenizer.TokenString(token) is { Length: > 0 } piece && (piece[0] == WordStart || char.IsWhiteSpace(piece[0]));

    // Words start at word-start tokens (see IsWordStart); a word spans its tokens' rows, and starts no earlier than the previous window's last word ended.
    private List<WordTiming> Words(List<AlignedToken> tokens, double offset, double rowSeconds, double earliest)
    {
        var words = new List<WordTiming>();
        int first = 0;
        for (int i = 1; i <= tokens.Count; i++)
        {
            if (i < tokens.Count && !IsWordStart(tokens[i].Token))
            {
                continue;
            }

            var word = tokens.GetRange(first, i - first);
            string text = _tokenizer.Decode(word.Select(t => t.Token).ToArray(), skipSpecial: true);
            if (!string.IsNullOrWhiteSpace(text))
            {
                double probability = Math.Exp(word.Sum(t => (double)t.LogProbability));
                double start = Math.Max(offset + (word[0].Row * rowSeconds), earliest);
                double end = Math.Max(start, offset + ((word[^1].Row + word[^1].Rows) * rowSeconds));
                words.Add(new WordTiming(first == 0 ? text : " " + text.TrimStart(), TimeSpan.FromSeconds(start), TimeSpan.FromSeconds(end), (float)probability));
            }

            first = i;
        }

        return words;
    }

    // What one window passes to the next: where its words ended in frames (Cut: the stretch it covered, Threshold: where the next window's
    // words may start) and in seconds (End: its segment's end).
    private sealed class WindowState
    {
        public int Cut { get; set; }

        public int Threshold { get; set; }

        public double End { get; set; }
    }
}
