using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Speech;

/// <summary>
/// The <see cref="ISpeechRecognizer"/> of speech models with a frame-aligned decoder (CTC heads and transducers such as Parakeet): a recording
/// up to the encoder's bound (e.g. 30 s) is one window of features over the whole recording, without padding; longer recordings run in
/// overlapping windows cut at quiet points (<see cref="FrameWindowing"/>, each word kept by one window: <see cref="FrameWordMerge"/>), each
/// with the features of its own audio. Per window the encoder runs and the decoding on the host — CTC greedy or prefix beam search
/// (<see cref="SpeechRecognitionOptions.BeamSize"/>), greedy RNN-T or TDT. Each window becomes one
/// segment whose times are those of its first and last kept token (the stretch between its cuts without timestamps); with
/// <see cref="TimestampGranularity.Word"/> the words carry the times of their tokens. The graphs compile on the first request. One request
/// runs at a time; concurrent requests wait.
/// </summary>
internal sealed partial class FrameSpeechRecognizer : ISpeechRecognizer
{
    /// <summary>The word-start marker of SentencePiece vocabularies.</summary>
    private const char WordStart = '▁';

    /// <summary>How far two windows' emissions of one word may lie apart (see <see cref="FrameWordMerge"/>).</summary>
    private const double JitterSeconds = 0.25;

    private readonly TaskModel _model;
    private readonly IAudioFeatureExtractor _features;
    private readonly FrameDecodingSettings _settings;
    private readonly ITokenizer _tokenizer;
    private readonly IServiceProvider? _services;
    private readonly SpeechLanguagePrompt _languagePrompt;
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
        _languagePrompt = SpeechLanguagePrompt.From(model.Description.Component(ModelComponentRoles.Encoder));
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <summary>How recordings longer than the encoder's bound are split into windows (<see cref="FrameWindowing.Default"/>).</summary>
    internal FrameWindowing Windowing { get; set; } = FrameWindowing.Default;

    /// <inheritdoc/>
    public int SampleRate => _features.SampleRate;

    /// <inheritdoc/>
    /// <remarks>The tags of the encoder's language prompt (Nemotron ASR streaming, GigaAM-Multilingual-v2); empty for models without one.</remarks>
    public IReadOnlyList<string> SupportedLanguages => _languagePrompt.Languages;

    /// <inheritdoc/>
    /// <remarks>True when the encoder's language prompt defaults to its "auto" slot.</remarks>
    public bool CanDetectLanguage => _languagePrompt.CanDetectLanguage;

    /// <summary>
    /// <paramref name="options"/> with the language resolved (<see cref="SpeechLanguages.ResolveFor"/>), except a language mixture of a
    /// mixing prompt ("ru-en"), which the encoder takes as it is.
    /// </summary>
    private SpeechRecognitionOptions ResolveLanguage(SpeechRecognitionOptions? options)
    {
        options ??= new SpeechRecognitionOptions();
        return _languagePrompt.IsMixture(options.Language) ? options : SpeechLanguages.ResolveFor(this, options);
    }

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
        options = ResolveLanguage(options);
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
        options = ResolveLanguage(options);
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

            using var mono = audio.ConvertTo(SampleRate, 1, _model.BufferPool);
            var samples = mono.Samples;
            int hop = _features.HopLength;
            var state = new WindowState
            {
                Merge = new FrameWordMerge((long)Math.Round(JitterSeconds * SampleRate / hop), _settings.RowFrames),
            };
            if (samples.Length / hop <= encoder.MaxFrames)
            {
                using var features = await Task.Run(() => _features.Extract(samples.Span), cancellationToken).ConfigureAwait(false);
                int content = Math.Max(Math.Min(features.Frames, samples.Length / hop), 1);
                var segment = await Task.Run(() => RecognizeWindow(encoder, features, 0, new FrameWindow(0, content, int.MaxValue, int.MaxValue), state, options, cancellationToken),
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
                    using var features = _features.Extract(samples.Span[first..end]);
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
        _windowEncoder?.Dispose();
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
        string text = SingleSpaced(_tokenizer.Decode(ids, skipSpecial: true));
        if (string.IsNullOrWhiteSpace(text))
        {
            return null;
        }

        // The window's own stretch: from the previous keep boundary to its own (or its end), so that segments without timestamps follow each other.
        double first = Math.Max(seek, from) * frameSeconds;
        double last = Math.Min((long)seek + frames, window.Keep) * frameSeconds;
        bool timestamps = options.Timestamps != TimestampGranularity.None;
        double start = timestamps ? Math.Max(offset + (tokens[0].Row * rowSeconds), state.End) : first;
        double end = timestamps ? offset + ((tokens[^1].Row + tokens[^1].Rows) * rowSeconds) : last;
        end = Math.Max(start, Math.Min(end, offset + (frames * frameSeconds)));
        var words = options.Timestamps == TimestampGranularity.Word ? Words(CollectionsMarshal.AsSpan(tokens), offset, rowSeconds, state.End) : [];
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

    // The tokens of the words this window keeps (whole words; FrameWordMerge picks them across windows), after those of the previous
    // window's words it skipped at its start.
    private List<AlignedToken> KeepWords(List<AlignedToken> tokens, FrameWindow window, WindowState state)
    {
        state.Cut = window.Keep;
        if (window.Start == 0 && window.Keep == int.MaxValue)
        {
            return tokens;
        }

        var words = new List<FrameWord>();
        int first = 0;
        for (int i = 1; i <= tokens.Count; i++)
        {
            if (i < tokens.Count && !IsWordStart(tokens[i].Token))
            {
                continue;
            }

            long start = window.Start + ((long)tokens[first].Row * _settings.RowFrames);
            long end = window.Start + ((long)(tokens[i - 1].Row + tokens[i - 1].Rows) * _settings.RowFrames);
            string text = _tokenizer.Decode(tokens.GetRange(first, i - first).Select(t => t.Token).ToArray(), skipSpecial: true);
            words.Add(new FrameWord(first, i - first, start, end, WordKey(text)));
            first = i;
        }

        var (from, count, borrowed) = state.Merge.Keep(words, window.Keep, (long)window.Start + window.Frames);
        var kept = new List<AlignedToken>();
        foreach (var word in borrowed)
        {
            // The previous window's tokens of a word this window skipped, its rows moved to this window's start (the word starts after it).
            foreach (var token in state.Previous.GetRange(word.First, word.Count))
            {
                long frame = state.PreviousStart + ((long)token.Row * _settings.RowFrames);
                kept.Add(token with { Row = (int)Math.Max(0, (frame - window.Start) / _settings.RowFrames) });
            }
        }

        state.Previous = tokens;
        state.PreviousStart = window.Start;
        if (count > 0)
        {
            int begin = words[from].First;
            var last = words[from + count - 1];
            kept.AddRange(tokens.GetRange(begin, last.First + last.Count - begin));
        }

        return kept;
    }

    // Runs of spaces as one space: a word-start marker before a skipped control token (Nemotron 3.5 ASR ends every sentence with "▁" and a language
    // tag such as <en-US>, and the next word brings its own marker) would otherwise leave two spaces between the sentences (#1464).
    private static string SingleSpaced(string text)
    {
        if (!text.Contains("  ", StringComparison.Ordinal))
        {
            return text;
        }

        var result = new StringBuilder(text.Length);
        foreach (char c in text)
        {
            if (c != ' ' || result.Length == 0 || result[^1] != ' ')
            {
                result.Append(c);
            }
        }

        return result.ToString();
    }

    // A word's text in lower case without punctuation (the two windows of a word may punctuate or capitalize it differently).
    private static string WordKey(string text)
    {
        var key = new StringBuilder(text.Length);
        foreach (char c in text)
        {
            if (char.IsLetterOrDigit(c))
            {
                key.Append(char.ToLowerInvariant(c));
            }
        }

        return key.ToString();
    }

    // SentencePiece pieces start a word with their marker; character vocabularies have a space token.
    private bool IsWordStart(int token) => _tokenizer.TokenString(token) is { Length: > 0 } piece && (piece[0] == WordStart || char.IsWhiteSpace(piece[0]));

    // Words start at word-start tokens (see IsWordStart); a word spans its tokens' rows, and starts no earlier than the previous window's last word ended.
    // The first word's text is as decoded, later ones get one leading space; with `live` set every word's text is trimmed and gets one leading space,
    // the first one `firstPrefix` instead (the live updates' word texts, #1563: one string and one WordTiming per word, no per-word copies).
    private List<WordTiming> Words(ReadOnlySpan<AlignedToken> tokens, double offset, double rowSeconds, double earliest, bool live = false, string firstPrefix = "")
    {
        var words = new List<WordTiming>();
        int[]? rented = null;
        Span<int> ids = tokens.Length <= 256 ? stackalloc int[tokens.Length] : (rented = ArrayPool<int>.Shared.Rent(tokens.Length));
        try
        {
            int first = 0;
            for (int i = 1; i <= tokens.Length; i++)
            {
                if (i < tokens.Length && !IsWordStart(tokens[i].Token))
                {
                    continue;
                }

                var word = tokens[first..i];
                double logProbability = 0;
                for (int t = 0; t < word.Length; t++)
                {
                    ids[t] = word[t].Token;
                    logProbability += word[t].LogProbability;
                }

                string text = _tokenizer.Decode(ids[..word.Length], skipSpecial: true);
                if (!string.IsNullOrWhiteSpace(text))
                {
                    double start = Math.Max(offset + (word[0].Row * rowSeconds), earliest);
                    double end = Math.Max(start, offset + ((word[^1].Row + word[^1].Rows) * rowSeconds));
                    string shown = live ? string.Concat(words.Count == 0 ? firstPrefix : " ", text.AsSpan().Trim())
                        : first == 0 ? text : string.Concat(" ", text.AsSpan().TrimStart());
                    words.Add(new WordTiming(shown, TimeSpan.FromSeconds(start), TimeSpan.FromSeconds(end), (float)Math.Exp(logProbability)));
                }

                first = i;
            }
        }
        finally
        {
            if (rented is not null)
            {
                ArrayPool<int>.Shared.Return(rented);
            }
        }

        return words;
    }

    // What one window passes to the next: the stretch it covered in frames (Cut: its keep boundary), which words the next one keeps (Merge),
    // its decoded tokens and first frame (Previous, PreviousStart: words the next one skipped are borrowed from them) and where its segment
    // ended in seconds (End).
    private sealed class WindowState
    {
        public int Cut { get; set; }

        public required FrameWordMerge Merge { get; init; }

        public List<AlignedToken> Previous { get; set; } = [];

        public int PreviousStart { get; set; }

        public double End { get; set; }
    }
}
