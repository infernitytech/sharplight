using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Speech;

/// <summary>
/// The <see cref="ISpeechRecognizer"/> of encoder-decoder speech models whose decoder is prompted with control tokens (Whisper and its
/// derivatives): host-side features over the whole recording, then window by window (the encoder's fixed window, e.g. 30 s) the encoder,
/// language detection when no language is given, and the decoding loop with the timestamp rules (greedy, sampled or beam search). Long recordings advance by the last
/// complete timestamp segment of each window, as the reference implementations do. The graphs compile on the first request. One
/// request runs at a time; concurrent requests wait.
/// </summary>
internal sealed class EncoderDecoderSpeechRecognizer : ISpeechRecognizer
{
    /// <summary>A window counts as silence when its no-speech probability is above this and its text is unlikely (see below).</summary>
    private const double NoSpeechThreshold = 0.6;

    /// <summary>The mean log probability below which the text of a probable no-speech window is dropped.</summary>
    private const double LogProbabilityThreshold = -1.0;

    private readonly TaskModel _model;
    private readonly IAudioFeatureExtractor _features;
    private readonly SpeechTokenProtocol _protocol;
    private readonly ITokenizer _tokenizer;
    private readonly WaveformChunking? _chunking;
    private readonly IServiceProvider? _services;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private SpeechEncoderDecoder? _network;
    private bool _disposed;

    /// <summary>Creates the recognizer; nothing is compiled until the first request.</summary>
    /// <param name="model">A speech-recognition model with encoder, decoder, tokenizer and feature-extractor components.</param>
    /// <param name="services">The container a voice activity detector is resolved from for <see cref="SpeechRecognitionOptions.VoiceActivity"/>, or <see langword="null"/>.</param>
    public EncoderDecoderSpeechRecognizer(TaskModel model, IServiceProvider? services = null)
    {
        _model = model;
        _services = services;
        _features = AudioFeatureExtractors.CreateRecognizerFrontEnd(model);
        var metadata = model.Metadata(ModelComponentRoles.Decoder);
        _protocol = SpeechTokenProtocol.From(metadata);
        _chunking = WaveformChunking.From(metadata, _features.SampleRate);
        _tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public int SampleRate => _features.SampleRate;

    /// <inheritdoc/>
    public IReadOnlyList<string> SupportedLanguages => _protocol.Languages;

    /// <inheritdoc/>
    /// <remarks>Multilingual models without a default language (<see cref="SpeechKeys.DefaultLanguage"/>) detect it from the first window (Whisper).</remarks>
    public bool CanDetectLanguage => _protocol.IsMultilingual && _protocol.DefaultLanguage is null;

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
        options = SpeechLanguages.ResolveFor(this, options ?? new SpeechRecognitionOptions());
        var segments = new List<TranscriptionSegment>();
        await foreach (var segment in TranscribeStreamingAsync(audio, options, cancellationToken).ConfigureAwait(false))
        {
            segments.Add(segment);
        }

        string text = string.Concat(segments.Select(s => s.Text)).Trim();
        string? language = options?.Language ?? segments.FirstOrDefault()?.Language;
        return new SpeechRecognitionResult(text, language, segments, audio.Duration);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Returns at once: recognition runs on a background task (<see cref="BackgroundCompute"/>), one request at a time per client, and
    /// queues the segments for the caller without waiting for them to be consumed.
    /// </remarks>
    public IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
        CancellationToken cancellationToken = default)
        => BackgroundCompute.StreamAsync(token => TranscribeCoreAsync(audio, options, token), cancellationToken);

    private async IAsyncEnumerable<TranscriptionSegment> TranscribeCoreAsync(AudioBuffer audio, SpeechRecognitionOptions? options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options = SpeechLanguages.ResolveFor(this, options ?? new SpeechRecognitionOptions());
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
            var network = _network ??= await Task.Run(() => new SpeechEncoderDecoder(_model), cancellationToken).ConfigureAwait(false);
            if (network.FeatureChannels != _features.Channels)
            {
                throw new InvalidDataException($"The encoder takes {network.FeatureChannels} feature channels, the feature extractor makes {_features.Channels}.");
            }

            long requestStarted = System.Diagnostics.Stopwatch.GetTimestamp();
            var samples = audio.ConvertTo(SampleRate, 1).Samples;
            if (_chunking is not null)
            {
                await foreach (var segment in TranscribeChunksAsync(network, samples.AsArray(), _chunking, options, cancellationToken).ConfigureAwait(false))
                {
                    yield return segment;
                }

                await WriteTimingAsync(network, requestStarted).ConfigureAwait(false);
                yield break;
            }

            var features = await Task.Run(() => ExtractFeatures(network, samples.Span), cancellationToken).ConfigureAwait(false);
            var state = new RecognitionState(options, samples.Length / _features.HopLength, PromptHistory(options));
            while (state.Seek < state.ContentFrames)
            {
                var segments = await Task.Run(() => RecognizeWindow(network, features, state, cancellationToken), cancellationToken).ConfigureAwait(false);
                foreach (var segment in segments)
                {
                    yield return segment;
                }
            }

            await WriteTimingAsync(network, requestStarted).ConfigureAwait(false);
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
        _network?.Dispose();
        (_features as IDisposable)?.Dispose();
        _gate.Dispose();
    }

    /// <summary>
    /// Recognizes a recording chunk by chunk (<see cref="WaveformChunking"/>): each chunk gets its own features and windows, its segments move to
    /// the chunk's place in the recording, and the texts of later chunks start with the language's separator.
    /// </summary>
    private async IAsyncEnumerable<TranscriptionSegment> TranscribeChunksAsync(SpeechEncoderDecoder network, float[] samples, WaveformChunking chunking,
        SpeechRecognitionOptions options, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var history = PromptHistory(options);
        int? language = null;
        bool first = true;
        foreach (var (start, end) in chunking.Split(samples))
        {
            var features = await Task.Run(() => ExtractFeatures(network, samples.AsSpan(start, end - start)), cancellationToken).ConfigureAwait(false);
            var state = new RecognitionState(options, (end - start) / _features.HopLength, history) { Language = language };
            var offset = TimeSpan.FromSeconds((double)start / SampleRate);
            while (state.Seek < state.ContentFrames)
            {
                var segments = await Task.Run(() => RecognizeWindow(network, features, state, cancellationToken), cancellationToken).ConfigureAwait(false);
                foreach (var segment in segments)
                {
                    string text = segment.Text.Trim();
                    yield return segment with
                    {
                        Start = segment.Start + offset,
                        End = segment.End + offset,
                        Text = first ? text : chunking.Separator(segment.Language) + text,
                        Words = [.. segment.Words.Select(w => w with { Start = w.Start + offset, End = w.End + offset })],
                    };
                    first = false;
                }
            }

            language = state.Language;
        }
    }

    /// <summary>Writes the request's stage report to stderr when <c>SHARPLIGHT_SPEECH_TIMING=1</c> (<see cref="SpeechStageTiming"/>).</summary>
    private static async Task WriteTimingAsync(SpeechEncoderDecoder network, long requestStarted)
    {
        if (network.Timing is { } timing)
        {
            await Console.Error.WriteAsync(timing.TakeReport(System.Diagnostics.Stopwatch.GetTimestamp() - requestStarted,
                ("encoder", network.EncoderModel), ("decoder", network.DecoderModel))).ConfigureAwait(false);
        }
    }

    private AudioFeatures ExtractFeatures(SpeechEncoderDecoder network, ReadOnlySpan<float> samples)
    {
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        var features = _features.Extract(samples);
        network.Timing?.Add(SpeechStageTiming.Stage.Features, started, null);
        return features;
    }

    private List<int> PromptHistory(SpeechRecognitionOptions options)
        => string.IsNullOrWhiteSpace(options.Prompt) ? [] : [.. _tokenizer.Encode(" " + options.Prompt.Trim(), addSpecial: false, parseSpecial: false)];

    /// <summary>Decodes the window at <see cref="RecognitionState.Seek"/>, advances the seek position and returns the window's segments.</summary>
    private List<TranscriptionSegment> RecognizeWindow(SpeechEncoderDecoder network, AudioFeatures features, RecognitionState state, CancellationToken cancellationToken)
    {
        int windowFrames = network.FeatureFrames;
        int segmentFrames = Math.Min(windowFrames, state.ContentFrames - state.Seek);
        // Variable-length encoders take just the remaining content; fixed windows are filled up with the front end's padding.
        int encodedFrames = network.VariableLength ? Math.Max(segmentFrames, network.MinFeatureFrames) : windowFrames;
        var window = new float[network.FeatureChannels * encodedFrames];
        features.CopyWindow(state.Seek, encodedFrames, window);
        network.Encode(window, encodedFrames);
        state.Language ??= DetectLanguage(network, state.Options);

        // Timestamps decide what is returned, not how windows advance (#942): a recording longer than one window is always decoded with
        // timestamp tokens (as openai-whisper and transformers' long-form generation do), so each window continues after its last complete
        // segment instead of jumping a whole window and losing the sentence cut at its end. Without requested timestamps the window's
        // segments are then merged into one (MergeWindow); a single window keeps the plain decoding (transformers' short-form default).
        bool longForm = state.ContentFrames > windowFrames;
        bool timestamps = _protocol.HasTimestamps && (state.Options.Timestamps != TimestampGranularity.None || longForm);
        var decoding = DecodeWindow(network, state, timestamps, cancellationToken);
        double frameSeconds = (double)_features.HopLength / SampleRate;
        double offset = state.Seek * frameSeconds;
        string? language = state.Language is int languageToken ? _protocol.LanguageCode(languageToken) : null;
        if (decoding.NoSpeechProbability > NoSpeechThreshold && decoding.AverageLogProbability < LogProbabilityThreshold)
        {
            state.Seek += segmentFrames;
            return [];
        }

        var segments = new List<TranscriptionSegment>();
        var tokens = decoding.Tokens;
        int framesPerRow = windowFrames / network.MaxSourceRows;
        int begin = _protocol.TimestampBeginId ?? int.MaxValue;
        bool singleTimestampEnding = tokens.Count >= 2 && tokens[^2] < begin && tokens[^1] >= begin;
        var boundaries = new List<int>();
        for (int i = 1; i < tokens.Count; i++)
        {
            if (tokens[i] >= begin && tokens[i - 1] >= begin)
            {
                boundaries.Add(i);
            }
        }

        if (timestamps && boundaries.Count > 0)
        {
            if (singleTimestampEnding)
            {
                boundaries.Add(tokens.Count);
            }

            int last = 0;
            foreach (int boundary in boundaries)
            {
                var slice = tokens.Skip(last).Take(boundary - last).ToArray();
                AddSegment(segments, slice, offset + ((slice[0] - begin) * _protocol.TimestampStep), offset + ((slice[^1] - begin) * _protocol.TimestampStep),
                    decoding, language);
                last = boundary;
            }

            // Continue after the last complete segment; a window that ended in silence (a lone timestamp) is consumed whole.
            int advance = singleTimestampEnding ? segmentFrames : (tokens[last - 1] - begin) * framesPerRow;
            int seek = state.Seek + (advance > 0 ? advance : segmentFrames);
            if (AddWords(network, state, segments, decoding, segmentFrames, offset, cancellationToken) is double lastWordEnd && !singleTimestampEnding
                && lastWordEnd > offset)
            {
                // The reference continues at the last word's end instead.
                seek = (int)Math.Round(lastWordEnd / frameSeconds, MidpointRounding.ToEven);
            }

            state.Seek = seek;
        }
        else
        {
            double duration = segmentFrames * frameSeconds;
            int lastTimestamp = tokens.LastOrDefault(t => t >= begin, -1);
            if (timestamps && lastTimestamp > begin)
            {
                duration = (lastTimestamp - begin) * _protocol.TimestampStep;
            }

            AddSegment(segments, tokens, offset, offset + duration, decoding, language);
            AddWords(network, state, segments, decoding, segmentFrames, offset, cancellationToken);
            state.Seek += segmentFrames;
        }

        if (decoding.Temperature > 0.5f)
        {
            // As in the reference: text sampled at a high temperature does not prompt later windows, nor does anything before it.
            state.History.Clear();
        }
        else if (state.Options.ConditionOnPreviousText)
        {
            state.History.AddRange(tokens);
        }

        return timestamps && state.Options.Timestamps == TimestampGranularity.None
            ? MergeWindow(segments, offset, state.Seek * frameSeconds, decoding, language)
            : segments;
    }

    /// <summary>
    /// The window's segments as one segment without timestamps (<see cref="TimestampGranularity.None"/> on a window decoded with them): its text
    /// tokens, spanning the window from <paramref name="start"/> to where the next window starts.
    /// </summary>
    private List<TranscriptionSegment> MergeWindow(List<TranscriptionSegment> segments, double start, double end, WindowDecoding decoding, string? language)
    {
        if (segments.Count == 0)
        {
            return segments;
        }

        int[] text = [.. segments.SelectMany(s => s.Tokens).Where(t => t != _protocol.EndId && !(t >= _protocol.TimestampBeginId))];
        var merged = new List<TranscriptionSegment>();
        AddSegment(merged, text, start, Math.Max(end, segments[^1].End.TotalSeconds), decoding, language);
        return merged;
    }

    /// <summary>
    /// Word timings of the window's segments (<see cref="TimestampGranularity.Word"/> on a model with an alignment graph): the segments are
    /// replaced by copies with words, and the end of the last word (seconds) is returned; null when nothing was aligned.
    /// </summary>
    private double? AddWords(SpeechEncoderDecoder network, RecognitionState state, List<TranscriptionSegment> segments, WindowDecoding decoding,
        int segmentFrames, double offset, CancellationToken cancellationToken)
    {
        if (state.Options.Timestamps != TimestampGranularity.Word || !network.CanAlign || segments.Count == 0)
        {
            return null;
        }

        var text = new List<int>();
        var probabilities = decoding.TokenProbabilities is null ? null : new List<float>();
        foreach (var segment in segments)
        {
            text.AddRange(segment.Tokens.Where(t => t < _protocol.EndId));
        }

        if (probabilities is not null)
        {
            // The probabilities of the window's text tokens, in order (timestamp tokens left out).
            for (int i = 0; i < decoding.Tokens.Count; i++)
            {
                if (decoding.Tokens[i] < _protocol.EndId)
                {
                    probabilities.Add(decoding.TokenProbabilities![i]);
                }
            }

            if (probabilities.Count != text.Count)
            {
                probabilities = null;
            }
        }

        if (text.Count == 0)
        {
            return null;
        }

        var prompt = _protocol.StartSequence(state.Language, state.Options.Translate, timestamps: false);
        int[] sequence = [.. prompt, .. text, _protocol.EndId];
        var scores = network.Align(sequence, out int heads, cancellationToken);
        int framesPerRow = network.FeatureFrames / network.MaxSourceRows;
        double rowSeconds = (double)framesPerRow * _features.HopLength / SampleRate;
        string? language = state.Language is int languageToken ? _protocol.LanguageCode(languageToken) : null;
        var words = WordAlignment.Find(scores, heads, network.SourceRows, segmentFrames / framesPerRow, prompt.Count - 1, text, probabilities, rowSeconds,
            ids => _tokenizer.Decode([.. ids], skipSpecial: false), _protocol.EndId, language);
        if (words.Count == 0)
        {
            return null;
        }

        double lastSpeech = state.LastSpeech;
        WordAlignment.Apply(segments, words, offset, _protocol.EndId, ref lastSpeech);
        state.LastSpeech = lastSpeech;
        var withWords = segments.LastOrDefault(s => s.Words.Count > 0);
        return withWords is null ? segments[^1].End.TotalSeconds : withWords.Words[^1].End.TotalSeconds;
    }

    private void AddSegment(List<TranscriptionSegment> segments, IReadOnlyList<int> tokens, double start, double end, WindowDecoding decoding, string? language)
    {
        int[] text = [.. tokens.Where(t => t != _protocol.EndId && !(t >= _protocol.TimestampBeginId))];
        // Timestamps are left out; other control tokens are special and skipped by the tokenizer.
        string decoded = _tokenizer.Decode(text, skipSpecial: true);
        if (string.IsNullOrWhiteSpace(decoded) || end <= start)
        {
            return;
        }

        segments.Add(new TranscriptionSegment
        {
            Start = TimeSpan.FromSeconds(start),
            End = TimeSpan.FromSeconds(end),
            Text = decoded,
            Tokens = tokens,
            Language = language,
            AverageLogProbability = decoding.AverageLogProbability,
            NoSpeechProbability = decoding.NoSpeechProbability,
        });
    }

    /// <summary>
    /// The requested language's token (resolved by <see cref="SpeechLanguages.Resolve"/>, which fails requests without one on models that
    /// cannot detect it), the detected one on other multilingual models, or null for single-language models.
    /// </summary>
    private int? DetectLanguage(SpeechEncoderDecoder network, SpeechRecognitionOptions options)
    {
        if (!_protocol.IsMultilingual)
        {
            return null;
        }

        if (options.Language is { } code)
        {
            return _protocol.LanguageToken(code);
        }

        if (!CanDetectLanguage)
        {
            throw new InvalidOperationException("The request reached the decoder without a language on a model that cannot detect it.");
        }

        var logits = network.Decode([_protocol.StartId]);
        network.Rewind(0);
        int best = _protocol.LanguageIds[0];
        foreach (int id in _protocol.LanguageIds)
        {
            if (logits[id] > logits[best])
            {
                best = id;
            }
        }

        return best;
    }

    /// <summary>
    /// Runs the decoder over the window's prompt and generates until the end token or the window's text limit; with
    /// <see cref="SpeechRecognitionOptions.TemperatureFallback"/> a failed result is decoded again at rising temperatures.
    /// </summary>
    private WindowDecoding DecodeWindow(SpeechEncoderDecoder network, RecognitionState state, bool timestamps, CancellationToken cancellationToken)
    {
        var start = _protocol.StartSequence(state.Language, state.Options.Translate, timestamps);
        var prompt = new List<int>();
        if (state.History.Count > 0 && _protocol.PreviousId is int previous)
        {
            int keep = Math.Min(state.History.Count, (network.ContextLength / 2) - 1);
            prompt.Add(previous);
            prompt.AddRange(state.History.Skip(state.History.Count - keep));
        }

        // The no-speech probability is read at the start token, so the prompt is fed up to it first.
        prompt.Add(start[0]);
        var logits = network.Decode(prompt.ToArray());
        double? noSpeech = _protocol.NoSpeechId is int noSpeechId ? Softmax(logits, noSpeechId) : null;
        if (start.Count > 1)
        {
            logits = network.Decode(start.Skip(1).ToArray());
        }

        int limit = Math.Min(_protocol.MaxTextTokens, network.ContextLength - network.Position);
        bool probabilities = state.Options.Timestamps == TimestampGranularity.Word;
        var fallback = state.Options.TemperatureFallback;
        if (fallback is null)
        {
            return DecodeAttempt(network, state.Options, logits, limit, timestamps, noSpeech, probabilities, 0, null, cancellationToken);
        }

        ArgumentOutOfRangeException.ThrowIfLessThan(fallback.Candidates, 1, nameof(state.Options));
        int promptEnd = network.Position;
        float[] first = [.. logits];
        var result = DecodeAttempt(network, state.Options, first.AsSpan(), limit, timestamps, noSpeech, probabilities, 0, null, cancellationToken);
        int attempt = 0;
        foreach (float temperature in fallback.Temperatures)
        {
            if (!NeedsFallback(result, fallback))
            {
                break;
            }

            WindowDecoding? best = null;
            double bestScore = double.NegativeInfinity;
            for (int candidate = 0; candidate < fallback.Candidates; candidate++)
            {
                network.Rewind(promptEnd);
                long? seed = state.Options.Sampling.Seed is long s ? s + (++attempt) : null;
                var sampling = new SamplingOptions { Temperature = temperature, TopK = 0, TopP = 1, Seed = seed };
                var sample = DecodeAttempt(network, state.Options, first.AsSpan(), limit, timestamps, noSpeech, probabilities, temperature, sampling, cancellationToken);
                // The reference ranks samples by their summed log probability over their length.
                double score = sample.AverageLogProbability * (sample.Tokens.Count + 1) / Math.Max(sample.Tokens.Count, 1);
                if (best is null || score > bestScore)
                {
                    (best, bestScore) = (sample, score);
                }
            }

            result = best!;
        }

        return result;
    }

    /// <summary>
    /// True when a result fails the fallback's checks: repetitive text or a low mean log probability, unless the window is probably silent.
    /// </summary>
    private bool NeedsFallback(WindowDecoding decoding, TemperatureFallbackOptions fallback)
    {
        bool lowProbability = fallback.LogProbabilityThreshold is double threshold && decoding.AverageLogProbability < threshold;
        if (lowProbability && decoding.NoSpeechProbability > NoSpeechThreshold)
        {
            return false;
        }

        if (lowProbability)
        {
            return true;
        }

        if (fallback.CompressionRatioThreshold is not double ratioThreshold)
        {
            return false;
        }

        string text = _tokenizer.Decode([.. decoding.Tokens.Where(t => t < _protocol.EndId)], skipSpecial: true).Trim();
        return CompressionRatio(text) > ratioThreshold;
    }

    /// <summary>The UTF-8 bytes of <paramref name="text"/> over their zlib-compressed size (the reference's <c>get_compression_ratio</c>).</summary>
    internal static double CompressionRatio(string text)
    {
        byte[] bytes = System.Text.Encoding.UTF8.GetBytes(text);
        if (bytes.Length == 0)
        {
            return 0;
        }

        using var compressed = new MemoryStream();
        using (var zlib = new System.IO.Compression.ZLibStream(compressed, System.IO.Compression.CompressionLevel.Optimal, leaveOpen: true))
        {
            zlib.Write(bytes);
        }

        return (double)bytes.Length / compressed.Length;
    }

    /// <summary>
    /// One decoding of the window from the logits after the prompt: beam search (<see cref="SpeechRecognitionOptions.BeamSize"/>) or token by
    /// token with <paramref name="sampling"/> (null: the request's).
    /// </summary>
    private WindowDecoding DecodeAttempt(SpeechEncoderDecoder network, SpeechRecognitionOptions options, ReadOnlySpan<float> promptLogits, int limit, bool timestamps,
        double? noSpeech, bool probabilities, float temperature, SamplingOptions? sampling, CancellationToken cancellationToken)
    {
        var filter = new SpeechLogitFilter(_protocol, timestamps);
        float[] logits = new float[promptLogits.Length];
        promptLogits.CopyTo(logits);
        if (sampling is null && options.BeamSize > 1)
        {
            var best = new SpeechBeamSearch(network, filter, _protocol.EndId, options.BeamSize).Run(logits, limit, cancellationToken);
            return new WindowDecoding(best.Tokens, best.LogProbability / (best.Tokens.Length + 1), noSpeech);
        }

        var sampler = new Sampler(sampling ?? options.Sampling);
        var generated = new List<int>();
        var tokenProbabilities = probabilities ? new List<float>() : null;
        double sumLogProbability = 0;
        for (int step = 0; step < limit; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            // Copied: the filter changes the logits, and the next step overwrites the decoder's buffer.
            var raw = tokenProbabilities is null ? null : (float[])logits.Clone();
            filter.Apply(logits, generated);
            int token = sampler.Sample(logits);
            sumLogProbability += LogProbabilities.Of(logits, token);
            if (token == _protocol.EndId)
            {
                break;
            }

            generated.Add(token);
            tokenProbabilities?.Add(token < _protocol.EndId ? (float)Math.Exp(LogProbabilities.Of(raw.AsSpan(0, _protocol.EndId), token)) : 0f);
            if (step + 1 < limit)
            {
                network.Decode([token]).CopyTo(logits, 0);
            }
        }

        return new WindowDecoding(generated, sumLogProbability / (generated.Count + 1), noSpeech, temperature, tokenProbabilities);
    }

    private static double Softmax(ReadOnlySpan<float> logits, int index) => Math.Exp(LogProbabilities.Of(logits, index));
}
