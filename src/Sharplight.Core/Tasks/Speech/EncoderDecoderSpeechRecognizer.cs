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
    /// <param name="services">The container a voice activity detector is resolved from for <see cref="SpeechRecognitionOptions.UseVoiceActivityDetection"/>, or <see langword="null"/>.</param>
    public EncoderDecoderSpeechRecognizer(TaskModel model, IServiceProvider? services = null)
    {
        _model = model;
        _services = services;
        _features = AudioFeatureExtractors.Create(model);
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
    public async Task<Transcription> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        var segments = new List<TranscriptionSegment>();
        await foreach (var segment in TranscribeStreamingAsync(audio, options, cancellationToken).ConfigureAwait(false))
        {
            segments.Add(segment);
        }

        string text = string.Concat(segments.Select(s => s.Text)).Trim();
        string? language = options?.Language ?? segments.FirstOrDefault()?.Language;
        return new Transcription(text, language, segments, audio.Duration);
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
        options ??= SpeechRecognitionOptions.Default;
        if (options.UseVoiceActivityDetection)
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

            var samples = audio.ToModelInput(SampleRate).Samples;
            if (_chunking is not null)
            {
                await foreach (var segment in TranscribeChunksAsync(network, samples.AsArray(), _chunking, options, cancellationToken).ConfigureAwait(false))
                {
                    yield return segment;
                }

                yield break;
            }

            var features = await Task.Run(() => _features.Extract(samples.Span), cancellationToken).ConfigureAwait(false);
            var state = new RecognitionState(options, samples.Length / _features.HopLength, PromptHistory(options));
            while (state.Seek < state.ContentFrames)
            {
                var segments = await Task.Run(() => RecognizeWindow(network, features, state, cancellationToken), cancellationToken).ConfigureAwait(false);
                foreach (var segment in segments)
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
        _network?.Dispose();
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
            var features = await Task.Run(() => _features.Extract(samples.AsSpan(start, end - start)), cancellationToken).ConfigureAwait(false);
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
                    };
                    first = false;
                }
            }

            language = state.Language;
        }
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

        bool timestamps = state.Options.Timestamps != TimestampGranularity.None && _protocol.HasTimestamps;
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
            state.Seek += advance > 0 ? advance : segmentFrames;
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
            state.Seek += segmentFrames;
        }

        if (state.Options.ConditionOnPreviousText)
        {
            state.History.AddRange(tokens);
        }

        return segments;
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
    /// The requested language's token, the model's default language for models that cannot detect it, the detected one on other multilingual
    /// models, or null for single-language models.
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

        if (_protocol.DefaultLanguage is { } fallback)
        {
            return _protocol.LanguageToken(fallback);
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

    /// <summary>Runs the decoder over the window's prompt and generates until the end token or the window's text limit.</summary>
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

        var filter = new SpeechLogitFilter(_protocol, timestamps);
        int limit = Math.Min(_protocol.MaxTextTokens, network.ContextLength - network.Position);
        if (state.Options.BeamSize > 1)
        {
            var best = new SpeechBeamSearch(network, filter, _protocol.EndId, state.Options.BeamSize).Run(logits, limit, cancellationToken);
            return new WindowDecoding(best.Tokens, best.LogProbability / (best.Tokens.Length + 1), noSpeech);
        }

        var sampler = new Sampler(state.Options.Sampling);
        var generated = new List<int>();
        double sumLogProbability = 0;
        for (int step = 0; step < limit; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            filter.Apply(logits, generated);
            int token = sampler.Sample(logits);
            sumLogProbability += LogProbabilities.Of(logits, token);
            if (token == _protocol.EndId)
            {
                break;
            }

            generated.Add(token);
            if (step + 1 < limit)
            {
                logits = network.Decode([token]);
            }
        }

        return new WindowDecoding(generated, sumLogProbability / (generated.Count + 1), noSpeech);
    }

    private static double Softmax(ReadOnlySpan<float> logits, int index) => Math.Exp(LogProbabilities.Of(logits, index));
}
