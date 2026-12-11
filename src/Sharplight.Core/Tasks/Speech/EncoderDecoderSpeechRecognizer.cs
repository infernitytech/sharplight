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

    /// <summary>A chunk without text with at least this much loud audio (seconds) is decoded again in parts (#2266).</summary>
    internal const double RedecodeLoudSeconds = 1.5;

    /// <summary>The shortest chunk or piece (seconds) that is split in two to decode it again.</summary>
    internal const double RedecodeMinSeconds = 4;

    /// <summary>How many times an empty chunk's pieces are split again.</summary>
    internal const int RedecodeDepth = 3;

    // SHARPLIGHT_SPEECH_CHUNK_LOG=1 (#2251): each chunk's text and each seam's alignment on stderr.
    private static readonly bool s_chunkLog = Sharplight.Runtime.FeatureToggles.ReadBool("SHARPLIGHT_SPEECH_CHUNK_LOG") == true;

    /// <summary>The compression ratio above which a window's text counts as a decoding loop (openai-whisper's <c>compression_ratio_threshold</c>).</summary>
    internal const double RepetitionThreshold = 2.4;

    // SHARPLIGHT_SPEECH_ALTERNATE_MODE=0 (#2871): a repetitive window is not decoded again in the other timestamp mode.
    private static readonly bool s_alternateMode = Sharplight.Runtime.FeatureToggles.ReadBool("SHARPLIGHT_SPEECH_ALTERNATE_MODE") != false;

    // SHARPLIGHT_SPEECH_COMPACT_SILENCE=0 (#2871): timestamp-token models decode long pauses at their full length (SilenceCompaction).
    private static readonly bool s_compactSilence = Sharplight.Runtime.FeatureToggles.ReadBool("SHARPLIGHT_SPEECH_COMPACT_SILENCE") != false;

    /// <summary>
    /// A window whose text ends before this much loud audio of the window (seconds) is decoded on from the text's end instead of being consumed
    /// whole (#2888, Whisper's "missing end").
    /// </summary>
    internal const double ContinueLoudSeconds = 1.0;

    // SHARPLIGHT_SPEECH_CONTINUE_END=0 (#2888): a window that ends its text before loud audio is consumed whole, as in the reference.
    private static readonly bool s_continueEnd = Sharplight.Runtime.FeatureToggles.ReadBool("SHARPLIGHT_SPEECH_CONTINUE_END") != false;

    private readonly TaskModel _model;
    private readonly IAudioFeatureExtractor _features;
    private readonly SpeechTokenProtocol _protocol;
    private readonly ITokenizer _tokenizer;
    private readonly IServiceProvider? _services;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private SpeechEncoderDecoder? _network;
    private EncoderDecoderLanguageIdentifier? _languageIdentifier;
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
        Chunking = WaveformChunking.From(metadata, _features.SampleRate);
        _tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <summary>
    /// The chunking of long recordings: the metadata's (<see cref="SpeechKeys.ChunkSeconds"/>), or null for encoder windows (models without timestamp
    /// tokens then chunk at the encoder's window, <see cref="WaveformChunking.ForWindow"/>). Settable for tests.
    /// </summary>
    internal WaveformChunking? Chunking { get; init; }

    /// <inheritdoc/>
    public int SampleRate => _features.SampleRate;

    /// <inheritdoc/>
    public IReadOnlyList<string> SupportedLanguages => _protocol.Languages;

    /// <inheritdoc/>
    /// <remarks>Multilingual models without a default language (<see cref="SpeechKeys.DefaultLanguage"/>) detect it from the first window (Whisper).</remarks>
    public bool CanDetectLanguage => _protocol.IsMultilingual && _protocol.DefaultLanguage is null;

    /// <inheritdoc/>
    /// <remarks>See <see cref="SpeechTokenProtocol.CanTranslate"/>.</remarks>
    public bool CanTranslate => _protocol.CanTranslate;

    /// <inheritdoc/>
    /// <remarks>
    /// Recognizers that detect the language (<see cref="CanDetectLanguage"/>) also hand out an <see cref="ISpokenLanguageIdentifier"/> over the same
    /// network (#2877): the language probabilities of the first window's detection step. The recognizer owns it; disposing it does nothing.
    /// </remarks>
    public object? GetService(Type serviceType, object? serviceKey = null)
        => TaskServices.Resolve(serviceType, serviceKey, _model, this, CanDetectLanguage ? _languageIdentifier ??= new EncoderDecoderLanguageIdentifier(this) : null);

    /// <summary>The language codes of the model's language tokens (<see cref="SpeechTokenProtocol.Languages"/>).</summary>
    internal IReadOnlyList<string> LanguageTokenCodes => _protocol.Languages;

    /// <summary>The audio the language detection hears: the encoder's first window (compiles the network on first use).</summary>
    internal TimeSpan LanguageWindow
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _gate.Wait();
            try
            {
                return TimeSpan.FromSeconds((double)Network().FeatureFrames * _features.HopLength / SampleRate);
            }
            finally
            {
                _gate.Release();
            }
        }
    }

    /// <summary>
    /// The logits of the language tokens (in <see cref="LanguageTokenCodes"/> order) after the start token over the encoder's first window of the
    /// recording: the step language detection takes its argmax of.
    /// </summary>
    internal Task<float[]> LanguageLogitsAsync(AudioBuffer audio, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            var network = Network();
            using var mono = audio.ConvertTo(SampleRate, 1, _model.BufferPool);
            var samples = mono.Samples.Span;
            // Only the first window is encoded; its features are those of the recording cut to the window (as transformers pads or cuts to 30 s).
            int windowSamples = network.FeatureFrames * _features.HopLength;
            using var features = ExtractFeatures(network, samples.Length > windowSamples ? samples[..windowSamples] : samples);
            EncodeWindow(network, features, 0, Math.Min(network.FeatureFrames, samples.Length / _features.HopLength));
            return LanguageLogits(network);
        }, cancellationToken);
    }

    private SpeechEncoderDecoder Network()
    {
        var network = _network ??= new SpeechEncoderDecoder(_model);
        if (network.FeatureChannels != _features.Channels)
        {
            throw new InvalidDataException($"The encoder takes {network.FeatureChannels} feature channels, the feature extractor makes {_features.Channels}.");
        }

        return network;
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
            var network = await Task.Run(Network, cancellationToken).ConfigureAwait(false);

            long requestStarted = System.Diagnostics.Stopwatch.GetTimestamp();
            using var mono = audio.ConvertTo(SampleRate, 1, _model.BufferPool);
            var samples = mono.Samples;
            // Without timestamp tokens a window cannot continue where its text ended, so long recordings are cut at quiet points (#1461).
            double windowSeconds = (double)network.FeatureFrames * _features.HopLength / SampleRate;
            var chunking = Chunking ?? (_protocol.HasTimestamps || samples.Length <= windowSeconds * SampleRate ? null
                : WaveformChunking.ForWindow(_model.Metadata(ModelComponentRoles.Decoder), windowSeconds, SampleRate));
            if (chunking is not null)
            {
                await foreach (var segment in TranscribeChunksAsync(network, samples, chunking, options, cancellationToken).ConfigureAwait(false))
                {
                    yield return segment;
                }

                await WriteTimingAsync(network, requestStarted).ConfigureAwait(false);
                yield break;
            }

            // Long pauses are shortened before timestamp-token models decode (#2871): Whisper hallucinates through them and loses the passage
            // on the other side. The segments' times are moved back to the recording.
            var compaction = _protocol.HasTimestamps && s_compactSilence ? SilenceCompaction.Find(samples.Span, SampleRate) : null;
            using var compacted = compaction is null ? null : _model.BufferPool.Rent<float>(compaction.Length);
            if (compaction is not null)
            {
                compaction.Compact(samples.Span, compacted!.Span);
                samples = compacted.Memory;
            }

            using var features = await Task.Run(() => ExtractFeatures(network, samples.Span), cancellationToken).ConfigureAwait(false);
            var history = PromptHistory(options);
            var state = new RecognitionState(options, samples.Length / _features.HopLength, history) { Samples = samples };
            bool any = false;
            while (state.Seek < state.ContentFrames)
            {
                var segments = await Task.Run(() => RecognizeWindow(network, features, state, cancellationToken), cancellationToken).ConfigureAwait(false);
                foreach (var segment in segments)
                {
                    any = true;
                    yield return compaction?.ToRecording(segment) ?? segment;
                }
            }

            // A recording without text that does not sound silent is decoded again in parts (#2266), as an empty chunk of a long one.
            if (!any && !_protocol.HasTimestamps)
            {
                var redecoded = await RedecodeSilentChunkAsync(network, samples, 0, samples.Length, options, history, state.Language, 0, cancellationToken).ConfigureAwait(false);
                var combined = Combine(redecoded, TimeSpan.Zero, TimeSpan.FromSeconds((double)samples.Length / SampleRate),
                    WaveformChunking.ForWindow(_model.Metadata(ModelComponentRoles.Decoder), windowSeconds, SampleRate));
                if (combined is not null)
                {
                    yield return combined;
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
    /// the chunk's place in the recording, and the texts of later chunks start with the language's separator. Overlapping chunks
    /// (<see cref="WaveformChunking.OverlapSamples"/>) become one segment each, held back until the next chunk's text is aligned with it
    /// (<see cref="OverlapTextMerge"/>): each segment ends at its cut and keeps the words up to the middle of the aligned words.
    /// </summary>
    private async IAsyncEnumerable<TranscriptionSegment> TranscribeChunksAsync(SpeechEncoderDecoder network, ReadOnlyMemory<float> samples, WaveformChunking chunking,
        SpeechRecognitionOptions options, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var history = PromptHistory(options);
        int? language = null;
        bool first = true;
        bool overlapping = chunking.OverlapSamples > 0;
        TranscriptionSegment? pending = null;
        foreach (var (start, end) in chunking.Split(samples.Span))
        {
            var (chunk, detected) = await DecodeChunkAsync(network, samples, start, end, options, history, language, cancellationToken).ConfigureAwait(false);
            if (chunk.Count == 0)
            {
                chunk = await RedecodeSilentChunkAsync(network, samples, start, end, options, history, detected, 0, cancellationToken).ConfigureAwait(false);
            }

            language = detected;
            if (!overlapping)
            {
                foreach (var placed in chunk)
                {
                    string text = placed.Text.Trim();
                    yield return placed with { Text = first ? text : chunking.Separator(placed.Language) + text };
                    first = false;
                }

                continue;
            }

            var whole = Combine(chunk, TimeSpan.FromSeconds((double)start / SampleRate), TimeSpan.FromSeconds((double)end / SampleRate), chunking);
            if (s_chunkLog)
            {
                Console.Error.WriteLine($"[speech-chunks] chunk {(double)start / SampleRate:F2}-{(double)end / SampleRate:F2} s: {whole?.Text ?? "(no text)"}");
            }

            if (pending is null || whole is null)
            {
                if (pending is not null)
                {
                    yield return Emit(pending, chunking, ref first);
                }

                pending = whole;
                continue;
            }

            // The cut lies in the audio both chunks heard; its middle stands for it.
            var cut = (pending.End + whole.Start) / 2;
            var (done, rest) = JoinOverlap(pending, whole, cut, Math.Max(0, (pending.End - whole.Start).TotalSeconds), chunking);
            if (done is not null)
            {
                yield return Emit(done, chunking, ref first);
            }

            pending = rest;
        }

        if (pending is not null)
        {
            yield return Emit(pending, chunking, ref first);
        }
    }

    /// <summary>A segment with its text trimmed, and after the first one led by the language's separator.</summary>
    private static TranscriptionSegment Emit(TranscriptionSegment segment, WaveformChunking chunking, ref bool first)
    {
        string text = segment.Text.Trim();
        var emitted = segment with { Text = first ? text : chunking.Separator(segment.Language) + text };
        first = false;
        return emitted;
    }

    /// <summary>
    /// The segments of one chunk as one segment over the chunk's audio (null: the chunk has no text), their texts joined with the language's
    /// separator (a capitalized sentence start of a re-decoded piece continues the sentence before it in lower case, <see cref="OverlapTextMerge.Continue"/>).
    /// </summary>
    private static TranscriptionSegment? Combine(List<TranscriptionSegment> segments, TimeSpan start, TimeSpan end, WaveformChunking chunking)
    {
        if (segments.Count == 0)
        {
            return null;
        }

        bool unspaced = chunking.IsUnspaced(segments[0].Language);
        string text = "";
        foreach (var segment in segments)
        {
            string next = segment.Text.Trim();
            if (next.Length == 0)
            {
                continue;
            }

            text = text.Length == 0 ? next : text + chunking.Separator(segment.Language) + (unspaced ? next : OverlapTextMerge.Continue(text, next));
        }

        return segments[0] with
        {
            Start = start,
            End = end,
            Text = text,
            Tokens = [.. segments.SelectMany(s => s.Tokens)],
            Words = [.. segments.SelectMany(s => s.Words)],
        };
    }

    /// <summary>
    /// Decodes the audio [<paramref name="start"/>, <paramref name="end"/>) of the recording on its own (its own features and windows) and returns
    /// its segments moved to their place in the recording, and the language token (given, or detected from its first window).
    /// </summary>
    private async Task<(List<TranscriptionSegment> Segments, int? Language)> DecodeChunkAsync(SpeechEncoderDecoder network, ReadOnlyMemory<float> samples,
        int start, int end, SpeechRecognitionOptions options, List<int> history, int? language, CancellationToken cancellationToken)
    {
        using var features = await Task.Run(() => ExtractFeatures(network, samples.Span.Slice(start, end - start)), cancellationToken).ConfigureAwait(false);
        var state = new RecognitionState(options, (end - start) / _features.HopLength, history) { Language = language, Samples = samples[start..end] };
        var offset = TimeSpan.FromSeconds((double)start / SampleRate);
        var placed = new List<TranscriptionSegment>();
        while (state.Seek < state.ContentFrames)
        {
            var segments = await Task.Run(() => RecognizeWindow(network, features, state, cancellationToken), cancellationToken).ConfigureAwait(false);
            foreach (var segment in segments)
            {
                placed.Add(segment with
                {
                    Start = segment.Start + offset,
                    End = segment.End + offset,
                    Words = [.. segment.Words.Select(w => w with { Start = w.Start + offset, End = w.End + offset })],
                });
            }
        }

        return (placed, state.Language);
    }

    /// <summary>
    /// A chunk that came back without text although it does not sound silent (#2266: canary-180m-flash ends some 10-20 s stretches of plain
    /// speech at its first token, transcribe.cpp as well, and the same audio cut 0.2-0.5 s earlier or later, or in two, mostly decodes fine):
    /// split in two at the quietest 0.1 s of its middle third and each half decoded on its own, an empty half that does not sound silent split
    /// again (<see cref="RedecodeDepth"/> times, pieces of at least <see cref="RedecodeMinSeconds"/>). What stays empty is reported on stderr
    /// instead of vanishing silently. Silent chunks (<see cref="WaveformChunking.LoudSeconds(ReadOnlySpan{float}, int, int, int, int)"/> under <see cref="RedecodeLoudSeconds"/>) are left
    /// empty without a second decode.
    /// </summary>
    private async Task<List<TranscriptionSegment>> RedecodeSilentChunkAsync(SpeechEncoderDecoder network, ReadOnlyMemory<float> samples, int start, int end,
        SpeechRecognitionOptions options, List<int> history, int? language, int depth, CancellationToken cancellationToken)
    {
        int window = SampleRate / 10;
        double loud = WaveformChunking.LoudSeconds(samples.Span, start, end, window, SampleRate);
        if (loud < RedecodeLoudSeconds)
        {
            return [];
        }

        var segments = new List<TranscriptionSegment>();
        if (depth < RedecodeDepth && end - start >= RedecodeMinSeconds * SampleRate)
        {
            int third = (end - start) / 3;
            int split = WaveformChunking.QuietestPoint(samples.Span, start + third, end - third, window) + (window / 2);
            foreach (var (from, to) in new[] { (start, split), (split, end) })
            {
                var (half, _) = await DecodeChunkAsync(network, samples, from, to, options, history, language, cancellationToken).ConfigureAwait(false);
                if (half.Count == 0)
                {
                    half = await RedecodeSilentChunkAsync(network, samples, from, to, options, history, language, depth + 1, cancellationToken).ConfigureAwait(false);
                }

                segments.AddRange(half);
            }

            if (s_chunkLog)
            {
                Console.Error.WriteLine($"[speech-chunks] {(double)start / SampleRate:F2}-{(double)end / SampleRate:F2} s had no text ({loud:F1} s loud), "
                    + $"decoded again in two at {(double)split / SampleRate:F2} s: {(segments.Count == 0 ? "(no text)" : string.Join(" ", segments.Select(s => s.Text.Trim())))}");
            }

            if (depth > 0 || segments.Count > 0)
            {
                return segments;
            }
        }
        else if (depth > 0)
        {
            // A piece too short to split: the caller reports the chunk.
            return [];
        }

        Console.Error.WriteLine($"[speech] {(double)start / SampleRate:F2}-{(double)end / SampleRate:F2} s of the recording have no text although {loud:F1} s "
            + "of it are not quiet (music or noise, or speech the model skipped; decoding it again in parts gave no text either).");
        return segments;
    }

    /// <summary>
    /// The held-back text of the earlier chunk up to the aligned switch point (ending at the <paramref name="cut"/>) and the later chunk's text
    /// after it (starting there), either null when it has no words left (<see cref="OverlapTextMerge"/>). Word timings survive where the
    /// segment has one per word; the tokens of a shortened segment are its text encoded again.
    /// </summary>
    private (TranscriptionSegment? Done, TranscriptionSegment? Later) JoinOverlap(TranscriptionSegment earlier, TranscriptionSegment later, TimeSpan cut,
        double sharedSeconds, WaveformChunking chunking)
    {
        bool unspaced = chunking.IsUnspaced(later.Language ?? earlier.Language);
        var a = OverlapTextMerge.Words(earlier.Text, unspaced);
        var b = OverlapTextMerge.Words(later.Text, unspaced);
        var (keep, skip, matches) = OverlapTextMerge.Align(a, (earlier.End - earlier.Start).TotalSeconds, b, (later.End - later.Start).TotalSeconds,
            sharedSeconds);
        if (s_chunkLog)
        {
            Console.Error.WriteLine($"[speech-chunks] seam at {cut.TotalSeconds:F2} s ({sharedSeconds:F2} s shared): {matches} aligned, earlier keeps {keep} of {a.Count} "
                + $"(ends \"{OverlapTextMerge.Join(a.Take(keep).TakeLast(6), unspaced)}\"), later skips {skip} of {b.Count} "
                + $"(skipped \"{OverlapTextMerge.Join(b.Take(skip), unspaced)}\", continues \"{OverlapTextMerge.Join(b.Skip(skip).Take(6), unspaced)}\")");
        }

        var done = Slice(earlier, a, 0, keep, unspaced, earlier.Start, cut > earlier.Start ? cut : earlier.End);
        var rest = Slice(later, b, skip, b.Count - skip, unspaced, cut < later.End ? cut : later.Start, later.End);
        if (matches == 0 && done is not null && rest is not null && !unspaced)
        {
            // Joined whole: a capitalized sentence start of the later chunk continues the earlier chunk's sentence in lower case.
            string text = OverlapTextMerge.Continue(done.Text, rest.Text);
            if (!ReferenceEquals(text, rest.Text))
            {
                rest = rest with { Text = text, Tokens = Encode(text) };
            }
        }

        return (done, rest);
    }

    /// <summary>The segment with only the words [<paramref name="from"/>, <paramref name="from"/> + <paramref name="count"/>) of its text.</summary>
    private TranscriptionSegment? Slice(TranscriptionSegment segment, List<string> words, int from, int count, bool unspaced, TimeSpan start, TimeSpan end)
    {
        if (count <= 0)
        {
            return null;
        }

        if (from == 0 && count == words.Count)
        {
            return segment with { Start = start, End = end };
        }

        string text = OverlapTextMerge.Join(words.Skip(from).Take(count), unspaced);
        return segment with
        {
            Start = start,
            End = end,
            Text = text,
            Tokens = Encode(text),
            Words = segment.Words.Count == words.Count ? [.. segment.Words.Skip(from).Take(count)] : [],
        };
    }

    private int[] Encode(string text) => [.. _tokenizer.Encode(text, addSpecial: false, parseSpecial: false)];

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
        EncodeWindow(network, features, state.Seek, segmentFrames);
        state.Language ??= DetectLanguage(network, state.Options);

        // Timestamps decide what is returned, not how windows advance (#942): a recording longer than one window is always decoded with
        // timestamp tokens (as openai-whisper and transformers' long-form generation do), so each window continues after its last complete
        // segment instead of jumping a whole window and losing the sentence cut at its end. Without requested timestamps the window's
        // segments are then merged into one (MergeWindow); a single window keeps the plain decoding (transformers' short-form default).
        bool longForm = state.ContentFrames > windowFrames;
        bool timestamps = _protocol.HasTimestamps && (state.Options.Timestamps != TimestampGranularity.None || longForm);
        var decoding = DecodeWindow(network, state, timestamps, cancellationToken);
        if (_protocol.HasTimestamps && s_alternateMode && IsRepetitive(decoding, state.Options))
        {
            // A window whose text is a loop ("President Obama, President Obama, ...") is decoded again in the other mode (#2871): Whisper loops
            // with or without timestamp tokens on different windows, and the loop replaces the window's speech. The other result is kept
            // when it is not repetitive; without timestamps the window is consumed whole, as a single window always is.
            network.Rewind(0);
            var other = DecodeWindow(network, state, !timestamps, cancellationToken);
            if (!IsRepetitive(other, state.Options))
            {
                (decoding, timestamps) = (other, !timestamps);
            }
        }

        state.Carry = null;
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

            // Continue after the last complete segment; a window that ended in silence (a lone timestamp) is consumed whole, unless loud audio
            // follows the end of its text (#2888: the decoder ended the text early).
            bool consumed = singleTimestampEnding;
            int advance = (tokens[last - 1] - begin) * framesPerRow;
            if (singleTimestampEnding)
            {
                int textEnd = TextEnd(network, state, tokens, advance, segmentFrames, cancellationToken);
                consumed = !ContinuesAfter(state, textEnd, segmentFrames);
                if (!consumed)
                {
                    advance = textEnd;
                    EndLastSegmentAt(segments, offset + (textEnd * frameSeconds));
                    state.Carry = tokens;
                }
                else
                {
                    advance = segmentFrames;
                }
            }

            int seek = state.Seek + (advance > 0 ? advance : segmentFrames);
            if (AddWords(network, state, segments, decoding, segmentFrames, offset, cancellationToken) is double lastWordEnd && !consumed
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

            // Loud audio after the end of the text (#2888) is decoded in the next window instead of being dropped with the rest of this one.
            int textEnd = TextEnd(network, state, tokens, timestamps && lastTimestamp > begin ? (lastTimestamp - begin) * framesPerRow : 0, segmentFrames,
                cancellationToken);
            int advance = segmentFrames;
            if (ContinuesAfter(state, textEnd, segmentFrames))
            {
                advance = textEnd;
                state.Carry = tokens;
            }

            AddSegment(segments, tokens, offset, offset + (advance < segmentFrames ? advance * frameSeconds : duration), decoding, language);
            AddWords(network, state, segments, decoding, segmentFrames, offset, cancellationToken);
            state.Seek += advance;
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
    /// True when at least <see cref="ContinueLoudSeconds"/> of the window's audio after its text's end (<paramref name="textEnd"/> frames into the
    /// window) is loud (<see cref="WaveformChunking.LoudSeconds(ReadOnlySpan{float}, int, int, int, int, int)"/>, noise floor of the whole window):
    /// the decoder ended the text before the speech (#2888, Whisper's "missing end"), so the next window starts there.
    /// </summary>
    private bool ContinuesAfter(RecognitionState state, int textEnd, int segmentFrames)
    {
        if (!s_continueEnd || textEnd <= 0 || textEnd >= segmentFrames || state.Samples.IsEmpty)
        {
            return false;
        }

        int hop = _features.HopLength;
        int windowStart = Math.Min(state.Seek * hop, state.Samples.Length);
        int end = Math.Min((state.Seek + segmentFrames) * hop, state.Samples.Length);
        int start = Math.Min((state.Seek + textEnd) * hop, end);
        double loud = WaveformChunking.LoudSeconds(state.Samples.Span, windowStart, start, end, SampleRate / 10, SampleRate);
        if (s_chunkLog)
        {
            Console.Error.WriteLine($"[speech-chunks] window at {(double)windowStart / SampleRate:F2} s: text ends {(double)(start - windowStart) / SampleRate:F2} s into it, {loud:F1} s loud after it");
        }

        return loud >= ContinueLoudSeconds;
    }

    /// <summary>
    /// Where a window's text ends (feature frames into the window): the end of its last word by the cross-attention alignment, or
    /// <paramref name="timestampEnd"/> (its last timestamp; 0 without) when the model cannot align. The alignment also sees the last segment of a
    /// window whose closing timestamp reaches past words the decoder left out (#2888).
    /// </summary>
    private int TextEnd(SpeechEncoderDecoder network, RecognitionState state, IReadOnlyList<int> tokens, int timestampEnd, int segmentFrames,
        CancellationToken cancellationToken)
    {
        if (!s_continueEnd || state.Samples.IsEmpty)
        {
            return 0;
        }

        int aligned = AlignedTextEnd(network, state, tokens, segmentFrames, cancellationToken);
        return aligned > 0 ? aligned : timestampEnd;
    }

    /// <summary>Ends the last segment at <paramref name="end"/> (seconds) when that is inside it.</summary>
    private static void EndLastSegmentAt(List<TranscriptionSegment> segments, double end)
    {
        if (segments.Count > 0 && segments[^1].Start.TotalSeconds < end && end < segments[^1].End.TotalSeconds)
        {
            segments[^1] = segments[^1] with { End = TimeSpan.FromSeconds(end) };
        }
    }

    /// <summary>
    /// The end (feature frames into the window) of the last word of a window, by the cross-attention alignment
    /// (<see cref="WordAlignment"/>); 0 when the model cannot align, the window has no text or nothing was aligned.
    /// </summary>
    private int AlignedTextEnd(SpeechEncoderDecoder network, RecognitionState state, IReadOnlyList<int> tokens, int segmentFrames, CancellationToken cancellationToken)
    {
        if (!s_continueEnd || !network.CanAlign || state.Samples.IsEmpty)
        {
            return 0;
        }

        int[] text = [.. tokens.Where(t => t < _protocol.EndId)];
        if (text.Length == 0)
        {
            return 0;
        }

        var prompt = _protocol.StartSequence(state.Language, state.Options.Translate, timestamps: false);
        int[] sequence = [.. prompt, .. text, _protocol.EndId];
        if (sequence.Length > network.ContextLength)
        {
            return 0;
        }

        var scores = network.Align(sequence, out int heads, cancellationToken);
        int framesPerRow = network.FeatureFrames / network.MaxSourceRows;
        double rowSeconds = (double)framesPerRow * _features.HopLength / SampleRate;
        string? language = state.Language is int languageToken ? _protocol.LanguageCode(languageToken) : null;
        var words = WordAlignment.Find(scores, heads, network.SourceRows, Math.Max(1, segmentFrames / framesPerRow), prompt.Count - 1, text, null, rowSeconds,
            ids => _tokenizer.Decode([.. ids], skipSpecial: false), _protocol.EndId, language);
        return words.Count == 0 ? 0 : (int)Math.Round(words[^1].End * SampleRate / _features.HopLength, MidpointRounding.ToEven);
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

        // The best language, the first of equals (as the identifier ranks them).
        var logits = LanguageLogits(network);
        int best = 0;
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > logits[best])
            {
                best = i;
            }
        }

        return _protocol.LanguageIds[best];
    }

    /// <summary>
    /// The logits of the language tokens (<see cref="SpeechTokenProtocol.LanguageIds"/> order) after the start token over the encoded window; the
    /// decoder is rewound afterwards.
    /// </summary>
    private float[] LanguageLogits(SpeechEncoderDecoder network)
    {
        var logits = network.Decode([_protocol.StartId]);
        network.Rewind(0);
        return [.. _protocol.LanguageIds.Select(id => logits[id])];
    }

    /// <summary>
    /// Encodes the window of <paramref name="segmentFrames"/> content frames at <paramref name="seek"/>: variable-length encoders take just that
    /// content, fixed windows are filled up with the front end's padding.
    /// </summary>
    private static void EncodeWindow(SpeechEncoderDecoder network, AudioFeatures features, int seek, int segmentFrames)
    {
        int encodedFrames = network.VariableLength ? Math.Max(segmentFrames, network.MinFeatureFrames) : network.FeatureFrames;
        var window = new float[network.FeatureChannels * encodedFrames];
        features.CopyWindow(seek, encodedFrames, window);
        network.Encode(window, encodedFrames);
    }

    /// <summary>
    /// Runs the decoder over the window's prompt and generates until the end token or the window's text limit; with
    /// <see cref="SpeechRecognitionOptions.TemperatureFallback"/> a failed result is decoded again at rising temperatures.
    /// </summary>
    private WindowDecoding DecodeWindow(SpeechEncoderDecoder network, RecognitionState state, bool timestamps, CancellationToken cancellationToken)
    {
        var start = _protocol.StartSequence(state.Language, state.Options.Translate, timestamps);
        var prompt = new List<int>();
        // A window that continues where the previous one ended its text early (#2888) is prompted with that text, so it goes on from it (when
        // conditioning on previous text, the history holds it already).
        var history = state.Carry is { } carry && !state.Options.ConditionOnPreviousText ? [.. state.History, .. carry.Where(t => t < _protocol.EndId)] : state.History;
        if (history.Count > 0 && _protocol.PreviousId is int previous)
        {
            int keep = Math.Min(history.Count, (network.ContextLength / 2) - 1);
            prompt.Add(previous);
            prompt.AddRange(history.Skip(history.Count - keep));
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
    /// True when the text of a result compresses better than the reference's repetition threshold (<see cref="TemperatureFallbackOptions.CompressionRatioThreshold"/>
    /// of the request's fallback, else the reference's 2.4) — a decoding loop.
    /// </summary>
    private bool IsRepetitive(WindowDecoding decoding, SpeechRecognitionOptions options)
    {
        double threshold = options.TemperatureFallback is { } fallback ? fallback.CompressionRatioThreshold ?? double.PositiveInfinity : RepetitionThreshold;
        string text = _tokenizer.Decode([.. decoding.Tokens.Where(t => t < _protocol.EndId)], skipSpecial: true).Trim();
        return CompressionRatio(text) > threshold;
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
