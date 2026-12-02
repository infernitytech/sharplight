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
    private InferenceSession? _session;
    private bool _disposed;

    /// <summary>Creates the recognizer; nothing is compiled until the first request.</summary>
    /// <param name="model">A loaded delayed-streams STT model.</param>
    /// <param name="services">The container a voice activity detector is resolved from, or <see langword="null"/>.</param>
    public MoshiSpeechRecognizer(TaskModel model, IServiceProvider? services = null)
    {
        _model = model;
        _services = services;
        _llm = LlmModel.FromTaskModel(model);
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
    public async Task<Transcription> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        var segments = new List<TranscriptionSegment>();
        await foreach (var segment in TranscribeStreamingAsync(audio, options, cancellationToken).ConfigureAwait(false))
        {
            segments.Add(segment);
        }

        string text = string.Join(" ", segments.Select(s => s.Text.Trim()).Where(t => t.Length > 0));
        return new Transcription(text, options?.Language, segments, audio.Duration);
    }

    /// <inheritdoc/>
    public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= SpeechRecognitionOptions.Default;
        if (options.Translate)
        {
            throw new NotSupportedException("This model transcribes only; it does not translate.");
        }

        if (options.UseVoiceActivityDetection)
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
            var samples = audio.ToModelInput(SampleRate).Samples;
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
        session.Reset();
        session.CaptureHidden = observe is not null;
        var sampler = new Sampler(sampling ?? SamplingOptions.Greedy);
        var tables = _tables.Value;
        var streams = Enumerable.Range(0, _audioStreams + 1).Select(_ => new List<int>()).ToArray();
        var output = new List<int>(codes.Count);
        for (int offset = 0; offset < codes.Count; offset++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int q = 0; q < _audioStreams; q++)
            {
                Write(streams[1 + q], offset + _delays[1 + q], codes[offset][q]);
            }

            var input = new int[_audioStreams + 1];
            for (int s = 0; s < input.Length; s++)
            {
                input[s] = offset <= _delays[s] ? (s == 0 ? _textCard : _card) : Read(streams[s], offset);
            }

            if (session.RopePosition >= session.ContextLength)
            {
                throw new InvalidOperationException($"Moshi STT: the recording reached the session's {session.ContextLength} frames.");
            }

            var logits = MoshiStreams.Process(session, MoshiStreams.Compose(tables, input));
            observe?.Invoke(input, logits, session.LastHidden[^tables.Hidden..].ToArray());
            int token;
            if (force is not null)
            {
                token = force[offset];
            }
            else
            {
                token = sampler.Sample(logits);
                sampler.Accept(token);
            }

            Write(streams[0], offset + 1, token);
            if (offset + 1 > _maxDelay)
            {
                output.Add(Read(streams[0], offset + 1 - _maxDelay + _delays[0]));
            }
        }

        return output;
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
        int? eos = _tokenizer.TokenId("</s>");
        int end = (int)Math.Min(tokens.Count, last + _frameRate);
        for (int i = last; eos is not null && i < tokens.Count; i++)
        {
            if (tokens[i] == eos)
            {
                end = i;
                break;
            }
        }

        Segment(tokens, last, end, words);
        return words;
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
        _gate.Dispose();
    }
}
