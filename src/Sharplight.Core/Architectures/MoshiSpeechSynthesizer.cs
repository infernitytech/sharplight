using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Architectures;

/// <summary>
/// The <see cref="ISpeechSynthesizer"/> of Kyutai's delayed-streams TTS (<c>kyutai/tts-1.6b-en_fr</c>; <see cref="MoshiAdapter"/> with cross-attention), as the <c>moshi</c>
/// package's <c>TTSModel.simple_generate</c> runs it: the text becomes word entries (<see cref="MoshiTtsMachine"/>) that the state machine feeds into the text stream as the
/// model asks for them; every 80 ms step the temporal transformer (<see cref="MoshiTtsGraph"/>: the sum of the stream embeddings and the summed conditions, cross-attention to
/// the voice) predicts the text stream's next token, and the depformer the frame's 32 Mimi codes, which trail the text by <c>tts_config.audio_delay</c> (16 steps) and the
/// acoustic codebooks the semantic one by their stream delay. The voice is one of the model's voice embeddings (<see cref="Voices"/>, kyutai/tts-voices' <c>speaker_wavs</c>,
/// cross-attended with sinusoidal positions in the first of 5 speaker slots, the others the learnt padding). Classifier-free guidance is distilled into the <c>cfg</c>
/// condition (<see cref="SpeechSynthesisOptions.GuidanceScale"/>, one of the model's values; default 2). Mimi decodes the frames from the audio delay on; the first two
/// frames' audio is dropped and the speech ends at the step the model asked for a word past the last one (the package's end step).
/// </summary>
/// <remarks>
/// Texts longer than <see cref="MaxWordsPerGeneration"/> words are spoken in several generations (split at sentence ends). Not covered: the package's real CFG (models without the
/// <c>cfg</c> condition and <c>cfg_coef</c> ≠ 1), audio prefixes (<c>kyutai/tts-0.75b-en-public</c>'s voice conditioning), multi-speaker scripts and multistream models.
/// </remarks>
internal sealed class MoshiSpeechSynthesizer : ISpeechSynthesizer
{
    /// <summary>The speaker slots of the voice condition (<c>TTSModel.max_speakers</c>).</summary>
    public const int SpeakerSlots = 5;

    /// <summary>Steps sampled past the end step (<c>TTSModel.final_padding</c>).</summary>
    public const int FinalPadding = 4;

    /// <summary>The frames after the audio delay whose audio is dropped (<c>simple_generate</c>'s "little click").</summary>
    public const int DroppedFrames = 2;

    /// <summary>The most words of one generation; longer texts are split at sentence ends.</summary>
    public const int MaxWordsPerGeneration = 200;

    /// <summary>Frames decoded per streamed chunk.</summary>
    public const int StreamFrames = 25;

    /// <summary>Frames of context before each decoded chunk.</summary>
    public const int DecodeContextFrames = 32;

    /// <summary>The voice used when a request names none and the model has it (<c>run_tts.py</c>'s default).</summary>
    public const string PreferredVoice = "expresso/ex03-ex01_happy_001_channel1_334s.wav";

    private const string Prefix = MoshiAdapter.Architecture + ".";
    private readonly TaskModel _model;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly int _textCard;
    private readonly int _card;
    private readonly int _streams;
    private readonly int[] _delays;
    private readonly int _maxDelay;
    private readonly bool _textDemux;
    private readonly int _maxFrames;
    private readonly string[] _conditions;
    private readonly Dictionary<string, string[]> _conditionValues;
    private readonly string _voiceCondition;
    private readonly int _voiceWidth;
    private readonly float _voicePositionScale;
    private readonly SamplingOptions _audioDefaults;
    private readonly SamplingOptions _textDefaults;
    private readonly Lazy<MoshiStreams.Tables> _tables;
    private readonly Lazy<ITokenizer> _tokenizer;
    private CompiledModel? _temporal;
    private CompiledModel[]? _depth;
    private CompiledModel? _decoder;
    private bool _disposed;

    /// <summary>Wraps a loaded Kyutai TTS model.</summary>
    /// <param name="model">The model (<see cref="Handles"/>).</param>
    public MoshiSpeechSynthesizer(TaskModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        _model = model;
        var text = model.Description.Component(MoshiAdapter.TextModelRole);
        _textCard = text.ConfigValue("textCard", 8000);
        _card = text.ConfigValue("card", 2048);
        _streams = text.ConfigValue("audioStreams", 32);
        _delays = [.. text.ConfigValue("delays", "").Split(',', StringSplitOptions.RemoveEmptyEntries).Select(v => int.Parse(v, CultureInfo.InvariantCulture))];
        if (_delays.Length != _streams + 1 || model.Description.Component(MoshiAdapter.DepthRole).ConfigValue("steps", 0) != _streams)
        {
            throw new InvalidDataException($"Moshi TTS: {_delays.Length} stream delays and a depformer for {_streams} codebooks expected.");
        }

        _maxDelay = _delays.Max();
        _textDemux = text.ConfigValue("textDemux", false);
        _maxFrames = text.ConfigValue("maxFrames", MoshiAdapter.TtsMaxFrames);
        _conditions = text.ConfigValue(MoshiAdapter.TtsConditionsKey, "").Split(',', StringSplitOptions.RemoveEmptyEntries);
        _conditionValues = _conditions.ToDictionary(c => c, c => text.ConfigValue($"{MoshiAdapter.TtsConditionsKey}.{c}", "").Split('|'), StringComparer.Ordinal);
        _voiceCondition = text.ConfigValue(MoshiAdapter.TtsVoiceConditionKey, "speaker_wavs");
        _voiceWidth = text.ConfigValue(MoshiAdapter.TtsVoiceWidthKey, 512);
        _voicePositionScale = (float)text.ConfigValue(MoshiAdapter.TtsVoicePositionScaleKey, 1.0);
        _audioDefaults = new SamplingOptions
        {
            Temperature = (float)text.ConfigValue("sampling.temperature", 0.6), TopK = (int)text.ConfigValue("sampling.top_k", 250.0), TopP = 1f, MinP = 0f, RepetitionPenalty = 1f,
        };
        _textDefaults = _audioDefaults with { Temperature = (float)text.ConfigValue("sampling.text_temperature", 0.6), TopK = (int)text.ConfigValue("sampling.text_top_k", 25.0) };
        var codec = model.Description.Component(MoshiAdapter.CodecDecoderRole);
        SampleRate = codec.ConfigValue(AudioCodecGraphs.SampleRateKey, 24000);
        FrameSamples = codec.ConfigValue(AudioCodecGraphs.SamplesPerFrameKey, 1920);
        FrameRate = (double)SampleRate / FrameSamples;
        DelaySteps = (int)(text.ConfigValue(MoshiAdapter.TtsDelayKey, 1.28) * FrameRate);
        Machine = new MoshiTtsMachine(_textCard + 1, text.ConfigValue(MoshiAdapter.TtsSecondStreamKey, 0));
        Voices = [.. text.Attachments.Keys.Where(k => k.StartsWith(MoshiAdapter.VoicePrefix, StringComparison.Ordinal) && k.EndsWith(".f32", StringComparison.Ordinal))
            .Select(k => k[MoshiAdapter.VoicePrefix.Length..^".f32".Length]).Order(StringComparer.Ordinal)];
        DefaultVoice = Voices.Contains(PreferredVoice) ? PreferredVoice : Voices.FirstOrDefault();
        _tables = new Lazy<MoshiStreams.Tables>(() => new MoshiStreams.Tables(model.Definition, _streams));
        _tokenizer = new Lazy<ITokenizer>(() => model.CreateTokenizer(ModelComponentRoles.Tokenizer));
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public int SampleRate { get; }

    /// <summary>Samples per frame (1920).</summary>
    public int FrameSamples { get; }

    /// <summary>Frames per second (12.5).</summary>
    public double FrameRate { get; }

    /// <summary>The steps the audio trails the text (<c>tts_config.audio_delay</c> · frame rate).</summary>
    public int DelaySteps { get; }

    /// <summary>The voices shipped with the model (the release folder's <c>voices/</c> when imported).</summary>
    public IReadOnlyList<string> Voices { get; }

    /// <summary>The voice used when a request names none, or <see langword="null"/> when the model has none.</summary>
    public string? DefaultVoice { get; }

    /// <summary>The text state machine.</summary>
    internal MoshiTtsMachine Machine { get; }

    /// <summary>The CFG values the model was distilled for (its <c>cfg</c> condition), empty when it has none.</summary>
    public IReadOnlyList<float> GuidanceScales
        => _conditionValues.TryGetValue("cfg", out var values) ? [.. values.Select(v => float.Parse(v, CultureInfo.InvariantCulture))] : [];

    /// <summary>Whether <paramref name="model"/> is a Kyutai TTS model.</summary>
    /// <param name="model">A loaded speech-synthesis model.</param>
    public static bool Handles(TaskModel model)
        => model.Description.TryGetComponent(MoshiAdapter.TextModelRole, out var text) && text.ConfigValue("family", "") == MoshiAdapter.Family
           && text.ConfigValue("modelType", "") == "tts" && model.Description.TryGetComponent(MoshiAdapter.DepthRole, out _);

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null)
        {
            return null;
        }

        return serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : null;
    }

    /// <inheritdoc/>
    public async Task<SpeechSynthesisResult> SynthesizeAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        var samples = new List<float>();
        await foreach (var chunk in SynthesizeStreamingAsync(text, options, cancellationToken).ConfigureAwait(false))
        {
            samples.AddRange(chunk.Samples.Span);
        }

        return new SpeechSynthesisResult(new AudioBuffer(samples.ToArray(), SampleRate), options?.Voice ?? DefaultVoice);
    }

    /// <inheritdoc/>
    /// <remarks>Generation and decoding run on a background thread, one request at a time per client; every <see cref="StreamFrames"/> frames are decoded and yielded.</remarks>
    public IAsyncEnumerable<AudioBuffer> SynthesizeStreamingAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        ObjectDisposedException.ThrowIf(_disposed, this);
        string normalized = options.NormalizedText(text);
        var voice = VoiceRows(options?.Voice ?? DefaultVoice ?? throw new InvalidOperationException("Moshi TTS: the model has no voices (put kyutai/tts-voices' files into the release folder's voices/ before importing)."));
        float[] sum = ConditionSum(options?.GuidanceScale ?? 2f);
        return BackgroundCompute.StreamBlocking<AudioBuffer>((emit, token) =>
        {
            _gate.Wait(token);
            try
            {
                var sampling = Sampling(options);
                foreach (string chunk in Chunks(normalized))
                {
                    var entries = MoshiTtsMachine.Entries(chunk, _tokenizer.Value, FrameRate, multiSpeaker: true);
                    if (entries.Count == 0)
                    {
                        continue;
                    }

                    var generation = new Generation(this, entries, sum, voice, sampling.Text, sampling.Audio);
                    int decoded = 0;
                    while (generation.Step(token))
                    {
                        int ready = generation.AudioFrames;
                        if (ready - decoded >= StreamFrames)
                        {
                            emit(new AudioBuffer(generation.Decode(decoded, ready), SampleRate));
                            decoded = ready;
                        }
                    }

                    if (generation.AudioFrames > decoded)
                    {
                        emit(new AudioBuffer(generation.Decode(decoded, generation.AudioFrames), SampleRate));
                    }
                }
            }
            finally
            {
                _gate.Release();
            }
        }, cancellationToken);
    }

    /// <summary>
    /// The summed conditions (<c>ConditionFuser.get_sum</c>): per look-up-table condition its value's embedding through the output projection; <c>cfg</c> takes
    /// <paramref name="guidance"/> (one of the model's values), the other conditions their first value (<c>control</c>: <c>ok</c>).
    /// </summary>
    /// <param name="guidance">The CFG value, or <see langword="null"/> for the condition's padding (the package's <c>cfg_coef=None</c>).</param>
    public float[] ConditionSum(float? guidance)
    {
        var row = new float[Hidden];
        foreach (string name in _conditions)
        {
            string p = $"{Prefix}conditions.{name}.";
            var values = _conditionValues[name];
            int index = 0;
            if (name == "cfg")
            {
                if (guidance is not { } g)
                {
                    index = -1;
                }
                else
                {
                    string formatted = g.ToString("0.0", CultureInfo.InvariantCulture);
                    index = Array.IndexOf(values, formatted);
                    if (index < 0)
                    {
                        throw new ArgumentException($"Kyutai TTS takes the guidance scales {string.Join(", ", values)}, not {formatted}.", nameof(guidance));
                    }
                }
            }

            AddTo(row, index < 0 ? Weight(p + "padding") : Project(Weight(p + "proj.weight"), Row(p + "embed.weight", index)));
        }

        return row;
    }

    /// <summary>
    /// The cross-attention source of a voice (<c>make_condition_attributes</c> and <c>ConditionFuser.get_cross</c>): the voice frames through the output projection in the first of
    /// the <see cref="SpeakerSlots"/> slots, the learnt padding in the others, plus the sinusoidal positions; [slots · frames, width].
    /// </summary>
    /// <param name="voice">A name of <see cref="Voices"/>.</param>
    public float[] VoiceRows(string voice)
    {
        string key = MoshiAdapter.VoicePrefix + voice + ".f32";
        if (!Voices.Contains(voice))
        {
            throw new ArgumentException($"Kyutai TTS has no voice '{voice}'; the voices are {string.Join(", ", Voices)}.", nameof(voice));
        }

        var embedding = MemoryMarshal.Cast<byte, float>(_model.ReadAttachment(MoshiAdapter.TextModelRole, key)).ToArray();
        int frames = embedding.Length / _voiceWidth;
        int rows = SpeakerSlots * frames;
        if (rows > MoshiTtsGraph.MaxSourceRows)
        {
            throw new NotSupportedException($"Kyutai TTS: the voice '{voice}' has {frames} frames; at most {MoshiTtsGraph.MaxSourceRows / SpeakerSlots} are supported.");
        }

        string p = $"{Prefix}conditions.{_voiceCondition}.";
        var projection = Weight(p + "proj.weight");
        var padding = Weight(p + "padding");
        int hidden = Hidden;
        var result = new float[rows * hidden];
        var column = new float[_voiceWidth];
        for (int f = 0; f < frames; f++)
        {
            for (int c = 0; c < _voiceWidth; c++)
            {
                column[c] = embedding[(c * frames) + f];
            }

            Project(projection, column).CopyTo(result.AsSpan(f * hidden));
        }

        for (int r = frames; r < rows; r++)
        {
            padding.CopyTo(result.AsSpan(r * hidden));
        }

        if (_voicePositionScale != 0)
        {
            // create_sin_embedding: [cos(t / P^(i / (half - 1))), sin(...)], P = 10000.
            int half = hidden / 2;
            for (int r = 0; r < rows; r++)
            {
                for (int i = 0; i < half; i++)
                {
                    float phase = r / MathF.Pow(10000f, i / (float)(half - 1));
                    result[(r * hidden) + i] += _voicePositionScale * MathF.Cos(phase);
                    result[(r * hidden) + half + i] += _voicePositionScale * MathF.Sin(phase);
                }
            }
        }

        return result;
    }

    /// <summary>Starts a generation (tests drive it step by step).</summary>
    /// <param name="entries">The words.</param>
    /// <param name="sum">The summed conditions (<see cref="ConditionSum"/>).</param>
    /// <param name="voice">The cross-attention rows (<see cref="VoiceRows"/>).</param>
    /// <param name="options">The sampling settings, or <see langword="null"/> for the model's.</param>
    internal Generation Start(IReadOnlyList<MoshiTtsMachine.Entry> entries, float[] sum, float[] voice, SpeechSynthesisOptions? options = null)
    {
        var sampling = Sampling(options);
        return new Generation(this, entries, sum, voice, sampling.Text, sampling.Audio);
    }

    /// <summary>Tokenizes a text into the state machine's entries.</summary>
    internal List<MoshiTtsMachine.Entry> Entries(string text) => MoshiTtsMachine.Entries(text, _tokenizer.Value, FrameRate, multiSpeaker: true);

    private int Hidden => _tables.Value.Hidden;

    private (SamplingOptions Text, SamplingOptions Audio) Sampling(SpeechSynthesisOptions? options)
    {
        var requested = options?.Sampling;
        if (requested is null || requested with { Seed = null } == new SamplingOptions())
        {
            long? seed = requested?.Seed;
            return (_textDefaults with { Seed = seed }, _audioDefaults with { Seed = seed is { } s ? s + 1 : null });
        }

        var r = requested with { RepetitionPenalty = 1f };
        return (r, r with { Seed = r.Seed is { } s2 ? s2 + 1 : null });
    }

    // The texts of the generations: sentences grouped up to MaxWordsPerGeneration words.
    private static IEnumerable<string> Chunks(string text)
    {
        var current = new List<string>();
        int words = 0;
        foreach (string sentence in System.Text.RegularExpressions.Regex.Split(text.Trim(), @"(?<=[.!?…])\s+"))
        {
            int n = sentence.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length;
            if (words > 0 && words + n > MaxWordsPerGeneration)
            {
                yield return string.Join(' ', current);
                current.Clear();
                words = 0;
            }

            current.Add(sentence);
            words += n;
        }

        if (words > 0)
        {
            yield return string.Join(' ', current);
        }
    }

    private float[] Weight(string name) => WeightConversions.ReadFloats(_model.Definition.Weights[name], 0, _model.Definition.Weights[name].Shape.Elements());

    private float[] Row(string name, int row)
    {
        var w = _model.Definition.Weights[name];
        int width = (int)w.Shape[1].Fixed;
        return WeightConversions.ReadFloats(w, (long)row * width, width);
    }

    // y = W x for a [out, in] weight.
    private static float[] Project(float[] weight, float[] x)
    {
        int width = x.Length;
        var y = new float[weight.Length / width];
        for (int o = 0; o < y.Length; o++)
        {
            y[o] = Dot(weight.AsSpan(o * width, width), x);
        }

        return y;
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var sum = Vector<float>.Zero;
        int i = 0;
        for (; i <= a.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            sum += new Vector<float>(a[i..]) * new Vector<float>(b[i..]);
        }

        float result = Vector.Sum(sum);
        for (; i < a.Length; i++)
        {
            result += a[i] * b[i];
        }

        return result;
    }

    private static void AddTo(Span<float> target, ReadOnlySpan<float> values)
    {
        for (int i = 0; i < target.Length; i++)
        {
            target[i] += values[i];
        }
    }

    private CompiledModel Temporal() => _temporal ??= _model.CompileComponent(MoshiAdapter.TextModelRole, MoshiTtsGraph.StepGraph);

    private CompiledModel[] Depth()
        => _depth ??= [.. Enumerable.Range(0, _streams).Select(k => _model.CompileComponent(MoshiAdapter.DepthRole, MoshiDepformerGraph.GraphName(k)))];

    // Decodes frames [first, end) of the codes, with up to DecodeContextFrames frames of context from `floor` on.
    private float[] Decode(IReadOnlyList<int[]> frames, int floor, int first, int end)
    {
        _decoder ??= _model.CompileComponent(MoshiAdapter.CodecDecoderRole, AudioCodecGraphs.DecodeGraph);
        var component = _model.Description.Component(MoshiAdapter.CodecDecoderRole);
        int codebooks = component.ConfigValue(AudioCodecGraphs.CodebooksKey, 32);
        var audio = new float[(end - first) * FrameSamples];
        for (int start = first; start < end; start += MoshiAdapter.CodecMaxFrames - DecodeContextFrames)
        {
            int stop = Math.Min(end, start + MoshiAdapter.CodecMaxFrames - DecodeContextFrames);
            int context = Math.Min(DecodeContextFrames, start - floor);
            int from = start - context;
            int count = stop - from;
            var mask = new float[codebooks];
            mask.AsSpan(0, Math.Min(codebooks, _streams)).Fill(1f);
            _decoder.SetInput<float>(MoshiStreams.Input(_decoder, AudioCodecGraphs.MaskInput), mask);
            for (int q = 0; q < codebooks; q++)
            {
                var codes = new int[count];
                if (q < _streams)
                {
                    for (int f = 0; f < count; f++)
                    {
                        codes[f] = Math.Clamp(frames[from + f][1 + q], 0, _card - 1);
                    }
                }

                _decoder.SetInput<int>(MoshiStreams.Input(_decoder, AudioCodecGraphs.CodesName(q)), codes);
            }

            MoshiStreams.SetPositions(_decoder, count * component.ConfigValue(AudioCodecGraphs.PositionsNumeratorKey, 2));
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = count;
            _decoder.Run(parameters);
            var samples = new float[count * FrameSamples];
            _decoder.GetOutput<float>(AudioCodecGraphs.AudioOutput, samples);
            for (int i = context * FrameSamples; i < samples.Length; i++)
            {
                audio[((start - first) * FrameSamples) + (i - (context * FrameSamples))] = Math.Clamp(samples[i], -1f, 1f);
            }
        }

        return audio;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _temporal?.Dispose();
        foreach (var graph in _depth ?? [])
        {
            graph.Dispose();
        }

        _decoder?.Dispose();
        _gate.Dispose();
    }

    /// <summary>
    /// One generation (<c>TTSModel.generate</c> over <c>LMGen</c> for a batch of one): the token streams, the state machine and the frames. Tests replace the samplers
    /// (<see cref="Choose"/>) and watch the steps (<see cref="Observe"/>, <see cref="ObserveDepth"/>).
    /// </summary>
    internal sealed class Generation
    {
        private readonly MoshiSpeechSynthesizer _owner;
        private readonly float[] _sum;
        private readonly float[] _voice;
        private readonly Sampler _text;
        private readonly Sampler _audio;
        private readonly List<int[]> _generated = [];
        private readonly float[] _logits;
        private readonly float[] _hidden;

        public Generation(MoshiSpeechSynthesizer owner, IEnumerable<MoshiTtsMachine.Entry> entries, float[] sum, float[] voice, SamplingOptions text, SamplingOptions audio)
        {
            _owner = owner;
            _sum = sum;
            _voice = voice;
            _text = new Sampler(text);
            _audio = new Sampler(audio);
            State = owner.Machine.Start(entries);
            _logits = new float[owner._textCard];
            _hidden = new float[owner.Hidden];
        }

        /// <summary>The state machine's state.</summary>
        public MoshiTtsMachine.State State { get; }

        /// <summary>The steps run.</summary>
        public int Steps { get; private set; }

        /// <summary>The re-aligned frames (<c>LMGen.step</c>'s outputs from step <c>max delay</c> on): the text token and the 32 codes, -1 where the stream is zeroed.</summary>
        public List<int[]> Frames { get; } = [];

        /// <summary>Replaces sampling: (step, stream (0 text, 1 + q codebook q), logits) → token.</summary>
        public Func<int, int, float[], int>? Choose { get; set; }

        /// <summary>Receives every temporal step: (step, the 33 input tokens, the output after the norm, the text logits).</summary>
        public Action<int, int[], float[], float[]>? Observe { get; set; }

        /// <summary>Receives every depformer step: (step, codebook, input token, logits).</summary>
        public Action<int, int, int, float[]>? ObserveDepth { get; set; }

        /// <summary>Whether generation is over (the end step plus the audio delay and the final padding, or the frame limit).</summary>
        public bool Done
            => Steps >= _owner._maxFrames || (State.EndStep is { } end && Steps >= end + _owner.DelaySteps + FinalPadding);

        /// <summary>The frames whose audio is ready (from <see cref="FirstAudioFrame"/>, cut at the end step).</summary>
        public int AudioFrames
        {
            get
            {
                int available = Math.Max(0, Frames.Count - FirstAudioFrame);
                return State.EndStep is { } end ? Math.Min(available, end) : available;
            }
        }

        /// <summary>The first frame whose audio is kept (the audio delay plus the dropped frames).</summary>
        public int FirstAudioFrame => _owner.DelaySteps + DroppedFrames;

        /// <summary>Runs one step; false when generation is over.</summary>
        public bool Step(CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (Done)
            {
                return false;
            }

            var o = _owner;
            int t = Steps;
            var input = new int[1 + o._streams];
            for (int k = 0; k <= o._streams; k++)
            {
                input[k] = t <= o._delays[k] ? (k == 0 ? o._textCard : o._card) : _generated[t - 1][k];
            }

            Temporal(t, input);
            Observe?.Invoke(t, input, _hidden, _logits);
            int predicted = Choose?.Invoke(t, 0, _logits) ?? Sample(_text, _logits);
            int textToken = o.Machine.Process(t, State, predicted);
            var tokens = new int[1 + o._streams];
            tokens[0] = textToken;
            if (t < o.DelaySteps)
            {
                tokens.AsSpan(1).Fill(MoshiTtsMachine.Zero);
            }
            else
            {
                Depformer(t, textToken, tokens);
                for (int q = 0; q < o._streams; q++)
                {
                    if (t < o._delays[1 + q] + o.DelaySteps)
                    {
                        tokens[1 + q] = MoshiTtsMachine.Zero;
                    }
                }
            }

            _generated.Add(tokens);
            Steps = t + 1;
            if (t >= o._maxDelay)
            {
                var frame = new int[1 + o._streams];
                int j = t - o._maxDelay;
                for (int k = 0; k <= o._streams; k++)
                {
                    frame[k] = _generated[j + o._delays[k]][k];
                }

                Frames.Add(frame);
            }

            return true;
        }

        /// <summary>The audio of kept frames <c>[first, end)</c> (counted from <see cref="FirstAudioFrame"/>), clipped to [-1, 1].</summary>
        public float[] Decode(int first, int end)
            => _owner.Decode(Frames, _owner.DelaySteps, FirstAudioFrame + first, FirstAudioFrame + end);

        private static int Sample(Sampler sampler, float[] logits)
        {
            int token = sampler.Sample(logits);
            sampler.Accept(token);
            return token;
        }

        private void Temporal(int t, int[] input)
        {
            var o = _owner;
            var tables = o._tables.Value;
            int hidden = tables.Hidden;
            var row = (float[])_sum.Clone();
            for (int q = 0; q < o._streams; q++)
            {
                if (input[1 + q] != MoshiTtsMachine.Zero)
                {
                    AddTo(row, tables.AudioRow(q, input[1 + q]));
                }
            }

            var graph = o.Temporal();
            var first = new float[hidden];
            var second = new float[hidden];
            int text = input[0];
            if (text != MoshiTtsMachine.Zero)
            {
                int left = text % (o._textCard + 1);
                int right = (text / (o._textCard + 1)) - 1;
                if (o._textDemux)
                {
                    first = tables.TextRow(left);
                    if (right >= 0)
                    {
                        second = tables.TextRow(right);
                    }
                }
                else
                {
                    AddTo(row, tables.TextRow(text));
                }
            }

            graph.SetInput<float>(MoshiStreams.Input(graph, MoshiTtsGraph.EmbeddingInput), row);
            if (o._textDemux)
            {
                graph.SetInput<float>(MoshiStreams.Input(graph, MoshiTtsGraph.TextInput), first);
                graph.SetInput<float>(MoshiStreams.Input(graph, MoshiTtsGraph.SecondTextInput), second);
            }

            int sourceRows = _voice.Length / hidden;
            int passed = t == 0 ? sourceRows : 0;
            graph.SetInput<float>(MoshiStreams.Input(graph, MoshiTtsGraph.ConditionInput), _voice.AsSpan(0, passed * hidden));
            graph.SetInput<int>(MoshiStreams.Input(graph, MoshiTtsGraph.PositionsInput), [t]);
            graph.SetInput<int>(MoshiStreams.Input(graph, MoshiTtsGraph.SpansInput), [0, sourceRows]);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = 1;
            parameters.Symbols[WellKnown.EncoderSymbol] = passed;
            parameters.Scalars[WellKnown.PastScalar] = t;
            parameters.Scalars[WellKnown.SourcePastScalar] = 0;
            graph.Run(parameters);
            graph.GetOutput<float>(MoshiTtsGraph.HiddenOutput, _hidden);
            graph.GetOutput<float>(MoshiTtsGraph.LogitsOutput, _logits);
        }

        // The frame's codes, one depformer step per codebook (LMGen.depformer_step without CFG).
        private void Depformer(int t, int textToken, int[] tokens)
        {
            var o = _owner;
            var graphs = o.Depth();
            int layers = o._model.Description.Component(MoshiAdapter.DepthRole).ConfigValue("layers", 1);
            var keys = new List<float>[layers];
            var values = new List<float>[layers];
            for (int il = 0; il < layers; il++)
            {
                keys[il] = [];
                values[il] = [];
            }

            int previous = textToken;
            var logits = new float[o._card];
            for (int k = 0; k < o._streams; k++)
            {
                var graph = graphs[k];
                graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.HiddenInput), _hidden);
                if (k == 0 && o._textDemux)
                {
                    int right = (previous / (o._textCard + 1)) - 1;
                    graph.SetInput<int>(MoshiStreams.Input(graph, MoshiDepformerGraph.TokenInput), [previous % (o._textCard + 1)]);
                    graph.SetInput<int>(MoshiStreams.Input(graph, MoshiDepformerGraph.SecondTokenInput), [Math.Max(0, right)]);
                    graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.SecondScaleInput), [right >= 0 ? 1f : 0f]);
                }
                else
                {
                    graph.SetInput<int>(MoshiStreams.Input(graph, MoshiDepformerGraph.TokenInput), [previous]);
                }

                graph.SetInput<int>(MoshiStreams.Input(graph, MoshiDepformerGraph.SpansInput), [0, k + 1]);
                if (k > 0)
                {
                    for (int il = 0; il < layers; il++)
                    {
                        graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.PastKeys(il)), CollectionsMarshal.AsSpan(keys[il]));
                        graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.PastValues(il)), CollectionsMarshal.AsSpan(values[il]));
                    }
                }

                graph.Run(new RunParameters());
                graph.GetOutput<float>(MoshiDepformerGraph.LogitsOutput, logits);
                for (int il = 0; il < layers; il++)
                {
                    int width = (int)graph.Graph.Outputs[MoshiDepformerGraph.Keys(il)].Shape.Elements();
                    var key = new float[width];
                    var value = new float[width];
                    graph.GetOutput<float>(MoshiDepformerGraph.Keys(il), key);
                    graph.GetOutput<float>(MoshiDepformerGraph.Values(il), value);
                    keys[il].AddRange(key);
                    values[il].AddRange(value);
                }

                ObserveDepth?.Invoke(t, k, previous, logits);
                int next = Choose?.Invoke(t, 1 + k, logits) ?? Sample(_audio, logits);
                tokens[1 + k] = next;
                previous = next;
            }
        }
    }
}
