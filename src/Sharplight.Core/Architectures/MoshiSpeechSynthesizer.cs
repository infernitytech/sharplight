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
/// <para>
/// Models without the <c>cfg</c> condition (<c>kyutai/tts-0.75b-en-public</c>) run the package's real classifier-free guidance (<c>TTSModel.cfg_coef</c> =
/// <see cref="SpeechSynthesisOptions.GuidanceScale"/>, default 2, 1 turns it off): a second temporal state runs the null branch (the conditions dropped as
/// <c>dropout_all_conditions</c> does: every condition's padding; its text stream zeroed, <c>cfg_is_no_text</c>; with an audio prefix every stream zeroed until the prefix
/// and the audio delay have passed, <c>cfg_is_masked_until</c>), the text is sampled from the conditioned logits alone, and every codebook runs the depformer for both
/// branches (the same input token) and samples <c>null + (conditioned − null) · scale</c>.
/// </para>
/// <para>
/// Models without a voice condition take their voice as an audio prefix (<c>TTSModel.get_prefix</c>): the recording (<see cref="SpeechVoice.FromRecording"/>, a
/// WAV path in <see cref="SpeechSynthesisOptions.Voice"/>, or a <see cref="VoiceProfile"/> of <see cref="CreateVoiceAsync"/>) is Mimi-encoded, its last two frames dropped,
/// and its codes forced into the audio streams (after the audio delay and each stream's delay) while the text stream is zero and the state machine waits; the speech starts
/// after the prefix. Without a voice such a model speaks unprompted. Models with voice embeddings also take a kyutai/tts-voices <c>.safetensors</c> file by path.
/// </para>
/// <para>
/// Texts longer than <see cref="MaxWordsPerGeneration"/> words are spoken in several generations (split at sentence ends). Not covered: multi-speaker scripts and multistream models.
/// </para>
/// </remarks>
internal sealed class MoshiSpeechSynthesizer : ISpeechSynthesizer, IVoiceCloner
{
    /// <summary>The <see cref="VoiceProfile.Architecture"/> of the audio-prefix voices (Mimi codes, <c>codes</c> [frames, codebooks]).</summary>
    public const string VoiceFamily = "moshi-tts";

    /// <summary>The longest audio prefix in frames (20 s).</summary>
    public const int MaxPrefixFrames = 250;

    /// <summary>The frames dropped from the end of an audio prefix's codes (<c>get_prefix</c>'s <c>[:, :-2]</c>).</summary>
    public const int PrefixDroppedFrames = 2;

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

    /// <summary>
    /// Frames of context before each decoded chunk of the windowed decode (packages without <see cref="MimiGraph.DecodeStepGraph"/>, or
    /// <c>SHARPLIGHT_MOSHI_WINDOWED_CODEC=1</c>): one whole window of Mimi's decoder transformer (250 rows = 125 frames). The package decodes the whole stream with
    /// streaming state, whose stacked windows reach further back still: audio that starts deep into the stream (after a long audio prefix) is within ~2e-2 relative RMS of
    /// it (32 frames: 0.14). The streaming decoder (<see cref="MimiStepper"/>, #1429) decodes as the package does, continuing the stream, up to
    /// <see cref="StreamFrames"/> frames per run (#1435).
    /// </summary>
    public const int DecodeContextFrames = 128;

    /// <summary>The voice used when a request names none and the model has it (<c>run_tts.py</c>'s default).</summary>
    public const string PreferredVoice = "expresso/ex03-ex01_happy_001_channel1_334s.wav";

    /// <summary>
    /// The voice used when a request names none and the model lacks <see cref="PreferredVoice"/>: Kyutai's own Unmute voice (CC0), which the catalog installs instead of
    /// the expresso set (CC-BY-NC, #1040).
    /// </summary>
    public const string FallbackVoice = "unmute-prod-website/default_voice.wav";

    private const string Prefix = MoshiAdapter.Architecture + ".";
    private readonly TaskModel _model;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly int _textCard;
    private readonly int _textOut;
    private readonly bool _prefixVoices;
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
    private CompiledModel? _temporalNull;
    private CompiledModel? _encoder;
    private CompiledModel[]? _depth;
    private CompiledModel? _decoder;
    private MimiStepper? _decodeStep;
    private bool _decodeStepCompiled;
    private int _decodeStepFrames = StreamFrames;
    private object? _decodeStream;
    private int _decodeStreamFrames;
    private bool _disposed;

    /// <summary>Wraps a loaded Kyutai TTS model.</summary>
    /// <param name="model">The model (<see cref="Handles"/>).</param>
    public MoshiSpeechSynthesizer(TaskModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        _model = model;
        var text = model.Description.Component(MoshiAdapter.TextModelRole);
        _textCard = text.ConfigValue("textCard", 8000);
        _textOut = text.ConfigValue(MoshiAdapter.TextCardOutKey, _textCard);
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
        _voiceCondition = text.ConfigValue(MoshiAdapter.TtsVoiceConditionKey, "");
        _prefixVoices = _voiceCondition.Length == 0;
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
        DefaultVoice = Voices.Contains(PreferredVoice) ? PreferredVoice : Voices.Contains(FallbackVoice) ? FallbackVoice : Voices.FirstOrDefault();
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

    /// <summary>The voices shipped with the model (the release folder's <c>voices/</c> and a <c>tts-voices</c> folder beside it when imported).</summary>
    public IReadOnlyList<string> Voices { get; }

    /// <summary>The voice used when a request names none, or <see langword="null"/> when the model has none.</summary>
    public string? DefaultVoice { get; }

    /// <summary>The text state machine.</summary>
    internal MoshiTtsMachine Machine { get; }

    /// <summary>Whether the model takes its voice as an audio prefix (no voice condition: <c>kyutai/tts-0.75b-en-public</c>) rather than a voice embedding.</summary>
    public bool PrefixVoices => _prefixVoices;

    /// <summary>Whether guidance is the package's real CFG (no <c>cfg</c> condition) rather than a distilled condition value (<see cref="GuidanceScales"/>).</summary>
    public bool RealGuidance => !_conditionValues.ContainsKey("cfg");

    /// <inheritdoc/>
    public string VoiceArchitecture => VoiceFamily;

    /// <inheritdoc/>
    /// <remarks>The CFG values the model was distilled for (its <c>cfg</c> condition), empty when it has none (real guidance takes any value).</remarks>
    public IReadOnlyList<float> GuidanceScales
        => _conditionValues.TryGetValue("cfg", out var values) ? [.. values.Select(v => float.Parse(v, CultureInfo.InvariantCulture)).Order()] : [];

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

        if (serviceType == typeof(IVoiceCloner) && !_prefixVoices)
        {
            // Voice embeddings come from kyutai's voice encoder, which is not released.
            return null;
        }

        return serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : null;
    }

    /// <inheritdoc/>
    public async Task<SpeechSynthesisResult> SynthesizeAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        using var chunks = new AudioParts();
        await foreach (var chunk in SynthesizeStreamingAsync(text, options, cancellationToken).ConfigureAwait(false))
        {
            chunks.Add(chunk);
        }

        string? voice = options?.Voice?.ToString() ?? DefaultVoice;
        return new SpeechSynthesisResult(chunks.ToBuffer(SampleRate, _model.BufferPool), voice);
    }

    /// <inheritdoc/>
    /// <remarks>Models with audio-prefix voices only: the voice is the recording's Mimi codes (<c>get_prefix</c>), saved as the profile's <c>codes</c> [frames, codebooks].</remarks>
    public async Task<VoiceProfile> CreateVoiceAsync(string name, AudioBuffer recording, string? referenceText = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(recording);
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_prefixVoices)
        {
            throw new NotSupportedException("This Kyutai TTS model takes voice embeddings (kyutai/tts-voices), whose encoder is not released; it cannot clone a recording.");
        }

        var frames = await BackgroundCompute.RunAsync(_gate, () => EncodePrefix(recording, cancellationToken), cancellationToken).ConfigureAwait(false);
        return new VoiceProfile
        {
            Name = name,
            Architecture = VoiceArchitecture,
            ReferenceText = referenceText,
            SampleRate = SampleRate,
            Tensors = new Dictionary<string, VoiceTensor> { ["codes"] = VoiceTensor.From([.. frames.SelectMany(f => f)], [frames.Count, _streams]) },
        };
    }

    /// <inheritdoc/>
    /// <remarks>Generation and decoding run on a background thread, one request at a time per client; every <see cref="StreamFrames"/> frames are decoded and yielded.</remarks>
    public IAsyncEnumerable<AudioBuffer> SynthesizeStreamingAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        ObjectDisposedException.ThrowIf(_disposed, this);
        string normalized = options.NormalizedText(text);
        var voice = CrossVoice(options);
        float scale = options?.GuidanceScale ?? 2f;
        float[] sum = ConditionSum(scale);
        var guidance = Guide(scale, voice);
        return BackgroundCompute.StreamBlocking<AudioBuffer>((emit, token) =>
        {
            _gate.Wait(token);
            try
            {
                var sampling = Sampling(options);
                var prefix = PrefixVoice(options, token);
                foreach (string chunk in Chunks(normalized))
                {
                    var entries = Entries(chunk);
                    if (entries.Count == 0)
                    {
                        continue;
                    }

                    var generation = new Generation(this, entries, sum, voice, sampling.Text, sampling.Audio, guidance, prefix);
                    int decoded = 0;
                    while (generation.Step(token))
                    {
                        int ready = generation.AudioFrames;
                        if (ready - decoded >= StreamFrames)
                        {
                            emit(AudioBuffer.CopyOf(generation.Decode(decoded, ready), SampleRate, 1, _model.BufferPool));
                            decoded = ready;
                        }
                    }

                    if (generation.AudioFrames > decoded)
                    {
                        emit(AudioBuffer.CopyOf(generation.Decode(decoded, generation.AudioFrames), SampleRate, 1, _model.BufferPool));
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
    /// <param name="dropped">Every condition's padding (the null branch of real CFG, <c>dropout_all_conditions</c>).</param>
    public float[] ConditionSum(float? guidance, bool dropped = false)
    {
        var row = new float[Hidden];
        foreach (string name in _conditions)
        {
            string p = $"{Prefix}conditions.{name}.";
            var values = _conditionValues[name];
            int index = 0;
            if (dropped)
            {
                index = -1;
            }
            else if (name == "cfg")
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
    /// <param name="voice">A name of <see cref="Voices"/>, or the path of a kyutai/tts-voices <c>.safetensors</c> file (<c>speaker_wavs</c> [1, width, frames]).</param>
    public float[] VoiceRows(string voice)
    {
        ArgumentNullException.ThrowIfNull(voice);
        if (_prefixVoices)
        {
            throw new InvalidOperationException("This Kyutai TTS model takes its voice as an audio prefix, not a voice embedding.");
        }

        float[] embedding;
        if (Voices.Contains(voice))
        {
            embedding = MemoryMarshal.Cast<byte, float>(_model.ReadAttachment(MoshiAdapter.TextModelRole, MoshiAdapter.VoicePrefix + voice + ".f32")).ToArray();
        }
        else if (voice.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) && File.Exists(voice))
        {
            embedding = MoshiVoiceFile.Read(voice, _voiceWidth);
        }
        else
        {
            throw new ArgumentException($"Kyutai TTS has no voice '{voice}' (a voice of the model or the path of a kyutai/tts-voices .safetensors file); the model's voices are "
                + $"{string.Join(", ", Voices)}.", nameof(voice));
        }

        return VoiceRows(embedding, dropped: false);
    }

    /// <summary>The cross-attention rows of the null branch of real CFG (the voice dropped: the learnt padding in every slot, plus the positions).</summary>
    /// <param name="frames">The voice's frames.</param>
    public float[] NullVoiceRows(int frames) => VoiceRows(new float[frames * _voiceWidth], dropped: true);

    // The cross-attention rows of a voice embedding f32 [width, frames]; dropped = every slot the padding.
    private float[] VoiceRows(float[] embedding, bool dropped)
    {
        int frames = embedding.Length / _voiceWidth;
        int rows = SpeakerSlots * frames;
        if (frames < 1 || rows > MoshiTtsGraph.MaxSourceRows)
        {
            throw new NotSupportedException($"Kyutai TTS: the voice has {frames} frames; 1 to {MoshiTtsGraph.MaxSourceRows / SpeakerSlots} are supported.");
        }

        string p = $"{Prefix}conditions.{_voiceCondition}.";
        var projection = Weight(p + "proj.weight");
        var padding = Weight(p + "padding");
        int hidden = Hidden;
        var result = new float[rows * hidden];
        var column = new float[_voiceWidth];
        for (int f = 0; f < (dropped ? 0 : frames); f++)
        {
            for (int c = 0; c < _voiceWidth; c++)
            {
                column[c] = embedding[(c * frames) + f];
            }

            Project(projection, column).CopyTo(result.AsSpan(f * hidden));
        }

        for (int r = dropped ? 0 : frames; r < rows; r++)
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
    /// <param name="voice">The cross-attention rows (<see cref="VoiceRows(string)"/>), <see langword="null"/> for a model without a voice condition.</param>
    /// <param name="options">The sampling settings, or <see langword="null"/> for the model's.</param>
    /// <param name="guidance">Real CFG (<see cref="Guide"/>), or <see langword="null"/> for none.</param>
    /// <param name="prefix">The audio prefix's frames of codes (<see cref="EncodePrefix"/>), or <see langword="null"/>.</param>
    internal Generation Start(IReadOnlyList<MoshiTtsMachine.Entry> entries, float[] sum, float[]? voice, SpeechSynthesisOptions? options = null, Guidance? guidance = null,
        IReadOnlyList<int[]>? prefix = null)
    {
        var sampling = Sampling(options);
        return new Generation(this, entries, sum, voice, sampling.Text, sampling.Audio, guidance, prefix);
    }

    /// <summary>The real CFG of a guidance scale, or <see langword="null"/> when the model's guidance is distilled or the scale is 1.</summary>
    /// <param name="scale">The guidance scale (<c>cfg_coef</c>).</param>
    /// <param name="voice">The conditioned branch's cross-attention rows, or <see langword="null"/>.</param>
    internal Guidance? Guide(float scale, float[]? voice)
        => !RealGuidance || scale == 1f ? null : new Guidance(scale, ConditionSum(null, dropped: true), voice is null ? null : NullVoiceRows(voice.Length / Hidden / SpeakerSlots));

    /// <summary>
    /// The audio-prefix frames of a recording (<c>TTSModel.get_prefix</c>): Mimi codes of the recording at 24 kHz mono (padded to whole frames, encoded in windows with context),
    /// the last <see cref="PrefixDroppedFrames"/> frames dropped; [frames][codebooks].
    /// </summary>
    /// <param name="recording">The recording (any rate and channel count).</param>
    /// <param name="cancellationToken">Stops between encoder windows.</param>
    internal List<int[]> EncodePrefix(AudioBuffer recording, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(recording);
        if (!_prefixVoices)
        {
            throw new NotSupportedException("This Kyutai TTS model takes voice embeddings, not audio prefixes.");
        }

        using var monoAudio = recording.ConvertTo(SampleRate, 1);
        var mono = monoAudio.Samples;
        int frames = (mono.Length + FrameSamples - 1) / FrameSamples;
        if (frames <= PrefixDroppedFrames || frames - PrefixDroppedFrames > MaxPrefixFrames)
        {
            throw new ArgumentException($"A Kyutai TTS voice recording must be {(PrefixDroppedFrames + 1) * FrameSamples / (double)SampleRate:0.##} to "
                + $"{(MaxPrefixFrames + PrefixDroppedFrames) / FrameRate:0.#} s long; this one is {mono.Length / (double)SampleRate:0.##} s.", nameof(recording));
        }

        var samples = new float[frames * FrameSamples];
        mono.Span.CopyTo(samples);
        var codes = MoshiStreams.Encode(_model, ref _encoder, samples, 0, frames, _streams, cancellationToken);
        return [.. codes.Take(frames - PrefixDroppedFrames)];
    }

    /// <summary>Tokenizes a text into the state machine's entries (with the main speaker's token for models with voice embeddings, <c>TTSModel.multi_speaker</c>).</summary>
    internal List<MoshiTtsMachine.Entry> Entries(string text) => MoshiTtsMachine.Entries(text, _tokenizer.Value, FrameRate, multiSpeaker: !_prefixVoices);

    // The cross-attention rows of a request's voice (models with a voice condition).
    private float[]? CrossVoice(SpeechSynthesisOptions? options)
    {
        if (_prefixVoices)
        {
            return null;
        }

        if (options?.Voice?.Profile is not null || options?.Voice?.Recording is not null)
        {
            throw new NotSupportedException("This Kyutai TTS model takes a kyutai/tts-voices voice (a name of Voices or the path of a .safetensors file), not a recording or "
                + "a saved voice: the encoder of its voice embeddings is not released.");
        }

        return VoiceRows(options?.Voice?.Name ?? DefaultVoice
            ?? throw new InvalidOperationException("Moshi TTS: the model has no voices (put kyutai/tts-voices' files into the release folder's voices/ before importing, or pass a voice file's path)."));
    }

    // The audio prefix of a request's voice (models without a voice condition): a saved voice, the reference recording or a recording's path; null for none.
    private IReadOnlyList<int[]>? PrefixVoice(SpeechSynthesisOptions? options, CancellationToken cancellationToken)
    {
        if (!_prefixVoices)
        {
            return null;
        }

        if (options?.Voice?.Profile is { } profile)
        {
            profile.RequireArchitecture(VoiceArchitecture);
            var codes = profile.Tensor("codes");
            var values = codes.ToInts();
            if (codes.Shape.Count != 2 || codes.Shape[1] != _streams || values.Length == 0)
            {
                throw new ArgumentException($"The saved voice '{profile.Name}' holds codes of another codebook count than this model's {_streams}.", nameof(options));
            }

            return [.. Enumerable.Range(0, values.Length / _streams).Select(f => values.AsSpan(f * _streams, _streams).ToArray())];
        }

        if (options?.Voice?.Recording is { } recording)
        {
            return EncodePrefix(recording, cancellationToken);
        }

        if (options?.Voice?.Name is { } path)
        {
            if (!File.Exists(path) || path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException($"This Kyutai TTS model takes its voice as a recording: '{path}' is not a WAV file (pass a WAV path, a recording or a saved voice).",
                    nameof(options));
            }

            return EncodePrefix(WavFile.Read(path), cancellationToken);
        }

        return null;
    }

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

    // The null branch of real CFG: the same graph compiled again, so that it has a KV cache of its own.
    private CompiledModel TemporalNull() => _temporalNull ??= _model.CompileComponent(MoshiAdapter.TextModelRole, MoshiTtsGraph.StepGraph);

    private CompiledModel[] Depth()
        => _depth ??= [.. Enumerable.Range(0, _streams).Select(k => _model.CompileComponent(MoshiAdapter.DepthRole, MoshiDepformerGraph.GraphName(k)))];

    /// <summary>
    /// Whether this client uses the windowed Mimi graphs instead of the streaming ones; <see langword="null"/> (the default) follows <c>SHARPLIGHT_MOSHI_WINDOWED_CODEC</c>.
    /// Tests set it to measure both without changing the process-wide switch.
    /// </summary>
    internal bool? WindowedCodec { get; set; }

    /// <summary>
    /// The frames one run of the streaming decoder decodes at most (default <see cref="StreamFrames"/>, #1435; 1 is the package's graph as stored). Tests set it to compare
    /// the one-frame and the multi-frame decoder; a change compiles the decoder again on next use.
    /// </summary>
    internal int DecodeStepFrames
    {
        get => _decodeStepFrames;
        set
        {
            if (value != _decodeStepFrames)
            {
                _decodeStep?.Dispose();
                _decodeStep = null;
                _decodeStepCompiled = false;
                _decodeStream = null;
                _decodeStepFrames = value;
            }
        }
    }

    // The streaming Mimi decoder (compiled on first use), or null for packages from before it or when SHARPLIGHT_MOSHI_WINDOWED_CODEC asks for the windowed decode.
    private MimiStepper? DecodeStepper()
    {
        if (WindowedCodec ?? DiagnosticSwitches.MoshiWindowedCodec)
        {
            return null;
        }

        if (!_decodeStepCompiled)
        {
            _decodeStep = MimiStepper.TryCreate(_model, MoshiAdapter.CodecDecoderRole, encoder: false, CancellationToken.None, _decodeStepFrames);
            _decodeStepCompiled = true;
        }

        return _decodeStep;
    }

    // Decodes frames [first, end) of the codes of `stream` (a generation), whose audio stream starts at frame `floor`: with the streaming decoder frame by frame, continuing
    // the stream where the last call for the same generation stopped (a new generation, or a range before that, starts the stream over from `floor`); without it windowed.
    private float[] Decode(object stream, IReadOnlyList<int[]> frames, int floor, int first, int end)
    {
        if (DecodeStepper() is not { } stepper)
        {
            return DecodeWindowed(frames, floor, first, end);
        }

        if (!ReferenceEquals(_decodeStream, stream) || _decodeStreamFrames > first)
        {
            stepper.Reset();
            _decodeStream = stream;
            _decodeStreamFrames = floor;
        }

        var audio = new float[(end - first) * FrameSamples];
        int codebooks = Math.Min(stepper.Codebooks, _streams);
        var codes = new int[stepper.FramesPerRun * codebooks];
        while (_decodeStreamFrames < end)
        {
            int start = _decodeStreamFrames;
            int count = Math.Min(stepper.FramesPerRun, end - start);
            for (int f = 0; f < count; f++)
            {
                frames[start + f].AsSpan(1, codebooks).CopyTo(codes.AsSpan(f * codebooks));
            }

            var samples = stepper.Decode(codes.AsSpan(0, count * codebooks), codebooks, count, _card);
            _decodeStreamFrames += count;
            for (int f = Math.Max(start, first); f < start + count; f++)
            {
                var source = samples.AsSpan((f - start) * FrameSamples, FrameSamples);
                var target = audio.AsSpan((f - first) * FrameSamples, FrameSamples);
                for (int i = 0; i < target.Length; i++)
                {
                    target[i] = Math.Clamp(source[i], -1f, 1f);
                }
            }
        }

        return audio;
    }

    // Decodes frames [first, end) of the codes, with up to DecodeContextFrames frames of context from `floor` on.
    private float[] DecodeWindowed(IReadOnlyList<int[]> frames, int floor, int first, int end)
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
        _temporalNull?.Dispose();
        _encoder?.Dispose();
        foreach (var graph in _depth ?? [])
        {
            graph.Dispose();
        }

        _decoder?.Dispose();
        _decodeStep?.Dispose();
        _gate.Dispose();
    }

    /// <summary>The package's real classifier-free guidance of a generation: the scale and the null branch's conditions.</summary>
    /// <param name="Scale">The guidance scale (<c>cfg_coef</c>).</param>
    /// <param name="Sum">The null branch's summed conditions (every condition's padding).</param>
    /// <param name="Voice">The null branch's cross-attention rows, or <see langword="null"/> for a model without a voice condition.</param>
    internal sealed record Guidance(float Scale, float[] Sum, float[]? Voice);

    /// <summary>
    /// One generation (<c>TTSModel.generate</c> over <c>LMGen</c> for a batch of one): the token streams, the state machine and the frames; with real CFG also the null
    /// branch, with an audio prefix its forced frames. Tests replace the samplers (<see cref="Choose"/>) and watch the steps (<see cref="Observe"/>, <see cref="ObserveNull"/>,
    /// <see cref="ObserveDepth"/>).
    /// </summary>
    internal sealed class Generation
    {
        private readonly MoshiSpeechSynthesizer _owner;
        private readonly float[] _sum;
        private readonly float[]? _voice;
        private readonly Guidance? _guidance;
        private readonly IReadOnlyList<int[]>? _prefix;
        private readonly Sampler _text;
        private readonly Sampler _audio;
        private readonly List<int[]> _generated = [];
        private readonly float[] _logits;
        private readonly float[] _hidden;
        private readonly float[] _nullLogits;
        private readonly float[] _nullHidden;

        public Generation(MoshiSpeechSynthesizer owner, IEnumerable<MoshiTtsMachine.Entry> entries, float[] sum, float[]? voice, SamplingOptions text, SamplingOptions audio,
            Guidance? guidance = null, IReadOnlyList<int[]>? prefix = null)
        {
            if (owner._prefixVoices ? voice is not null || guidance?.Voice is not null : voice is null || (guidance is not null && guidance.Voice is null))
            {
                throw new ArgumentException(owner._prefixVoices ? "This Kyutai TTS model has no voice condition." : "This Kyutai TTS model needs a voice.", nameof(voice));
            }

            if (prefix is not null && (!owner._prefixVoices || prefix.Any(f => f.Length != owner._streams)))
            {
                throw new ArgumentException($"An audio prefix needs a model without a voice condition and {owner._streams} codes per frame.", nameof(prefix));
            }

            _owner = owner;
            _sum = sum;
            _voice = voice;
            _guidance = guidance;
            _prefix = prefix is { Count: > 0 } ? prefix : null;
            _text = new Sampler(text);
            _audio = new Sampler(audio);
            State = owner.Machine.Start(entries);
            _logits = new float[owner._textOut];
            _hidden = new float[owner.Hidden];
            _nullLogits = new float[owner._textOut];
            _nullHidden = new float[owner.Hidden];
        }

        /// <summary>The state machine's state.</summary>
        public MoshiTtsMachine.State State { get; }

        /// <summary>The steps run.</summary>
        public int Steps { get; private set; }

        /// <summary>The frames of the audio prefix (0 without one).</summary>
        public int PrefixFrames => _prefix?.Count ?? 0;

        /// <summary>The re-aligned frames (<c>LMGen.step</c>'s outputs from step <c>max delay</c> on): the text token and the codes, -1 where the stream is zeroed.</summary>
        public List<int[]> Frames { get; } = [];

        /// <summary>Replaces sampling: (step, stream (0 text, 1 + q codebook q), logits) → token.</summary>
        public Func<int, int, float[], int>? Choose { get; set; }

        /// <summary>Receives every temporal step: (step, the input tokens, the output after the norm, the text logits).</summary>
        public Action<int, int[], float[], float[]>? Observe { get; set; }

        /// <summary>Receives every temporal step of real CFG's null branch: (step, its input tokens, its output, its text logits).</summary>
        public Action<int, int[], float[], float[]>? ObserveNull { get; set; }

        /// <summary>Receives every depformer step: (step, codebook, input token, logits; with real CFG the guided ones).</summary>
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
                return State.EndStep is { } end ? Math.Max(0, Math.Min(available, end - PrefixFrames)) : available;
            }
        }

        /// <summary>The first frame whose audio is kept (the audio delay plus the dropped frames, then the audio prefix's frames).</summary>
        public int FirstAudioFrame => _owner.DelaySteps + DroppedFrames + PrefixFrames;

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

            Temporal(o.Temporal(), t, input, _sum, _voice, _hidden, _logits);
            Observe?.Invoke(t, input, _hidden, _logits);
            if (_guidance is { } g)
            {
                // LMGen._step's null branch: the text zeroed (cfg_is_no_text), with a prefix every stream until it and the audio delay have passed (cfg_is_masked_until).
                var masked = (int[])input.Clone();
                int? until = _prefix is null ? null : _prefix.Count + o.DelaySteps;
                for (int k = 0; k <= o._streams; k++)
                {
                    bool initial = t <= o._delays[k];
                    if (!initial && (k == 0 || (until is { } u && t <= o._delays[k] + u)))
                    {
                        masked[k] = MoshiTtsMachine.Zero;
                    }
                }

                Temporal(o.TemporalNull(), t, masked, g.Sum, g.Voice, _nullHidden, _nullLogits);
                ObserveNull?.Invoke(t, masked, _nullHidden, _nullLogits);
            }

            // The text is sampled from the conditioned logits alone (cfg_is_no_text); during an audio prefix the text stream is zero and the state machine waits.
            int predicted = Choose?.Invoke(t, 0, _logits) ?? Sample(_text, _logits);
            int textToken = t < PrefixFrames ? MoshiTtsMachine.Zero : o.Machine.Process(t, State, predicted);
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

            if (_prefix is not null)
            {
                // The prefix's codes, delayed by the audio delay and each stream's delay (generate's _on_audio_hook).
                for (int q = 0; q < o._streams; q++)
                {
                    int f = t - o._delays[1 + q] - o.DelaySteps;
                    if (f >= 0 && f < _prefix.Count)
                    {
                        tokens[1 + q] = _prefix[f][q];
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
            => _owner.Decode(this, Frames, _owner.DelaySteps, FirstAudioFrame + first, FirstAudioFrame + end);

        private static int Sample(Sampler sampler, float[] logits)
        {
            int token = sampler.Sample(logits);
            sampler.Accept(token);
            return token;
        }

        private static void AddTo(Span<float> target, ReadOnlySpan<float> values)
        {
            for (int i = 0; i < target.Length; i++)
            {
                target[i] += values[i];
            }
        }

        // One temporal step of a branch (its own compiled graph and KV cache).
        private void Temporal(CompiledModel graph, int t, int[] input, float[] sum, float[]? voice, float[] hiddenOut, float[] logitsOut)
        {
            var o = _owner;
            var tables = o._tables.Value;
            int hidden = tables.Hidden;
            var row = (float[])sum.Clone();
            for (int q = 0; q < o._streams; q++)
            {
                if (input[1 + q] != MoshiTtsMachine.Zero)
                {
                    AddTo(row, tables.AudioRow(q, input[1 + q]));
                }
            }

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

            graph.SetInput<int>(MoshiStreams.Input(graph, MoshiTtsGraph.PositionsInput), [t]);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = 1;
            parameters.Scalars[WellKnown.PastScalar] = t;
            if (voice is not null)
            {
                int sourceRows = voice.Length / hidden;
                int passed = t == 0 ? sourceRows : 0;
                graph.SetInput<float>(MoshiStreams.Input(graph, MoshiTtsGraph.ConditionInput), voice.AsSpan(0, passed * hidden));
                graph.SetInput<int>(MoshiStreams.Input(graph, MoshiTtsGraph.SpansInput), [0, sourceRows]);
                parameters.Symbols[WellKnown.EncoderSymbol] = passed;
                parameters.Scalars[WellKnown.SourcePastScalar] = 0;
            }

            graph.Run(parameters);
            graph.GetOutput<float>(MoshiTtsGraph.HiddenOutput, hiddenOut);
            graph.GetOutput<float>(MoshiTtsGraph.LogitsOutput, logitsOut);
        }

        // The frame's codes, one depformer step per codebook (LMGen.depformer_step; with real CFG both branches per codebook, the same input token, guided logits).
        private void Depformer(int t, int textToken, int[] tokens)
        {
            var o = _owner;
            var graphs = o.Depth();
            int layers = o._model.Description.Component(MoshiAdapter.DepthRole).ConfigValue("layers", 1);
            var conditioned = new DepthCache(layers);
            var unconditioned = _guidance is null ? null : new DepthCache(layers);
            int previous = textToken;
            var logits = new float[o._card];
            var nullLogits = new float[o._card];
            for (int k = 0; k < o._streams; k++)
            {
                RunDepth(graphs[k], k, previous, _hidden, conditioned, logits);
                if (unconditioned is not null)
                {
                    RunDepth(graphs[k], k, previous, _nullHidden, unconditioned, nullLogits);
                    float scale = _guidance!.Scale;
                    for (int i = 0; i < logits.Length; i++)
                    {
                        logits[i] = nullLogits[i] + ((logits[i] - nullLogits[i]) * scale);
                    }
                }

                ObserveDepth?.Invoke(t, k, previous, logits);
                int next = Choose?.Invoke(t, 1 + k, logits) ?? Sample(_audio, logits);
                tokens[1 + k] = next;
                previous = next;
            }
        }

        // One depformer step of a branch: its logits, and its keys / values appended to the branch's cache.
        private void RunDepth(CompiledModel graph, int k, int previous, float[] hidden, DepthCache cache, float[] logits)
        {
            var o = _owner;
            graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.HiddenInput), hidden);
            bool zero = previous == MoshiTtsMachine.Zero;
            if (k == 0 && o._textDemux)
            {
                int token = Math.Max(0, previous);
                int right = zero ? -1 : (token / (o._textCard + 1)) - 1;
                graph.SetInput<int>(MoshiStreams.Input(graph, MoshiDepformerGraph.TokenInput), [token % (o._textCard + 1)]);
                graph.SetInput<int>(MoshiStreams.Input(graph, MoshiDepformerGraph.SecondTokenInput), [Math.Max(0, right)]);
                graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.SecondScaleInput), [right >= 0 ? 1f : 0f]);
            }
            else
            {
                graph.SetInput<int>(MoshiStreams.Input(graph, MoshiDepformerGraph.TokenInput), [Math.Max(0, previous)]);
            }

            if (k == 0 && MoshiStreams.HasInput(graph, MoshiDepformerGraph.TokenScaleInput))
            {
                graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.TokenScaleInput), [zero ? 0f : 1f]);
            }
            else if (zero)
            {
                throw new InvalidOperationException("Kyutai TTS: this package's depformer graphs predate zero text tokens (audio prefixes); import the model again.");
            }

            graph.SetInput<int>(MoshiStreams.Input(graph, MoshiDepformerGraph.SpansInput), [0, k + 1]);
            if (k > 0)
            {
                for (int il = 0; il < cache.Keys.Length; il++)
                {
                    graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.PastKeys(il)), CollectionsMarshal.AsSpan(cache.Keys[il]));
                    graph.SetInput<float>(MoshiStreams.Input(graph, MoshiDepformerGraph.PastValues(il)), CollectionsMarshal.AsSpan(cache.Values[il]));
                }
            }

            graph.Run(new RunParameters());
            graph.GetOutput<float>(MoshiDepformerGraph.LogitsOutput, logits);
            for (int il = 0; il < cache.Keys.Length; il++)
            {
                int width = (int)graph.Graph.Outputs[MoshiDepformerGraph.Keys(il)].Shape.Elements();
                var key = new float[width];
                var value = new float[width];
                graph.GetOutput<float>(MoshiDepformerGraph.Keys(il), key);
                graph.GetOutput<float>(MoshiDepformerGraph.Values(il), value);
                cache.Keys[il].AddRange(key);
                cache.Values[il].AddRange(value);
            }
        }

        // A frame's depformer keys and values of one branch, per layer.
        private sealed class DepthCache(int layers)
        {
            public List<float>[] Keys { get; } = [.. Enumerable.Range(0, layers).Select(_ => new List<float>())];

            public List<float>[] Values { get; } = [.. Enumerable.Range(0, layers).Select(_ => new List<float>())];
        }
    }
}
