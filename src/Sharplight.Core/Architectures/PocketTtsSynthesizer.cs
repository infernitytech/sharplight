using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// The <see cref="ISpeechSynthesizer"/> of a Pocket TTS model (<see cref="PocketTtsAdapter"/>), as the reference package's <c>generate_audio</c>: the text is prepared and split into chunks
/// of whole sentences (<see cref="PocketTtsText"/>); for each chunk the voice's key-value cache and the chunk's text embeddings go into the transformer, then every step feeds the previous
/// latent (the learned start latent first), draws Gaussian noise with variance <c>temperature</c>, turns it into the next latent with the flow network and checks the end-of-speech
/// logit (ignored for the first 6 frames; generation stops a few frames after it). The latents, denormalized, go through the Mimi decoder; each chunk starts with a fresh decoder state
/// and a 5 ms fade-in. Models with the Mimi encoder (<see cref="PocketTtsAdapter.VoiceEncoderRole"/>) clone voices (<see cref="IVoiceCloner"/>, the reference's
/// <c>get_state_for_audio_prompt</c>): the recording, at 24 kHz mono, ends on a pause (<see cref="EndOnPause"/>), the encoder turns it into the speaker-projected latent frames, and
/// those rows (after <c>bos_before_voice</c>) are prompted before the text.
/// </summary>
internal sealed class PocketTtsSynthesizer : ISpeechSynthesizer, IVoiceCloner
{
    /// <summary>The <see cref="VoiceProfile.Architecture"/> of cloned voices (<see cref="VoiceFramesTensor"/>: the speaker-projected latent frames [frames, hidden]).</summary>
    public const string VoiceFamily = PocketTtsAdapter.Family;

    /// <summary>The profile tensor of a cloned voice: f32 [frames, hidden], the transformer's input rows after <c>bos_before_voice</c>.</summary>
    public const string VoiceFramesTensor = "frames";

    /// <summary>The longest recording a voice is cloned from (longer ones are cut, as the reference's <c>truncate</c>).</summary>
    public const int MaxCloneSeconds = 30;

    /// <summary>Frames decoded per streamed buffer.</summary>
    public const int StreamFrames = 8;

    /// <summary>Frames generated before the end-of-speech logit counts.</summary>
    public const int MinFramesBeforeEos = 6;

    private const double TokensPerSecond = 3.0;
    private const double PaddingSeconds = 2.0;

    private readonly TaskModel _model;
    private readonly int _hidden;
    private readonly int _layers;
    private readonly int _heads;
    private readonly int _headDim;
    private readonly int _latent;
    private readonly int _flowWidth;
    private readonly int _timeConditions;
    private readonly int _contextLength;
    private readonly int _frameSamples;
    private readonly int _positionsPerFrame;
    private readonly double _frameRate;
    private readonly float _temperature;
    private readonly float _eosThreshold;
    private readonly int _decodeSteps;
    private readonly int _maxChunkTokens;
    private readonly Dictionary<string, string> _voices;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly Lazy<Tables> _tables;
    private readonly Lazy<PocketTtsText> _text;
    private readonly Dictionary<string, Voice> _voiceCache = new(StringComparer.Ordinal);
    private CompiledModel? _step;
    private CompiledModel? _flow;
    private CompiledModel? _codec;
    private CompiledModel? _encoder;
    private bool _disposed;

    /// <summary>Creates the synthesizer; nothing is compiled until the first request.</summary>
    /// <param name="model">A loaded Pocket TTS model.</param>
    public PocketTtsSynthesizer(TaskModel model)
    {
        _model = model;
        var text = model.Description.Component(PocketTtsAdapter.TextModelRole);
        _hidden = text.ConfigValue("hidden", 1024);
        _layers = text.ConfigValue("layers", 6);
        _heads = text.ConfigValue("heads", 16);
        _headDim = text.ConfigValue("headDim", 64);
        _latent = text.ConfigValue("latent", 32);
        _flowWidth = text.ConfigValue("flowWidth", 512);
        _timeConditions = text.ConfigValue("timeConditions", 2);
        _contextLength = (int)text.SymbolBounds.GetValueOrDefault(WellKnown.ContextSymbol, 1024);
        _temperature = (float)text.ConfigValue("sampling.temperature", 0.3);
        _eosThreshold = (float)text.ConfigValue("eosThreshold", -4.0);
        _decodeSteps = Math.Max(1, text.ConfigValue("decodeSteps", 1));
        _maxChunkTokens = text.ConfigValue("maxChunkTokens", 50);
        _frameRate = text.ConfigValue("frameRate", 12.5);
        var textOptions = new PocketTtsTextOptions(text.ConfigValue("text.capitalize", true), text.ConfigValue("text.terminalPunctuation", true),
            text.ConfigValue("text.removeSemicolons", false), text.ConfigValue("text.padShort", false),
            PocketTtsTextOptions.ParseReplacements(text.ConfigValue("text.replace", "")));
        var codec = model.Description.Component(PocketTtsAdapter.CodecRole);
        SampleRate = codec.ConfigValue(AudioCodecGraphs.SampleRateKey, 24000);
        _frameSamples = codec.ConfigValue(AudioCodecGraphs.SamplesPerFrameKey, 1920);
        _positionsPerFrame = codec.ConfigValue(AudioCodecGraphs.PositionsNumeratorKey, 16);
        _voices = text.Attachments.Keys.Where(k => k.StartsWith(PocketTtsAdapter.VoicePrefix, StringComparison.Ordinal) && k.EndsWith("/0.f32", StringComparison.Ordinal))
            .ToDictionary(k => k[PocketTtsAdapter.VoicePrefix.Length..^"/0.f32".Length], k => k[..^"0.f32".Length], StringComparer.Ordinal);
        foreach (string key in text.Attachments.Keys.Where(k => k.StartsWith(PocketTtsAdapter.VoiceFramesPrefix, StringComparison.Ordinal) && k.EndsWith(".f32", StringComparison.Ordinal)))
        {
            _voices.TryAdd(key[PocketTtsAdapter.VoiceFramesPrefix.Length..^".f32".Length], key);
        }

        Voices = [.. _voices.Keys.Order(StringComparer.Ordinal)];
        DefaultVoice = _voices.ContainsKey("alba") ? "alba" : Voices.FirstOrDefault() ?? "";
        _tables = new Lazy<Tables>(() => new Tables(model.Definition, _hidden, _latent, _flowWidth, _timeConditions, _decodeSteps));
        _text = new Lazy<PocketTtsText>(() => new PocketTtsText(model.CreateTokenizer(ModelComponentRoles.Tokenizer), textOptions));
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public int SampleRate { get; }

    /// <summary>The predefined voices (key-value caches shipped with the model).</summary>
    public IReadOnlyList<string> Voices { get; }

    /// <summary>The voice used when a request names none (<c>alba</c>, the reference's default).</summary>
    public string DefaultVoice { get; }

    /// <summary>The text preparation (tokenizer and chunking).</summary>
    internal PocketTtsText Text => _text.Value;

    /// <summary>Whether <paramref name="model"/> is a Pocket TTS model (<see cref="PocketTtsAdapter"/>).</summary>
    /// <param name="model">A loaded speech-synthesis model.</param>
    public static bool Handles(TaskModel model)
        => model.Description.TryGetComponent(PocketTtsAdapter.TextModelRole, out var text) && text.ConfigValue("family", "") == PocketTtsAdapter.Family
           && model.Description.TryGetComponent(PocketTtsAdapter.CodecRole, out _);

    /// <summary>Whether the model clones voices from recordings (it has the Mimi encoder and the speaker projection).</summary>
    public bool CanClone => _model.Description.TryGetComponent(PocketTtsAdapter.VoiceEncoderRole, out _);

    /// <inheritdoc/>
    public string VoiceArchitecture => VoiceFamily;

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null || (serviceType == typeof(IVoiceCloner) && !CanClone))
        {
            return null;
        }

        return serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : null;
    }

    /// <inheritdoc/>
    public async Task<SpeechSynthesisResult> SynthesizeAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        ObjectDisposedException.ThrowIf(_disposed, this);
        string normalized = options.NormalizedText(text);
        var audio = await BackgroundCompute.RunAsync(_gate, () =>
        {
            using var parts = new AudioParts();
            var noise = NoiseFor(options);
            var voice = VoiceFor(options?.Voice, cancellationToken);
            foreach (string chunk in Text.Split(normalized, _maxChunkTokens))
            {
                var latents = new List<float[]>();
                foreach (var latent in GenerateLatents(chunk, voice, noise, cancellationToken))
                {
                    latents.Add(latent);
                }

                parts.Add(Decode(latents, cancellationToken));
            }

            return parts.ToBuffer(SampleRate, _model.BufferPool);
        }, cancellationToken).ConfigureAwait(false);
        return new SpeechSynthesisResult(audio, options?.Voice?.ToString() ?? DefaultVoice);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The voice is the recording's speaker-projected Mimi latent frames (<see cref="VoiceFramesTensor"/>, 12.5 per second), computed as the reference's
    /// <c>get_state_for_audio_prompt</c>: 24 kHz mono, at most <see cref="MaxCloneSeconds"/> s, ended on a pause (<see cref="EndOnPause"/>). The reference text is not used.
    /// </remarks>
    public async Task<VoiceProfile> CreateVoiceAsync(string name, AudioBuffer recording, string? referenceText = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(recording);
        ObjectDisposedException.ThrowIf(_disposed, this);
        var frames = await BackgroundCompute.RunAsync(_gate, () => EncodeVoice(recording, cancellationToken), cancellationToken).ConfigureAwait(false);
        return new VoiceProfile
        {
            Name = name,
            Architecture = VoiceArchitecture,
            ReferenceText = referenceText,
            SampleRate = SampleRate,
            Tensors = new Dictionary<string, VoiceTensor> { [VoiceFramesTensor] = VoiceTensor.From(frames, [frames.Length / _hidden, _hidden]) },
        };
    }

    /// <summary>
    /// The voice prompt rows of a recording (the reference's <c>get_state_for_audio_prompt</c> up to the prompt): 24 kHz mono, cut to <see cref="MaxCloneSeconds"/> s, ended on a pause
    /// (<see cref="EndOnPause"/>), padded with zeros to whole frames, encoded by the Mimi encoder and projected by <c>speaker_proj_weight</c>; f32 [frames, hidden].
    /// </summary>
    /// <param name="recording">The recording (any rate and channel count).</param>
    /// <param name="cancellationToken">Stops before the encoder runs.</param>
    /// <exception cref="NotSupportedException">The model has no Mimi encoder (<c>kyutai/pocket-tts-without-voice-cloning</c>).</exception>
    /// <exception cref="ArgumentException">The recording is empty.</exception>
    internal float[] EncodeVoice(AudioBuffer recording, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(recording);
        if (!CanClone)
        {
            throw new NotSupportedException("This Pocket TTS model cannot clone voices: it was imported without the Mimi encoder and the speaker projection "
                + "(kyutai/pocket-tts-without-voice-cloning ships them zeroed; the gated kyutai/pocket-tts has them).");
        }

        using var monoAudio = recording.ConvertTo(SampleRate, 1);
        var mono = monoAudio.Samples.Span;
        if (mono.Length > MaxCloneSeconds * SampleRate)
        {
            mono = mono[..(MaxCloneSeconds * SampleRate)];
        }

        var prompt = EndOnPause(mono, SampleRate);
        int frames = (prompt.Length + _frameSamples - 1) / _frameSamples;
        if (mono.IsEmpty || frames == 0)
        {
            throw new ArgumentException("The recording to clone a voice from is empty.", nameof(recording));
        }

        cancellationToken.ThrowIfCancellationRequested();
        var samples = new float[frames * _frameSamples];
        prompt.CopyTo(samples, 0);
        var encoder = _encoder ??= _model.CompileComponent(PocketTtsAdapter.VoiceEncoderRole, AudioCodecGraphs.EncodeGraph, null, cancellationToken: cancellationToken);
        int rowSamples = _model.Description.Component(PocketTtsAdapter.VoiceEncoderRole).ConfigValue(AudioCodecGraphs.PositionsDenominatorKey, 960);
        int rows = samples.Length / rowSamples;
        var positions = new int[rows];
        var spans = new int[2 * rows];
        for (int i = 0; i < rows; i++)
        {
            positions[i] = i;
            spans[(2 * i) + 1] = rows;
        }

        encoder.SetInput<float>(Input(encoder, AudioCodecGraphs.AudioInput), samples);
        encoder.SetInput<int>(Input(encoder, AudioCodecGraphs.PositionsInput), positions);
        encoder.SetInput<int>(Input(encoder, AudioCodecGraphs.SpansInput), spans);
        var parameters = new RunParameters();
        parameters.Symbols[WellKnown.TokenSymbol] = samples.Length;
        encoder.Run(parameters);
        var result = new float[frames * _hidden];
        encoder.GetOutput<float>(MimiGraph.LatentOutput, result);
        return result;
    }

    /// <summary>
    /// The reference's <c>end_on_pause</c>: ends a voice prompt on exactly 80 ms of silence. The trailing 20 ms frames more than 35 dB below the loudest frame are cut, the last 20 ms
    /// of what remains fade out linearly, and 80 ms of zeros follow (a prompt shorter than one 20 ms frame is returned as it is).
    /// </summary>
    /// <param name="samples">Mono samples.</param>
    /// <param name="sampleRate">Their rate.</param>
    internal static float[] EndOnPause(ReadOnlySpan<float> samples, int sampleRate)
    {
        int frame = Math.Max(1, (int)(0.02 * sampleRate));
        int n = samples.Length / frame;
        if (n == 0)
        {
            return samples.ToArray();
        }

        var db = new double[n];
        double max = double.NegativeInfinity;
        for (int f = 0; f < n; f++)
        {
            double sum = 0;
            foreach (float v in samples.Slice(f * frame, frame))
            {
                sum += (double)v * v;
            }

            db[f] = 20 * Math.Log10(Math.Sqrt(sum / frame) + 1e-12);
            max = Math.Max(max, db[f]);
        }

        int last = n - 1;
        while (last > 0 && !(db[last] > max - 35.0))
        {
            last--;
        }

        int end = (last + 1) * frame;
        int pause = (int)(0.08 * sampleRate);
        var result = new float[end + pause];
        samples[..end].CopyTo(result);
        int fade = Math.Min((int)(0.02 * sampleRate), end);
        for (int i = 0; i < fade; i++)
        {
            // torch.linspace(1, 0, fade)
            result[end - fade + i] *= fade == 1 ? 1f : 1f - ((float)i / (fade - 1));
        }

        return result;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Returns at once: generation and decoding run on a background task (<see cref="BackgroundCompute"/>), one request at a time per client; every <see cref="StreamFrames"/> frames
    /// are decoded with up to <see cref="PocketTtsAdapter.CodecContextFrames"/> frames of context before them (the decoder is causal, so the audio equals a whole decode).
    /// </remarks>
    public IAsyncEnumerable<AudioBuffer> SynthesizeStreamingAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        ObjectDisposedException.ThrowIf(_disposed, this);
        return BackgroundCompute.StreamAsync(token => SynthesizeCoreAsync(text, options, token), cancellationToken);
    }

    private async IAsyncEnumerable<AudioBuffer> SynthesizeCoreAsync(string text, SpeechSynthesisOptions? options, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            string normalized = options.NormalizedText(text);
            var noise = NoiseFor(options);
            var voice = await Task.Run(() => VoiceFor(options?.Voice, cancellationToken), cancellationToken).ConfigureAwait(false);
            foreach (string chunk in Text.Split(normalized, _maxChunkTokens))
            {
                var latents = new List<float[]>();
                int decoded = 0;
                using var generation = GenerateLatents(chunk, voice, noise, cancellationToken).GetEnumerator();
                while (await Task.Run(generation.MoveNext, cancellationToken).ConfigureAwait(false))
                {
                    latents.Add(generation.Current);
                    if (latents.Count - decoded >= StreamFrames)
                    {
                        int end = latents.Count;
                        int first = decoded;
                        yield return await Task.Run(() => DecodeSlice(latents, first, end, cancellationToken), cancellationToken).ConfigureAwait(false);
                        decoded = end;
                    }
                }

                if (latents.Count > decoded)
                {
                    int first = decoded;
                    yield return await Task.Run(() => DecodeSlice(latents, first, latents.Count, cancellationToken), cancellationToken).ConfigureAwait(false);
                }
            }
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// Generates the latents of one chunk of text (normalized space, as fed back), frame by frame.
    /// </summary>
    /// <param name="chunk">A chunk of <see cref="PocketTtsText.Split"/>.</param>
    /// <param name="voice">The voice (a name of <see cref="Voices"/>, a saved voice or a recording to clone), or <see langword="null"/> for <see cref="DefaultVoice"/>.</param>
    /// <param name="noise">Gives the noise of every flow language model call (the text prompt's call first, whose latent is not used).</param>
    /// <param name="cancellationToken">Stops generation between frames.</param>
    /// <param name="forced">Feeds these latents instead of the generated ones (teacher forcing), or <see langword="null"/>.</param>
    /// <param name="observe">Receives each step's hidden state, end-of-speech logit and latent, or <see langword="null"/>.</param>
    public IEnumerable<float[]> GenerateLatents(string chunk, SpeechVoice? voice, Func<float[]> noise, CancellationToken cancellationToken, IReadOnlyList<float[]>? forced = null,
        Action<float[], float, float[]>? observe = null)
    {
        ArgumentNullException.ThrowIfNull(chunk);
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GenerateLatents(chunk, VoiceFor(voice, cancellationToken), noise, cancellationToken, forced, observe);
    }

    private IEnumerable<float[]> GenerateLatents(string chunk, Voice cache, Func<float[]> noise, CancellationToken cancellationToken, IReadOnlyList<float[]>? forced = null,
        Action<float[], float, float[]>? observe = null)
    {
        ArgumentNullException.ThrowIfNull(chunk);
        ArgumentNullException.ThrowIfNull(noise);
        ObjectDisposedException.ThrowIf(_disposed, this);
        var tables = _tables.Value;
        var (prepared, framesAfterEos) = Text.Prepare(chunk);
        framesAfterEos += 2;
        var ids = Text.Encode(prepared);
        int maxFrames = (int)Math.Ceiling(((ids.Length / TokensPerSecond) + PaddingSeconds) * _frameRate);
        if (cache.Rows + ids.Length + maxFrames > _contextLength)
        {
            maxFrames = _contextLength - cache.Rows - ids.Length;
            if (maxFrames <= MinFramesBeforeEos)
            {
                throw new ArgumentException($"The chunk's {ids.Length} tokens and the voice's {cache.Rows} rows leave no room in the {_contextLength}-row context.", nameof(chunk));
            }
        }

        var step = _step ??= _model.CompileComponent(PocketTtsAdapter.TextModelRole, PocketTtsGraph.StepGraph, null, cancellationToken: cancellationToken);
        step.ResetState();
        var rows = new float[ids.Length * _hidden];
        for (int i = 0; i < ids.Length; i++)
        {
            tables.TextRow(ids[i]).CopyTo(rows, i * _hidden);
        }

        int position = 0;
        if (cache.Prompt is { } prompt)
        {
            // A voice given as input rows (llama.cpp's GGUF): prompted before the text, as the GGUF's reference does.
            rows = [.. prompt, .. rows];
            Run(step, rows, cache.Rows + ids.Length, ref position, null);
        }
        else
        {
            Run(step, rows, ids.Length, ref position, cache);
        }

        _ = noise();
        var input = tables.BosRow;
        int? eosStep = null;
        for (int s = 0; s < maxFrames; s++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var (hidden, eos) = Run(step, input, 1, ref position, null);
            var latent = Flow(tables, hidden, noise(), cancellationToken);
            observe?.Invoke(hidden, eos, latent);
            if (eos > _eosThreshold && eosStep is null && s >= MinFramesBeforeEos)
            {
                eosStep = s;
            }

            if (eosStep is { } e && s >= e + framesAfterEos)
            {
                yield break;
            }

            if (forced is not null)
            {
                if (s >= forced.Count)
                {
                    yield break;
                }

                latent = forced[s];
            }

            yield return latent;
            input = tables.Project(latent);
        }
    }

    /// <summary>The noise source of a request: Gaussian with variance = the temperature, seeded by the request's sampling seed.</summary>
    /// <param name="options">The request options.</param>
    public Func<float[]> NoiseFor(SpeechSynthesisOptions? options)
    {
        var sampling = options?.Sampling;
        float temperature = sampling is null || sampling with { Seed = null } == new SamplingOptions() ? _temperature : sampling.Temperature;
        float std = MathF.Sqrt(Math.Max(0f, temperature));
        var random = sampling?.Seed is { } seed ? new Random(unchecked((int)seed ^ (int)(seed >> 32))) : new Random();
        return () =>
        {
            var v = new float[_latent];
            for (int i = 0; i < v.Length; i += 2)
            {
                // Box-Muller: two independent standard normals per pair of uniforms.
                double u1 = 1.0 - random.NextDouble();
                double u2 = random.NextDouble();
                double r = Math.Sqrt(-2.0 * Math.Log(u1));
                v[i] = (float)(std * r * Math.Cos(2 * Math.PI * u2));
                if (i + 1 < v.Length)
                {
                    v[i + 1] = (float)(std * r * Math.Sin(2 * Math.PI * u2));
                }
            }

            return v;
        };
    }

    /// <summary>Decodes the latents of a chunk (normalized space) into audio, with the reference's 5 ms fade-in.</summary>
    /// <param name="latents">The latents.</param>
    /// <param name="cancellationToken">Stops between decoder runs.</param>
    public AudioBuffer Decode(IReadOnlyList<float[]> latents, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(latents);
        using var slices = new AudioParts();
        for (int start = 0; start < latents.Count; start += PocketTtsAdapter.CodecChunkFrames)
        {
            int end = Math.Min(latents.Count, start + PocketTtsAdapter.CodecChunkFrames);
            slices.Add(DecodeSlice(latents, start, end, cancellationToken));
        }

        return slices.ToBuffer(SampleRate, _model.BufferPool);
    }

    // Decodes latents [first, end) of a chunk with up to CodecContextFrames frames of context before them (their audio is dropped); the chunk's first samples fade in.
    private AudioBuffer DecodeSlice(IReadOnlyList<float[]> latents, int first, int end, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int context = Math.Min(PocketTtsAdapter.CodecContextFrames, first);
        int start = first - context;
        int count = end - start;
        if (count <= 0)
        {
            return new AudioBuffer(ReadOnlyMemory<float>.Empty, SampleRate);
        }

        var tables = _tables.Value;
        _codec ??= _model.CompileComponent(PocketTtsAdapter.CodecRole, AudioCodecGraphs.DecodeGraph, null, cancellationToken: cancellationToken);
        var input = new float[count * _latent];
        for (int f = 0; f < count; f++)
        {
            var latent = latents[start + f];
            for (int i = 0; i < _latent; i++)
            {
                input[(f * _latent) + i] = (latent[i] * tables.Std[i]) + tables.Mean[i];
            }
        }

        int rows = count * _positionsPerFrame;
        var positions = new int[rows];
        var spans = new int[2 * rows];
        for (int i = 0; i < rows; i++)
        {
            positions[i] = i;
            spans[(2 * i) + 1] = rows;
        }

        _codec.SetInput<float>(Input(_codec, MimiGraph.LatentInput), input);
        _codec.SetInput<int>(Input(_codec, AudioCodecGraphs.PositionsInput), positions);
        _codec.SetInput<int>(Input(_codec, AudioCodecGraphs.SpansInput), spans);
        var parameters = new RunParameters();
        parameters.Symbols[WellKnown.TokenSymbol] = count;
        _codec.Run(parameters);
        var samples = new float[count * _frameSamples];
        _codec.GetOutput<float>(AudioCodecGraphs.AudioOutput, samples);
        var audio = samples[(context * _frameSamples)..];
        if (first == 0)
        {
            // A fresh decoder state puts a small step into the first samples: the reference fades the first 5 ms in (torch.linspace(0, 1, n)).
            int n = Math.Min(SampleRate / 200, audio.Length);
            for (int i = 0; i < n; i++)
            {
                audio[i] *= n == 1 ? 0f : (float)i / (n - 1);
            }
        }

        return AudioBuffer.CopyOf(audio, SampleRate, 1, _model.BufferPool);
    }

    // Runs rows through the step graph from cache row `position` (the voice's rows first when given) and returns the last row's hidden state and end-of-speech logit.
    private (float[] Hidden, float Eos) Run(CompiledModel step, float[] rows, int count, ref int position, Voice? voice)
    {
        var graph = step.Graph;
        int voiceRows = voice?.Rows ?? 0;
        if (voice is not null)
        {
            position = voiceRows;
        }

        float[] hidden = new float[_hidden];
        float eos = 0f;
        int done = 0;
        while (done < count)
        {
            int n = Math.Min(PocketTtsAdapter.MaxRows, count - done);
            int written = done == 0 ? voiceRows : 0;
            for (int il = 0; il < _layers; il++)
            {
                step.SetInput<float>(Input(step, PocketTtsGraph.VoiceKeysInput(il)), written == 0 ? [] : voice!.Keys[il]);
                step.SetInput<float>(Input(step, PocketTtsGraph.VoiceValuesInput(il)), written == 0 ? [] : voice!.Values[il]);
            }

            step.SetInput<float>(Input(step, PocketTtsGraph.RowsInput), rows.AsSpan(done * _hidden, n * _hidden));
            var positions = new int[n];
            for (int i = 0; i < n; i++)
            {
                positions[i] = position + i;
            }

            step.SetInput<int>(Input(step, PocketTtsGraph.PositionsInput), positions);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = n;
            parameters.Symbols[WellKnown.EncoderSymbol] = written;
            parameters.Scalars[WellKnown.PastScalar] = position;
            parameters.Scalars[WellKnown.SourcePastScalar] = 0;
            step.Run(parameters);
            position += n;
            done += n;
            if (done == count)
            {
                var all = new float[n * _hidden];
                step.GetOutput<float>(PocketTtsGraph.HiddenOutput, all);
                all.AsSpan((n - 1) * _hidden, _hidden).CopyTo(hidden);
                var logits = new float[n];
                step.GetOutput<float>(PocketTtsGraph.EosOutput, logits);
                eos = logits[^1];
            }
        }

        return (hidden, eos);
    }

    // Lagrangian self-distillation: x ← x + v(c, s, t, x) / n for s = i / n, t = (i + 1) / n, starting from the noise.
    private float[] Flow(Tables tables, float[] hidden, float[] noise, CancellationToken cancellationToken)
    {
        var flow = _flow ??= _model.CompileComponent(PocketTtsAdapter.FlowRole, PocketTtsGraph.FlowGraph, null, cancellationToken: cancellationToken);
        var x = (float[])noise.Clone();
        flow.SetInput<float>(Input(flow, PocketTtsGraph.ConditionInput), hidden);
        var velocity = new float[_latent];
        for (int i = 0; i < _decodeSteps; i++)
        {
            flow.SetInput<float>(Input(flow, PocketTtsGraph.LatentInput), x);
            flow.SetInput<float>(Input(flow, PocketTtsGraph.TimeInput), tables.Time[i]);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = 1;
            flow.Run(parameters);
            flow.GetOutput<float>(PocketTtsGraph.VelocityOutput, velocity);
            for (int j = 0; j < x.Length; j++)
            {
                x[j] += velocity[j] / _decodeSteps;
            }
        }

        return x;
    }

    // The voice of a request: a saved voice, a recording (cloned now) or a name (the default voice for none).
    private Voice VoiceFor(SpeechVoice? voice, CancellationToken cancellationToken)
    {
        if (voice?.Profile is { } profile)
        {
            profile.RequireArchitecture(VoiceArchitecture);
            var tensor = profile.Tensor(VoiceFramesTensor);
            if (tensor.Shape.Count != 2 || tensor.Shape[1] != _hidden || tensor.Shape[0] == 0)
            {
                throw new ArgumentException($"The saved voice '{profile.Name}' holds frames of another width than this model's {_hidden}.", nameof(voice));
            }

            return FramesVoice(profile.Name, tensor.ToFloats());
        }

        if (voice?.Recording is { } recording)
        {
            return FramesVoice("reference", EncodeVoice(recording, cancellationToken));
        }

        return VoiceFor(voice?.Name ?? DefaultVoice);
    }

    // A voice given as the transformer's input rows after bos_before_voice (cloned voices, llama.cpp's GGUF voices).
    private Voice FramesVoice(string name, ReadOnlySpan<float> frames)
    {
        var start = _tables.Value.BosBeforeVoice ?? [];
        float[] prompt = [.. start, .. frames];
        int promptRows = prompt.Length / _hidden;
        if (prompt.Length % _hidden != 0 || promptRows + 1 > _contextLength)
        {
            throw new NotSupportedException($"The voice '{name}' has {frames.Length} values, not whole rows of {_hidden} that fit the model's context.");
        }

        return new Voice(promptRows, [], [], prompt);
    }

    private Voice VoiceFor(string name)
    {
        if (_voiceCache.TryGetValue(name, out var cached))
        {
            return cached;
        }

        if (!_voices.TryGetValue(name, out var prefix))
        {
            throw new ArgumentException($"Pocket TTS has no voice '{name}'; the voices are {string.Join(", ", Voices)}.", nameof(name));
        }

        if (prefix.StartsWith(PocketTtsAdapter.VoiceFramesPrefix, StringComparison.Ordinal))
        {
            var framed = FramesVoice(name, MemoryMarshal.Cast<byte, float>(_model.ReadAttachment(PocketTtsAdapter.TextModelRole, prefix)));
            _voiceCache[name] = framed;
            return framed;
        }

        var keys = new float[_layers][];
        var values = new float[_layers][];
        int rows = 0;
        for (int il = 0; il < _layers; il++)
        {
            var all = MemoryMarshal.Cast<byte, float>(_model.ReadAttachment(PocketTtsAdapter.TextModelRole, prefix + il.ToString(CultureInfo.InvariantCulture) + ".f32"));
            int half = all.Length / 2;
            rows = half / (_heads * _headDim);
            keys[il] = all[..half].ToArray();
            values[il] = all[half..].ToArray();
        }

        if (rows + 1 > _contextLength || rows > PocketTtsAdapter.MaxVoiceRows)
        {
            throw new NotSupportedException($"The voice '{name}' has {rows} rows, more than the model takes.");
        }

        var voice = new Voice(rows, keys, values);
        _voiceCache[name] = voice;
        return voice;
    }

    private static Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.First(i => i.Input!.Name == name);

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _step?.Dispose();
        _flow?.Dispose();
        _codec?.Dispose();
        _encoder?.Dispose();
        _gate.Dispose();
    }

    /// <summary>
    /// A voice: the transformer's keys and values per layer ([rows, heads, head width] each), or the input rows that give them (<paramref name="Prompt"/>,
    /// [rows, hidden]: <c>bos_before_voice</c> and the frames of llama.cpp's GGUF), prompted before the text.
    /// </summary>
    private sealed record Voice(int Rows, float[][] Keys, float[][] Values, float[]? Prompt = null);

    /// <summary>
    /// The host-side tables: text embedding rows (read on demand), the latent input projection, the start latent, the latent statistics and the flow network's time conditioning of
    /// each decoding step (the mean of its time embeddings, which depend on the step only).
    /// </summary>
    private sealed class Tables
    {
        private const string Prefix = "flow_lm.";
        private readonly WeightInfo _text;
        private readonly float[] _inputLinear;
        private readonly int _hidden;
        private readonly int _latent;

        public Tables(ModelDefinition definition, int hidden, int latent, int flowWidth, int timeConditions, int steps)
        {
            var w = definition.Weights;
            _hidden = hidden;
            _latent = latent;
            _text = w[Prefix + "conditioner.embed.weight"];
            _inputLinear = WeightConversions.ReadFloats(w[Prefix + "input_linear.weight"]);
            Mean = WeightConversions.ReadFloats(w[Prefix + "emb_mean"]);
            Std = WeightConversions.ReadFloats(w[Prefix + "emb_std"]);
            // llama.cpp's GGUF keeps the start latent only through input_linear (bos_row).
            BosRow = w.TryGetValue(Prefix + "bos_emb", out var bos) ? Project(WeightConversions.ReadFloats(bos)) : WeightConversions.ReadFloats(w[Prefix + "bos_row"]);
            BosBeforeVoice = w.TryGetValue(Prefix + "bos_before_voice", out var before) ? WeightConversions.ReadFloats(before) : null;
            Time = new float[steps][];
            for (int i = 0; i < steps; i++)
            {
                float[] times = timeConditions == 2 ? [(float)i / steps, (float)(i + 1) / steps] : timeConditions == 1 ? [(float)i / steps] : [];
                var sum = new float[flowWidth];
                for (int c = 0; c < times.Length; c++)
                {
                    var e = TimeEmbedding(w, c, times[c], flowWidth);
                    for (int j = 0; j < flowWidth; j++)
                    {
                        sum[j] += e[j];
                    }
                }

                for (int j = 0; j < flowWidth && times.Length > 0; j++)
                {
                    sum[j] /= times.Length;
                }

                Time[i] = sum;
            }
        }

        public float[] Mean { get; }

        public float[] Std { get; }

        public float[] BosRow { get; }

        // The learned row before a voice's frames, or null when the model has none.
        public float[]? BosBeforeVoice { get; }

        public float[][] Time { get; }

        public float[] TextRow(int token) => WeightConversions.ReadFloats(_text, (long)token * _hidden, _hidden);

        // input_linear: [hidden, latent] times a latent.
        public float[] Project(ReadOnlySpan<float> latent)
        {
            var y = new float[_hidden];
            for (int o = 0; o < _hidden; o++)
            {
                double s = 0;
                for (int i = 0; i < _latent; i++)
                {
                    s += (double)_inputLinear[(o * _latent) + i] * latent[i];
                }

                y[o] = (float)s;
            }

            return y;
        }

        // TimestepEmbedder: [cos(t f), sin(t f)] → Linear → SiLU → Linear → RMSNorm (x · α / sqrt(eps + unbiased variance of x)).
        private static float[] TimeEmbedding(IReadOnlyDictionary<string, WeightInfo> w, int index, float t, int width)
        {
            string n = $"flow_lm.flow_net.time_embed.{index}.";
            var freqs = WeightConversions.ReadFloats(w[n + "freqs"]);
            var features = new float[2 * freqs.Length];
            for (int i = 0; i < freqs.Length; i++)
            {
                float arg = t * freqs[i];
                features[i] = MathF.Cos(arg);
                features[freqs.Length + i] = MathF.Sin(arg);
            }

            var h = Dense(w, n + "mlp.0", features, width);
            for (int i = 0; i < h.Length; i++)
            {
                h[i] = h[i] / (1f + MathF.Exp(-h[i]));
            }

            h = Dense(w, n + "mlp.2", h, width);
            var alpha = WeightConversions.ReadFloats(w[n + "mlp.3.alpha"]);
            double mean = h.Average(v => (double)v);
            double variance = h.Sum(v => (v - mean) * (v - mean)) / (h.Length - 1);
            double scale = 1.0 / Math.Sqrt(variance + 1e-5);
            for (int i = 0; i < h.Length; i++)
            {
                h[i] = (float)(h[i] * alpha[i] * scale);
            }

            return h;
        }

        private static float[] Dense(IReadOnlyDictionary<string, WeightInfo> w, string name, float[] x, int width)
        {
            var weight = WeightConversions.ReadFloats(w[name + ".weight"]);
            var bias = WeightConversions.ReadFloats(w[name + ".bias"]);
            var y = new float[width];
            for (int o = 0; o < width; o++)
            {
                double s = bias[o];
                for (int i = 0; i < x.Length; i++)
                {
                    s += (double)weight[(o * x.Length) + i] * x[i];
                }

                y[o] = (float)s;
            }

            return y;
        }
    }
}
