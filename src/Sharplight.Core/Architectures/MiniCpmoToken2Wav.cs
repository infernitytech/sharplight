using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// MiniCPM-o 4.5's token2wav (<see cref="MiniCpmoToken2WavAdapter"/>) as a decode-only <see cref="IAudioCodec"/>: S3 speech tokens (one codebook of
/// 6561 codes, 25 per second) to 24 kHz audio in a voice's timbre, decoded in chunks the way MiniCPM-o streams them (<c>Token2wav.stream</c> of
/// minicpmo-utils 1.0.6, the version that vocodes with the original HiFT openbmb ships): each chunk's tokens are encoded after the stream's cache (the
/// voice's prompt cache plus the earlier chunks, <see cref="MiniCpmoToken2WavStream"/>) with the next chunk's first three tokens as the pre-lookahead
/// (zero rows for the last chunk; <see cref="MiniCpmoToken2WavGraphs.EncodeGraph"/>); starting from Gaussian noise, the voice's number of
/// cosine-scheduled Euler steps (5 for openbmb's prompt cache) of the guided flow field (<c>(1 + 0.7) · cond − 0.7 · uncond</c>, each evaluation over
/// that step's cache) give the chunk's mel; the chunk's keys, values and convolution rows join the cache, which is then trimmed; HiFT vocodes the
/// last eight mel frames of the previous chunk again in front of the chunk's (keeping their source), cross-fades the first 3840 samples with the
/// previous chunk's held-back tail (Hamming window) and holds back its own last 3840 samples until the next chunk (the F0 graph first, SineGen2's
/// harmonics on the host, then the generator and the inverse STFT's overlap-add). <see cref="Decode"/> runs a whole utterance as one last chunk.
/// When the model was imported with the S3 tokenizer v2 and CAM++ (<see cref="SupportsCloning"/>), <see cref="CreateVoice(string, AudioBuffer, CancellationToken)"/>
/// takes a voice from a recording (<see cref="MiniCpmoToken2WavCloning"/>) and <see cref="EncodeAsync"/> gives a recording's speech tokens; the GGUF set
/// alone holds neither. One chunk runs at a time; streams are independent.
/// </summary>
internal sealed partial class MiniCpmoToken2Wav : IAudioCodec, IVoiceCloner, IVoicedAudioCodec
{
    /// <summary>The name of the built-in voice.</summary>
    public const string DefaultVoice = "default";

    /// <summary>The <see cref="VoiceProfile.Architecture"/> of token2wav voices (<see cref="ProfileOf"/>).</summary>
    public const string VoiceFamily = "minicpmo-token2wav";

    /// <summary>The fresh tokens of a streamed chunk (MiniCPM-o's <c>CHUNK_SIZE</c>, one second); the next chunk's first tokens follow as its pre-lookahead.</summary>
    public const int ChunkTokens = 25;

    /// <summary>The mel frames HiFT vocodes again in front of a chunk (160 ms).</summary>
    public const int VocoderOverlapFrames = 8;

    private const float SineAmplitude = 0.1f;
    private readonly TaskModel _model;
    private readonly int _layers;
    private readonly int _upLayers;
    private readonly int _lookahead;
    private readonly int _blocks;
    private readonly int _steps;
    private readonly float _guidance;
    private readonly int _samplesPerFrame;
    private readonly int _fftSize;
    private readonly int _hop;
    private readonly int _harmonics;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly Dictionary<string, MiniCpmoToken2WavVoice> _voices = new(StringComparer.Ordinal);
    private readonly string[] _builtInVoices;
    private MiniCpmoToken2WavCloning? _cloning;
    private double[]? _fade;
    private CompiledModel? _encoder;
    private CompiledModel? _estimator;
    private CompiledModel? _f0;
    private CompiledModel? _vocoder;
    // The running chunk's timing (SHARPLIGHT_T2W_TIMING=1, #1566), else null.
    private MiniCpmoToken2WavChunkTiming? _timing;
    private bool _disposed;

    /// <summary>Creates the client; nothing is compiled until the first request.</summary>
    /// <param name="model">A loaded token2wav model.</param>
    public MiniCpmoToken2Wav(TaskModel model)
    {
        _model = model;
        var encoder = model.Description.Component(MiniCpmoToken2WavAdapter.EncoderRole);
        _layers = encoder.ConfigValue("layers", 6);
        _upLayers = encoder.ConfigValue("upLayers", 4);
        _lookahead = encoder.ConfigValue("lookahead", 3);
        var estimator = model.Description.Component(MiniCpmoToken2WavAdapter.EstimatorRole);
        _blocks = estimator.ConfigValue("blocks", 16);
        _steps = estimator.ConfigValue("steps", 5);
        _guidance = (float)estimator.ConfigValue("guidance", 0.7);
        var vocoder = model.Description.Component(MiniCpmoToken2WavAdapter.VocoderRole);
        _samplesPerFrame = vocoder.ConfigValue("samplesPerFrame", 480);
        _fftSize = vocoder.ConfigValue("fftSize", 16);
        _hop = vocoder.ConfigValue("hop", 4);
        _harmonics = vocoder.ConfigValue("harmonics", 9);
        SampleRate = model.Description.ConfigValue(AudioCodecGraphs.SampleRateKey, 24000);
        CodebookSize = model.Description.ConfigValue(AudioCodecGraphs.CodebookSizeKey, 6561);
        _builtInVoices = [.. vocoder.Attachments.Keys
            .Where(k => k.EndsWith("/" + MiniCpmoToken2WavAdapter.SpeakerPart, StringComparison.Ordinal))
            .Select(k => k[MiniCpmoToken2WavAdapter.VoicePrefix.Length..^(MiniCpmoToken2WavAdapter.SpeakerPart.Length + 1)])
            .Order(StringComparer.Ordinal)];
        Metadata = TaskClientMetadata.For(model.Definition);
        SupportsCloning = MiniCpmoToken2WavCloning.Supports(model);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public int SampleRate { get; }

    /// <inheritdoc/>
    public int SamplesPerFrame => 2 * _samplesPerFrame;

    /// <inheritdoc/>
    public double FrameRate => (double)SampleRate / SamplesPerFrame;

    /// <inheritdoc/>
    public int CodebookCount => 1;

    /// <inheritdoc/>
    public int DefaultCodebooks => 1;

    /// <inheritdoc/>
    public int CodebookSize { get; }

    /// <summary>The voices (prompt caches): the model's built-in ones (<see cref="DefaultVoice"/> is openbmb's) and those taken from recordings.</summary>
    public IReadOnlyList<string> Voices
    {
        get
        {
            lock (_voices)
            {
                return [.. _builtInVoices.Union(_voices.Keys, StringComparer.Ordinal).Order(StringComparer.Ordinal)];
            }
        }
    }

    /// <summary>The model's built-in voices (<c>voices/{name}/*</c> attachments; <see cref="DefaultVoice"/> is openbmb's).</summary>
    public IReadOnlyList<string> BuiltInVoices => _builtInVoices;

    /// <summary>Whether the model can take voices from recordings and encode audio (imported with <c>speech_tokenizer_v2_25hz.onnx</c> and <c>campplus.onnx</c>).</summary>
    public bool SupportsCloning { get; }

    /// <summary>The Euler steps of the flow (fixed by the voices' caches, one cache per step).</summary>
    public int FlowSteps => _steps;

    /// <summary>The pre-lookahead tokens a streamed chunk carries after its fresh ones (3).</summary>
    public int LookaheadTokens => _lookahead;

    /// <summary>Replaces the source of standard-normal noise (the flow's starting noise and HiFT's source noise; <c>count</c> values, <c>stream</c> 0 or 1).</summary>
    public Func<int, int, float[]>? NoiseSource { get; set; }

    /// <summary>The samples HiFT holds back from a chunk and cross-fades into the next one (3840).</summary>
    private int OverlapSamples => VocoderOverlapFrames * _samplesPerFrame;

    /// <inheritdoc/>
    public string VoiceArchitecture => VoiceFamily;

    /// <summary>Whether <paramref name="model"/> is a token2wav model.</summary>
    /// <param name="model">A loaded model.</param>
    public static bool Handles(TaskModel model) => model.Definition.Architecture == MiniCpmoToken2WavAdapter.Architecture;

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null || (serviceType == typeof(IVoiceCloner) && !SupportsCloning))
        {
            return null;
        }

        return serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : null;
    }

    /// <inheritdoc/>
    /// <remarks>The S3 tokenizer v2's tokens of the audio mixed down and resampled to 16 kHz (at most <see cref="MiniCpmoToken2WavAdapter.MaxPromptSeconds"/> s).</remarks>
    /// <exception cref="NotSupportedException">The model was imported without the S3 tokenizer (<see cref="SupportsCloning"/>).</exception>
    public async Task<CodecCodes> EncodeAsync(AudioBuffer audio, AudioCodecOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        var cloning = Cloning();
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var tokens = await Task.Run(() => cloning.SpeechTokens(audio, cancellationToken), cancellationToken).ConfigureAwait(false);
            return new CodecCodes(1, tokens.Length, tokens);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// Takes a voice from a recording as MiniCPM-o's <c>Token2wav.set_stream_cache</c> does (<see cref="MiniCpmoToken2WavCloning"/>) and adds it to
    /// <see cref="Voices"/> under <paramref name="name"/> (replacing an earlier voice of that name taken from a recording). The caller serializes calls.
    /// </summary>
    /// <param name="name">The voice's name (not a built-in voice's).</param>
    /// <param name="recording">The recording: the speaker alone, at most <see cref="MiniCpmoToken2WavAdapter.MaxPromptSeconds"/> s, any rate.</param>
    /// <param name="cancellationToken">Stops between stages and the flow's steps.</param>
    /// <exception cref="NotSupportedException">The model was imported without the S3 tokenizer and CAM++ (<see cref="SupportsCloning"/>).</exception>
    public void CreateVoice(string name, AudioBuffer recording, CancellationToken cancellationToken = default)
    {
        var (tokens, xvector, mel) = Cloning().Prepare(recording, cancellationToken);
        CreateVoice(name, tokens, xvector, mel, null, cancellationToken);
    }

    /// <summary>
    /// Takes a voice from a recording's parts (<c>flow.setup_cache</c>) and adds it to <see cref="Voices"/>: the encoder's mean over the prompt and the prompt
    /// pass's mel are returned (both [2P, 80], time-major). The caller serializes calls.
    /// </summary>
    /// <param name="name">The voice's name (not a built-in voice's).</param>
    /// <param name="tokens">The prompt's S3 speech tokens P.</param>
    /// <param name="xvector">The CAM++ x-vector [192].</param>
    /// <param name="mel">The prompt mel [2P, 80] (24 kHz Matcha mel, two frames per token).</param>
    /// <param name="noise">The flow's starting noise [2P, 80], or <see langword="null"/> for the noise source's.</param>
    /// <param name="cancellationToken">Stops between the flow's steps.</param>
    public (float[] Mu, float[] Mel) CreateVoice(string name, int[] tokens, float[] xvector, float[] mel, float[]? noise = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(tokens);
        if (_builtInVoices.Contains(name, StringComparer.Ordinal))
        {
            throw new ArgumentException($"'{name}' is a built-in token2wav voice.", nameof(name));
        }

        var cloning = _cloning ??= new MiniCpmoToken2WavCloning(_model, _layers, _upLayers, _lookahead, _blocks, _steps, _guidance);
        noise ??= (NoiseSource ?? ((n, s) => SpeechNoise.Gaussian(n, s)))(2 * tokens.Length * MiniCpmoToken2WavGraphs.MelBins, 0);
        var (voice, mu, promptMel) = cloning.Build(tokens, xvector, mel, noise, cancellationToken);
        lock (_voices)
        {
            _voices[name] = voice;
        }

        return (mu, promptMel);
    }

    /// <summary>
    /// Takes a voice from a recording (<see cref="CreateVoice(string, AudioBuffer, CancellationToken)"/>), adds it to <see cref="Voices"/> and returns it as a
    /// voice profile (<see cref="ProfileOf"/>: the whole prompt cache, about 33 MB per second of recording) that <see cref="VoiceLibrary.Save"/> stores and
    /// <see cref="AddVoice(VoiceLibrary, string)"/> or <see cref="AddVoice(VoiceProfile)"/> brings back without the prompt pass.
    /// </summary>
    /// <param name="name">The voice's name (not a built-in voice's).</param>
    /// <param name="recording">The recording: the speaker alone, at most <see cref="MiniCpmoToken2WavAdapter.MaxPromptSeconds"/> s, any rate.</param>
    /// <param name="referenceText">Not used (token2wav takes no transcript); kept on the profile.</param>
    /// <param name="cancellationToken">Stops between stages and the flow's steps.</param>
    /// <exception cref="NotSupportedException">The model was imported without the S3 tokenizer and CAM++ (<see cref="SupportsCloning"/>).</exception>
    public Task<VoiceProfile> CreateVoiceAsync(string name, AudioBuffer recording, string? referenceText = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(recording);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        _ = Cloning();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            CreateVoice(name, recording, cancellationToken);
            var profile = ProfileOf(name, referenceText);

            // The voice now reads the profile's bytes instead of its own arrays, so the cache is held once.
            AddVoice(profile);
            return profile;
        }, cancellationToken);
    }

    /// <summary>
    /// A voice of <see cref="Voices"/> (a built-in one too) as a voice profile of family <see cref="VoiceFamily"/>: the prompt cache in
    /// <c>prompt_cache.gguf</c>'s tensor names and layout (<see cref="MiniCpmoToken2WavVoice.ToProfileTensors"/>).
    /// </summary>
    /// <param name="name">The voice.</param>
    /// <param name="referenceText">Kept on the profile, or <see langword="null"/>.</param>
    public VoiceProfile ProfileOf(string name, string? referenceText = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new VoiceProfile
        {
            Name = name,
            Architecture = VoiceFamily,
            ReferenceText = referenceText,
            SampleRate = SampleRate,
            Tensors = LoadVoice(name).ToProfileTensors(),
        };
    }

    /// <summary>Adds a voice profile (<see cref="ProfileOf"/>) to <see cref="Voices"/> under its name, replacing a voice of that name taken from a recording; its bytes are read, not copied.</summary>
    /// <param name="profile">The voice.</param>
    /// <exception cref="ArgumentException">The profile is of another family or names a built-in voice.</exception>
    /// <exception cref="InvalidDataException">The profile's caches do not fit the model (another number of flow steps, ...).</exception>
    public void AddVoice(VoiceProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        profile.RequireArchitecture(VoiceFamily);
        var sources = profile.Tensors.ToDictionary(p => p.Key, p => (IWeightSource)new MemoryWeightSource(
            System.Runtime.InteropServices.MemoryMarshal.TryGetArray(p.Value.Data, out var segment) && segment.Offset == 0 && segment.Count == segment.Array!.Length
                ? segment.Array : p.Value.Data.ToArray()), StringComparer.Ordinal);
        Register(profile.Name, sources);
    }

    /// <summary>
    /// Adds a saved voice (<see cref="VoiceLibrary.Save"/> of a <see cref="ProfileOf"/> profile) to <see cref="Voices"/> without reading it whole: the small parts are
    /// read now, the estimator's keys and values (most of it) per flow evaluation from the library's file, as the built-in voices stream theirs.
    /// </summary>
    /// <param name="library">The library.</param>
    /// <param name="name">The saved voice.</param>
    /// <exception cref="FileNotFoundException">The library has no such voice.</exception>
    /// <exception cref="ArgumentException">The voice is of another family or names a built-in voice.</exception>
    /// <exception cref="InvalidDataException">The voice's caches do not fit the model.</exception>
    public void AddVoice(VoiceLibrary library, string name)
    {
        ArgumentNullException.ThrowIfNull(library);
        var (saved, architecture, _, tensors) = library.Open(name);
        if (!string.Equals(architecture, VoiceFamily, StringComparison.Ordinal))
        {
            throw new ArgumentException($"The voice '{saved}' was made for {architecture} models, not {VoiceFamily}.", nameof(name));
        }

        Register(saved, tensors);
    }

    /// <summary>
    /// Takes a voice from a recording without adding it to <see cref="Voices"/> (#1222): the voice's profile only, for a caller that keeps it in a library of its
    /// own (a tenant's) and passes it back per answer (<see cref="OpenVoice"/>), so voices of different libraries never share token2wav's voice table.
    /// </summary>
    /// <param name="name">The voice's name (not a built-in voice's).</param>
    /// <param name="recording">The recording: the speaker alone, at most <see cref="MiniCpmoToken2WavAdapter.MaxPromptSeconds"/> s, any rate.</param>
    /// <param name="cancellationToken">Stops between stages and the flow's steps.</param>
    /// <exception cref="NotSupportedException">The model was imported without the S3 tokenizer and CAM++ (<see cref="SupportsCloning"/>).</exception>
    internal Task<VoiceProfile> TakeVoiceAsync(string name, AudioBuffer recording, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(recording);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        if (_builtInVoices.Contains(name, StringComparer.Ordinal))
        {
            throw new ArgumentException($"'{name}' is a built-in token2wav voice.", nameof(name));
        }

        var cloning = Cloning();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var (tokens, xvector, mel) = cloning.Prepare(recording, cancellationToken);
            var noise = (NoiseSource ?? ((n, s) => SpeechNoise.Gaussian(n, s)))(2 * tokens.Length * MiniCpmoToken2WavGraphs.MelBins, 0);
            var (voice, _, _) = cloning.Build(tokens, xvector, mel, noise, cancellationToken);
            return new VoiceProfile
            {
                Name = name,
                Architecture = VoiceFamily,
                SampleRate = SampleRate,
                Tensors = voice.ToProfileTensors(),
            };
        }, cancellationToken);
    }

    /// <summary>
    /// A saved voice's prompt cache read from <paramref name="library"/> without adding it to <see cref="Voices"/> (#1222): decode with it through
    /// <see cref="DecodeStreamingAsync(IAsyncEnumerable{int}, MiniCpmoToken2WavVoice, CancellationToken)"/>. The small parts are read now, the estimator's keys and
    /// values per flow evaluation from the library's file.
    /// </summary>
    /// <param name="library">The library.</param>
    /// <param name="name">The saved voice.</param>
    /// <exception cref="FileNotFoundException">The library has no such voice.</exception>
    /// <exception cref="ArgumentException">The voice is of another family or names a built-in voice.</exception>
    /// <exception cref="InvalidDataException">The voice's caches do not fit the model.</exception>
    internal MiniCpmoToken2WavVoice OpenVoice(VoiceLibrary library, string name)
    {
        ArgumentNullException.ThrowIfNull(library);
        ObjectDisposedException.ThrowIf(_disposed, this);
        var (saved, architecture, _, tensors) = library.Open(name);
        if (!string.Equals(architecture, VoiceFamily, StringComparison.Ordinal))
        {
            throw new ArgumentException($"The voice '{saved}' was made for {architecture} models, not {VoiceFamily}.", nameof(name));
        }

        if (_builtInVoices.Contains(saved, StringComparer.Ordinal))
        {
            throw new ArgumentException($"'{saved}' is a built-in token2wav voice.", nameof(name));
        }

        return new MiniCpmoToken2WavVoice(MiniCpmoToken2WavVoice.PartsOf(tensors, saved), saved, _layers, _upLayers, _blocks, _steps);
    }

    /// <summary>A voice of <see cref="Voices"/> (built-in voices are read on first use).</summary>
    /// <param name="name">The voice.</param>
    /// <exception cref="ArgumentException">The model has no such voice.</exception>
    internal MiniCpmoToken2WavVoice VoiceOf(string name) => LoadVoice(name);

    /// <summary>Removes a voice taken from a recording or added from a profile; built-in voices stay.</summary>
    /// <param name="name">The voice.</param>
    /// <returns>Whether a voice was removed.</returns>
    public bool RemoveVoice(string name)
    {
        if (_builtInVoices.Contains(name, StringComparer.Ordinal))
        {
            return false;
        }

        lock (_voices)
        {
            return _voices.Remove(name);
        }
    }

    private void Register(string name, IReadOnlyDictionary<string, IWeightSource> tensors)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        if (_builtInVoices.Contains(name, StringComparer.Ordinal))
        {
            throw new ArgumentException($"'{name}' is a built-in token2wav voice.", nameof(name));
        }

        var voice = new MiniCpmoToken2WavVoice(MiniCpmoToken2WavVoice.PartsOf(tensors, name), name, _layers, _upLayers, _blocks, _steps);
        lock (_voices)
        {
            _voices[name] = voice;
        }
    }

    /// <summary>
    /// <c>_prepare_prompt</c>: a recording's S3 speech tokens, CAM++ x-vector [192] and prompt mel [2P, 80] (<see cref="MiniCpmoToken2WavCloning.Prepare"/>).
    /// The caller serializes calls.
    /// </summary>
    /// <param name="recording">The recording (at most <see cref="MiniCpmoToken2WavAdapter.MaxPromptSeconds"/> s).</param>
    /// <param name="cancellationToken">Stops between stages.</param>
    /// <exception cref="NotSupportedException">The model was imported without the S3 tokenizer and CAM++.</exception>
    public (int[] Tokens, float[] XVector, float[] Mel) PreparePrompt(AudioBuffer recording, CancellationToken cancellationToken = default)
        => Cloning().Prepare(recording, cancellationToken);

    /// <inheritdoc/>
    string IVoicedAudioCodec.DefaultVoice => DefaultVoice;

    /// <inheritdoc/>
    public Task<AudioBuffer> DecodeAsync(CodecCodes codes, CancellationToken cancellationToken = default) => DecodeAsync(codes, DefaultVoice, cancellationToken);

    /// <inheritdoc/>
    public async Task<AudioBuffer> DecodeAsync(CodecCodes codes, string voice, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codes);
        ArgumentException.ThrowIfNullOrWhiteSpace(voice);
        if (!Voices.Contains(voice, StringComparer.Ordinal))
        {
            throw new ArgumentException($"token2wav has no voice '{voice}'.", nameof(voice));
        }

        if (codes.Codebooks != 1)
        {
            throw new ArgumentException($"token2wav decodes one codebook of S3 speech tokens, got {codes.Codebooks}.", nameof(codes));
        }

        var tokens = codes.Codebook(0).ToArray();
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            return await Task.Run(() => Decode(tokens, voice, cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// Decodes speech tokens as they arrive, the way MiniCPM-o streams them: whenever <see cref="ChunkTokens"/> fresh tokens and the
    /// <see cref="LookaheadTokens"/> after them are there, a chunk of audio (one second; the first chunk starts with 160 ms of silence, and each chunk
    /// holds back its last 160 ms for the next one's cross-fade); the remaining tokens as the last chunk when the source ends. Chunks of different
    /// streams interleave.
    /// </summary>
    /// <param name="tokens">The S3 speech tokens.</param>
    /// <param name="voice">The voice.</param>
    /// <param name="cancellationToken">Stops between chunks and the flow's steps.</param>
    public async IAsyncEnumerable<AudioBuffer> DecodeStreamingAsync(IAsyncEnumerable<int> tokens, string voice = DefaultVoice,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        ObjectDisposedException.ThrowIf(_disposed, this);
        await foreach (var chunk in DecodeStreamingAsync(tokens, LoadVoice(voice), cancellationToken).ConfigureAwait(false))
        {
            yield return chunk;
        }
    }

    /// <summary>
    /// <see cref="DecodeStreamingAsync(IAsyncEnumerable{int}, string, CancellationToken)"/> in a voice's prompt cache that need not be one of <see cref="Voices"/>
    /// (<see cref="OpenVoice"/>, #1222).
    /// </summary>
    /// <param name="tokens">The S3 speech tokens.</param>
    /// <param name="voice">The voice's prompt cache.</param>
    /// <param name="cancellationToken">Stops between chunks and the flow's steps.</param>
    internal async IAsyncEnumerable<AudioBuffer> DecodeStreamingAsync(IAsyncEnumerable<int> tokens, MiniCpmoToken2WavVoice voice,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        ArgumentNullException.ThrowIfNull(voice);
        ObjectDisposedException.ThrowIf(_disposed, this);
        var stream = OpenStream(voice);
        // The voice's flow caches are loaded while the first chunk's tokens are produced, not in the first chunk (#1566): into the device caches when
        // the stream gets them (#1575), else into the stream's buffers.
        var prefetch = Task.Run(() => PrepareStream(stream, cancellationToken), cancellationToken);
        try
        {
            var buffer = new List<int>();
            await foreach (int token in tokens.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                buffer.Add(token);
                if (buffer.Count >= ChunkTokens + _lookahead)
                {
                    var chunk = buffer.GetRange(0, ChunkTokens + _lookahead).ToArray();
                    buffer.RemoveRange(0, ChunkTokens);
                    await prefetch.ConfigureAwait(false);
                    var audio = await RunChunkAsync(stream, chunk, false, cancellationToken).ConfigureAwait(false);
                    yield return AudioBuffer.CopyOf(audio, SampleRate, 1, _model.BufferPool);
                }
            }

            await prefetch.ConfigureAwait(false);
            if (buffer.Count > 0)
            {
                var audio = await RunChunkAsync(stream, [.. buffer], true, cancellationToken).ConfigureAwait(false);
                yield return AudioBuffer.CopyOf(audio, SampleRate, 1, _model.BufferPool);
            }
        }
        finally
        {
            // The flow caches' ~390 MB go back at once, after the prefetch stopped writing into them (it stops between blocks when cancelled).
            await prefetch.ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);
            ReleaseDeviceFlow(stream);
            stream.ReleaseBuffers();
        }
    }

    /// <summary>The audio of speech tokens in a voice, decoded as one last chunk after the voice's prompt (the caller serializes calls).</summary>
    /// <param name="tokens">The S3 speech tokens.</param>
    /// <param name="voice">The voice.</param>
    /// <param name="cancellationToken">Stops between the flow's steps.</param>
    public AudioBuffer Decode(int[] tokens, string voice = DefaultVoice, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(tokens);
        if (tokens.Length == 0)
        {
            return new AudioBuffer(Array.Empty<float>(), SampleRate);
        }

        var stream = OpenStream(voice);
        try
        {
            return AudioBuffer.CopyOf(DecodeChunk(stream, tokens, true, cancellationToken: cancellationToken), SampleRate, 1, _model.BufferPool);
        }
        finally
        {
            // The flow caches are native (#1566): free them now, not in the finalizer.
            stream.ReleaseBuffers();
        }
    }

    /// <summary>Starts a stream at a voice's prompt cache (<see cref="DecodeChunk"/>).</summary>
    /// <param name="voice">The voice.</param>
    public MiniCpmoToken2WavStream OpenStream(string voice = DefaultVoice)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new MiniCpmoToken2WavStream(LoadVoice(voice), _layers, _upLayers, _steps, _blocks);
    }

    /// <summary>Starts a stream at a prompt cache that need not be one of <see cref="Voices"/> (<see cref="OpenVoice"/>, #1222).</summary>
    /// <param name="voice">The voice's prompt cache.</param>
    internal MiniCpmoToken2WavStream OpenStream(MiniCpmoToken2WavVoice voice)
    {
        ArgumentNullException.ThrowIfNull(voice);
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new MiniCpmoToken2WavStream(voice, _layers, _upLayers, _steps, _blocks);
    }

    /// <summary>
    /// One <c>Token2wav.stream</c> call: decodes a chunk of a stream and returns its audio. A chunk that is not the last holds its fresh tokens and then
    /// <see cref="LookaheadTokens"/> more (the next chunk starts with them again); its audio covers the fresh tokens, shifted by 160 ms (the first
    /// chunk starts with 160 ms of silence, the tail goes out with the next chunk). The last chunk holds only fresh tokens and returns everything left.
    /// The caller serializes calls.
    /// </summary>
    /// <param name="stream">The stream (<see cref="OpenStream(string)"/>).</param>
    /// <param name="tokens">The chunk's tokens.</param>
    /// <param name="last">Whether this is the last chunk.</param>
    /// <param name="flowNoise">The flow's starting noise [2T, 80], or <see langword="null"/> for the noise source's.</param>
    /// <param name="sourceNoise">SineGen2's noise [(cached + 2T) · 480, 9], or <see langword="null"/> for the noise source's.</param>
    /// <param name="cancellationToken">Stops between the flow's steps (the stream is unusable after a cancellation).</param>
    public float[] DecodeChunk(MiniCpmoToken2WavStream stream, int[] tokens, bool last, float[]? flowNoise = null, float[]? sourceNoise = null,
        CancellationToken cancellationToken = default)
    {
        bool first = stream.VocoderSpeech.Length == 0;
        _timing = MiniCpmoToken2WavChunkTiming.CreateIfEnabled();
        try
        {
            var mel = MelChunk(stream, tokens, last, flowNoise, cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            var audio = VocodeChunk(stream, mel, last, sourceNoise, cancellationToken);
            if (_timing is { } timing)
            {
                Console.Error.WriteLine(timing.Report(mel.Length / MiniCpmoToken2WavGraphs.MelBins, first));
            }

            return audio;
        }
        finally
        {
            _timing = null;
        }
    }

    /// <summary>The flow's part of <see cref="DecodeChunk"/>: the chunk's mel [2T, 80], time-major; the stream's flow cache advances (and is trimmed).</summary>
    /// <param name="stream">The stream.</param>
    /// <param name="tokens">The chunk's tokens (with the pre-lookahead unless <paramref name="last"/>).</param>
    /// <param name="last">Whether this is the last chunk.</param>
    /// <param name="noise">The starting noise [2T, 80], or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Stops between steps.</param>
    public float[] MelChunk(MiniCpmoToken2WavStream stream, int[] tokens, bool last, float[]? noise = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (stream.Finished)
        {
            throw new InvalidOperationException("The token2wav stream already decoded its last chunk.");
        }

        var (mu, speaker) = Encode(stream, tokens, last, cancellationToken);
        var x = noise ?? (NoiseSource ?? ((n, s) => SpeechNoise.Gaussian(n, s)))(mu.Length, 0);
        if (x.Length != mu.Length)
        {
            throw new ArgumentException($"The flow noise has {x.Length} values, {mu.Length} are needed.", nameof(noise));
        }

        if (stream.DeviceFlow)
        {
            var mel = FlowChunk(stream, x, mu, speaker, last, cancellationToken);
            stream.CompleteChunk(mel.Length / MiniCpmoToken2WavGraphs.MelBins, last);
            return mel;
        }

        x = (float[])x.Clone();
        var zeros = new float[mu.Length];
        var noSpeaker = new float[speaker.Length];
        var span = TimeSpan(_steps);
        float t = span[0];
        float dt = span[1] - span[0];
        float conditionalWeight = (float)(1.0 + _guidance);
        for (int step = 1; step <= _steps; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var conditioned = Velocity(stream, step - 1, true, x, mu, speaker, t, !last, cancellationToken);
            var unconditioned = Velocity(stream, step - 1, false, x, zeros, noSpeaker, t, !last, cancellationToken);
            for (int i = 0; i < x.Length; i++)
            {
                x[i] += dt * ((conditionalWeight * conditioned[i]) - (_guidance * unconditioned[i]));
            }

            t += dt;
            if (step < _steps)
            {
                dt = span[step + 1] - t;
            }
        }

        stream.CompleteChunk(x.Length / MiniCpmoToken2WavGraphs.MelBins, last);
        return x;
    }

    /// <summary>
    /// HiFT's part of <see cref="DecodeChunk"/>: vocodes the stream's cached mel frames and the chunk's (the cached frames keep their source),
    /// cross-fades the start with the held-back samples and holds back the new tail unless <paramref name="last"/>.
    /// </summary>
    /// <param name="stream">The stream.</param>
    /// <param name="mel">The chunk's mel [frames, 80].</param>
    /// <param name="last">Whether this is the last chunk (nothing is held back).</param>
    /// <param name="noise">SineGen2's noise over the cached and the chunk's frames, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the vocoder on the first call.</param>
    public float[] VocodeChunk(MiniCpmoToken2WavStream stream, float[] mel, bool last, float[]? noise = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(mel);
        float[] full = [.. stream.VocoderMel, .. mel];
        var (speech, _, source) = Vocode(full, noise, stream.VocoderSource, cancellationToken);
        int overlap = OverlapSamples;
        var held = stream.VocoderSpeech;
        bool first = held.Length == 0;
        if (!first)
        {
            var window = _fade ??= Window.Hamming(2 * overlap);
            int n = Math.Min(overlap, Math.Min(held.Length, speech.Length));
            for (int i = 0; i < n; i++)
            {
                speech[i] = (float)((speech[i] * window[i]) + (held[held.Length - n + i] * window[overlap + i]));
            }
        }

        int melFrames = full.Length / MiniCpmoToken2WavGraphs.MelBins;
        stream.SetVocoderCache(
            full[(Math.Max(0, melFrames - VocoderOverlapFrames) * MiniCpmoToken2WavGraphs.MelBins)..],
            source[Math.Max(0, source.Length - overlap)..],
            speech[Math.Max(0, speech.Length - overlap)..]);
        if (last)
        {
            return speech;
        }

        var kept = speech.AsSpan(0, Math.Max(0, speech.Length - overlap));
        return first ? [.. new float[overlap], .. kept] : kept.ToArray();
    }

    /// <summary>The encoder's mean [2 · tokens, 80] of speech tokens decoded as one last chunk after a voice's prompt, and the voice's speaker condition [80].</summary>
    /// <param name="tokens">The speech tokens.</param>
    /// <param name="voice">The voice.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the encoder on the first call.</param>
    public (float[] Mu, float[] Speaker) Encode(int[] tokens, string voice = DefaultVoice, CancellationToken cancellationToken = default)
        => Encode(OpenStream(voice), tokens, true, cancellationToken);

    /// <summary>
    /// The encoder's mean [2T, 80] of a chunk after a stream's cache and the speaker condition [80]; a chunk that is not the last carries
    /// <see cref="LookaheadTokens"/> more tokens after its T fresh ones, and its keys, values and convolution rows join the stream's cache.
    /// </summary>
    /// <param name="stream">The stream.</param>
    /// <param name="tokens">The chunk's tokens.</param>
    /// <param name="last">Whether this is the last chunk (zero pre-lookahead rows).</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the encoder on the first call.</param>
    public (float[] Mu, float[] Speaker) Encode(MiniCpmoToken2WavStream stream, int[] tokens, bool last, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(tokens);
        int count = last ? tokens.Length : tokens.Length - _lookahead;
        if (count <= 0 || count > MiniCpmoToken2WavAdapter.MaxTokens)
        {
            throw new ArgumentException(last
                ? $"Between 1 and {MiniCpmoToken2WavAdapter.MaxTokens} speech tokens are decoded at once, got {tokens.Length}."
                : $"A chunk that is not the last holds between 1 and {MiniCpmoToken2WavAdapter.MaxTokens} fresh tokens and {_lookahead} pre-lookahead tokens, got {tokens.Length} tokens.", nameof(tokens));
        }

        foreach (int token in tokens)
        {
            if ((uint)token >= (uint)CodebookSize)
            {
                throw new ArgumentOutOfRangeException(nameof(tokens), $"Speech token {token} is outside the codebook of {CodebookSize}.");
            }
        }

        const int hidden = MiniCpmoToken2WavGraphs.Hidden;
        // A stream with device caches runs the encoder over the device conformer caches (#1583).
        var encoder = stream.DeviceFlow
            ? _stateEncoder ?? throw new InvalidOperationException("The device encoder is not compiled.")
            : _encoder ??= _model.CompileComponent(MiniCpmoToken2WavAdapter.EncoderRole, null, null, cancellationToken: cancellationToken);
        int prompt = stream.ConformerTokens;
        var padded = new int[count + _lookahead];
        tokens.CopyTo(padded, 0);
        var mask = new float[count + _lookahead];
        mask.AsSpan(0, last ? count : mask.Length).Fill(1f);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.TokensInput), padded);
        encoder.SetInput<float>(Input(encoder, MiniCpmoToken2WavGraphs.LookaheadMaskInput), mask);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.LookaheadTailInput), [count, count + 1]);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.UpsampleTailInput), [.. Enumerable.Range(2 * count, 4)]);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.DistancesInput), Distances(prompt, count));
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.UpDistancesInput), Distances(2 * prompt, 2 * count));
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.RowsInput), [.. Enumerable.Range(0, count)]);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.UpRowsInput), [.. Enumerable.Range(0, 2 * count)]);
        encoder.SetInput<float>(Input(encoder, MiniCpmoToken2WavGraphs.LookaheadCacheInput), stream.LookaheadCache);
        encoder.SetInput<float>(Input(encoder, MiniCpmoToken2WavGraphs.UpsampleCacheInput), stream.UpsampleCache);
        encoder.SetInput<float>(Input(encoder, MiniCpmoToken2WavGraphs.SpeakerInput), stream.Speaker);
        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = count;
        run.Symbols[MiniCpmoToken2WavGraphs.PromptSymbol] = prompt;
        if (stream.DeviceFlow)
        {
            SetDeviceConformer(encoder, stream, count, last, run);
        }
        else
        {
            for (int i = 0; i < _layers + _upLayers; i++)
            {
                encoder.SetInput<float>(Input(encoder, MiniCpmoToken2WavGraphs.LayerCacheInput(i)), stream.LayerCaches[i]);
            }
        }

        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        encoder.Run(run);
        var mu = new float[2 * count * MiniCpmoToken2WavGraphs.MelBins];
        var speaker = new float[MiniCpmoToken2WavGraphs.MelBins];
        encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.MuOutput, mu);
        encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.SpeakerOutput, speaker);
        if (!last)
        {
            var lookahead = new float[2 * hidden];
            var upsample = new float[4 * hidden];
            encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.LookaheadCacheOutput, lookahead);
            encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.UpsampleCacheOutput, upsample);
            float[][]? layers = null;
            if (!stream.DeviceFlow)
            {
                layers = new float[_layers + _upLayers][];
                for (int i = 0; i < layers.Length; i++)
                {
                    layers[i] = new float[(i < _layers ? count : 2 * count) * MiniCpmoToken2WavGraphs.Heads * 2 * MiniCpmoToken2WavGraphs.HeadDim];
                    encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.LayerCacheOutput(i), layers[i]);
                }
            }

            stream.AppendConformer(count, lookahead, upsample, layers);
        }

        _timing?.Add(MiniCpmoToken2WavChunkTiming.Part.Encoder, started, encoder);
        return (mu, speaker);
    }

    /// <summary>One evaluation of the flow field [frames, 80] at an Euler step over a voice's prompt cache of that step (time-major inputs).</summary>
    /// <param name="step">The Euler step (selects the cached prompt keys and values).</param>
    /// <param name="conditional">The conditional evaluation (else the unconditional one: pass zero <paramref name="mu"/> and <paramref name="speaker"/>).</param>
    /// <param name="x">The current sample.</param>
    /// <param name="mu">The encoder's mean.</param>
    /// <param name="speaker">The speaker condition.</param>
    /// <param name="t">The time.</param>
    /// <param name="voice">The voice.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the estimator on the first call.</param>
    public float[] Velocity(int step, bool conditional, float[] x, float[] mu, float[] speaker, float t, string voice = DefaultVoice, CancellationToken cancellationToken = default)
    {
        var stream = OpenStream(voice);
        try
        {
            return Velocity(stream, step, conditional, x, mu, speaker, t, false, cancellationToken);
        }
        finally
        {
            stream.ReleaseBuffers();
        }
    }

    /// <summary>The mel spectrogram [2 · tokens, 80] of speech tokens decoded as one last chunk in a voice, starting from the given noise (or the noise source's), time-major.</summary>
    /// <param name="tokens">The speech tokens.</param>
    /// <param name="voice">The voice.</param>
    /// <param name="noise">The starting noise [2 · tokens, 80], or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Stops between steps.</param>
    public float[] Mel(int[] tokens, string voice = DefaultVoice, float[]? noise = null, CancellationToken cancellationToken = default)
    {
        var stream = OpenStream(voice);
        try
        {
            return MelChunk(stream, tokens, true, noise, cancellationToken);
        }
        finally
        {
            stream.ReleaseBuffers();
        }
    }

    /// <summary>HiFT's F0 per mel frame.</summary>
    /// <param name="mel">The mel frames [frames, 80].</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the F0 graph on the first call.</param>
    public float[] F0(float[] mel, CancellationToken cancellationToken = default)
    {
        var f0Graph = _f0 ??= _model.CompileComponent(MiniCpmoToken2WavAdapter.VocoderRole, MiniCpmoToken2WavAdapter.F0Graph, null, cancellationToken: cancellationToken);
        int frames = mel.Length / MiniCpmoToken2WavGraphs.MelBins;
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        f0Graph.SetInput<float>(Input(f0Graph, ChatterboxVocoderGraph.MelInput), mel);
        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = frames;
        f0Graph.Run(run);
        var f0 = new float[frames];
        f0Graph.GetOutput<float>(ChatterboxVocoderGraph.F0Output, f0);
        _timing?.Add(MiniCpmoToken2WavChunkTiming.Part.F0, started, f0Graph);
        return f0;
    }

    /// <summary>HiFT over a mel spectrogram [frames, 80]: the waveform (clamped to ±0.99) and the F0 per frame; the source noise [samples, harmonics] comes from the argument or the source.</summary>
    /// <param name="mel">The mel frames.</param>
    /// <param name="noise">SineGen2's Gaussian noise, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the vocoder on the first call.</param>
    public (float[] Samples, float[] F0) Vocode(float[] mel, float[]? noise = null, CancellationToken cancellationToken = default)
    {
        var (samples, f0, _) = Vocode(mel, noise, [], cancellationToken);
        return (samples, f0);
    }

    /// <summary>
    /// CosyVoice 2's SineGen2 harmonics at the sample rate [frames · up, harmonics] (amplitude 0.1, before the voiced mask), in torch's float32 order:
    /// each harmonic's phase step (F0 · k / rate mod 1) per frame, summed over the frames (in double, as torch's CPU cumsum) times 2π and the upsampling
    /// factor, linearly interpolated to the samples (half-sample centres, clamped at the start). The random start phase SineGen2 adds to the first sample
    /// never reaches the frame-rate sum (the downsampling reads samples 239 and 240 of each frame), so it has no input here.
    /// </summary>
    /// <param name="f0">The F0 per frame.</param>
    /// <param name="up">Samples per frame (480).</param>
    /// <param name="harmonics">Harmonics including the fundamental (9).</param>
    /// <param name="rate">The sample rate.</param>
    public static float[] Sines(ReadOnlySpan<float> f0, int up, int harmonics, int rate)
    {
        int frames = f0.Length;
        var phase = new float[frames * harmonics];
        var sums = new double[harmonics];
        for (int t = 0; t < frames; t++)
        {
            for (int k = 0; k < harmonics; k++)
            {
                float step = f0[t] * (k + 1) / rate;
                step -= MathF.Floor(step);
                sums[k] += step;
                phase[(t * harmonics) + k] = (float)sums[k] * 2f * MathF.PI * up;
            }
        }

        var sines = new float[frames * up * harmonics];
        float scale = (float)(1.0 / up);
        for (int j = 0; j < frames * up; j++)
        {
            float source = Math.Max((scale * (j + 0.5f)) - 0.5f, 0f);
            int i0 = (int)source;
            int i1 = i0 < frames - 1 ? i0 + 1 : i0;
            float lambda1 = Math.Clamp(source - i0, 0f, 1f);
            float lambda0 = 1f - lambda1;
            for (int k = 0; k < harmonics; k++)
            {
                float value = (lambda0 * phase[(i0 * harmonics) + k]) + (lambda1 * phase[(i1 * harmonics) + k]);
                sines[(j * harmonics) + k] = MathF.Sin(value) * SineAmplitude;
            }
        }

        return sines;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _encoder?.Dispose();
        _estimator?.Dispose();
        DisposeDeviceFlow();
        _f0?.Dispose();
        _vocoder?.Dispose();
        _cloning?.Dispose();
        _gate.Dispose();
    }

    // The cosine schedule 1 − cos(linspace(0, 1, n + 1) · π / 2) in float32.
    internal static float[] TimeSpan(int steps)
    {
        var span = new float[steps + 1];
        for (int i = 0; i <= steps; i++)
        {
            float linear = (float)i / steps;
            span[i] = 1f - MathF.Cos(linear * 0.5f * MathF.PI);
        }

        return span;
    }

    // The distance table of a relative-position attention whose T queries sit after P cached keys: row r holds P + (P + T) − 1 − r.
    internal static int[] Distances(int prompt, int count)
    {
        int keys = prompt + count;
        var distances = new int[(2 * keys) - 1];
        for (int r = 0; r < distances.Length; r++)
        {
            distances[r] = prompt + keys - 1 - r;
        }

        return distances;
    }

    private static Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.First(v => v.Input!.Name == name);

    // One estimator evaluation over a stream's cache of the step; with `collect` the chunk's keys, values and convolution rows join the cache.
    private float[] Velocity(MiniCpmoToken2WavStream stream, int step, bool conditional, float[] x, float[] mu, float[] speaker, float t, bool collect,
        CancellationToken cancellationToken)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(step);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(step, _steps);
        var estimator = _estimator ??= _model.CompileComponent(MiniCpmoToken2WavAdapter.EstimatorRole, null, null, cancellationToken: cancellationToken);
        int frames = x.Length / MiniCpmoToken2WavGraphs.MelBins;
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.SampleInput), x);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.MeanInput), mu);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.ConditionSpeakerInput), speaker);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.CondInput), new float[x.Length]);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.TimeInput), [t]);
        estimator.SetInput<int>(Input(estimator, MiniCpmoToken2WavGraphs.ConvTailInput), [frames, frames + 1]);
        int batch = conditional ? 0 : 1;
        long readTicks = 0;
        long inputStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        for (int i = 0; i < _blocks; i++)
        {
            long read = System.Diagnostics.Stopwatch.GetTimestamp();
            var kv = stream.BlockKv(batch, step, i, collect ? frames + MiniCpmoToken2WavStream.HistoryFrames : 0);
            readTicks += System.Diagnostics.Stopwatch.GetTimestamp() - read;
            estimator.SetInput(Input(estimator, MiniCpmoToken2WavGraphs.BlockCacheInput(i)), kv);
            estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.BlockConvInput(i)), stream.BlockConv(batch, step, i));
        }

        if (_timing is { } timing)
        {
            long now = System.Diagnostics.Stopwatch.GetTimestamp();
            timing.Add(MiniCpmoToken2WavChunkTiming.Part.CacheRead, now - readTicks, null);
            timing.Add(MiniCpmoToken2WavChunkTiming.Part.CacheInput, inputStarted + readTicks, null);
        }

        var run = new RunParameters();
        run.Symbols[MiniCpmoToken2WavGraphs.FrameSymbol] = frames;
        run.Symbols[MiniCpmoToken2WavGraphs.CacheSymbol] = stream.EstimatorFrames;
        estimator.Run(run);
        var output = new float[x.Length];
        estimator.GetOutput<float>(MiniCpmoToken2WavGraphs.VelocityOutput, output);
        long appendStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        if (collect)
        {
            for (int i = 0; i < _blocks; i++)
            {
                var conv = new float[4 * MiniCpmoToken2WavGraphs.Hidden];
                estimator.GetOutput<float>(MiniCpmoToken2WavGraphs.BlockConvOutput(i), conv);
                estimator.GetOutput(MiniCpmoToken2WavGraphs.BlockCacheOutput(i), stream.PrependBlockRows(batch, step, i, frames, conv));
            }
        }

        _timing?.Add(MiniCpmoToken2WavChunkTiming.Part.CacheAppend, appendStarted, null);
        _timing?.Add(MiniCpmoToken2WavChunkTiming.Part.Estimator, started, estimator);
        return output;
    }

    // HiFT over [frames, 80] with the first samples' source taken from `sourceCache`: the clamped waveform, the F0 per frame and the merged source.
    private (float[] Samples, float[] F0, float[] Source) Vocode(float[] mel, float[]? noise, float[] sourceCache, CancellationToken cancellationToken)
    {
        int frames = mel.Length / MiniCpmoToken2WavGraphs.MelBins;
        int samples = frames * _samplesPerFrame;
        var f0 = F0(mel, cancellationToken);
        var vocoder = _vocoder ??= _model.CompileComponent(MiniCpmoToken2WavAdapter.VocoderRole, MiniCpmoToken2WavAdapter.VocoderGraph, null, cancellationToken: cancellationToken);
        noise ??= (NoiseSource ?? ((n, s) => SpeechNoise.Gaussian(n, s)))(samples * _harmonics, 1);
        if (noise.Length != samples * _harmonics)
        {
            throw new ArgumentException($"The source noise has {noise.Length} values, {samples * _harmonics} are needed.", nameof(noise));
        }

        int cachedSamples = Math.Min(sourceCache.Length, samples);
        var cache = new float[samples];
        var keep = new float[samples];
        sourceCache.AsSpan(0, cachedSamples).CopyTo(cache);
        keep.AsSpan(cachedSamples).Fill(1f);
        var sines = Sines(f0, _samplesPerFrame, _harmonics, SampleRate);
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        vocoder.SetInput<float>(Input(vocoder, ChatterboxVocoderGraph.MelInput), mel);
        vocoder.SetInput<float>(Input(vocoder, ChatterboxVocoderGraph.SinesInput), sines);
        vocoder.SetInput<float>(Input(vocoder, ChatterboxVocoderGraph.NoiseInput), noise);
        vocoder.SetInput<float>(Input(vocoder, ChatterboxVocoderGraph.SourceCacheInput), cache);
        vocoder.SetInput<float>(Input(vocoder, ChatterboxVocoderGraph.SourceKeepInput), keep);
        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = frames;
        vocoder.Run(run);
        int stftFrames = (samples / _hop) + 1;
        var spectrum = new float[stftFrames * _fftSize];
        vocoder.GetOutput<float>(ChatterboxVocoderGraph.FramesOutput, spectrum);
        var source = new float[samples];
        vocoder.GetOutput<float>(ChatterboxVocoderGraph.SourceOutput, source);
        _timing?.Add(MiniCpmoToken2WavChunkTiming.Part.Vocoder, started, vocoder);
        var audio = OverlapAdd.Synthesize(spectrum, stftFrames, _fftSize, _hop, Window.Hann(_fftSize), _fftSize / 2);
        if (audio.Length > samples)
        {
            audio = audio[..samples];
        }

        for (int i = 0; i < audio.Length; i++)
        {
            audio[i] = Math.Clamp(audio[i], -0.99f, 0.99f);
        }

        return (audio, f0, source);
    }

    private async Task<float[]> RunChunkAsync(MiniCpmoToken2WavStream stream, int[] tokens, bool last, CancellationToken cancellationToken)
    {
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            return await Task.Run(() => DecodeChunk(stream, tokens, last, cancellationToken: cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>A voice's prompt cache (built-in voices are read on first use).</summary>
    /// <param name="name">The voice.</param>
    internal MiniCpmoToken2WavVoice VoiceCache(string name) => LoadVoice(name);

    // The cloning path, or NotSupportedException when the model lacks the S3 tokenizer and CAM++.
    private MiniCpmoToken2WavCloning Cloning()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!SupportsCloning)
        {
            throw new NotSupportedException("This token2wav model was imported without speech_tokenizer_v2_25hz.onnx and campplus.onnx (openbmb/MiniCPM-o-4_5's assets/token2wav, beside the GGUF set or in a sibling token2wav/ folder), so it cannot encode audio or take a voice from a recording.");
        }

        return _cloning ??= new MiniCpmoToken2WavCloning(_model, _layers, _upLayers, _lookahead, _blocks, _steps, _guidance);
    }

    private MiniCpmoToken2WavVoice LoadVoice(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        lock (_voices)
        {
            if (!_voices.TryGetValue(name, out var voice))
            {
                if (!_builtInVoices.Contains(name, StringComparer.Ordinal))
                {
                    throw new ArgumentException($"Unknown token2wav voice '{name}'; the model has {string.Join(", ", Voices)}.", nameof(name));
                }

                voice = new MiniCpmoToken2WavVoice(_model, $"{MiniCpmoToken2WavAdapter.VoicePrefix}{name}/", _layers, _upLayers, _blocks, _steps);
                _voices[name] = voice;
            }

            return voice;
        }
    }
}
