using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// MiniCPM-o 4.5's token2wav (<see cref="MiniCpmoToken2WavAdapter"/>) as a decode-only <see cref="IAudioCodec"/>: S3 speech tokens (one codebook of
/// 6561 codes, 25 per second) to 24 kHz audio in a voice's timbre. As the reference streams (<c>Token2wav.stream</c> with <c>last_chunk=True</c>):
/// the tokens are encoded after the voice's cached prompt (<see cref="MiniCpmoToken2WavGraphs.EncodeGraph"/>); starting from Gaussian noise, the
/// voice's number of cosine-scheduled Euler steps (5 for openbmb's prompt cache) of the guided flow field (<c>(1 + 0.7) · cond − 0.7 · uncond</c>,
/// each evaluation over that step's cached prompt keys and values) give the mel; HiFT turns it into audio (the F0 graph first, SineGen2's harmonics
/// on the host, then the generator and the inverse STFT's overlap-add). Encoding needs the S3 tokenizer, which the GGUF set does not hold.
/// One request runs at a time.
/// </summary>
internal sealed class MiniCpmoToken2Wav : IAudioCodec
{
    /// <summary>The name of the built-in voice.</summary>
    public const string DefaultVoice = "default";

    private const float SineAmplitude = 0.1f;
    private readonly TaskModel _model;
    private readonly int _layers;
    private readonly int _upLayers;
    private readonly int _blocks;
    private readonly int _steps;
    private readonly float _guidance;
    private readonly int _samplesPerFrame;
    private readonly int _fftSize;
    private readonly int _hop;
    private readonly int _harmonics;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly Dictionary<string, Voice> _voices = new(StringComparer.Ordinal);
    private CompiledModel? _encoder;
    private CompiledModel? _estimator;
    private CompiledModel? _f0;
    private CompiledModel? _vocoder;
    private bool _disposed;

    /// <summary>Creates the client; nothing is compiled until the first request.</summary>
    /// <param name="model">A loaded token2wav model.</param>
    public MiniCpmoToken2Wav(TaskModel model)
    {
        _model = model;
        var encoder = model.Description.Component(MiniCpmoToken2WavAdapter.EncoderRole);
        _layers = encoder.ConfigValue("layers", 6);
        _upLayers = encoder.ConfigValue("upLayers", 4);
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
        Voices = [.. vocoder.Attachments.Keys
            .Where(k => k.EndsWith("/" + MiniCpmoToken2WavAdapter.SpeakerPart, StringComparison.Ordinal))
            .Select(k => k[MiniCpmoToken2WavAdapter.VoicePrefix.Length..^(MiniCpmoToken2WavAdapter.SpeakerPart.Length + 1)])
            .Order(StringComparer.Ordinal)];
        Metadata = TaskClientMetadata.For(model.Definition);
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

    /// <summary>The voices (prompt caches) the model holds; <see cref="DefaultVoice"/> is openbmb's built-in one.</summary>
    public IReadOnlyList<string> Voices { get; }

    /// <summary>The Euler steps of the flow (fixed by the voices' caches, one cache per step).</summary>
    public int FlowSteps => _steps;

    /// <summary>Replaces the source of standard-normal noise (the flow's starting noise and HiFT's source noise; <c>count</c> values, <c>stream</c> 0 or 1).</summary>
    public Func<int, int, float[]>? NoiseSource { get; set; }

    /// <summary>Whether <paramref name="model"/> is a token2wav model.</summary>
    /// <param name="model">A loaded model.</param>
    public static bool Handles(TaskModel model) => model.Definition.Architecture == MiniCpmoToken2WavAdapter.Architecture;

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is not null ? null : serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : null;
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: token2wav only decodes (MiniCPM-o's TTS model produces the tokens).</exception>
    public Task<CodecCodes> EncodeAsync(AudioBuffer audio, AudioCodecOptions? options = null, CancellationToken cancellationToken = default)
        => throw new NotSupportedException("MiniCPM-o's token2wav only decodes speech tokens; encoding needs the S3 speech tokenizer, which the GGUF set does not hold.");

    /// <inheritdoc/>
    public async Task<AudioBuffer> DecodeAsync(CodecCodes codes, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Codebooks != 1)
        {
            throw new ArgumentException($"token2wav decodes one codebook of S3 speech tokens, got {codes.Codebooks}.", nameof(codes));
        }

        var tokens = codes.Codebook(0).ToArray();
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            return await Task.Run(() => Decode(tokens, DefaultVoice, cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>The audio of speech tokens in a voice (the caller serializes calls).</summary>
    /// <param name="tokens">The S3 speech tokens.</param>
    /// <param name="voice">The voice.</param>
    /// <param name="cancellationToken">Stops between the flow's steps.</param>
    public AudioBuffer Decode(int[] tokens, string voice = DefaultVoice, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.Length == 0)
        {
            return new AudioBuffer(Array.Empty<float>(), SampleRate);
        }

        var mel = Mel(tokens, voice, null, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        return new AudioBuffer(Vocode(mel, null, cancellationToken).Samples, SampleRate);
    }

    /// <summary>The encoder's mean [2 · tokens, 80] of speech tokens after a voice's prompt, and the voice's speaker condition [80].</summary>
    /// <param name="tokens">The speech tokens.</param>
    /// <param name="voice">The voice.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the encoder on the first call.</param>
    public (float[] Mu, float[] Speaker) Encode(int[] tokens, string voice = DefaultVoice, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        if (tokens.Length is 0 or > MiniCpmoToken2WavAdapter.MaxTokens)
        {
            throw new ArgumentException($"Between 1 and {MiniCpmoToken2WavAdapter.MaxTokens} speech tokens are decoded at once, got {tokens.Length}.", nameof(tokens));
        }

        foreach (int token in tokens)
        {
            if ((uint)token >= (uint)CodebookSize)
            {
                throw new ArgumentOutOfRangeException(nameof(tokens), $"Speech token {token} is outside the codebook of {CodebookSize}.");
            }
        }

        var v = LoadVoice(voice);
        var encoder = _encoder ??= _model.CompileComponent(MiniCpmoToken2WavAdapter.EncoderRole, null, null, cancellationToken: cancellationToken);
        int prompt = v.PromptTokens;
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.TokensInput), tokens);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.DistancesInput), Distances(prompt, tokens.Length));
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.UpDistancesInput), Distances(2 * prompt, 2 * tokens.Length));
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.RowsInput), [.. Enumerable.Range(0, tokens.Length)]);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.UpRowsInput), [.. Enumerable.Range(0, 2 * tokens.Length)]);
        encoder.SetInput<float>(Input(encoder, MiniCpmoToken2WavGraphs.LookaheadCacheInput), v.ConformerConv.AsSpan(0, 2 * MiniCpmoToken2WavGraphs.Hidden));
        encoder.SetInput<float>(Input(encoder, MiniCpmoToken2WavGraphs.UpsampleCacheInput), v.ConformerConv.AsSpan(2 * MiniCpmoToken2WavGraphs.Hidden));
        encoder.SetInput<float>(Input(encoder, MiniCpmoToken2WavGraphs.SpeakerInput), v.Speaker);
        for (int i = 0; i < _layers + _upLayers; i++)
        {
            encoder.SetInput<float>(Input(encoder, MiniCpmoToken2WavGraphs.LayerCacheInput(i)), v.LayerCache(i));
        }

        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = tokens.Length;
        run.Symbols[MiniCpmoToken2WavGraphs.PromptSymbol] = prompt;
        encoder.Run(run);
        var mu = new float[2 * tokens.Length * MiniCpmoToken2WavGraphs.MelBins];
        var speaker = new float[MiniCpmoToken2WavGraphs.MelBins];
        encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.MuOutput, mu);
        encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.SpeakerOutput, speaker);
        return (mu, speaker);
    }

    /// <summary>One evaluation of the flow field [frames, 80] at an Euler step over the voice's cache of that step (time-major inputs).</summary>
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
        var v = LoadVoice(voice);
        ArgumentOutOfRangeException.ThrowIfNegative(step);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(step, _steps);
        var estimator = _estimator ??= _model.CompileComponent(MiniCpmoToken2WavAdapter.EstimatorRole, null, null, cancellationToken: cancellationToken);
        int frames = x.Length / MiniCpmoToken2WavGraphs.MelBins;
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.SampleInput), x);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.MeanInput), mu);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.ConditionSpeakerInput), speaker);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.CondInput), new float[x.Length]);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.TimeInput), [t]);
        int batch = conditional ? 0 : 1;
        var block = new float[v.BlockCacheLength];
        var conv = new float[4 * MiniCpmoToken2WavGraphs.Hidden];
        for (int i = 0; i < _blocks; i++)
        {
            v.ReadBlockCache(batch, step, i, block, conv);
            estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.BlockCacheInput(i)), block);
            estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.BlockConvInput(i)), conv);
        }

        var run = new RunParameters();
        run.Symbols[MiniCpmoToken2WavGraphs.FrameSymbol] = frames;
        run.Symbols[MiniCpmoToken2WavGraphs.CacheSymbol] = v.PromptFrames;
        estimator.Run(run);
        var output = new float[x.Length];
        estimator.GetOutput<float>(MiniCpmoToken2WavGraphs.VelocityOutput, output);
        return output;
    }

    /// <summary>The mel spectrogram [2 · tokens, 80] of speech tokens in a voice, starting from the given noise (or the noise source's), time-major.</summary>
    /// <param name="tokens">The speech tokens.</param>
    /// <param name="voice">The voice.</param>
    /// <param name="noise">The starting noise [2 · tokens, 80], or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Stops between steps.</param>
    public float[] Mel(int[] tokens, string voice = DefaultVoice, float[]? noise = null, CancellationToken cancellationToken = default)
    {
        var (mu, speaker) = Encode(tokens, voice, cancellationToken);
        var x = noise ?? (NoiseSource ?? ((n, s) => SpeechNoise.Gaussian(n, s)))(mu.Length, 0);
        if (x.Length != mu.Length)
        {
            throw new ArgumentException($"The flow noise has {x.Length} values, {mu.Length} are needed.", nameof(noise));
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
            var conditioned = Velocity(step - 1, true, x, mu, speaker, t, voice, cancellationToken);
            var unconditioned = Velocity(step - 1, false, x, zeros, noSpeaker, t, voice, cancellationToken);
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

        return x;
    }

    /// <summary>HiFT's F0 per mel frame.</summary>
    /// <param name="mel">The mel frames [frames, 80].</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the F0 graph on the first call.</param>
    public float[] F0(float[] mel, CancellationToken cancellationToken = default)
    {
        var f0Graph = _f0 ??= _model.CompileComponent(MiniCpmoToken2WavAdapter.VocoderRole, MiniCpmoToken2WavAdapter.F0Graph, null, cancellationToken: cancellationToken);
        int frames = mel.Length / MiniCpmoToken2WavGraphs.MelBins;
        f0Graph.SetInput<float>(Input(f0Graph, ChatterboxVocoderGraph.MelInput), mel);
        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = frames;
        f0Graph.Run(run);
        var f0 = new float[frames];
        f0Graph.GetOutput<float>(ChatterboxVocoderGraph.F0Output, f0);
        return f0;
    }

    /// <summary>HiFT over a mel spectrogram [frames, 80]: the waveform (clamped to ±0.99) and the F0 per frame; the source noise [samples, harmonics] comes from the argument or the source.</summary>
    /// <param name="mel">The mel frames.</param>
    /// <param name="noise">SineGen2's Gaussian noise, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the vocoder on the first call.</param>
    public (float[] Samples, float[] F0) Vocode(float[] mel, float[]? noise = null, CancellationToken cancellationToken = default)
    {
        int frames = mel.Length / MiniCpmoToken2WavGraphs.MelBins;
        int samples = frames * _samplesPerFrame;
        var f0 = F0(mel, cancellationToken);
        var vocoder = _vocoder ??= _model.CompileComponent(MiniCpmoToken2WavAdapter.VocoderRole, MiniCpmoToken2WavAdapter.VocoderGraph, null, cancellationToken: cancellationToken);
        noise ??= (NoiseSource ?? ((n, s) => SpeechNoise.Gaussian(n, s)))(samples * _harmonics, 1);
        vocoder.SetInput<float>(Input(vocoder, ChatterboxVocoderGraph.MelInput), mel);
        vocoder.SetInput<float>(Input(vocoder, ChatterboxVocoderGraph.SinesInput), Sines(f0, _samplesPerFrame, _harmonics, SampleRate));
        vocoder.SetInput<float>(Input(vocoder, ChatterboxVocoderGraph.NoiseInput), noise);
        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = frames;
        vocoder.Run(run);
        int stftFrames = (samples / _hop) + 1;
        var spectrum = new float[stftFrames * _fftSize];
        vocoder.GetOutput<float>(ChatterboxVocoderGraph.FramesOutput, spectrum);
        var audio = OverlapAdd.Synthesize(spectrum, stftFrames, _fftSize, _hop, Window.Hann(_fftSize), _fftSize / 2);
        if (audio.Length > samples)
        {
            audio = audio[..samples];
        }

        for (int i = 0; i < audio.Length; i++)
        {
            audio[i] = Math.Clamp(audio[i], -0.99f, 0.99f);
        }

        return (audio, f0);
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
        _f0?.Dispose();
        _vocoder?.Dispose();
        _gate.Dispose();
    }

    // The cosine schedule 1 − cos(linspace(0, 1, n + 1) · π / 2) in float32.
    private static float[] TimeSpan(int steps)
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
    private static int[] Distances(int prompt, int count)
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

    private Voice LoadVoice(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        lock (_voices)
        {
            if (!_voices.TryGetValue(name, out var voice))
            {
                if (!Voices.Contains(name))
                {
                    throw new ArgumentException($"Unknown token2wav voice '{name}'; the model has {string.Join(", ", Voices)}.", nameof(name));
                }

                voice = new Voice(_model, $"{MiniCpmoToken2WavAdapter.VoicePrefix}{name}/", _layers, _upLayers, _blocks, _steps);
                _voices[name] = voice;
            }

            return voice;
        }
    }

    /// <summary>A voice's prompt cache: the small parts read once, the estimator's keys and values read per evaluation from the attachment.</summary>
    private sealed class Voice
    {
        private readonly IWeightSource _estimatorKv;
        private readonly float[] _estimatorConv;
        private readonly float[][] _layerCaches;
        private readonly int _blocks;
        private readonly int _steps;
        private float[]? _scratch;

        public Voice(TaskModel model, string prefix, int layers, int upLayers, int blocks, int steps)
        {
            const int heads = MiniCpmoToken2WavGraphs.Heads;
            const int width = 2 * MiniCpmoToken2WavGraphs.HeadDim;
            _blocks = blocks;
            _steps = steps;
            var component = model.Description.Component(MiniCpmoToken2WavAdapter.VocoderRole);
            IWeightSource Source(string part) => model.Definition.Attachments[component.Attachments[prefix + part]];
            Speaker = Floats(Source(MiniCpmoToken2WavAdapter.SpeakerPart));
            ConformerConv = Floats(Source(MiniCpmoToken2WavAdapter.ConformerConvPart));
            _estimatorConv = Floats(Source(MiniCpmoToken2WavAdapter.EstimatorConvPart));
            var kv = Floats(Source(MiniCpmoToken2WavAdapter.ConformerKvPart));
            int doubled = kv.Length / ((layers + upLayers) * heads * width);
            PromptTokens = doubled / 2;
            _layerCaches = new float[layers + upLayers][];
            for (int l = 0; l < _layerCaches.Length; l++)
            {
                // Token-rate layers hold their P rows twice ([cache, cache]); the frame-rate layers hold 2P rows.
                int rows = l < layers ? PromptTokens : doubled;
                var cache = new float[heads * rows * width];
                for (int h = 0; h < heads; h++)
                {
                    for (int r = 0; r < rows; r++)
                    {
                        kv.AsSpan((((((l * heads) + h) * doubled) + r) * width), width).CopyTo(cache.AsSpan(((r * heads) + h) * width));
                    }
                }

                _layerCaches[l] = cache;
            }

            _estimatorKv = Source(MiniCpmoToken2WavAdapter.EstimatorKvPart);
            PromptFrames = (int)(_estimatorKv.ByteLength / sizeof(float) / (2L * steps * blocks * heads * width));
            if (PromptFrames != 2 * PromptTokens || _estimatorConv.Length != 2 * steps * blocks * 2 * 2 * MiniCpmoToken2WavGraphs.Hidden)
            {
                throw new InvalidDataException($"The token2wav voice '{prefix}' does not fit the model: {PromptTokens} prompt tokens, {PromptFrames} cached frames for {steps} steps of {blocks} blocks.");
            }
        }

        public float[] Speaker { get; }

        public float[] ConformerConv { get; }

        public int PromptTokens { get; }

        public int PromptFrames { get; }

        public int BlockCacheLength => MiniCpmoToken2WavGraphs.Heads * PromptFrames * 2 * MiniCpmoToken2WavGraphs.HeadDim;

        public float[] LayerCache(int layer) => _layerCaches[layer];

        /// <summary>Reads the keys | values [C, heads, 128] (stored [heads, C, 128]) and the convolution rows [2, 1024] of a block at a step for the conditional (0) or unconditional (1) evaluation.</summary>
        public void ReadBlockCache(int batch, int step, int block, float[] kv, float[] conv)
        {
            const int heads = MiniCpmoToken2WavGraphs.Heads;
            const int width = 2 * MiniCpmoToken2WavGraphs.HeadDim;
            long index = (((long)batch * _steps) + step) * _blocks + block;
            var stored = _scratch ??= new float[kv.Length];
            _estimatorKv.Read(index * kv.Length * sizeof(float), MemoryMarshal.AsBytes(stored.AsSpan()));
            for (int h = 0; h < heads; h++)
            {
                for (int r = 0; r < PromptFrames; r++)
                {
                    stored.AsSpan(((h * PromptFrames) + r) * width, width).CopyTo(kv.AsSpan(((r * heads) + h) * width));
                }
            }

            _estimatorConv.AsSpan((int)(index * conv.Length), conv.Length).CopyTo(conv);
        }

        private static float[] Floats(IWeightSource source)
        {
            var values = new float[source.ByteLength / sizeof(float)];
            source.Read(0, MemoryMarshal.AsBytes(values.AsSpan()));
            return values;
        }
    }
}
