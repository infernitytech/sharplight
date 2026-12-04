using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// Qwen2.5-Omni's token2wav (<see cref="Qwen25OmniToken2WavAdapter"/>) as a decode-only <see cref="IAudioCodec"/>: the talker's codec codes (one codebook,
/// 50 per second) to 24 kHz audio in a voice of the release's <c>spk_dict.pt</c>, as <c>Qwen2_5OmniToken2WavModel.forward</c> runs it: from Gaussian noise
/// [2 · codes, 80], <c>RungeKutta4ODESolver</c> (the 3/8 rule, four evaluations per step) over the swayed time points
/// (<c>t + sway · (cos(πt / 2) − 1 + t)</c> of <c>linspace(0, 1, 10)</c>) of the guided velocity <c>c + (c − u) · 0.5</c>, both halves in one DiT pass; then
/// BigVGAN over the mel. The voice's ECAPA-TDNN conditions (of its reference mel, and of zeros for the unconditional half) are computed once per voice.
/// One request runs at a time.
/// </summary>
internal sealed class Qwen25OmniToken2Wav : IAudioCodec
{
    /// <summary>The voice transformers' <c>generate</c> speaks in by default.</summary>
    public const string DefaultVoice = "Chelsie";

    /// <summary>Mel frames of context on each side of a BigVGAN window (longer mels than <see cref="Qwen25OmniToken2WavAdapter.MaxVocoderFrames"/>).</summary>
    public const int VocoderContextFrames = 64;

    private readonly TaskModel _model;
    private readonly int _melBins;
    private readonly int _repeats;
    private readonly int _blockSize;
    private readonly (int Back, int Ahead)[] _variants;
    private readonly int _steps;
    private readonly float _guidance;
    private readonly float _sway;
    private readonly int _conditionWidth;
    private readonly int _speakerEmbedding;
    private readonly int _maxFrames;
    private readonly int _samplesPerFrame;
    private readonly int[] _rates;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly Dictionary<string, float[]> _conditions = new(StringComparer.Ordinal);
    private CompiledModel? _speaker;
    private CompiledModel? _dit;
    private CompiledModel? _vocoder;
    private bool _disposed;

    /// <summary>Creates the client; nothing is compiled until the first request.</summary>
    /// <param name="model">A loaded token2wav model.</param>
    public Qwen25OmniToken2Wav(TaskModel model)
    {
        _model = model;
        var flow = model.Description.Component(Qwen25OmniToken2WavAdapter.FlowRole);
        _melBins = flow.ConfigValue("melBins", 80);
        _repeats = flow.ConfigValue("repeats", 2);
        _blockSize = flow.ConfigValue("blockSize", 24);
        _variants = [.. flow.ConfigValue("variants", "0,0").Split(';').Select(v => v.Split(',')).Select(v => (int.Parse(v[0], System.Globalization.CultureInfo.InvariantCulture),
            int.Parse(v[1], System.Globalization.CultureInfo.InvariantCulture)))];
        _steps = flow.ConfigValue("steps", 10);
        _guidance = (float)flow.ConfigValue("guidance", 0.5);
        _sway = (float)flow.ConfigValue("sway", -1.0);
        _conditionWidth = flow.ConfigValue("conditionWidth", 192);
        _speakerEmbedding = flow.ConfigValue("speakerEmbedding", 128);
        _maxFrames = flow.ConfigValue("maxFrames", Qwen25OmniToken2WavAdapter.MaxFrames);
        var vocoder = model.Description.Component(Qwen25OmniToken2WavAdapter.VocoderRole);
        _samplesPerFrame = vocoder.ConfigValue("samplesPerFrame", 240);
        _rates = [.. vocoder.ConfigValue("rates", "5,3,2,2,2,2").Split(',').Select(v => int.Parse(v, System.Globalization.CultureInfo.InvariantCulture))];
        SampleRate = model.Description.ConfigValue(AudioCodecGraphs.SampleRateKey, 24000);
        CodebookSize = model.Description.ConfigValue(AudioCodecGraphs.CodebookSizeKey, 8193);
        Voices = [.. flow.Attachments.Keys
            .Where(k => k.EndsWith("/" + Qwen25OmniToken2WavAdapter.ConditionPart, StringComparison.Ordinal))
            .Select(k => k[Qwen25OmniToken2WavAdapter.VoicePrefix.Length..^(Qwen25OmniToken2WavAdapter.ConditionPart.Length + 1)])
            .Order(StringComparer.Ordinal)];
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public int SampleRate { get; }

    /// <inheritdoc/>
    public int SamplesPerFrame => _repeats * _samplesPerFrame;

    /// <inheritdoc/>
    public double FrameRate => (double)SampleRate / SamplesPerFrame;

    /// <inheritdoc/>
    public int CodebookCount => 1;

    /// <inheritdoc/>
    public int DefaultCodebooks => 1;

    /// <inheritdoc/>
    public int CodebookSize { get; }

    /// <summary>The voices of <c>spk_dict.pt</c> (Chelsie and Ethan for the releases).</summary>
    public IReadOnlyList<string> Voices { get; }

    /// <summary>The flow's time points (10: nine RK4 steps of four DiT passes each).</summary>
    public int FlowSteps => _steps;

    /// <summary>The mel frames per code (2).</summary>
    public int FramesPerCode => _repeats;

    /// <summary>The DiT's attention block in mel frames (24).</summary>
    public int BlockSize => _blockSize;

    /// <summary>The mel bins (80).</summary>
    public int MelBins => _melBins;

    /// <summary>Replaces the source of the flow's standard-normal starting noise (<c>count</c> values, <c>stream</c> 0).</summary>
    public Func<int, int, float[]>? NoiseSource { get; set; }

    /// <summary>Whether <paramref name="model"/> is a Qwen2.5-Omni token2wav model.</summary>
    /// <param name="model">A loaded model.</param>
    public static bool Handles(TaskModel model) => model.Definition.Architecture == Qwen25OmniToken2WavAdapter.Architecture;

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is not null ? null : serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : null;
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: the codes come from Qwen2.5-Omni's talker; there is no codec encoder.</exception>
    public Task<CodecCodes> EncodeAsync(AudioBuffer audio, AudioCodecOptions? options = null, CancellationToken cancellationToken = default)
        => throw new NotSupportedException("Qwen2.5-Omni's token2wav only decodes the talker's codes; the release has no codec encoder.");

    /// <inheritdoc/>
    public async Task<AudioBuffer> DecodeAsync(CodecCodes codes, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Codebooks != 1)
        {
            throw new ArgumentException($"token2wav decodes one codebook of talker codes, got {codes.Codebooks}.", nameof(codes));
        }

        var tokens = codes.Codebook(0).ToArray();
        string voice = Voices.Contains(DefaultVoice) ? DefaultVoice : Voices[0];
        return await BackgroundCompute.RunAsync(_gate, () => Decode(tokens, voice, cancellationToken), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>The audio of talker codes in a voice (the caller serializes calls).</summary>
    /// <param name="codes">The codes (the talker's, without its end token).</param>
    /// <param name="voice">The voice.</param>
    /// <param name="cancellationToken">Stops between DiT passes.</param>
    public AudioBuffer Decode(int[] codes, string voice = DefaultVoice, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Length == 0)
        {
            return new AudioBuffer(Array.Empty<float>(), SampleRate);
        }

        var mel = Mel(codes, voice, null, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        return AudioBuffer.CopyOf(Vocode(mel, cancellationToken), SampleRate, 1, _model.BufferPool);
    }

    /// <summary>
    /// The voice's two condition rows [2, speaker embedding + x-vector]: the ECAPA-TDNN output of its reference mel and its x-vector, then the ECAPA-TDNN output
    /// of zeros of the same length and zeros (the unconditional half).
    /// </summary>
    /// <param name="voice">The voice.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the speaker encoder.</param>
    public float[] Conditions(string voice = DefaultVoice, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(voice);
        lock (_conditions)
        {
            if (_conditions.TryGetValue(voice, out var cached))
            {
                return cached;
            }
        }

        if (!Voices.Contains(voice))
        {
            throw new ArgumentException($"Unknown Qwen2.5-Omni voice '{voice}'; the model has {string.Join(", ", Voices)}.", nameof(voice));
        }

        var flow = _model.Description.Component(Qwen25OmniToken2WavAdapter.FlowRole);
        float[] Part(string part) => Floats(_model.Definition.Attachments[flow.Attachments[$"{Qwen25OmniToken2WavAdapter.VoicePrefix}{voice}/{part}"]]);
        var condition = Part(Qwen25OmniToken2WavAdapter.ConditionPart);
        var reference = Part(Qwen25OmniToken2WavAdapter.ReferenceMelPart);
        if (condition.Length != _conditionWidth || reference.Length % _melBins != 0)
        {
            throw new InvalidDataException($"The voice '{voice}' does not fit the model: x-vector of {condition.Length} (expected {_conditionWidth}), reference mel of {reference.Length} values.");
        }

        int width = _speakerEmbedding + _conditionWidth;
        var rows = new float[2 * width];
        SpeakerEmbedding(reference, cancellationToken).CopyTo(rows, 0);
        condition.CopyTo(rows, _speakerEmbedding);
        SpeakerEmbedding(new float[reference.Length], cancellationToken).CopyTo(rows, width);
        lock (_conditions)
        {
            _conditions[voice] = rows;
        }

        return rows;
    }

    /// <summary>The ECAPA-TDNN embedding of mel frames [frames, 80].</summary>
    /// <param name="mel">The frames.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the speaker encoder.</param>
    public float[] SpeakerEmbedding(float[] mel, CancellationToken cancellationToken = default)
    {
        int frames = mel.Length / _melBins;
        if (frames is 0 or > Qwen25OmniToken2WavAdapter.MaxReferenceFrames)
        {
            throw new ArgumentException($"A reference mel of {frames} frames is outside 1 … {Qwen25OmniToken2WavAdapter.MaxReferenceFrames}.", nameof(mel));
        }

        var encoder = _speaker ??= _model.CompileComponent(Qwen25OmniToken2WavAdapter.SpeakerRole, EcapaTdnnGraph.GraphName, null, cancellationToken: cancellationToken);
        encoder.SetInput<float>(Input(encoder, EcapaTdnnGraph.FeaturesInput), mel);
        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = frames;
        encoder.Run(run);
        var embedding = new float[_speakerEmbedding];
        encoder.GetOutput<float>(EcapaTdnnGraph.EmbeddingOutput, embedding);
        return embedding;
    }

    /// <summary>One DiT pass: the conditional and the unconditional velocity [frames, 80] of the sample <paramref name="x"/> at time <paramref name="t"/>.</summary>
    /// <param name="x">The sample [frames, 80], frames = codes · 2.</param>
    /// <param name="codes">The codes.</param>
    /// <param name="conditions">The voice's condition rows (<see cref="Conditions"/>).</param>
    /// <param name="t">The flow time.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the DiT.</param>
    /// <param name="firstFrame">The frame of the sample's first row in the whole mel (a window of a streamed decode: its rotary positions continue from there; a
    /// multiple of the block size, so the attention blocks are the whole mel's).</param>
    public (float[] Conditional, float[] Unconditional) Velocity(float[] x, int[] codes, float[] conditions, float t, CancellationToken cancellationToken = default,
        int firstFrame = 0)
    {
        int frames = codes.Length * _repeats;
        if (x.Length != frames * _melBins)
        {
            throw new ArgumentException($"The sample has {x.Length} values, {frames * _melBins} are needed for {codes.Length} codes.", nameof(x));
        }

        var dit = _dit ??= _model.CompileComponent(Qwen25OmniToken2WavAdapter.FlowRole, Qwen25OmniToken2WavGraphs.DitGraph, null, cancellationToken: cancellationToken);
        int rows = 2 * frames;
        var sample = new float[rows * _melBins];
        x.CopyTo(sample, 0);
        x.CopyTo(sample, x.Length);
        var rowCodes = new int[rows];
        var halves = new int[rows];
        var positions = new int[rows];
        for (int r = 0; r < rows; r++)
        {
            int frame = r % frames;
            halves[r] = r / frames;
            positions[r] = firstFrame + frame;
            rowCodes[r] = r < frames ? codes[frame / _repeats] : 0;
        }

        dit.SetInput<float>(Input(dit, Qwen25OmniToken2WavGraphs.SampleInput), sample);
        dit.SetInput<int>(Input(dit, Qwen25OmniToken2WavGraphs.CodesInput), rowCodes);
        dit.SetInput<float>(Input(dit, Qwen25OmniToken2WavGraphs.ConditionsInput), conditions);
        dit.SetInput<int>(Input(dit, Qwen25OmniToken2WavGraphs.HalvesInput), halves);
        dit.SetInput<int>(Input(dit, Qwen25OmniToken2WavGraphs.PositionsInput), positions);
        dit.SetInput<float>(Input(dit, Qwen25OmniToken2WavGraphs.TimeInput), [t]);
        foreach (var (back, ahead) in _variants)
        {
            dit.SetInput<int>(Input(dit, Qwen25OmniToken2WavGraphs.SpansInput(back, ahead)), Spans(frames, back, ahead));
        }

        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = rows;
        dit.Run(run);
        var velocity = new float[rows * _melBins];
        dit.GetOutput<float>(Qwen25OmniToken2WavGraphs.VelocityOutput, velocity);
        return (velocity[..x.Length], velocity[x.Length..]);
    }

    /// <summary>The mel [2 · codes, 80] (time-major) of talker codes in a voice, from the given starting noise (or the noise source's).</summary>
    /// <param name="codes">The codes.</param>
    /// <param name="voice">The voice.</param>
    /// <param name="noise">The starting noise [2 · codes, 80], or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Stops between DiT passes.</param>
    public float[] Mel(int[] codes, string voice = DefaultVoice, float[]? noise = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codes);
        int frames = codes.Length * _repeats;
        if (codes.Length == 0 || frames > _maxFrames)
        {
            throw new ArgumentException($"token2wav generates 1 … {_maxFrames / _repeats} codes at once, got {codes.Length}.", nameof(codes));
        }

        if (codes.Any(c => c < 0 || c >= CodebookSize))
        {
            throw new ArgumentException($"A code is outside 0 … {CodebookSize - 1}.", nameof(codes));
        }

        var conditions = Conditions(voice, cancellationToken);
        int count = frames * _melBins;
        var x = noise ?? (NoiseSource ?? ((n, s) => SpeechNoise.Gaussian(n, s)))(count, 0);
        if (x.Length != count)
        {
            throw new ArgumentException($"The flow noise has {x.Length} values, {count} are needed.", nameof(noise));
        }

        return Integrate(codes, conditions, (float[])x.Clone(), 0, cancellationToken);
    }

    /// <summary>The flow from the noise <paramref name="x"/> (integrated in place) over a window of codes that starts at mel frame <paramref name="firstFrame"/>.</summary>
    private float[] Integrate(int[] codes, float[] conditions, float[] x, int firstFrame, CancellationToken cancellationToken)
    {
        int count = x.Length;
        float[] Field(float t, float[] value)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var (c, u) = Velocity(value, codes, conditions, t, cancellationToken, firstFrame);
            for (int i = 0; i < c.Length; i++)
            {
                c[i] += (c[i] - u[i]) * _guidance;
            }

            return c;
        }

        // RungeKutta4ODESolver.integrate: the 3/8 rule between consecutive time points, in float32 as torch.
        const float third = 1f / 3f;
        const float twoThirds = 2f / 3f;
        var times = TimePoints(_steps, _sway);
        var probe = new float[count];
        for (int s = 0; s + 1 < times.Length; s++)
        {
            float t0 = times[s];
            float t1 = times[s + 1];
            float dt = t1 - t0;
            var k1 = Field(t0, x);
            for (int i = 0; i < count; i++)
            {
                probe[i] = x[i] + (dt * k1[i] * third);
            }

            var k2 = Field(t0 + (dt * third), probe);
            for (int i = 0; i < count; i++)
            {
                probe[i] = x[i] + (dt * (k2[i] - (k1[i] * third)));
            }

            var k3 = Field(t0 + (dt * twoThirds), probe);
            for (int i = 0; i < count; i++)
            {
                probe[i] = x[i] + (dt * (k1[i] - k2[i] + k3[i]));
            }

            var k4 = Field(t1, probe);
            for (int i = 0; i < count; i++)
            {
                x[i] += (k1[i] + (3 * (k2[i] + k3[i])) + k4[i]) * dt / 8;
            }
        }

        return x;
    }

    /// <summary>
    /// The audio of the talker's codes as they arrive (<see cref="Qwen25OmniToken2WavStream"/>: the flow over windows of DiT blocks, BigVGAN over the new mel),
    /// in chunks of about a second; holds the model for the whole stream.
    /// </summary>
    /// <param name="codes">The codes (the talker's, without its end token).</param>
    /// <param name="voice">The voice.</param>
    /// <param name="cancellationToken">Stops between DiT passes.</param>
    public async IAsyncEnumerable<AudioBuffer> DecodeStreamingAsync(IAsyncEnumerable<int> codes, string voice = DefaultVoice,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codes);
        ObjectDisposedException.ThrowIf(_disposed, this);
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var stream = await Task.Run(() => new Qwen25OmniToken2WavStream(this, voice, cancellationToken), cancellationToken).ConfigureAwait(false);
            await foreach (int code in codes.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                stream.Add(code);
                if (stream.Ready)
                {
                    var samples = await Task.Run(() => stream.Next(false, cancellationToken), cancellationToken).ConfigureAwait(false);
                    if (samples.Length > 0)
                    {
                        yield return AudioBuffer.CopyOf(samples, SampleRate, 1, _model.BufferPool);
                    }
                }
            }

            if (stream.Codes > 0)
            {
                var rest = await Task.Run(() => stream.Next(true, cancellationToken), cancellationToken).ConfigureAwait(false);
                if (rest.Length > 0)
                {
                    yield return AudioBuffer.CopyOf(rest, SampleRate, 1, _model.BufferPool);
                }
            }
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>The mel a streamed decode computes (<see cref="Qwen25OmniToken2WavStream"/>, codes arriving one by one), to compare with <see cref="Mel"/>.</summary>
    /// <param name="codes">The codes.</param>
    /// <param name="voice">The voice.</param>
    /// <param name="cancellationToken">Stops between DiT passes.</param>
    internal float[] StreamedMel(int[] codes, string voice = DefaultVoice, CancellationToken cancellationToken = default)
    {
        var stream = new Qwen25OmniToken2WavStream(this, voice, cancellationToken);
        foreach (int code in codes)
        {
            stream.Add(code);
            if (stream.Ready)
            {
                stream.Next(false, cancellationToken);
            }
        }

        stream.Next(true, cancellationToken);
        return stream.Mel.ToArray();
    }

    /// <summary>The flow over one window of a streamed decode: codes of mel frames [firstFrame, firstFrame + 2 · codes) from their starting noise.</summary>
    internal float[] Window(int[] codes, float[] conditions, float[] noise, int firstFrame, CancellationToken cancellationToken)
    {
        if (firstFrame % _blockSize != 0 || noise.Length != codes.Length * _repeats * _melBins || codes.Length * _repeats > _maxFrames)
        {
            throw new ArgumentException($"A window starts at a block ({firstFrame} frames), has noise for its frames and at most {_maxFrames} frames.", nameof(codes));
        }

        return Integrate(codes, conditions, noise, firstFrame, cancellationToken);
    }

    /// <summary>The flow's starting noise for a mel of <paramref name="frames"/> frames (the noise source's, as <see cref="Mel"/> takes it).</summary>
    internal float[] StartingNoise(int frames) => (NoiseSource ?? ((n, s) => SpeechNoise.Gaussian(n, s)))(frames * _melBins, 0);

    /// <summary>BigVGAN over a mel [frames, 80] (time-major): the waveform [frames · 240], clamped to ±1. Mels longer than one pass go in overlapping windows.</summary>
    /// <param name="mel">The mel frames.</param>
    /// <param name="cancellationToken">Stops between windows.</param>
    public float[] Vocode(float[] mel, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(mel);
        int frames = mel.Length / _melBins;
        int max = Qwen25OmniToken2WavAdapter.MaxVocoderFrames;
        if (frames <= max)
        {
            return VocodeWindow(mel, frames, cancellationToken);
        }

        var audio = new float[frames * _samplesPerFrame];
        int step = max - (2 * VocoderContextFrames);
        for (int start = 0; start < frames; start += step)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int from = Math.Max(0, start - VocoderContextFrames);
            int to = Math.Min(frames, start + step + VocoderContextFrames);
            var window = VocodeWindow(mel[(from * _melBins)..(to * _melBins)], to - from, cancellationToken);
            int keep = Math.Min(step, frames - start);
            window.AsSpan((start - from) * _samplesPerFrame, keep * _samplesPerFrame).CopyTo(audio.AsSpan(start * _samplesPerFrame));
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
        _speaker?.Dispose();
        _dit?.Dispose();
        _vocoder?.Dispose();
        _gate.Dispose();
    }

    /// <summary>
    /// DiT.sample's time points: <c>linspace(0, 1, n)</c> (torch's two-sided form) plus <c>sway · (cos(π/2 · t) − 1 + t)</c>, in float32.
    /// </summary>
    /// <param name="steps">The number of points.</param>
    /// <param name="sway">The sway coefficient.</param>
    internal static float[] TimePoints(int steps, float sway)
    {
        var times = new float[steps];
        float step = 1f / (steps - 1);
        int halfway = steps / 2;
        for (int i = 0; i < steps; i++)
        {
            float t = i < halfway ? step * i : 1f - (step * (steps - i - 1));
            times[i] = t + (sway * (MathF.Cos((float)(Math.PI / 2) * t) - 1f + t));
        }

        return times;
    }

    // The attention spans of one variant [rows, 2]: a row sees the frames of its block, `back` blocks before and `ahead` blocks after, within its half.
    private int[] Spans(int frames, int back, int ahead)
    {
        var spans = new int[2 * 2 * frames];
        for (int r = 0; r < 2 * frames; r++)
        {
            int half = r / frames;
            int block = (r % frames) / _blockSize;
            int first = Math.Max(0, block - back) * _blockSize;
            int end = Math.Min(frames, (block + ahead + 1) * _blockSize);
            spans[2 * r] = (half * frames) + first;
            spans[(2 * r) + 1] = end - first;
        }

        return spans;
    }

    private float[] VocodeWindow(float[] mel, int frames, CancellationToken cancellationToken)
    {
        var vocoder = _vocoder ??= _model.CompileComponent(Qwen25OmniToken2WavAdapter.VocoderRole, Qwen25OmniToken2WavGraphs.VocoderGraph, null, cancellationToken: cancellationToken);
        var edges = new int[2 * _rates.Length];
        long length = frames;
        for (int s = 0; s < _rates.Length; s++)
        {
            length *= _rates[s];
            edges[2 * s] = (int)(length - 1);
            edges[(2 * s) + 1] = (int)((2 * length) - 1);
        }

        vocoder.SetInput<float>(Input(vocoder, Qwen25OmniToken2WavGraphs.MelInput), mel);
        vocoder.SetInput<int>(Input(vocoder, Qwen25OmniToken2WavGraphs.EdgesInput), edges);
        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = frames;
        vocoder.Run(run);
        var audio = new float[frames * _samplesPerFrame];
        vocoder.GetOutput<float>(Qwen25OmniToken2WavGraphs.AudioOutput, audio);
        return audio;
    }

    private static float[] Floats(IWeightSource source)
    {
        var bytes = new byte[source.ByteLength];
        source.Read(0, bytes);
        return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
    }

    private static Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.First(v => v.Input!.Name == name);
}
