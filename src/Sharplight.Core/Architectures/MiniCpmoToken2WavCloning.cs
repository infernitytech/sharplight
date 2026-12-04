using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// Takes a token2wav voice from a recording, as Step-Audio2's <c>Token2wav.set_stream_cache</c> does (<c>_prepare_prompt</c>, then
/// <c>flow.setup_cache</c>): the recording's S3 speech tokens (25 Hz) and CAM++ x-vector at 16 kHz and its Matcha mel at 24 kHz
/// (<see cref="S3SpeechEncoders"/>), the mel replicate-padded or cut to two frames per token; then the prompt pass of the flow
/// (<see cref="MiniCpmoToken2WavPromptGraphs"/>): the encoder over the tokens followed by their first three as the lookahead, and the voice's number of
/// cosine-scheduled Euler steps of the guided estimator over the prompt's frames (cond = the prompt mel; the unconditional pass with zero mean, speaker
/// and cond), each evaluation keeping its keys, values and convolution rows. The result is a <see cref="MiniCpmoToken2WavVoice"/> in memory.
/// Not thread-safe; nothing is compiled until first use.
/// </summary>
internal sealed class MiniCpmoToken2WavCloning : IDisposable
{
    private const int MelBins = MiniCpmoToken2WavGraphs.MelBins;
    private const int RowWidth = MiniCpmoToken2WavGraphs.Heads * 2 * MiniCpmoToken2WavGraphs.HeadDim;
    private readonly TaskModel _model;
    private readonly int _layers;
    private readonly int _upLayers;
    private readonly int _lookahead;
    private readonly int _blocks;
    private readonly int _steps;
    private readonly float _guidance;
    private S3SpeechEncoders? _encoders;
    private CompiledModel? _encoder;
    private CompiledModel? _estimator;

    /// <summary>Creates the cloning path of a token2wav model.</summary>
    /// <param name="model">The model (with the cloning components).</param>
    /// <param name="layers">Conformer layers at the token rate.</param>
    /// <param name="upLayers">Conformer layers at the frame rate.</param>
    /// <param name="lookahead">The pre-lookahead tokens.</param>
    /// <param name="blocks">Estimator blocks.</param>
    /// <param name="steps">Euler steps.</param>
    /// <param name="guidance">The classifier-free guidance rate.</param>
    public MiniCpmoToken2WavCloning(TaskModel model, int layers, int upLayers, int lookahead, int blocks, int steps, float guidance)
    {
        _model = model;
        _layers = layers;
        _upLayers = upLayers;
        _lookahead = lookahead;
        _blocks = blocks;
        _steps = steps;
        _guidance = guidance;
    }

    /// <summary>Whether <paramref name="model"/> has the S3 tokenizer and CAM++ (imported with <c>speech_tokenizer_v2_25hz.onnx</c> and <c>campplus.onnx</c>).</summary>
    /// <param name="model">A loaded token2wav model.</param>
    public static bool Supports(TaskModel model) => S3SpeechEncoders.Supports(model);

    /// <summary>
    /// <c>_prepare_prompt</c>: the speech tokens, x-vector [192] and prompt mel [2 · tokens, 80] (time-major) of a recording. The recording is mixed
    /// down and resampled to 16 kHz (tokens, x-vector) and 24 kHz (mel).
    /// </summary>
    /// <param name="recording">The recording (at most <see cref="MiniCpmoToken2WavAdapter.MaxPromptSeconds"/> s).</param>
    /// <param name="cancellationToken">Stops between stages.</param>
    /// <exception cref="ArgumentException">The recording is too long or too short.</exception>
    public (int[] Tokens, float[] XVector, float[] Mel) Prepare(AudioBuffer recording, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(recording);
        var encoders = _encoders ??= new S3SpeechEncoders(_model);
        using var monoAudio = recording.ToMono();
        var mono = monoAudio.Samples;
        var ref16 = Resample16(recording);

        var tokens = encoders.SpeechTokens(ref16, maxTokens: null, cancellationToken);
        if (tokens.Length < 2)
        {
            throw new ArgumentException("The recording is too short to take a voice from (it needs at least two speech tokens, 80 ms).", nameof(recording));
        }

        cancellationToken.ThrowIfCancellationRequested();
        var xvector = encoders.XVector(ref16, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        var ref24 = AudioResampler.Resample(mono.Span, 1, recording.SampleRate, 24000);
        var mel = encoders.PromptMel(ref24, out int frames);
        return (tokens, xvector, Fit(mel, frames, 2 * tokens.Length));
    }

    /// <summary>The S3 speech tokens (25 Hz) of a recording mixed down and resampled to 16 kHz.</summary>
    /// <param name="audio">The audio (at most <see cref="MiniCpmoToken2WavAdapter.MaxPromptSeconds"/> s).</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the tokenizer.</param>
    public int[] SpeechTokens(AudioBuffer audio, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        var encoders = _encoders ??= new S3SpeechEncoders(_model);
        var ref16 = Resample16(audio);
        return encoders.SpeechTokens(ref16, maxTokens: null, cancellationToken);
    }

    /// <summary>
    /// <c>flow.setup_cache</c>: the voice of prompt tokens, an x-vector and the prompt mel, starting the flow from <paramref name="noise"/>; also the
    /// encoder's mean over the prompt and the prompt pass's mel (both [2P, 80], time-major).
    /// </summary>
    /// <param name="tokens">The prompt's speech tokens (2 … <see cref="MiniCpmoToken2WavAdapter.MaxPromptTokens"/>).</param>
    /// <param name="xvector">The CAM++ x-vector [192].</param>
    /// <param name="mel">The prompt mel [2P, 80].</param>
    /// <param name="noise">The flow's starting noise [2P, 80].</param>
    /// <param name="cancellationToken">Stops between the flow's steps.</param>
    public (MiniCpmoToken2WavVoice Voice, float[] Mu, float[] Mel) Build(int[] tokens, float[] xvector, float[] mel, float[] noise, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        ArgumentNullException.ThrowIfNull(xvector);
        ArgumentNullException.ThrowIfNull(mel);
        ArgumentNullException.ThrowIfNull(noise);
        int prompt = tokens.Length;
        if (prompt is < 2 or > MiniCpmoToken2WavAdapter.MaxPromptTokens)
        {
            throw new ArgumentException($"A voice takes between 2 and {MiniCpmoToken2WavAdapter.MaxPromptTokens} prompt tokens, got {prompt}.", nameof(tokens));
        }

        int frames = 2 * prompt;
        if (mel.Length != frames * MelBins || noise.Length != frames * MelBins)
        {
            throw new ArgumentException($"The prompt mel and the noise need {frames} frames of {MelBins} for {prompt} tokens.", nameof(mel));
        }

        var (mu, speaker, lookaheadCache, upsampleCache, layerCaches) = Encode(tokens, xvector, cancellationToken);
        var blockKv = new float[2 * _steps * _blocks][];
        var blockConv = new float[2 * _steps * _blocks * 4 * MiniCpmoToken2WavGraphs.Hidden];
        var x = (float[])noise.Clone();
        var zeros = new float[mu.Length];
        var noSpeaker = new float[speaker.Length];
        var span = MiniCpmoToken2Wav.TimeSpan(_steps);
        float t = span[0];
        float dt = span[1] - span[0];
        float conditionalWeight = (float)(1.0 + _guidance);
        for (int step = 1; step <= _steps; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var conditioned = Estimate(0, step - 1, x, mu, speaker, mel, t, blockKv, blockConv, cancellationToken);
            var unconditioned = Estimate(1, step - 1, x, zeros, noSpeaker, zeros, t, blockKv, blockConv, cancellationToken);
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

        var voice = new MiniCpmoToken2WavVoice((float[])xvector.Clone(), lookaheadCache, upsampleCache, layerCaches, blockKv, blockConv, prompt, _blocks, _steps);
        return (voice, mu, x);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _encoders?.Dispose();
        _encoder?.Dispose();
        _estimator?.Dispose();
    }

    /// <summary>The prompt mel cut or replicate-padded (the last frame repeated) to <paramref name="target"/> frames.</summary>
    /// <param name="mel">The mel [frames, 80].</param>
    /// <param name="frames">Its frames.</param>
    /// <param name="target">The frames wanted.</param>
    internal static float[] Fit(float[] mel, int frames, int target)
    {
        var result = new float[target * MelBins];
        int kept = Math.Min(frames, target);
        mel.AsSpan(0, kept * MelBins).CopyTo(result);
        for (int f = kept; f < target && kept > 0; f++)
        {
            mel.AsSpan((kept - 1) * MelBins, MelBins).CopyTo(result.AsSpan(f * MelBins));
        }

        return result;
    }

    // Mixed down and resampled to 16 kHz, at most the tokenizer's 30 s window.
    private static float[] Resample16(AudioBuffer audio)
    {
        using var mono = audio.ToMono();
        var ref16 = AudioResampler.Resample(mono.Samples.Span, 1, audio.SampleRate, 16000);
        if (ref16.Length > MiniCpmoToken2WavAdapter.MaxPromptSeconds * 16000)
        {
            throw new ArgumentException($"At most {MiniCpmoToken2WavAdapter.MaxPromptSeconds} s of audio are tokenized at once.", nameof(audio));
        }

        return ref16;
    }

    // The prompt encoder: mu, the speaker condition, the pre-lookahead / upsampled tails and every conformer layer's keys | values.
    private (float[] Mu, float[] Speaker, float[] Lookahead, float[] Upsample, float[][] Layers) Encode(int[] tokens, float[] xvector, CancellationToken cancellationToken)
    {
        var encoder = _encoder ??= _model.CompileComponent(MiniCpmoToken2WavAdapter.EncoderRole, MiniCpmoToken2WavPromptGraphs.EncodeGraph, null, cancellationToken: cancellationToken);
        int prompt = tokens.Length;
        var input = new int[prompt + _lookahead];
        tokens.CopyTo(input, 0);
        for (int i = 0; i < _lookahead; i++)
        {
            // Token2wav.set_stream_cache: torch.cat([prompt_tokens, prompt_tokens[:, :3]]).
            input[prompt + i] = tokens[i % prompt];
        }

        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.TokensInput), input);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.DistancesInput), MiniCpmoToken2Wav.Distances(0, prompt));
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.UpDistancesInput), MiniCpmoToken2Wav.Distances(0, 2 * prompt));
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.RowsInput), [.. Enumerable.Range(0, prompt)]);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.LookaheadTailInput), [prompt - 2, prompt - 1]);
        encoder.SetInput<int>(Input(encoder, MiniCpmoToken2WavGraphs.UpsampleTailInput), [.. Enumerable.Range((2 * prompt) - 4, 4)]);
        encoder.SetInput<float>(Input(encoder, MiniCpmoToken2WavGraphs.SpeakerInput), xvector);
        var run = new RunParameters();
        run.Symbols[MiniCpmoToken2WavGraphs.PromptSymbol] = prompt;
        encoder.Run(run);
        var mu = new float[2 * prompt * MelBins];
        var speaker = new float[MelBins];
        var lookahead = new float[2 * MiniCpmoToken2WavGraphs.Hidden];
        var upsample = new float[4 * MiniCpmoToken2WavGraphs.Hidden];
        encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.MuOutput, mu);
        encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.SpeakerOutput, speaker);
        encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.LookaheadCacheOutput, lookahead);
        encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.UpsampleCacheOutput, upsample);
        var layers = new float[_layers + _upLayers][];
        for (int l = 0; l < layers.Length; l++)
        {
            layers[l] = new float[(l < _layers ? prompt : 2 * prompt) * RowWidth];
            encoder.GetOutput<float>(MiniCpmoToken2WavGraphs.LayerCacheOutput(l), layers[l]);
        }

        return (mu, speaker, lookahead, upsample, layers);
    }

    // One prompt evaluation of the estimator; its keys, values and convolution rows go to the voice's slot of (batch, step).
    private float[] Estimate(int batch, int step, float[] x, float[] mu, float[] speaker, float[] cond, float t, float[][] blockKv, float[] blockConv,
        CancellationToken cancellationToken)
    {
        var estimator = _estimator ??= _model.CompileComponent(MiniCpmoToken2WavAdapter.EstimatorRole, MiniCpmoToken2WavPromptGraphs.EstimateGraph, null, cancellationToken: cancellationToken);
        int frames = x.Length / MelBins;
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.SampleInput), x);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.MeanInput), mu);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.ConditionSpeakerInput), speaker);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.CondInput), cond);
        estimator.SetInput<float>(Input(estimator, MiniCpmoToken2WavGraphs.TimeInput), [t]);
        estimator.SetInput<int>(Input(estimator, MiniCpmoToken2WavGraphs.ConvTailInput), [frames - 2, frames - 1]);
        var run = new RunParameters();
        run.Symbols[MiniCpmoToken2WavGraphs.FrameSymbol] = frames;
        estimator.Run(run);
        var velocity = new float[x.Length];
        estimator.GetOutput<float>(MiniCpmoToken2WavGraphs.VelocityOutput, velocity);
        int convLength = 4 * MiniCpmoToken2WavGraphs.Hidden;
        for (int i = 0; i < _blocks; i++)
        {
            int index = (((batch * _steps) + step) * _blocks) + i;
            var kv = new float[frames * RowWidth];
            estimator.GetOutput<float>(MiniCpmoToken2WavGraphs.BlockCacheOutput(i), kv);
            blockKv[index] = kv;
            estimator.GetOutput<float>(MiniCpmoToken2WavGraphs.BlockConvOutput(i), blockConv.AsSpan(index * convLength, convLength));
        }

        return velocity;
    }

    private static Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.First(v => v.Input!.Name == name);
}
