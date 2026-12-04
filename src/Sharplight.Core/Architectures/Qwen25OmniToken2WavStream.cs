namespace Sharplight.Architectures;

/// <summary>
/// A streamed token2wav decode (#1029): the talker's codes arrive one by one and the audio comes out in chunks. The flow runs over windows of whole DiT blocks:
/// each window keeps <see cref="ChunkBlocks"/> blocks of mel and is computed with up to <see cref="BackBlocks"/> blocks of the mel before it and
/// <see cref="AheadBlocks"/> blocks of codes after it as context (the DiT's attention reaches one block ahead and back per layer that looks there, its input
/// convolution ±30 frames), from the same starting noise per frame as a single pass (<see cref="Qwen25OmniToken2Wav.NoiseSource"/> must give a prefix of the
/// same values for a shorter count, as the Gaussian default does). Window edges still shift the mel slightly against a single pass, because the 36 DiT passes
/// of the solver compound the reach; docs/model-support.md section 45 has the measured difference. BigVGAN then vocodes the new mel frames with
/// <see cref="Qwen25OmniToken2Wav.VocoderContextFrames"/> of mel on each side, so an audio chunk waits for that much mel after it (or the end).
/// </summary>
internal sealed class Qwen25OmniToken2WavStream
{
    /// <summary>The DiT blocks of mel one window keeps (4 · 24 frames = 48 codes, 0.96 s).</summary>
    public const int ChunkBlocks = 4;

    /// <summary>The blocks of already computed mel a window starts with as context.</summary>
    public const int BackBlocks = 4;

    /// <summary>The blocks of codes after the kept ones a window sees as context (a window waits for them, or the end).</summary>
    public const int AheadBlocks = 2;

    private readonly Qwen25OmniToken2Wav _decoder;
    private readonly float[] _conditions;
    private readonly int _block;
    private readonly int _bins;
    private readonly List<int> _codes = [];
    private float[] _mel = new float[1024];
    private float[] _noise = [];
    private int _melFrames;
    private int _vocoded;

    /// <summary>Starts a stream.</summary>
    /// <param name="decoder">The token2wav model.</param>
    /// <param name="voice">The voice.</param>
    /// <param name="cancellationToken">Cancels the voice's condition computation.</param>
    public Qwen25OmniToken2WavStream(Qwen25OmniToken2Wav decoder, string voice, CancellationToken cancellationToken = default)
    {
        _decoder = decoder;
        _conditions = decoder.Conditions(voice, cancellationToken);
        _block = decoder.BlockSize;
        _bins = decoder.MelBins;
    }

    /// <summary>The mel computed so far [frames, 80] time-major.</summary>
    public ReadOnlySpan<float> Mel => _mel.AsSpan(0, _melFrames * _bins);

    /// <summary>The codes received so far.</summary>
    public int Codes => _codes.Count;

    /// <summary>Adds a code.</summary>
    /// <param name="code">A talker code (without the end codes).</param>
    public void Add(int code)
    {
        if (code < 0 || code >= _decoder.CodebookSize)
        {
            throw new ArgumentOutOfRangeException(nameof(code), code, $"A code is outside 0 … {_decoder.CodebookSize - 1}.");
        }

        _codes.Add(code);
    }

    /// <summary>Whether <see cref="Next"/> without <c>final</c> would produce audio now (a window has its look-ahead).</summary>
    public bool Ready => (_codes.Count * _decoder.FramesPerCode) - _melFrames >= (ChunkBlocks + AheadBlocks) * _block;

    /// <summary>
    /// Computes every window whose look-ahead has arrived (all of them when <paramref name="final"/>) and vocodes the new mel: the next audio samples (24 kHz),
    /// empty when there are none yet.
    /// </summary>
    /// <param name="final">No more codes come.</param>
    /// <param name="cancellationToken">Stops between DiT passes.</param>
    public float[] Next(bool final, CancellationToken cancellationToken = default)
    {
        int frames = _codes.Count * _decoder.FramesPerCode;
        int chunk = ChunkBlocks * _block;
        while (_melFrames < frames && (final || frames - _melFrames >= chunk + (AheadBlocks * _block)))
        {
            cancellationToken.ThrowIfCancellationRequested();
            int start = Math.Max(0, _melFrames - (BackBlocks * _block));
            int end = Math.Min(frames, _melFrames + chunk + (AheadBlocks * _block));
            bool last = end == frames && final;
            int keep = last ? end - _melFrames : chunk;
            var window = _decoder.Window([.. _codes.GetRange(start / _decoder.FramesPerCode, (end - start) / _decoder.FramesPerCode)], _conditions,
                Noise(start, end), start, cancellationToken);
            Append(window.AsSpan((_melFrames - start) * _bins, keep * _bins), keep);
        }

        int context = Qwen25OmniToken2Wav.VocoderContextFrames;
        int target = final ? _melFrames : _melFrames - context;
        if (target <= _vocoded)
        {
            return [];
        }

        int from = Math.Max(0, _vocoded - context);
        var audio = _decoder.Vocode(_mel[(from * _bins)..(_melFrames * _bins)], cancellationToken);
        int perFrame = audio.Length / (_melFrames - from);
        var samples = audio[((_vocoded - from) * perFrame)..((target - from) * perFrame)];
        _vocoded = target;
        return samples;
    }

    // The starting noise of frames [start, end) of the whole mel (the noise source's values for the longest mel so far, of which every shorter one is a prefix).
    private float[] Noise(int start, int end)
    {
        if (_noise.Length < end * _bins)
        {
            int frames = Math.Max(end, 2 * (_noise.Length / _bins));
            _noise = _decoder.StartingNoise(frames);
        }

        return _noise[(start * _bins)..(end * _bins)];
    }

    private void Append(ReadOnlySpan<float> frames, int count)
    {
        if (_mel.Length < (_melFrames + count) * _bins)
        {
            Array.Resize(ref _mel, Math.Max((_melFrames + count) * _bins, 2 * _mel.Length));
        }

        frames.CopyTo(_mel.AsSpan(_melFrames * _bins));
        _melFrames += count;
    }
}
