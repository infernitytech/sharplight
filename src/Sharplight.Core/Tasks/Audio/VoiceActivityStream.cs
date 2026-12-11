using Sharplight.Tasks;

namespace Sharplight.Audio;

/// <summary>
/// The <see cref="IVoiceActivityStream"/> of the built-in detector (#2873): a frame window of the model's context samples followed by one frame, filled
/// piece by piece; a full window runs the detector's step graph with this stream's recurrent state, and its last context samples open the next window
/// (the reference streaming loop of silero-vad). Audio at another rate passes a <see cref="StreamingAudioResampler"/> first.
/// </summary>
internal sealed class VoiceActivityStream : IVoiceActivityStream
{
    private readonly VoiceActivityDetectorClient _detector;
    private readonly StreamingAudioResampler? _resampler;
    private readonly int _context;
    private readonly float[] _window;
    private readonly float[] _state;
    private float[] _resampled = [];
    private int _filled;
    private bool _disposed;

    public VoiceActivityStream(VoiceActivityDetectorClient detector, int sampleRate)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        _detector = detector;
        SampleRate = sampleRate;
        FrameSamples = detector.FrameSamples;
        FrameDuration = TimeSpan.FromSeconds((double)FrameSamples / detector.SampleRate);
        _context = detector.ContextSamples;
        _window = new float[_context + FrameSamples];
        _state = new float[detector.StateLength];
        _resampler = sampleRate == detector.SampleRate ? null : new StreamingAudioResampler(sampleRate, detector.SampleRate);
    }

    public int SampleRate { get; }

    public int FrameSamples { get; }

    public TimeSpan FrameDuration { get; }

    public long FrameCount { get; private set; }

    public int GetFrameCount(int samples)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(samples);
        return (_filled + (_resampler?.OutputFor(samples) ?? samples)) / FrameSamples;
    }

    public int Push(ReadOnlySpan<float> samples, Span<float> probabilities, CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        if (probabilities.Length < GetFrameCount(samples.Length))
        {
            throw new ArgumentException($"{samples.Length} samples complete {GetFrameCount(samples.Length)} frames; the span holds {probabilities.Length}.", nameof(probabilities));
        }

        _detector.Gate.Wait(cancellationToken);
        try
        {
            return PushUnlocked(samples, probabilities, cancellationToken);
        }
        finally
        {
            _detector.Gate.Release();
        }
    }

    public PooledBuffer<float> Push(ReadOnlySpan<float> samples, CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        var result = _detector.BufferPool.Rent<float>(GetFrameCount(samples.Length));
        try
        {
            Push(samples, result.Span, cancellationToken);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    public Task<PooledBuffer<float>> ProcessAsync(ReadOnlyMemory<float> samples, CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        return BackgroundCompute.RunAsync(_detector.Gate, () =>
        {
            var result = _detector.BufferPool.Rent<float>(GetFrameCount(samples.Length));
            try
            {
                PushUnlocked(samples.Span, result.Span, cancellationToken);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }, cancellationToken);
    }

    public PooledBuffer<float> Flush(CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        int resampled = _resampler?.FlushLength ?? 0;
        var result = _detector.BufferPool.Rent<float>((_filled + resampled + FrameSamples - 1) / FrameSamples);
        try
        {
            _detector.Gate.Wait(cancellationToken);
            try
            {
                FlushUnlocked(result.Span, cancellationToken);
            }
            finally
            {
                _detector.Gate.Release();
            }

            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    public void Reset()
    {
        _resampler?.Reset();
        _filled = 0;
        FrameCount = 0;
        Array.Clear(_state);
        Array.Clear(_window);
    }

    public void Dispose()
        => _disposed = true;

    /// <summary>Analyzes the next samples; the caller holds the detector's gate and passes room for <see cref="GetFrameCount"/> probabilities.</summary>
    internal int PushUnlocked(ReadOnlySpan<float> samples, Span<float> probabilities, CancellationToken cancellationToken)
    {
        if (_resampler is null)
        {
            return Feed(samples, probabilities, cancellationToken);
        }

        EnsureResampled(_resampler.MaxOutput(samples.Length));
        int count = _resampler.Push(samples, _resampled);
        return Feed(_resampled.AsSpan(0, count), probabilities, cancellationToken);
    }

    /// <summary>Ends the audio (see <see cref="Flush"/>); the caller holds the detector's gate and passes room for the remaining probabilities.</summary>
    internal int FlushUnlocked(Span<float> probabilities, CancellationToken cancellationToken)
    {
        int written = 0;
        if (_resampler is not null)
        {
            EnsureResampled(_resampler.FlushLength);
            int count = _resampler.Flush(_resampled);
            written = Feed(_resampled.AsSpan(0, count), probabilities, cancellationToken);
        }

        if (_filled > 0)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Array.Clear(_window, _context + _filled, FrameSamples - _filled);
            probabilities[written++] = _detector.RunFrame(_window, _state);
        }

        Reset();
        return written;
    }

    private int Feed(ReadOnlySpan<float> samples, Span<float> probabilities, CancellationToken cancellationToken)
    {
        int written = 0;
        while (!samples.IsEmpty)
        {
            int take = Math.Min(samples.Length, FrameSamples - _filled);
            samples[..take].CopyTo(_window.AsSpan(_context + _filled));
            samples = samples[take..];
            _filled += take;
            if (_filled < FrameSamples)
            {
                break;
            }

            cancellationToken.ThrowIfCancellationRequested();
            probabilities[written++] = _detector.RunFrame(_window, _state);
            FrameCount++;
            // The last context samples of this window precede the next frame.
            Array.Copy(_window, FrameSamples, _window, 0, _context);
            _filled = 0;
        }

        return written;
    }

    private void EnsureResampled(int length)
    {
        if (_resampled.Length < length)
        {
            _resampled = new float[Math.Max(length, _resampled.Length * 2)];
        }
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ObjectDisposedException.ThrowIf(_detector.IsDisposed, _detector);
    }
}
