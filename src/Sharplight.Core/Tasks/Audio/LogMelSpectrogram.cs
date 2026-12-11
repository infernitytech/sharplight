using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Sharplight.Models;

namespace Sharplight.Audio;

/// <summary>
/// Log-mel spectrogram front end (feature-extractor <c>type</c> <c>log-mel</c>): optional pre-emphasis, a short-time Fourier transform with
/// a Hann window, the power spectrum, a mel filter bank, the logarithm with a floor or an additive guard, an optional dynamic-range clamp
/// and affine rescale, and an optional per-channel normalization. With Whisper's settings it computes
/// <c>(max(log10(max(mel, 1e-10)), peak − 8) + 4) / 4</c> over the recording plus 30 s of silence; with NeMo's (Parakeet, Canary)
/// <c>ln(mel + 2⁻²⁴)</c> of the pre-emphasized signal, each channel normalized to zero mean and unit variance over the recording.
/// </summary>
/// <remarks>
/// Component configuration (all lengths in samples): <c>sampleRate</c>, <c>fftSize</c>, <c>hopLength</c>, <c>melBins</c>, optional
/// <c>windowSize</c> (default fftSize; centered in the FFT frame), <c>periodicWindow</c> (default true; false: the symmetric window), <c>window</c>
/// (<c>hann</c> (default) or <c>hamming</c>: 0.54 − 0.46 cos),
/// <c>preemphasis</c> (coefficient a of y[n] = x[n] − a·x[n − 1], default 0), <c>preemphasisEdge</c>
/// (<c>none</c> (default): y[0] = x[0]; <c>reflect</c>: y[0] = x[0] − a·x[1], the reflect-padded filter of Coqui's speaker encoders), <c>center</c> (default true: frames are centered on multiples of the hop,
/// the signal is padded by fftSize / 2 on both sides), <c>padMode</c> (<c>reflect</c> (default) or <c>constant</c>),
/// <c>trailingPadding</c> (zeros appended to the recording, default 0), <c>dropLastFrame</c> (default false), <c>edgePadding</c> (samples padded on both sides
/// in <c>padMode</c> when frames are not centered, default 0), <c>logBase</c> (<c>10</c> (default), <c>e</c> or <c>none</c>: the mel energies themselves), <c>logFloor</c> (default 1e-10), <c>logGuard</c> (when positive, log(mel + guard) instead of the floor; default 0),
/// <c>dynamicRange</c> (clamp to the recording's peak minus this many log units; 0 = none, the default), <c>logPeak</c> (a fixed peak in log units instead of the recording's, Voxtral Realtime's global 1.5), <c>logOffset</c> and <c>logScale</c>
/// (result = (log + offset) · scale; defaults 0 and 1), <c>normalize</c> (<c>none</c> (default), <c>per-channel</c>: each channel minus its
/// mean over the frames, divided by its standard deviation (n − 1 denominator) plus <c>normalizeEpsilon</c>, default 1e-5, or <c>per-channel-mean</c>: each
/// channel minus its mean only, SpeechBrain's sentence-level <c>InputNormalization</c> without <c>std_norm</c>), <c>magnitude</c>
/// (default false: the power spectrum; true: its square root, torchaudio's <c>power=1</c>, as Vocos and F5-TTS use), <c>magnitudeGuard</c> (added to
/// the power before the square root, default 0; Matcha's mel adds 1e-9). The filter bank is the
/// attachment <see cref="ModelComponentAttachments.MelFilters"/>: little-endian f32 [melBins, fftSize / 2 + 1]; an optional
/// <see cref="ModelComponentAttachments.Window"/> attachment (f32 [windowSize]) replaces the computed window.
/// </remarks>
internal sealed class LogMelSpectrogram : IAudioFeatureExtractor
{
    /// <summary>The feature-extractor type this class implements.</summary>
    public const string Type = "log-mel";

    // Frames up to which Extract computes on the calling thread (~1.3 s at a 10 ms hop: live steps; longer stretches run in parallel).
    private const int SerialFrames = 128;

    private readonly int _fftSize;
    private readonly int _bins;
    private readonly bool _center;
    private readonly bool _reflect;
    private readonly int _trailingPadding;
    private readonly bool _dropLastFrame;
    private readonly bool _log10;
    private readonly bool _linear;
    private readonly int _edgePadding;
    private readonly double _magnitudeGuard;
    private readonly bool _preemphasisReflect;
    private readonly double _logFloor;
    private readonly double _logGuard;
    private readonly double _preemphasis;
    private readonly bool _normalizeChannels;
    private readonly bool _normalizeDeviation;
    private readonly double _normalizeEpsilon;
    private readonly double _dynamicRange;
    private readonly double? _logPeak;
    private readonly double _logOffset;
    private readonly double _logScale;
    private readonly double[] _window;
    private readonly float[] _filters;
    private readonly FourierTransform _transform;
    private readonly bool _magnitude;

    /// <summary>Creates the extractor from a feature-extractor component's configuration and filter bank.</summary>
    /// <param name="component">The component (configuration keys in the remarks).</param>
    /// <param name="filters">The <c>mel-filters</c> attachment bytes.</param>
    /// <param name="window">The <c>window</c> attachment bytes, or empty for the computed window.</param>
    /// <param name="pool">The pool of the feature values (the model's <see cref="BufferPool"/>), or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    /// <exception cref="InvalidDataException">The configuration, filter bank or window is inconsistent.</exception>
    public LogMelSpectrogram(ModelComponent component, ReadOnlySpan<byte> filters, ReadOnlySpan<byte> window = default, BufferPool? pool = null)
    {
        Pool = pool ?? BufferPool.Shared;
        SampleRate = component.ConfigValue("sampleRate", 0);
        _fftSize = component.ConfigValue("fftSize", 0);
        HopLength = component.ConfigValue("hopLength", 0);
        Channels = component.ConfigValue("melBins", 0);
        int windowSize = component.ConfigValue("windowSize", _fftSize);
        if (SampleRate <= 0 || _fftSize <= 0 || HopLength <= 0 || Channels <= 0 || windowSize <= 0 || windowSize > _fftSize)
        {
            throw new InvalidDataException($"log-mel feature extractor: sampleRate {SampleRate}, fftSize {_fftSize}, hopLength {HopLength}, "
                + $"melBins {Channels} and windowSize {windowSize} must be positive (windowSize at most fftSize).");
        }

        _bins = (_fftSize / 2) + 1;
        if (filters.Length != Channels * _bins * sizeof(float))
        {
            throw new InvalidDataException($"log-mel feature extractor: the filter bank has {filters.Length} bytes, expected [{Channels}, {_bins}] f32.");
        }

        _filters = new float[Channels * _bins];
        for (int i = 0; i < _filters.Length; i++)
        {
            _filters[i] = BinaryPrimitives.ReadSingleLittleEndian(filters[(i * sizeof(float))..]);
        }

        _center = component.ConfigValue("center", true);
        _reflect = component.ConfigValue("padMode", "reflect") switch
        {
            "reflect" => true,
            "constant" => false,
            var other => throw new InvalidDataException($"log-mel feature extractor: unknown padMode '{other}'."),
        };
        _trailingPadding = component.ConfigValue("trailingPadding", 0);
        _dropLastFrame = component.ConfigValue("dropLastFrame", false);
        string logBase = component.ConfigValue("logBase", "10");
        _log10 = logBase switch
        {
            "10" => true,
            "e" or "none" => false,
            var other => throw new InvalidDataException($"log-mel feature extractor: unknown logBase '{other}'."),
        };
        _linear = logBase == "none";
        _edgePadding = component.ConfigValue("edgePadding", 0);
        _magnitudeGuard = component.ConfigValue("magnitudeGuard", 0.0);
        _preemphasisReflect = component.ConfigValue("preemphasisEdge", "none") switch
        {
            "none" => false,
            "reflect" => true,
            var other => throw new InvalidDataException($"log-mel feature extractor: unknown preemphasisEdge '{other}'."),
        };
        _logFloor = component.ConfigValue("logFloor", 1e-10);
        _magnitude = component.ConfigValue("magnitude", false);
        _logGuard = component.ConfigValue("logGuard", 0.0);
        _preemphasis = component.ConfigValue("preemphasis", 0.0);
        (_normalizeChannels, _normalizeDeviation) = component.ConfigValue("normalize", "none") switch
        {
            "none" => (false, false),
            "per-channel" => (true, true),
            "per-channel-mean" => (true, false),
            var other => throw new InvalidDataException($"log-mel feature extractor: unknown normalize '{other}'."),
        };
        _normalizeEpsilon = component.ConfigValue("normalizeEpsilon", 1e-5);
        _dynamicRange = component.ConfigValue("dynamicRange", 0.0);
        _logPeak = component.ConfigValue("logPeak", double.NaN) is var logPeak && !double.IsNaN(logPeak) ? logPeak : null;
        _logOffset = component.ConfigValue("logOffset", 0.0);
        _logScale = component.ConfigValue("logScale", 1.0);
        _window = new double[_fftSize];
        int start = (_fftSize - windowSize) / 2;
        int period = component.ConfigValue("periodicWindow", true) ? windowSize : windowSize - 1;
        double a0 = component.ConfigValue("window", "hann") switch
        {
            "hann" => 0.5,
            "hamming" => 0.54,
            var other => throw new InvalidDataException($"log-mel feature extractor: unknown window '{other}'."),
        };
        if (!window.IsEmpty && window.Length != windowSize * sizeof(float))
        {
            throw new InvalidDataException($"log-mel feature extractor: the window has {window.Length} bytes, expected [{windowSize}] f32.");
        }

        for (int i = 0; i < windowSize; i++)
        {
            _window[start + i] = window.IsEmpty
                ? a0 - ((1 - a0) * Math.Cos(2 * Math.PI * i / period))
                : BinaryPrimitives.ReadSingleLittleEndian(window[(i * sizeof(float))..]);
        }

        _transform = new FourierTransform(_fftSize);
    }

    /// <inheritdoc/>
    public int SampleRate { get; }

    /// <inheritdoc/>
    public int HopLength { get; }

    /// <inheritdoc/>
    public int Channels { get; }

    /// <summary>The pool the feature values are rented from.</summary>
    internal BufferPool Pool { get; }

    /// <inheritdoc/>
    /// <remarks>
    /// The padded signal, the mel energies and the per-thread frame buffers are rented from <see cref="ArrayPool{T}.Shared"/> and returned
    /// before it returns; the features are rented from <see cref="Pool"/> (the caller disposes them).
    /// </remarks>
    public AudioFeatures Extract(ReadOnlySpan<float> samples)
    {
        int length = PaddedLength(samples.Length);
        double[] signal = ArrayPool<double>.Shared.Rent(length);
        double[]? mel = null;
        try
        {
            PadSignal(samples, signal.AsSpan(0, length));
            int frames = FrameCount(length);
            int count = Channels * frames;
            double[] energies = mel = ArrayPool<double>.Shared.Rent(count);
            ComputeFrames(signal, frames, energies);
            var features = Pool.Rent<float>(count);
            Normalize(mel.AsSpan(0, count), features.Span);
            if (_normalizeChannels)
            {
                NormalizeChannels(features.Span, frames);
            }

            return new AudioFeatures(features, Channels, frames);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(signal);
            if (mel is not null)
            {
                ArrayPool<double>.Shared.Return(mel);
            }
        }
    }

    /// <summary>The FFT size (frame length in samples).</summary>
    internal int FftSize => _fftSize;

    /// <summary>The one-sided frequency bins, fftSize / 2 + 1.</summary>
    internal int Bins => _bins;

    /// <summary>The analysis window over the whole FFT frame (zero outside a shorter window).</summary>
    internal ReadOnlySpan<double> Window => _window;

    /// <summary>The filter bank, f32 [melBins, bins].</summary>
    internal ReadOnlySpan<float> Filters => _filters;

    /// <summary>The magnitude (square root of the power plus <see cref="MagnitudeGuard"/>) instead of the power.</summary>
    internal bool Magnitude => _magnitude;

    /// <summary>Added to the power before the square root of <see cref="Magnitude"/>.</summary>
    internal double MagnitudeGuard => _magnitudeGuard;

    /// <summary>The logarithm: <c>10</c>, <c>e</c> or none (the mel energies themselves).</summary>
    internal (bool Linear, bool Log10, double Floor, double Guard) Logarithm => (_linear, _log10, _logFloor, _logGuard);

    /// <summary>The frames of a padded signal of <paramref name="length"/> samples (see <see cref="PadSignal(ReadOnlySpan{float}, Span{double})"/>).</summary>
    /// <param name="length">The padded signal's length.</param>
    internal int FrameCount(int length)
    {
        int frames = length < _fftSize ? 0 : 1 + ((length - _fftSize) / HopLength);
        return Math.Max(_dropLastFrame ? frames - 1 : frames, 0);
    }

    /// <summary>
    /// The second pass of a front end that computed the logarithms (or the linear mel energies) elsewhere (<see cref="GraphLogMelSpectrogram"/>):
    /// the dynamic-range clamp against the recording's peak, the affine rescale and the per-channel normalization, in place.
    /// </summary>
    /// <param name="values">Channel-major [<see cref="Channels"/>, frames] values after the logarithm.</param>
    /// <param name="frames">The frames.</param>
    internal void Finish(Span<float> values, int frames)
    {
        if (_dynamicRange > 0 || _logOffset != 0 || _logScale != 1)
        {
            double lowest = double.NegativeInfinity;
            if (_dynamicRange > 0)
            {
                lowest = (_logPeak ?? Peak(values)) - _dynamicRange;
            }

            Rescale(values, lowest, _logOffset, _logScale);
        }

        if (_normalizeChannels)
        {
            NormalizeChannels(values, frames);
        }
    }

    // Values from which Finish's passes spread over the thread pool (a 10 min recording has 80-128 × 60,000).
    private const int ParallelFinishValues = 1 << 18;

    // Values per parallel chunk of Rescale.
    private const int RescaleChunk = 1 << 16;

    // values[i] = (max(values[i], lowest) + offset) · scale in double, in parallel chunks for a long recording.
    private static unsafe void Rescale(Span<float> values, double lowest, double offset, double scale)
    {
        if (values.Length < ParallelFinishValues)
        {
            RescaleRange(values, lowest, offset, scale);
            return;
        }

        int length = values.Length;
        fixed (float* pointer = values)
        {
            nint start = (nint)pointer;
            Parallel.For(0, (length + RescaleChunk - 1) / RescaleChunk, chunk =>
            {
                int first = chunk * RescaleChunk;
                RescaleRange(new Span<float>((float*)start + first, Math.Min(RescaleChunk, length - first)), lowest, offset, scale);
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RescaleRange(Span<float> values, double lowest, double offset, double scale)
    {
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var vl = Vector256.Create(lowest);
            var vo = Vector256.Create(offset);
            var vs = Vector256.Create(scale);
            for (; i + Vector256<float>.Count <= values.Length; i += Vector256<float>.Count)
            {
                var target = values.Slice(i, Vector256<float>.Count);
                var v = Vector256.Create(target);
                var low = (Vector256.Max(Vector256.WidenLower(v), vl) + vo) * vs;
                var high = (Vector256.Max(Vector256.WidenUpper(v), vl) + vo) * vs;
                Vector256.Narrow(low, high).CopyTo(target);
            }
        }

        for (; i < values.Length; i++)
        {
            values[i] = (float)((Math.Max(values[i], lowest) + offset) * scale);
        }
    }

    // The largest value (NaN-free features: Math.Max's NaN rule never applies).
    private static double Peak(ReadOnlySpan<float> values)
    {
        float peak = float.NegativeInfinity;
        int i = 0;
        if (Vector256.IsHardwareAccelerated && values.Length >= Vector256<float>.Count)
        {
            var max = Vector256.Create(float.NegativeInfinity);
            for (; i + Vector256<float>.Count <= values.Length; i += Vector256<float>.Count)
            {
                max = Vector256.Max(max, Vector256.Create(values.Slice(i, Vector256<float>.Count)));
            }

            for (int k = 0; k < Vector256<float>.Count; k++)
            {
                peak = Math.Max(peak, max[k]);
            }
        }

        for (; i < values.Length; i++)
        {
            peak = Math.Max(peak, values[i]);
        }

        return peak;
    }

    /// <summary>The length of the padded signal of <paramref name="samples"/> samples (see <see cref="PadSignal(ReadOnlySpan{float}, Span{double})"/>).</summary>
    /// <param name="samples">The recording's samples.</param>
    internal int PaddedLength(int samples) => samples + _trailingPadding + (2 * (_center ? _fftSize / 2 : _edgePadding));

    /// <summary>
    /// Writes the recording with the trailing padding and, for centered frames, fftSize / 2 samples of padding on both sides into
    /// <paramref name="signal"/> (exactly <see cref="PaddedLength"/> values, all written).
    /// </summary>
    /// <param name="samples">The recording.</param>
    /// <param name="signal">Receives the padded signal.</param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void PadSignal(ReadOnlySpan<float> samples, Span<double> signal)
    {
        int margin = _center ? _fftSize / 2 : _edgePadding;
        int content = samples.Length + _trailingPadding;
        if (signal.Length != content + (2 * margin))
        {
            throw new ArgumentException($"The padded signal of {samples.Length} samples has {content + (2 * margin)} values, not {signal.Length}.", nameof(signal));
        }

        signal[..margin].Clear();
        signal[(margin + samples.Length)..].Clear();
        for (int i = 0; i < samples.Length; i++)
        {
            signal[margin + i] = samples[i];
        }

        if (_preemphasis != 0)
        {
            // Backwards, so every step still reads the original previous sample.
            for (int i = samples.Length - 1; i >= 1; i--)
            {
                signal[margin + i] -= _preemphasis * samples[i - 1];
            }

            if (_preemphasisReflect && samples.Length > 1)
            {
                signal[margin] -= _preemphasis * samples[1];
            }
        }

        if (!_reflect || margin == 0)
        {
            return;
        }

        for (int i = 1; i <= margin; i++)
        {
            signal[margin - i] = i < content ? signal[margin + i] : 0;
            signal[margin + content - 1 + i] = content - 1 - i >= 0 ? signal[margin + content - 1 - i] : 0;
        }
    }

    /// <summary>
    /// Writes values <paramref name="start"/> .. <paramref name="start"/> + destination length of the padded signal of
    /// <see cref="PadSignal(ReadOnlySpan{float}, Span{double})"/> as f32 (zero past its end), without the double signal of the whole
    /// recording: the same double arithmetic per value, so each value equals the cast of the whole signal's (#1651).
    /// </summary>
    /// <param name="samples">The recording.</param>
    /// <param name="start">The first padded-signal index to write.</param>
    /// <param name="destination">Receives the values.</param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void PadSignal(ReadOnlySpan<float> samples, long start, Span<float> destination)
    {
        int margin = _center ? _fftSize / 2 : _edgePadding;
        int n = samples.Length;
        long content = (long)n + _trailingPadding;
        long length = content + (2L * margin);
        int count = destination.Length;

        // Interior: the samples after the first, where y[q] = x[q] − a·x[q − 1] needs no edge rule.
        int lo = (int)Math.Clamp(margin + 1 - start, 0, count);
        int hi = (int)Math.Clamp(margin + n - start, lo, count);
        int zeroEnd = (int)Math.Clamp(margin + content - start, hi, count);
        int end = (int)Math.Clamp(length - start, zeroEnd, count);
        for (int j = 0; j < lo; j++)
        {
            destination[j] = PaddedValue(samples, start + j, margin, content, length);
        }

        if (hi > lo)
        {
            int q = (int)(start + lo - margin);
            var target = destination[lo..hi];
            if (_preemphasis == 0)
            {
                samples.Slice(q, target.Length).CopyTo(target);
            }
            else
            {
                PreEmphasize(samples.Slice(q - 1, target.Length + 1), _preemphasis, target);
            }
        }

        destination[hi..zeroEnd].Clear();
        for (int j = zeroEnd; j < end; j++)
        {
            destination[j] = PaddedValue(samples, start + j, margin, content, length);
        }

        destination[end..].Clear();
    }

    // target[i] = (float)(x[i + 1] − a·x[i]) in double (the operation order of the whole-signal PadSignal: no fused multiply-add).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PreEmphasize(ReadOnlySpan<float> x, double a, Span<float> target)
    {
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var va = Vector256.Create(a);
            for (; i + Vector256<float>.Count <= target.Length; i += Vector256<float>.Count)
            {
                var previous = Vector256.Create(x.Slice(i, Vector256<float>.Count));
                var current = Vector256.Create(x.Slice(i + 1, Vector256<float>.Count));
                var low = Vector256.Subtract(Vector256.WidenLower(current), Vector256.Multiply(va, Vector256.WidenLower(previous)));
                var high = Vector256.Subtract(Vector256.WidenUpper(current), Vector256.Multiply(va, Vector256.WidenUpper(previous)));
                Vector256.Narrow(low, high).CopyTo(target.Slice(i, Vector256<float>.Count));
            }
        }

        for (; i < target.Length; i++)
        {
            target[i] = (float)(x[i + 1] - (a * x[i]));
        }
    }

    // One value of the padded signal (index p), as the whole-signal PadSignal computes it.
    private float PaddedValue(ReadOnlySpan<float> samples, long p, int margin, long content, long length)
    {
        if (p < 0 || p >= length)
        {
            return 0;
        }

        long q = p - margin;
        if (q >= 0 && q < content)
        {
            return Emphasized(samples, q);
        }

        if (!_reflect)
        {
            return 0;
        }

        if (q < 0)
        {
            return -q < content ? Emphasized(samples, -q) : 0;
        }

        long mirrored = content - 1 - (q - content + 1);
        return mirrored >= 0 ? Emphasized(samples, mirrored) : 0;
    }

    // Sample q of the pre-emphasized recording (zero in the trailing padding).
    private float Emphasized(ReadOnlySpan<float> samples, long q)
    {
        if (q >= samples.Length)
        {
            return 0;
        }

        double value = samples[(int)q];
        if (_preemphasis != 0)
        {
            if (q > 0)
            {
                value -= _preemphasis * samples[(int)q - 1];
            }
            else if (_preemphasisReflect && samples.Length > 1)
            {
                value -= _preemphasis * samples[1];
            }
        }

        return (float)value;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ComputeFrame(double[] signal, int frame, int frames, double[] mel, FrameScratch scratch)
    {
        int offset = frame * HopLength;
        Span<double> input = scratch.Frame;
        Span<double> real = scratch.Real;
        Span<double> imaginary = scratch.Imaginary;
        Span<double> powers = scratch.Power;
        for (int i = 0; i < _fftSize; i++)
        {
            input[i] = signal[offset + i] * _window[i];
        }

        _transform.Forward(input, real, imaginary, scratch.Work);
        for (int k = 0; k < _bins; k++)
        {
            double power = (real[k] * real[k]) + (imaginary[k] * imaginary[k]);
            powers[k] = _magnitude ? Math.Sqrt(power + _magnitudeGuard) : power;
        }

        for (int m = 0; m < Channels; m++)
        {
            double sum = 0;
            var filter = _filters.AsSpan(m * _bins, _bins);
            for (int k = 0; k < _bins; k++)
            {
                sum += filter[k] * powers[k];
            }

            mel[(m * frames) + frame] = sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Normalize(Span<double> mel, Span<float> features)
    {
        double peak = double.NegativeInfinity;
        for (int i = 0; i < mel.Length; i++)
        {
            if (!_linear)
            {
                double value = _logGuard > 0 ? mel[i] + _logGuard : Math.Max(mel[i], _logFloor);
                mel[i] = _log10 ? Math.Log10(value) : Math.Log(value);
            }

            peak = Math.Max(peak, mel[i]);
        }

        double lowest = _dynamicRange > 0 ? (_logPeak ?? peak) - _dynamicRange : double.NegativeInfinity;
        for (int i = 0; i < mel.Length; i++)
        {
            features[i] = (float)((Math.Max(mel[i], lowest) + _logOffset) * _logScale);
        }
    }

    // Each channel to zero mean and unit standard deviation over the frames (sample variance, the epsilon added to the deviation), or to zero
    // mean only (per-channel-mean); the channels of a long recording in parallel (#1651: 48 -> ~5 ms for 10 min of NeMo features on a 16-core host).
    private unsafe void NormalizeChannels(Span<float> features, int frames)
    {
        int channels = Channels;
        if ((long)channels * frames < ParallelFinishValues)
        {
            for (int channel = 0; channel < channels; channel++)
            {
                NormalizeChannel(features.Slice(channel * frames, frames), _normalizeEpsilon, _normalizeDeviation);
            }

            return;
        }

        double epsilon = _normalizeEpsilon;
        bool deviation = _normalizeDeviation;
        fixed (float* values = features)
        {
            nint start = (nint)values;
            Parallel.For(0, channels, channel => NormalizeChannel(new Span<float>((float*)start + ((long)channel * frames), frames), epsilon, deviation));
        }
    }

    // One channel: the mean and the sum of squared deviations in double, then (v − mean) / (deviation + epsilon); without the deviation v − mean.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NormalizeChannel(Span<float> row, double epsilon, bool deviation)
    {
        int frames = row.Length;
        int i = 0;
        double mean = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var sum = Vector256<double>.Zero;
            for (; i + Vector256<float>.Count <= frames; i += Vector256<float>.Count)
            {
                var v = Vector256.Create(row.Slice(i, Vector256<float>.Count));
                sum += Vector256.WidenLower(v) + Vector256.WidenUpper(v);
            }

            mean = Vector256.Sum(sum);
        }

        for (; i < frames; i++)
        {
            mean += row[i];
        }

        mean /= Math.Max(frames, 1);
        double scale = deviation ? 1 / (Deviation(row, mean) + epsilon) : 1;
        i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var vm = Vector256.Create(mean);
            var vs = Vector256.Create(scale);
            for (; i + Vector256<float>.Count <= frames; i += Vector256<float>.Count)
            {
                var target = row.Slice(i, Vector256<float>.Count);
                var v = Vector256.Create(target);
                Vector256.Narrow((Vector256.WidenLower(v) - vm) * vs, (Vector256.WidenUpper(v) - vm) * vs).CopyTo(target);
            }
        }

        for (; i < frames; i++)
        {
            row[i] = (float)((row[i] - mean) * scale);
        }
    }

    // The channel's sample standard deviation around mean (n − 1 denominator), summed in double.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static double Deviation(ReadOnlySpan<float> row, double mean)
    {
        int frames = row.Length;
        double squares = 0;
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var vm = Vector256.Create(mean);
            var sum = Vector256<double>.Zero;
            for (; i + Vector256<float>.Count <= frames; i += Vector256<float>.Count)
            {
                var v = Vector256.Create(row.Slice(i, Vector256<float>.Count));
                var low = Vector256.WidenLower(v) - vm;
                var high = Vector256.WidenUpper(v) - vm;
                sum += (low * low) + (high * high);
            }

            squares = Vector256.Sum(sum);
        }

        for (; i < frames; i++)
        {
            squares += (row[i] - mean) * (row[i] - mean);
        }

        return Math.Sqrt(squares / Math.Max(frames - 1, 1));
    }

    // The mel energies of every frame: on this thread for a short stretch (a live step's frames; Parallel.For's per-call delegates, state and
    // per-worker scratch would cost more than the frames themselves, #1563), else in parallel with one scratch per worker.
    private void ComputeFrames(double[] signal, int frames, double[] energies)
    {
        if (frames <= SerialFrames)
        {
            var scratch = new FrameScratch(_fftSize);
            try
            {
                for (int frame = 0; frame < frames; frame++)
                {
                    ComputeFrame(signal, frame, frames, energies, scratch);
                }
            }
            finally
            {
                scratch.Return();
            }

            return;
        }

        Parallel.For(0, frames, () => new FrameScratch(_fftSize), (frame, _, scratch) =>
        {
            ComputeFrame(signal, frame, frames, energies, scratch);
            return scratch;
        }, static scratch => scratch.Return());
    }

    /// <summary>Per-thread work buffers of one frame, rented from <see cref="ArrayPool{T}.Shared"/> (one array, sliced) until <see cref="Return"/>.</summary>
    private sealed class FrameScratch
    {
        private readonly double[] _array;

        public FrameScratch(int size)
        {
            Size = size;
            _array = ArrayPool<double>.Shared.Rent((5 * size) + (size / 2) + 1);
        }

        public int Size { get; }

        public Span<double> Frame => _array.AsSpan(0, Size);

        public Span<double> Real => _array.AsSpan(Size, Size);

        public Span<double> Imaginary => _array.AsSpan(2 * Size, Size);

        public Span<double> Work => _array.AsSpan(3 * Size, 2 * Size);

        public Span<double> Power => _array.AsSpan(5 * Size, (Size / 2) + 1);

        public void Return() => ArrayPool<double>.Shared.Return(_array);
    }
}
