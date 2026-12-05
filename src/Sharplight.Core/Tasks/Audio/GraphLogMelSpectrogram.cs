using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;

namespace Sharplight.Audio;

/// <summary>
/// The log-mel front end of <see cref="LogMelSpectrogram"/> as a graph on the model's devices (<see cref="AudioFeatureExtraction.Graph"/>):
/// framing, window, <see cref="StandardOps.Dft"/>, power (or magnitude), mel filter bank MatMul and the logarithm run in passes of
/// <see cref="FramesPerPass"/> frames; the parts that need the whole recording run on the host afterwards
/// (<see cref="LogMelSpectrogram.Finish"/>: Whisper's dynamic-range clamp against the recording's peak, the affine rescale, NeMo's
/// per-channel normalization). Padding and pre-emphasis stay on the host too, written per pass straight into the pass's input.
/// </summary>
/// <remarks>
/// The graph's input is the padded signal of one pass as rows of one hop, <c>[FramesPerPass + k − 1, hop]</c> with k = ⌈fftSize / hop⌉:
/// frame f is rows f .. f + k − 1 joined and cut to fftSize, so frames come from slices and a concatenation without a gather table.
/// The graph compiles on the first <see cref="Extract"/>; one extraction runs at a time.
/// </remarks>
internal sealed class GraphLogMelSpectrogram : IAudioFeatureExtractor, IDisposable
{
    /// <summary>Frames per graph pass (static shapes; the last pass is zero-filled and its extra frames dropped).</summary>
    public const int FramesPerPass = 2048;

    /// <summary>The graph's name.</summary>
    public const string GraphName = "log_mel";

    private const string SignalInput = "signal";
    private const string MelOutput = "mel";

    private readonly Func<ComputeGraph, CompiledModel> _compile;
    private readonly LogMelSpectrogram _settings;
    private readonly int _hopRows;
    private readonly Lock _lock = new();
    private readonly RunParameters _run = new();
    private CompiledModel? _compiled;
    private float[]? _input;
    private float[]? _output;
    private bool _disposed;

    /// <summary>Creates the extractor; nothing compiles before the first <see cref="Extract"/>.</summary>
    /// <param name="model">The model whose devices run the graph.</param>
    /// <param name="settings">The host extractor of the same component (configuration, window, filter bank, padding, second pass).</param>
    public GraphLogMelSpectrogram(TaskModel model, LogMelSpectrogram settings)
        : this(graph => model.Compile(graph), settings)
    {
    }

    /// <summary>Creates the extractor over another compilation (tests: a graph compiled straight onto a device).</summary>
    /// <param name="compile">Compiles the graph of <see cref="Build"/>.</param>
    /// <param name="settings">The host extractor of the same component.</param>
    internal GraphLogMelSpectrogram(Func<ComputeGraph, CompiledModel> compile, LogMelSpectrogram settings)
    {
        _compile = compile;
        _settings = settings;
        _hopRows = (settings.FftSize + settings.HopLength - 1) / settings.HopLength;
    }

    /// <inheritdoc/>
    public int SampleRate => _settings.SampleRate;

    /// <inheritdoc/>
    public int HopLength => _settings.HopLength;

    /// <inheritdoc/>
    public int Channels => _settings.Channels;

    /// <summary>The compiled graph, compiling it on first use (for tests and measurements).</summary>
    internal CompiledModel Compiled
    {
        get
        {
            lock (_lock)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                return _compiled ??= _compile(Build(_settings, _hopRows));
            }
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Each pass's input is written straight from <paramref name="samples"/> (<see cref="LogMelSpectrogram.PadSignal(ReadOnlySpan{float}, long, Span{float})"/>),
    /// and the host work of one pass overlaps the device's run of the other: the next pass's input is written while the device runs
    /// this one, and this pass's output is copied into the features while the device runs the next (#1651).
    /// </remarks>
    public AudioFeatures Extract(ReadOnlySpan<float> samples)
    {
        int length = _settings.PaddedLength(samples.Length);
        int frames = _settings.FrameCount(length);
        int channels = Channels;
        int hop = HopLength;
        var owner = _settings.Pool.Rent<float>(channels * frames);
        try
        {
            var values = owner.Span;
            lock (_lock)
            {
                var compiled = Compiled;
                _input ??= new float[(FramesPerPass + _hopRows - 1) * hop];
                _output ??= new float[FramesPerPass * channels];
                var input = compiled.Graph.Inputs.Single(v => v.Input!.Name == SignalInput);
                if (frames > 0)
                {
                    _settings.PadSignal(samples, 0, _input);
                    compiled.SetInput<float>(input, _input);
                    compiled.Run(_run);
                }

                for (int first = 0; first < frames; first += FramesPerPass)
                {
                    int next = first + FramesPerPass;
                    if (next < frames)
                    {
                        // While the device runs this pass (SetInput waits for it, so the next input goes in after GetOutput).
                        _settings.PadSignal(samples, (long)next * hop, _input);
                    }

                    compiled.GetOutput<float>(MelOutput, _output);
                    if (next < frames)
                    {
                        compiled.SetInput<float>(input, _input);
                        compiled.Run(_run);
                    }

                    // The output is channel-major [channels, FramesPerPass]: one contiguous copy per channel.
                    int count = Math.Min(FramesPerPass, frames - first);
                    for (int m = 0; m < channels; m++)
                    {
                        _output.AsSpan(m * FramesPerPass, count).CopyTo(values.Slice((m * frames) + first, count));
                    }
                }
            }

            _settings.Finish(values, frames);
            return new AudioFeatures(owner, channels, frames);
        }
        catch
        {
            owner.Dispose();
            throw;
        }
    }

    /// <summary>Releases the compiled graph.</summary>
    public void Dispose()
    {
        lock (_lock)
        {
            _disposed = true;
            _compiled?.Dispose();
            _compiled = null;
        }
    }

    /// <summary>
    /// The graph of one pass: input <c>signal</c> f32 [<see cref="FramesPerPass"/> + k − 1, hop], output <c>mel</c> f32
    /// [melBins, <see cref="FramesPerPass"/>] (the logarithm, or the mel energies with <c>logBase</c> none).
    /// </summary>
    /// <param name="s">The extractor settings.</param>
    /// <param name="hopRows">k = ⌈fftSize / hop⌉.</param>
    internal static ComputeGraph Build(LogMelSpectrogram s, int hopRows)
    {
        int fft = s.FftSize;
        int hop = s.HopLength;
        int bins = s.Bins;
        var b = new GraphBuilder(GraphName, _ => null);
        var signal = b.Input(SignalInput, InputRole.Other, DataType.F32, new Shape(FramesPerPass + hopRows - 1, hop));
        var parts = new Value[hopRows];
        for (int j = 0; j < hopRows; j++)
        {
            parts[j] = b.Slice(signal, 0, j, FramesPerPass);
        }

        var frames = hopRows == 1 ? parts[0] : b.Concat(1, parts);
        if (hopRows * hop != fft)
        {
            frames = b.Slice(frames, 1, 0, fft);
        }

        var window = new float[fft];
        for (int i = 0; i < fft; i++)
        {
            window[i] = (float)s.Window[i];
        }

        frames = b.Mul(frames, b.Constant("log_mel.window", DataType.F32, new Shape(fft), Bytes(window)));
        var spectrum = b.Emit1("Dft", [b.Reshape(frames, FramesPerPass, fft, 1)], Attributes.From(("length", (long)fft), ("out_bins", (long)bins)));
        var filters = s.Filters.ToArray();
        Value mel;
        if (s.Magnitude)
        {
            var real = b.Slice(spectrum, 2, 0, 1);
            var imaginary = b.Slice(spectrum, 2, 1, 1);
            var power = b.Reshape(b.Add(b.Mul(real, real), b.Mul(imaginary, imaginary)), FramesPerPass, bins);
            power = b.Unary("Sqrt", s.MagnitudeGuard != 0 ? b.Scale(power, 1f, (float)s.MagnitudeGuard) : power);
            mel = b.MatMul(power, b.Constant("log_mel.filters", DataType.F32, new Shape(s.Channels, bins), Bytes(filters)));
        }
        else
        {
            // The power re² + im² folds into the filter bank MatMul (#884): one dense square of the interleaved [re, im] pairs and a filter
            // bank with every column twice, instead of two strided slices, two strided products and an Add (larger than the Dft itself).
            var paired = new float[filters.Length * 2];
            for (int i = 0; i < filters.Length; i++)
            {
                paired[2 * i] = filters[i];
                paired[(2 * i) + 1] = filters[i];
            }

            var squares = b.Reshape(b.Mul(spectrum, spectrum), FramesPerPass, 2 * bins);
            mel = b.MatMul(squares, b.Constant("log_mel.filters", DataType.F32, new Shape(s.Channels, 2 * bins), Bytes(paired)));
        }

        var (linear, log10, floor, guard) = s.Logarithm;
        if (!linear)
        {
            mel = guard > 0
                ? b.Scale(mel, 1f, (float)guard)
                : b.Emit1("Clip", [mel], Attributes.From(("min", (float)floor), ("max", float.PositiveInfinity)));
            mel = b.Unary("Log", mel);
            if (log10)
            {
                mel = b.Scale(mel, (float)(1 / Math.Log(10)));
            }
        }

        // Channel-major, as the features are: the host copies rows instead of transposing (#1651).
        b.Output(MelOutput, b.Contiguous(b.Permute(mel, 1, 0)));
        return b.Build();
    }

    private static byte[] Bytes(float[] values)
    {
        var bytes = new byte[values.Length * sizeof(float)];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return bytes;
    }
}
