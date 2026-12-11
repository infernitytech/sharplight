using System.Runtime.CompilerServices;
using Sharplight.Audio;

namespace Sharplight.Native;

/// <summary>
/// What a <c>sharplight_vad_stream</c> handle stands for (#2873): an <see cref="IVoiceActivityStream"/> of a loaded voice activity model. It holds no lease on
/// the model, so it never holds an unload up: every push takes a lease (<see cref="NativeEngine.OnTask{TClient, T}"/>), and <see cref="NativeEngine.Release"/>
/// invalidates every stream of the model (<see cref="NativeModel.VadStreams"/>), which disposes the managed stream; later calls report
/// <see cref="NativeStatus.InvalidState"/>. A stream is not thread-safe: calls on one handle wait for each other.
/// </summary>
internal sealed class NativeVadStream
{
    private readonly Lock _gate = new();
    private IVoiceActivityDetector? _detector;
    private IVoiceActivityStream? _stream;
    private NativeVadStreamInfo _info;
    private bool _invalid;

    /// <summary>Creates the stream of <paramref name="model"/>, still without its managed stream (<see cref="Attach"/>).</summary>
    public NativeVadStream(NativeModel model)
    {
        Model = model;
    }

    /// <summary>The model whose detector it analyzes with.</summary>
    public NativeModel Model { get; }

    /// <summary>The engine's handle.</summary>
    public nint Engine => Model.Engine;

    /// <summary>Sets the managed stream once the model has made it; refused (and the stream disposed) when the model was unloaded meanwhile.</summary>
    public void Attach(IVoiceActivityDetector detector, IVoiceActivityStream stream)
    {
        lock (_gate)
        {
            if (_invalid)
            {
                stream.Dispose();
                throw new NativeApiException(NativeStatus.InvalidState, "The model was unloaded while the stream was created.");
            }

            _detector = detector;
            _stream = stream;
            _info = new NativeVadStreamInfo
            {
                StructSize = (uint)Unsafe.SizeOf<NativeVadStreamInfo>(),
                SampleRate = (uint)stream.SampleRate,
                DetectorSampleRate = (uint)detector.SampleRate,
                FrameSamples = (uint)stream.FrameSamples,
                FrameMs = stream.FrameDuration.TotalMilliseconds,
            };
        }
    }

    /// <summary>The stream's rates and frame length.</summary>
    public NativeVadStreamInfo Info
    {
        get
        {
            lock (_gate)
            {
                _ = Get();
                return _info;
            }
        }
    }

    /// <summary>The number of probabilities a push of <paramref name="samples"/> samples returns.</summary>
    public int GetFrameCount(int samples)
    {
        lock (_gate)
        {
            return Get().GetFrameCount(samples);
        }
    }

    /// <summary>Analyzes <paramref name="samples"/> on the caller's thread with <paramref name="detector"/> (the model's current one) and writes the probabilities.</summary>
    public int Push(IVoiceActivityDetector detector, ReadOnlySpan<float> samples, Span<float> probabilities, CancellationToken cancellationToken)
    {
        lock (_gate)
        {
            var stream = Get(detector);
            int needed = stream.GetFrameCount(samples.Length);
            if (probabilities.Length < needed)
            {
                throw NativeApiException.InvalidArgument(
                    $"capacity {probabilities.Length} is smaller than the {needed} probabilities this push returns (sharplight_vad_stream_frame_count).");
            }

            return stream.Push(samples, probabilities, cancellationToken);
        }
    }

    /// <summary>Ends the audio with <paramref name="detector"/> (the model's current one) and writes the last probabilities (two at most); the stream starts over.</summary>
    public int Flush(IVoiceActivityDetector detector, Span<float> probabilities, CancellationToken cancellationToken)
    {
        lock (_gate)
        {
            var stream = Get(detector);
            using var rest = stream.Flush(cancellationToken);
            if (probabilities.Length < rest.Length)
            {
                throw NativeApiException.InvalidArgument($"capacity {probabilities.Length} is smaller than the {rest.Length} probabilities of the flush (2 always suffice).");
            }

            rest.Span.CopyTo(probabilities);
            return rest.Length;
        }
    }

    /// <summary>Starts over (clears the detector's state and the buffered samples).</summary>
    public void Reset()
    {
        lock (_gate)
        {
            Get().Reset();
        }
    }

    /// <summary>Drops the stream for good (the model's unload or the handle's destruction); waits for a push running on it.</summary>
    public void Invalidate()
    {
        lock (_gate)
        {
            _invalid = true;
            _stream?.Dispose();
            _stream = null;
            _detector = null;
        }
    }

    private IVoiceActivityStream Get()
    {
        return _invalid || _stream is null
            ? throw new NativeApiException(NativeStatus.InvalidState, "The model was unloaded after the stream was created; load it and create the stream again (sharplight_vad_stream_create).")
            : _stream;
    }

    private IVoiceActivityStream Get(IVoiceActivityDetector detector)
    {
        var stream = Get();
        return ReferenceEquals(detector, _detector)
            ? stream
            : throw new NativeApiException(NativeStatus.InvalidState, "The model was reloaded after the stream was created; create the stream again (sharplight_vad_stream_create).");
    }
}
