namespace Sharplight.Video.Ffmpeg;

/// <summary>
/// Numbers decoded frames and, with a target frame rate, resamples them: each output slot <c>start + k / rate</c> shows the last frame
/// whose presentation time is at or before it (frames are repeated or dropped). Ownership of pooled frames (#1514): the first emission of a frame hands
/// its buffer on, a repeat emits a pooled copy (each emitted frame is disposed on its own), and a frame that is never emitted is disposed here.
/// </summary>
internal sealed class FrameSequencer
{
    private const double Epsilon = 1e-6;
    private readonly double? _rate;
    private readonly double _start;
    private readonly int _limit;
    private readonly Action<VideoFrame> _emit;
    private readonly BufferPool _pool;
    private VideoFrame? _previous;
    private VideoFrame? _handed;
    private int _count;

    /// <param name="rate">The output frame rate, or <see langword="null"/> to pass every frame through.</param>
    /// <param name="start">The time of the first output slot in seconds.</param>
    /// <param name="limit">The most frames to emit.</param>
    /// <param name="emit">Receives the numbered frames; it owns each one.</param>
    /// <param name="pool">The pool of repeated frames' copies (<see langword="null"/>: <see cref="BufferPool.Shared"/>).</param>
    public FrameSequencer(double? rate, double start, int limit, Action<VideoFrame> emit, BufferPool? pool = null)
    {
        if (rate is double value && (!double.IsFinite(value) || value <= 0))
        {
            throw new ArgumentOutOfRangeException(nameof(rate), value, "The frame rate must be positive and finite.");
        }

        _rate = rate;
        _start = start;
        _limit = limit;
        _emit = emit;
        _pool = pool ?? BufferPool.Shared;
    }

    /// <summary>Whether the frame limit is reached.</summary>
    public bool IsFull => _count >= _limit;

    /// <summary>Accepts the next decoded frame.</summary>
    /// <param name="frame">The converted frame (its index and timestamp are replaced).</param>
    /// <param name="time">Its presentation time in seconds.</param>
    public void Add(VideoFrame frame, double time)
    {
        if (_rate is null)
        {
            Emit(frame, time);
            if (!ReferenceEquals(frame, _handed))
            {
                frame.Dispose();
            }

            return;
        }

        // Slots before this frame show the previous one (or, before the first frame, this one).
        EmitSlotsBefore(time, _previous ?? frame);
        if (_previous is not null && !ReferenceEquals(_previous, frame))
        {
            Drop(_previous);
        }

        _previous = frame;
    }

    /// <summary>Fills the slots up to the end of the last frame.</summary>
    /// <param name="end">Where the last frame stops showing, in seconds.</param>
    public void Finish(double end)
    {
        if (_rate is not null && _previous is not null)
        {
            EmitSlotsBefore(end, _previous);
            Drop(_previous);
            _previous = null;
        }
    }

    private void EmitSlotsBefore(double time, VideoFrame frame)
    {
        double rate = _rate!.Value;
        while (!IsFull)
        {
            double slot = _start + _count / rate;
            if (slot >= time - Epsilon)
            {
                return;
            }

            Emit(frame, slot);
        }
    }

    private void Emit(VideoFrame frame, double time)
    {
        if (IsFull)
        {
            return;
        }

        var timestamp = TimeSpan.FromSeconds(Math.Max(0, time));
        if (ReferenceEquals(frame, _handed))
        {
            // A repeat: the first emission owns the buffer, so this one gets a copy.
            _emit(VideoFrame.Create(_count, timestamp, frame.Width, frame.Height, frame.Format, _pool.RentCopy(frame.Data.Span)));
        }
        else
        {
            _emit(frame with { Index = _count, Timestamp = timestamp });
            _handed = frame;
        }

        _count++;
    }

    // Disposes a frame that was replaced or is done unless an emission owns its buffer.
    private void Drop(VideoFrame frame)
    {
        if (!ReferenceEquals(frame, _handed))
        {
            frame.Dispose();
        }
    }
}
