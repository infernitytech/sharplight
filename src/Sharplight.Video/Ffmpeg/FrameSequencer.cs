namespace Sharplight.Video.Ffmpeg;

/// <summary>
/// Numbers decoded frames and, with a target frame rate, resamples them: each output slot <c>start + k / rate</c> shows the last frame
/// whose presentation time is at or before it (frames are repeated or dropped). Ownership of pooled frames (#1514): the consumer may dispose
/// an emitted frame at once (on another thread), so a frame's pixels are never read after its buffer was handed on. A frame's emissions
/// wait in <c>_pending</c> until the next one is known: an earlier emission of the same frame gets a pooled copy made before any hand-off,
/// and only the frame's last emission hands on the original buffer (in <see cref="Drop"/>, when the frame is replaced or done). A frame
/// that is never emitted is disposed here.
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
    private VideoFrame? _pending;
    private int _pendingIndex;
    private TimeSpan _pendingTimestamp;
    private int _count;

    /// <param name="rate">The output frame rate, or <see langword="null"/> to pass every frame through.</param>
    /// <param name="start">The time of the first output slot in seconds.</param>
    /// <param name="limit">The most frames to emit.</param>
    /// <param name="emit">Receives the numbered frames; it owns each one and may dispose it right away.</param>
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

    /// <summary>Accepts the next decoded frame; the sequencer owns it from here on.</summary>
    /// <param name="frame">The converted frame (its index and timestamp are replaced). The same instance may be added several times in a row
    /// (repeated <see cref="VideoDecodeOptions.FrameIndices"/> picks); its last emission gets the original buffer.</param>
    /// <param name="time">Its presentation time in seconds.</param>
    public void Add(VideoFrame frame, double time)
    {
        if (_previous is not null && !ReferenceEquals(_previous, frame))
        {
            if (_rate is not null)
            {
                // Slots before this frame show the previous one.
                EmitSlotsBefore(time, _previous);
            }

            Drop(_previous);
        }

        if (_rate is null)
        {
            Emit(frame, time);
        }
        else
        {
            // Before the first frame, the slots before it show this one.
            EmitSlotsBefore(time, frame);
        }

        _previous = frame;
    }

    /// <summary>Fills the slots up to the end of the last frame and hands on (or disposes) the frame still held.</summary>
    /// <param name="end">Where the last frame stops showing, in seconds.</param>
    public void Finish(double end)
    {
        if (_previous is not null)
        {
            if (_rate is not null)
            {
                EmitSlotsBefore(end, _previous);
            }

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

        if (_pending is not null)
        {
            // A repeat: the earlier emission gets a copy while this sequencer still owns the original.
            _emit(VideoFrame.Create(_pendingIndex, _pendingTimestamp, frame.Width, frame.Height, frame.Format, _pool.RentCopy(frame.Data.Span)));
        }

        _pending = frame;
        _pendingIndex = _count;
        _pendingTimestamp = TimeSpan.FromSeconds(Math.Max(0, time));
        _count++;
    }

    // Hands a frame that was replaced or is done to its last emission, or disposes it when it was never emitted.
    private void Drop(VideoFrame frame)
    {
        if (ReferenceEquals(frame, _pending))
        {
            _pending = null;
            _emit(frame with { Index = _pendingIndex, Timestamp = _pendingTimestamp });
        }
        else
        {
            frame.Dispose();
        }
    }
}
