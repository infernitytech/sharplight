namespace Sharplight.Distributed.Transport;

/// <summary>
/// A <see cref="ISegmentConnection.Receive"/> with a time limit that blocks no thread-pool thread (#386): the read runs on the calling
/// thread (or on a thread of its own for <see cref="ReceiveAsync"/>), and a timer closes the connection when the limit passes, which ends
/// the read. Used for handshakes, whose callers close the connection on a timeout anyway.
/// </summary>
internal static class TimedReceive
{
    private const int Waiting = 0;
    private const int Received = 1;
    private const int TimedOut = 2;

    /// <summary>Waits on the calling thread for the next frame, closing <paramref name="connection"/> if none arrives in time.</summary>
    /// <exception cref="TimeoutException">No frame arrived within <paramref name="timeout"/>; the connection is closed.</exception>
    /// <exception cref="IOException">The connection was closed or broke, or the frame is malformed.</exception>
    public static Frame Receive(ISegmentConnection connection, TimeSpan timeout)
    {
        int state = Waiting;
        using var timer = new Timer(_ =>
        {
            if (Interlocked.CompareExchange(ref state, TimedOut, Waiting) == Waiting)
            {
                connection.Dispose();
            }
        }, null, timeout, Timeout.InfiniteTimeSpan);
        try
        {
            var frame = connection.Receive();
            if (Interlocked.CompareExchange(ref state, Received, Waiting) == TimedOut)
            {
                throw new TimeoutException($"No answer from {connection.RemoteName} within {timeout.TotalSeconds:F0} s.");
            }

            return frame;
        }
        catch (Exception e) when (e is IOException or ObjectDisposedException && Volatile.Read(ref state) == TimedOut)
        {
            throw new TimeoutException($"No answer from {connection.RemoteName} within {timeout.TotalSeconds:F0} s.", e);
        }
    }

    /// <summary>Waits on a thread of its own for the next frame, closing <paramref name="connection"/> if none arrives in time.</summary>
    /// <returns>The frame; faults with <see cref="TimeoutException"/> or the read's exception.</returns>
    public static Task<Frame> ReceiveAsync(ISegmentConnection connection, TimeSpan timeout)
    {
        var result = new TaskCompletionSource<Frame>(TaskCreationOptions.RunContinuationsAsynchronously);
        var thread = new Thread(() =>
        {
            try
            {
                result.SetResult(Receive(connection, timeout));
            }
            catch (Exception e)
            {
                result.SetException(e);
            }
        })
        { IsBackground = true, Name = $"sharplight-handshake {connection.RemoteName}" };
        thread.Start();
        return result.Task;
    }
}
