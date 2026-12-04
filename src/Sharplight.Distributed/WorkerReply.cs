using System.Buffers.Binary;
using Sharplight.Distributed.Transport;

namespace Sharplight.Distributed;

/// <summary>
/// A worker's reply and when the reader thread received it (a <see cref="System.Diagnostics.Stopwatch"/> timestamp). The reader of the reply
/// disposes <see cref="Frame"/> (a pooled payload, #1516); <see cref="WorkerMs"/> and <see cref="WaitMs"/> are copied out of an execution
/// reply first, so statistics never touch a payload another thread may have released.
/// </summary>
internal readonly record struct WorkerReply(Frame Frame, long ArrivedAt)
{
    /// <summary>The worker's time for the execution (<see cref="FrameKind.ExecuteReply"/>, else 0).</summary>
    public double WorkerMs { get; } = TimingField(Frame, 0);

    /// <summary>How long the execution waited on the worker before it ran (<see cref="FrameKind.ExecuteReply"/>, else 0).</summary>
    public double WaitMs { get; } = TimingField(Frame, 8);

    private static double TimingField(Frame frame, int offset)
        => frame.Kind == FrameKind.ExecuteReply && frame.Payload.Length >= 16 ? BinaryPrimitives.ReadDoubleLittleEndian(frame.Payload.Span[offset..]) : 0;
}
