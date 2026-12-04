namespace Sharplight.Distributed.Transport;

/// <summary>
/// One message of the segment protocol. A received frame owns its payload buffer, rented from the connection's
/// <see cref="BufferPool"/> (#1516): the receiver disposes the frame once it consumed the message, which returns the buffer, and every view
/// of <see cref="Payload"/> (<see cref="Protocol.PayloadReader.Bytes"/>, <see cref="Protocol.PayloadReader.Rest"/>) is invalid afterwards.
/// Whoever takes a frame over (a lane queue, a pending reply, the peer mailbox) disposes it instead. Disposing twice (copies of the struct
/// share the owner) is harmless; a frame that is never disposed only costs the pooling.
/// </summary>
/// <param name="Kind">What the message is.</param>
/// <param name="RequestId">Correlates a reply with its request (0 for messages without a reply).</param>
/// <param name="Payload">The message body, a borrowed view valid until the frame is disposed.</param>
/// <param name="Owner">The pooled buffer behind <see cref="Payload"/>, or null when the payload belongs to nobody (tests, empty frames).</param>
internal readonly record struct Frame(FrameKind Kind, uint RequestId, ReadOnlyMemory<byte> Payload, IDisposable? Owner = null) : IDisposable
{
    /// <summary>Returns the payload buffer to its pool. Idempotent.</summary>
    public void Dispose() => Owner?.Dispose();
}
