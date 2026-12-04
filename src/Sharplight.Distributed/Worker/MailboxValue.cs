namespace Sharplight.Distributed.Worker;

/// <summary>
/// A boundary value taken from the <see cref="PeerMailbox"/>: the bytes as they travelled and the pooled buffer behind them (#1516). The
/// consumer disposes it once the value is set as the segment's input; <see cref="Data"/> is invalid afterwards.
/// </summary>
/// <param name="Data">The value's bytes, a borrowed view of <paramref name="Owner"/>.</param>
/// <param name="Owner">The buffer behind <paramref name="Data"/> (a received frame's payload or a rented output copy), or null.</param>
internal readonly record struct MailboxValue(ReadOnlyMemory<byte> Data, IDisposable? Owner) : IDisposable
{
    /// <summary>Returns the buffer to its pool. Idempotent.</summary>
    public void Dispose() => Owner?.Dispose();
}
