using System.Buffers.Binary;

namespace Sharplight.Distributed.Transport;

/// <summary>
/// The bootstrap message of <see cref="RdmaSegmentTransport"/> (44 bytes, little-endian): magic <c>SLRD</c> (u32), version (u16), flags (u16:
/// 1 = RDMA available, 2 = global routing), slot bytes (u32), receive slots (u32), queue pair number (u32), packet sequence number (u32),
/// LID (u16), MTU (u8), a reserved byte and the GID (16 bytes). Both ends send theirs, then read the other's.
/// </summary>
/// <param name="Rdma">Whether this end offers a queue pair.</param>
/// <param name="SlotBytes">The size of this end's receive slots (the largest message it accepts).</param>
/// <param name="ReceiveSlots">This end's receive slot count.</param>
/// <param name="Address">The queue pair address (when <paramref name="Rdma"/>).</param>
internal sealed record RdmaHello(bool Rdma, int SlotBytes, int ReceiveSlots, RdmaQueuePairAddress? Address)
{
    /// <summary>Message size in bytes.</summary>
    public const int Size = 44;

    private const uint Magic = 0x44524C53;
    private const ushort Version = 1;
    private const byte Ready = 0x52;

    /// <summary>Sends this end's hello and reads the peer's.</summary>
    /// <exception cref="InvalidDataException">The peer is not an RDMA segment transport of this version.</exception>
    /// <exception cref="EndOfStreamException">The peer closed the connection.</exception>
    public static async Task<RdmaHello> ExchangeAsync(Stream stream, RdmaHello local, CancellationToken cancellationToken)
    {
        var buffer = new byte[Size];
        local.Write(buffer);
        await stream.WriteAsync(buffer, cancellationToken).ConfigureAwait(false);
        await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
        await stream.ReadExactlyAsync(buffer, cancellationToken).ConfigureAwait(false);
        return Read(buffer);
    }

    /// <summary>Tells the peer this end's queue pair is ready to receive and waits until the peer's is.</summary>
    /// <exception cref="InvalidDataException">The peer sent something else.</exception>
    /// <exception cref="EndOfStreamException">The peer closed the connection (its queue pair failed).</exception>
    public static async Task SyncAsync(Stream stream, CancellationToken cancellationToken)
    {
        var buffer = new byte[] { Ready };
        await stream.WriteAsync(buffer, cancellationToken).ConfigureAwait(false);
        await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
        await stream.ReadExactlyAsync(buffer, cancellationToken).ConfigureAwait(false);
        if (buffer[0] != Ready)
        {
            throw new InvalidDataException($"Unexpected RDMA ready byte {buffer[0]}.");
        }
    }

    /// <summary>Writes the message.</summary>
    public void Write(Span<byte> destination)
    {
        destination[..Size].Clear();
        BinaryPrimitives.WriteUInt32LittleEndian(destination, Magic);
        BinaryPrimitives.WriteUInt16LittleEndian(destination[4..], Version);
        ushort flags = (ushort)((Rdma ? 1 : 0) | (Address is { Global: true } ? 2 : 0));
        BinaryPrimitives.WriteUInt16LittleEndian(destination[6..], flags);
        BinaryPrimitives.WriteUInt32LittleEndian(destination[8..], (uint)SlotBytes);
        BinaryPrimitives.WriteUInt32LittleEndian(destination[12..], (uint)ReceiveSlots);
        if (Rdma && Address is { } address)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(destination[16..], address.QueuePairNumber);
            BinaryPrimitives.WriteUInt32LittleEndian(destination[20..], address.PacketSequence);
            BinaryPrimitives.WriteUInt16LittleEndian(destination[24..], address.Lid);
            destination[26] = address.Mtu;
            address.Gid.AsSpan(0, 16).CopyTo(destination[28..]);
        }
    }

    /// <summary>Reads a message.</summary>
    /// <exception cref="InvalidDataException">Not a hello of this version.</exception>
    public static RdmaHello Read(ReadOnlySpan<byte> source)
    {
        if (BinaryPrimitives.ReadUInt32LittleEndian(source) != Magic)
        {
            throw new InvalidDataException("The peer is not an RDMA segment transport (bad magic; is it listening with TCP?).");
        }

        ushort version = BinaryPrimitives.ReadUInt16LittleEndian(source[4..]);
        if (version != Version)
        {
            throw new InvalidDataException($"The peer speaks RDMA bootstrap version {version}, this end {Version}.");
        }

        ushort flags = BinaryPrimitives.ReadUInt16LittleEndian(source[6..]);
        bool rdma = (flags & 1) != 0;
        int slotBytes = (int)Math.Min(BinaryPrimitives.ReadUInt32LittleEndian(source[8..]), int.MaxValue);
        int receiveSlots = (int)Math.Min(BinaryPrimitives.ReadUInt32LittleEndian(source[12..]), int.MaxValue);
        var address = rdma
            ? new RdmaQueuePairAddress(BinaryPrimitives.ReadUInt32LittleEndian(source[16..]), BinaryPrimitives.ReadUInt32LittleEndian(source[20..]),
                BinaryPrimitives.ReadUInt16LittleEndian(source[24..]), source[26], (flags & 2) != 0, source.Slice(28, 16).ToArray())
            : null;
        return new RdmaHello(rdma, slotBytes, receiveSlots, address);
    }
}
