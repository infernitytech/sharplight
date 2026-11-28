namespace Sharplight.Distributed.Transport;

/// <summary>What the other end needs to connect its queue pair to this one (exchanged over the bootstrap connection).</summary>
/// <param name="QueuePairNumber">The queue pair number (24 bits).</param>
/// <param name="PacketSequence">The initial packet sequence number (24 bits).</param>
/// <param name="Lid">The port's local identifier (InfiniBand; 0 on RoCE).</param>
/// <param name="Mtu">The port's active MTU (verbs enum: 1 = 256 bytes ... 5 = 4096).</param>
/// <param name="Global">Whether packets carry a global route header (always on RoCE).</param>
/// <param name="Gid">The port GID (16 bytes).</param>
internal sealed record RdmaQueuePairAddress(uint QueuePairNumber, uint PacketSequence, ushort Lid, byte Mtu, bool Global, byte[] Gid);
