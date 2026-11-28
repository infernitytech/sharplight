namespace Sharplight.Distributed.Transport;

/// <summary>The registered memory of one queue pair: send and receive slots of one size.</summary>
/// <param name="SlotBytes">Bytes per slot (the largest message).</param>
/// <param name="SendSlots">Send slots (messages in flight).</param>
/// <param name="ReceiveSlots">Posted receive slots.</param>
internal readonly record struct RdmaQueueShape(int SlotBytes, int SendSlots, int ReceiveSlots);
