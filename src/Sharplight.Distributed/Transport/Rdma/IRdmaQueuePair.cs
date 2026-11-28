namespace Sharplight.Distributed.Transport;

/// <summary>
/// A reliable-connected queue pair with registered slots: messages are sent from send slots into the peer's posted receive slots, in order;
/// a message waits in the hardware (receiver-not-ready retries) until the peer posts a receive. One thread sends and polls the send queue,
/// another receives and polls the receive queue.
/// </summary>
internal interface IRdmaQueuePair : IDisposable
{
    /// <summary>This end's address, for the peer.</summary>
    public RdmaQueuePairAddress Address { get; }

    /// <summary>The slot layout.</summary>
    public RdmaQueueShape Shape { get; }

    /// <summary>Connects to the peer (moves the queue pair to ready-to-send). Post the receives first.</summary>
    /// <exception cref="IOException">A verbs call failed.</exception>
    public void Connect(RdmaQueuePairAddress remote);

    /// <summary>The registered memory of a send slot.</summary>
    public Span<byte> SendSlot(int slot);

    /// <summary>The registered memory of a receive slot.</summary>
    public ReadOnlySpan<byte> ReceiveSlot(int slot);

    /// <summary>Sends <paramref name="length"/> bytes of a send slot as one message (signaled: a send completion frees the slot).</summary>
    /// <exception cref="IOException">The post failed.</exception>
    public void PostSend(int slot, int length);

    /// <summary>Makes a receive slot available for the next incoming message.</summary>
    /// <exception cref="IOException">The post failed.</exception>
    public void PostReceive(int slot);

    /// <summary>Takes finished sends without waiting.</summary>
    public int PollSend(Span<RdmaCompletion> completions);

    /// <summary>Takes received messages without waiting.</summary>
    public int PollReceive(Span<RdmaCompletion> completions);

    /// <summary>Waits until receive completions are available (and takes them), <see cref="Interrupt"/> was called, or the timeout passes.</summary>
    /// <returns>The completions taken (0 after an interrupt or the timeout).</returns>
    public int WaitReceive(Span<RdmaCompletion> completions, int timeoutMilliseconds);

    /// <summary>Wakes <see cref="WaitReceive"/> now and makes every later wait return at once (the connection is closing).</summary>
    public void Interrupt();
}
