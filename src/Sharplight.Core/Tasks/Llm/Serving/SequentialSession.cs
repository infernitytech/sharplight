namespace Sharplight.Llm.Serving;

/// <summary>
/// One session of a <see cref="SequentialEngine"/>: a single-sequence decoder with its context (the tokens it holds and the namespace they were
/// computed in), and its worker thread. Touched only by its worker thread, apart from the token gauges.
/// </summary>
internal sealed class SequentialSession(int index, IBatchDecoder decoder)
{
    /// <summary>The session's number (its worker thread's name).</summary>
    public int Index { get; } = index;

    /// <summary>The decoder (one slot, slot 0).</summary>
    public IBatchDecoder Decoder { get; } = decoder;

    /// <summary>The context the decoder holds: tokens, cache namespace and the content keys of its media.</summary>
    public EngineSlot Context { get; } = new(0);

    /// <summary>The steering factor the context was computed with (null: the decoder's default).</summary>
    public float? Steering { get; set; }

    /// <summary>The request the session runs, or null while it waits.</summary>
    public EngineSequence? Active { get; set; }

    /// <summary>Whether the decoder captures hidden states now (<see cref="IBatchDecoder.CaptureHiddenStates"/>).</summary>
    public bool Capturing { get; set; }

    /// <summary>Tokens in the context (for the metrics; written after each step).</summary>
    public volatile int Tokens;

    /// <summary>The worker thread.</summary>
    public Thread? Thread { get; set; }

    /// <summary>The event-loop worker (single-threaded WebAssembly, <see cref="SequentialEngine.EventLoop"/>), instead of <see cref="Thread"/>.</summary>
    public Task? Worker { get; set; }
}
