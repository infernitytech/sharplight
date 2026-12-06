using Sharplight.Llm.Serving.Speculative;

namespace Sharplight.Llm.Serving;

/// <summary>
/// One session of a <see cref="SequentialEngine"/>: a single-sequence decoder with its context (the tokens it holds and the namespace they were
/// computed in), the session's speculator and its worker thread. Touched only by its worker thread, apart from the token gauges.
/// </summary>
internal sealed class SequentialSession(int index, IBatchDecoder decoder, ISpeculator? speculator)
{
    /// <summary>The session's number (its worker thread's name).</summary>
    public int Index { get; } = index;

    /// <summary>The decoder (one slot, slot 0).</summary>
    public IBatchDecoder Decoder { get; } = decoder;

    /// <summary>Drafts for the session's sequence, or null.</summary>
    public ISpeculator? Speculator { get; } = speculator;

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

    /// <summary>The speculator's request and context view (reused).</summary>
    public SpeculationRequest? Draft { get; } = speculator is null ? null : new SpeculationRequest { Slot = 0, Draft = new int[speculator.MaxDraftTokens] };

    /// <summary>The context view the speculator reads.</summary>
    public ContextView View { get; } = new();

    /// <summary>The worker thread.</summary>
    public Thread? Thread { get; set; }
}
