#if DEBUG
using System.Buffers;
using System.Runtime.InteropServices;
#endif

namespace Sharplight.Llm.Serving;

/// <summary>
/// Debug-only guard for the borrowed views of an <see cref="IBatchDecoder"/> (docs/api/buffers.md, class <b>borrowed</b>; #1512): the logits
/// <see cref="IBatchDecoder.Step"/> returns and the rows <see cref="IBatchDecoder.HiddenStates"/> returns point into decoder-owned memory that the
/// next step overwrites. <see cref="Advance"/> starts a step; in Debug builds <see cref="Guard(IReadOnlyList{Memory{float}})"/> wraps each view
/// so that reading it after the next <see cref="Advance"/> throws <see cref="InvalidOperationException"/>. Release builds return the views
/// as they are (no wrapper, no allocation). Used by the scheduler thread only.
/// </summary>
internal sealed class StepViewGuard
{
#if DEBUG
    private long _step;
#endif

    /// <summary>Starts a new step: views guarded before it become invalid.</summary>
    public void Advance()
    {
#if DEBUG
        _step++;
#endif
    }

    /// <summary>The step's logits, guarded in Debug builds.</summary>
    public IReadOnlyList<Memory<float>> Guard(IReadOnlyList<Memory<float>> views)
    {
#if DEBUG
        var guarded = new Memory<float>[views.Count];
        for (int i = 0; i < guarded.Length; i++)
        {
            guarded[i] = views[i].IsEmpty ? views[i] : new GuardedView(this, _step, views[i]).Memory;
        }

        return guarded;
#else
        return views;
#endif
    }

    /// <summary>A borrowed view of the current step (hidden states), guarded in Debug builds.</summary>
    public ReadOnlyMemory<float> Guard(ReadOnlyMemory<float> view)
    {
#if DEBUG
        return view.IsEmpty ? view : new GuardedView(this, _step, MemoryMarshal.AsMemory(view)).Memory;
#else
        return view;
#endif
    }

#if DEBUG
    private void Check(long step)
    {
        if (step != _step)
        {
            throw new InvalidOperationException(
                "A borrowed view of a decoder step (logits or hidden states) was used after the next step; it is valid until the next Step only — copy what must outlive it.");
        }
    }

    private sealed class GuardedView(StepViewGuard owner, long step, Memory<float> inner) : MemoryManager<float>
    {
        public override Span<float> GetSpan()
        {
            owner.Check(step);
            return inner.Span;
        }

        public override MemoryHandle Pin(int elementIndex = 0)
        {
            owner.Check(step);
            return inner[elementIndex..].Pin();
        }

        public override void Unpin()
        {
        }

        protected override void Dispose(bool disposing)
        {
        }
    }
#endif
}
