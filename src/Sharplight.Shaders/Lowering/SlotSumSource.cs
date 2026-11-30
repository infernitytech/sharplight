namespace Sharplight.Shaders.Lowering;

/// <summary>The per-slot rows a fused group sums in place of a routed expert sum's launch (<see cref="GraphLowerer"/>, slot-sum readers).</summary>
/// <param name="Slots">The rows [T, N] of each slot, in the order of the sum.</param>
/// <param name="Serves">The bindings whose slot rows are written (the sum's own launch does not run there).</param>
internal sealed record SlotSumSource(TensorRef[] Slots, Func<Bindings, bool> Serves);
