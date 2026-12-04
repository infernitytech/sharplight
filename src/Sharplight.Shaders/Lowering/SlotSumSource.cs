namespace Sharplight.Shaders.Lowering;

/// <summary>The per-slot rows a fused group sums in place of a routed expert sum's launch (<see cref="GraphLowerer"/>, slot-sum readers).</summary>
/// <param name="Slots">The rows [T, N] of each slot, in the order of the sum.</param>
/// <param name="Serves">The bindings whose slot rows are written (the sum's own launch does not run there).</param>
/// <param name="Bf16Slots">The same rows as bf16 (element e of the slot rows as the 16-bit word e of their bytes), or null.</param>
/// <param name="Bf16">The bindings of <paramref name="Serves"/> whose slot rows are written as <paramref name="Bf16Slots"/> (#1354), or null.</param>
internal sealed record SlotSumSource(TensorRef[] Slots, Func<Bindings, bool> Serves, TensorRef[]? Bf16Slots = null, Func<Bindings, bool>? Bf16 = null);
