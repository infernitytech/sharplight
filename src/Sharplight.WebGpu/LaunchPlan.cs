using Sharplight.Shaders.Lowering;

namespace Sharplight.WebGpu;

/// <summary>
/// The buffers a launch's pointers address, in slot order (slot i is bound at binding 1 + i), the window of each buffer that is
/// bound (from the lowest address the launch uses, aligned down to the device's storage offset alignment, on), and the slots that hold
/// weights, which the launch only reads and binds read-only (bit k = slot k), and the slot of each pointer argument in argument order,
/// which the pipeline gets as constants (#2132; empty to read them from the parameters). <c>Arguments</c> is the launch's parameter
/// block without its symbols, which go to the byte offsets of <c>SymbolWords</c> at each execution.
/// </summary>
internal sealed record LaunchPlan(List<BufferDecl> Order, (ulong Offset, ulong Size)[] Windows, uint ReadOnlySlots, int[] PointerSlots,
    byte[] Arguments, (int Offset, SymbolArg Symbol)[] SymbolWords);
