using Sharplight.Shaders.Lowering;

namespace Sharplight.WebGpu;

/// <summary>
/// The buffers a launch's pointers address, in slot order (slot i is bound at binding 1 + i), and the window of each buffer that is
/// bound: from the lowest address the launch uses (aligned down to the device's storage offset alignment) on.
/// </summary>
internal sealed record LaunchPlan(List<BufferDecl> Order, (ulong Offset, ulong Size)[] Windows);
