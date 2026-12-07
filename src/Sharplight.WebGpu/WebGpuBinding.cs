namespace Sharplight.WebGpu;

/// <summary>One buffer range bound at a binding index of a bind group.</summary>
/// <param name="Binding">The <c>@binding</c> index in group 0.</param>
/// <param name="Buffer">The buffer handle (<see cref="WebGpuContext.CreateBuffer"/>).</param>
/// <param name="Offset">Byte offset of the range; a multiple of the device's storage buffer offset alignment.</param>
/// <param name="Size">Byte size of the range.</param>
internal readonly record struct WebGpuBinding(uint Binding, nint Buffer, ulong Offset, ulong Size);
