namespace Sharplight.Shaders.Lowering;

/// <summary>One buffer of a segment compiled for a device profile (<see cref="CompileOnlySegment.Buffers"/>): its kind, name and size in bytes.</summary>
/// <param name="Kind">What the buffer holds.</param>
/// <param name="Name">The program's name of the buffer (a state's name, the weight's, <c>arena</c>, ...).</param>
/// <param name="Bytes">Its size: one allocation on a device without sparse binding.</param>
internal sealed record CompiledBufferSize(BufferKind Kind, string Name, long Bytes);
