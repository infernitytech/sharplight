namespace Sharplight.Shaders.Lowering;

/// <summary>A 32-bit unsigned integer scalar argument.</summary>
/// <param name="Value">The value.</param>
internal sealed record UIntArg(uint Value) : KernelArg;
