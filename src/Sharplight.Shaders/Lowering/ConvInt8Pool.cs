using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// A max pool over an int8 convolution's codes computed in that convolution's store (#1904, <c>conv_int8.cu</c>'s <c>CI8_POOL</c>): the
/// pool, its elementwise group as a store epilogue over the pool's output (<see cref="ConvEpilogue.Output"/> its f32 output,
/// <see cref="ConvEpilogue.Codes"/> the codes int8 convolutions read; without codes the output is those codes and has no f32 store), and
/// the block shape: <paramref name="BlockRows"/> x <paramref name="BlockColumns"/> pooled pixels per block of
/// <paramref name="WarpsM"/> x 2 warps (<paramref name="WarpsM"/> · 32 conv pixels).
/// </summary>
internal sealed record ConvInt8Pool(Node Pool, ConvEpilogue Group, int BlockRows, int BlockColumns, int WarpsM);
