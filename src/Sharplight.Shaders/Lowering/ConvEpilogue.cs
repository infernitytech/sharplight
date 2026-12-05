using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// An elementwise group applied in a convolution's store (see <see cref="LoweringUnit.ConvHead"/>): the group's nodes in
/// order and the one value it materializes, of the convolution output's shape; for an int8 convolution optionally the codes of a value
/// inside the group that its store writes only in their int8 channels-last form (<see cref="LoweringUnit.ConvCodes"/>).
/// </summary>
internal sealed record ConvEpilogue(List<Node> Group, Value Output, Value? Codes = null);
