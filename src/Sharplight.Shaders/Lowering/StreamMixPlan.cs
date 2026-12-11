using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The stream mix of gated hyper-connections over a matmul epilogue unit's output (<see cref="LoweringUnit.StreamMix"/>, #2819): the
/// <paramref name="Streams"/> Slice nodes cutting the product's group output [T, Streams·Width] into the streams' column blocks
/// (<paramref name="GateSlices"/>, stream order), and the plain elementwise group <paramref name="Group"/> of output [T, Width] that reads
/// them (Σ_s gate_s · xn_s / Streams in <c>HyperConnections.Mix</c>).
/// </summary>
internal sealed record StreamMixPlan(LoweringUnit Group, int Streams, long Width, Node[] GateSlices);
