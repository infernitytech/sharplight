namespace Sharplight.Cpu;

/// <summary>Per-call constants of <see cref="FakeQuantKernel"/>'s reciprocal path (#1928).</summary>
/// <param name="H">Largest |q - round(q)| a lane inside [Tlo, Thi] may have to be safe.</param>
/// <param name="Thi">Lanes with q above it clip to the upper bound whatever the rounding.</param>
/// <param name="Tlo">Lanes with q below it clip to the lower bound whatever the rounding.</param>
/// <param name="Reciprocal">fl(1 / s).</param>
internal readonly record struct FakeQuantThresholds(float H, float Thi, float Tlo, float Reciprocal);
