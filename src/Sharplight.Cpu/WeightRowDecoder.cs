namespace Sharplight.Cpu;

/// <summary>Writes columns [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of weight row <paramref name="row"/> as f32.</summary>
/// <param name="row">The weight row (output feature).</param>
/// <param name="first">The first column, a multiple of <see cref="Gemm.KC"/>.</param>
/// <param name="count">Columns to write, at most <see cref="Gemm.KC"/>.</param>
/// <param name="destination">Where the values go.</param>
internal unsafe delegate void WeightRowDecoder(long row, long first, int count, float* destination);
