using System.Globalization;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The bf16 residual stream of a GEMM's residual store (#1483, <c>RES16_IN</c> / <c>RES16_OUT</c> of gemm_f16_native.cu, gemm_fp8_native.cu and
/// gemm_fp8_tma.cu): the step rows from which the residual rows are read as bf16 (<paramref name="In"/>) and the sum is stored as bf16
/// (<paramref name="Out"/>); 0: never (f32).
/// </summary>
/// <param name="In">Rows from which the residual input is a bf16 plane, or 0.</param>
/// <param name="Out">Rows from which the output is stored as a bf16 plane, or 0.</param>
internal readonly record struct ResidualBf16Rows(long In, long Out)
{
    /// <summary>Adds the kernels' macros (none for an all-f32 store).</summary>
    public void AddMacros(IDictionary<string, string> macros)
    {
        if (In > 0)
        {
            macros["RES16_IN"] = In.ToString(CultureInfo.InvariantCulture);
        }

        if (Out > 0)
        {
            macros["RES16_OUT"] = Out.ToString(CultureInfo.InvariantCulture);
        }
    }
}
