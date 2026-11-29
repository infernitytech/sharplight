using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Bit-exact ports of ggml's IQ2_XXS / IQ2_XS / IQ2_S quantizers (ggml-quants.c, #308). The float arithmetic keeps ggml's operation order and is never fused.
internal static unsafe partial class Quant
{
    /// <summary>TODO (#308): ggml's quantize_* for one row of <paramref name="n"/> values (a multiple of 256).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq2XxsRow(float* x, long n, byte* dst, float* qw)
    {
        throw new NotImplementedException();
    }

    /// <summary>TODO (#308): ggml's quantize_* for one row of <paramref name="n"/> values (a multiple of 256).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq2XsRow(float* x, long n, byte* dst, float* qw)
    {
        throw new NotImplementedException();
    }

    /// <summary>TODO (#308): ggml's quantize_* for one row of <paramref name="n"/> values (a multiple of 256).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq2SRow(float* x, long n, byte* dst, float* qw)
    {
        throw new NotImplementedException();
    }
}
