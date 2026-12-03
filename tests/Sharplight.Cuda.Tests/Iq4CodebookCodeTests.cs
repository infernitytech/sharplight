using Sharplight.Shaders;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The IQ4_NL / IQ4_XS codebook in the CUDA kernels (#1277): the int-dot matvec, the int8 prompt GEMM and the f32 decoders must look the codes
/// up with byte permutes, never through an array or a vector indexed by the nibble, which NVRTC keeps in local memory and rebuilds per lookup
/// (the IQ4_XS split-K matvec of [5120 → 17408] took 2.6 ms instead of 17 µs).
/// </summary>
public sealed class Iq4CodebookCodeTests
{
    [Theory]
    [InlineData("mmvq.slang", "mmvq", 23)]
    [InlineData("mmvq.slang", "mmvq", 20)]
    [InlineData("matmul.slang", "matvec_sk", 23)]
    [InlineData("matmul.slang", "matvec_sk", 20)]
    public void CodebookLookupsArePermutes(string file, string entry, int format)
    {
        var macros = new Dictionary<string, string>
        {
            ["WFMT"] = format.ToString(System.Globalization.CultureInfo.InvariantCulture), ["K"] = "5120", ["N"] = "17408", ["Y_STRIDE"] = "17408",
            ["ROW_BYTES"] = (format == 23 ? 5120 / 256 * 136 : 5120 / 32 * 18) + "ull", ["X_STRIDE"] = "5120", ["SG"] = "32",
        };
        if (entry == "mmvq")
        {
            foreach (var (name, value) in new[] { ("MQ_COLS", "1"), ("MQ_ROWS", "1"), ("MQ_SG", "4"), ("MQ_LPR", "32"), ("DUAL", "0"), ("KERNEL_MMVQ", "1") })
            {
                macros[name] = value;
            }
        }

        var source = System.Text.Encoding.UTF8.GetString(
            new SlangCompiler().CompileLibrary(file, entry, ShaderTarget.CudaSource, macros, null, TestContext.Current.CancellationToken).Code);

        Assert.Contains("__byte_perm", source);
    }
}
