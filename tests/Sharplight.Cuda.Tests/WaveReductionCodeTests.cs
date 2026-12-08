using System.Text;
using Sharplight.Shaders;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// <c>WaveActiveSum</c> / <c>WaveActiveMax</c> / <c>WaveActiveMin</c> on CUDA (#2441): common.slang maps float scalars to the prelude's
/// unrolled full-warp butterflies (<c>sl_wave_sum_f</c> / <c>sl_wave_max_f</c> / <c>sl_wave_min_f</c>; Slang's own <c>_waveSum</c> reads the
/// lane count of the active mask at run time and loops) and keeps Slang's operations for other types (integers: <c>redux.sync</c>).
/// </summary>
public sealed class WaveReductionCodeTests
{
    [Fact]
    public void SubgroupSoftmaxTakesTheUnrolledFloatReductions()
    {
        var macros = new Dictionary<string, string>
        {
            ["D"] = "1000", ["R1"] = "1", ["S0"] = "1000", ["S1"] = "1000", ["SCALE"] = "1.0", ["ROWS_PER_WG"] = "4", ["SG"] = "32",
        };

        string source = Compile("rows.slang", "softmax", macros);

        Assert.Contains("sl_wave_max_f(", source);
        Assert.Contains("sl_wave_sum_f(", source);
        Assert.DoesNotContain("_waveMax(", KernelBody(source));
        Assert.DoesNotContain("_waveSum(", KernelBody(source));
    }

    [Fact]
    public void RouterTopKKeepsSlangsIntegerReductions()
    {
        var macros = new Dictionary<string, string>
        {
            ["LEN"] = "128", ["K"] = "8", ["INNER"] = "1", ["LARGEST"] = "1", ["WG"] = "256", ["P2"] = "8", ["NORM"] = "1", ["NORM_SCALE"] = "1.0",
            ["NORM_BIAS"] = "0.0", ["SELECTED_SOFTMAX"] = "0", ["ROW_SLOTS"] = "4", ["SG"] = "32",
        };

        string source = Compile("topk.slang", "topk_softmax", macros);

        // The float softmax sums and the picked probabilities take the butterflies, the uint key / index selections Slang's _waveMax / _waveMin.
        Assert.Contains("sl_wave_max_f(", source);
        Assert.Contains("sl_wave_sum_f(", source);
        Assert.Contains("_waveMin(", KernelBody(source));
        Assert.Contains("_waveMax(", KernelBody(source));
    }

    private static string Compile(string file, string entry, Dictionary<string, string> macros) =>
        Encoding.UTF8.GetString(new SlangCompiler().CompileLibrary(file, entry, ShaderTarget.CudaSource, macros, null, TestContext.Current.CancellationToken).Code);

    // The code after common.slang's wave prelude (Slang's CUDA prelude and the fallbacks of the butterflies come before it).
    private static string KernelBody(string source)
    {
        int prelude = source.IndexOf("bool sl_wave_first()", StringComparison.Ordinal);
        Assert.True(prelude >= 0);
        return source[prelude..];
    }
}
