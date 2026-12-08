using System.Globalization;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Warps per block of <c>conv_tokens_native.cu</c> (<c>CTN_WARPS</c>): each over its own rows of the block's 128 channels.</summary>
    private const int ConvTokensNativeWarps = 4;

    /// <summary>
    /// The CUDA C++ form of the token-parallel causal conv1d's q / k planes form (<c>conv_tokens_native.cu</c>, #2312) for one form's
    /// macros (<paramref name="macros"/>, recurrent.slang's <c>conv1d_tokens</c> with <c>QK_PLANES</c>), and its grid by step rows; null
    /// where it does not apply (not CUDA, <c>SHARPLIGHT_CONV_TOKENS_NATIVE=0</c>, a rollback / fused-state form, channel counts or offsets
    /// that are no multiples of 4, q / k heads other than 32, 64 or 128 wide, operands not 16-byte aligned). Same parameters as
    /// the Slang kernel; a lane computes <see cref="DiagnosticSwitches.ConvTokensNativeRows"/> rows of 4 channels, a warp 128 channels.
    /// </summary>
    private (CompiledKernel Kernel, Func<long, Grid> Grid)? ConvTokensNative(Dictionary<string, string> macros, TensorRef x, TensorRef w, TensorRef st,
        TensorRef y, TensorRef? bias, long channels, long taps, long extraRows)
    {
        if (!DiagnosticSwitches.ConvTokensNative || !_compiler.CompilesCuda(_opt.Target) || !macros.ContainsKey("QK_PLANES"))
        {
            return null;
        }

        long Macro(string name) => macros.TryGetValue(name, out var v) && long.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out long n) ? n : 0;
        if (Macro("ROLLBACK") != 0 || Macro("PAR_MIN") != 0 || macros.ContainsKey("STATE_FUSED") || macros.ContainsKey("CONV_STATE_LOADS"))
        {
            return null;
        }

        long dk = Macro("DK");
        bool v16 = macros.ContainsKey("V16_ALL");
        if (channels % 4 != 0 || x.Strides[0] % 4 != 0 || Macro("Q_C0") % 4 != 0 || Macro("K_C0") % 4 != 0 || dk is not (32 or 64 or 128)
            || (v16 && (Macro("V_C0") % 4 != 0 || Macro("V_C1") % 4 != 0)) || taps is < 2 or > 16)
        {
            return null;
        }

        // float4 / 8-byte quads of x, the taps, the state rows, y and the bias.
        if (x.ByteOffset % 16 != 0 || w.ByteOffset % 16 != 0 || st.ByteOffset % 16 != 0 || y.ByteOffset % 16 != 0 || (bias is { } b && b.ByteOffset % 16 != 0))
        {
            return null;
        }

        int rows = Math.Clamp(DiagnosticSwitches.ConvTokensNativeRows, 1, 16);
        var native = new Dictionary<string, string>(macros, StringComparer.Ordinal)
        {
            ["CTN_TOK"] = rows.ToString(CultureInfo.InvariantCulture),
        };
        var kernel = _compiler.CompileCuda("conv_tokens_native.cu", "", "conv_tokens_native", ConvTokensNativeWarps * 32, 0, _opt.Target, native, _opt.Cache, null,
            _opt.Compile.CancellationToken);
        long rowsPerBlock = ConvTokensNativeWarps * rows;
        return (kernel, stepRows => new Grid(Grid.Div(channels, 128), Grid.Div(stepRows + extraRows, rowsPerBlock), 1));
    }
}
