using System.Globalization;
using System.Text;
using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

// Discrete Fourier transforms as mixed-radix FFTs in workgroup memory (#1022).
internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Longest Dft lowered to the workgroup FFT on any device: the row (L complex double-f32 values, <see cref="FftBytesPerTerm"/> each)
    /// lives in workgroup memory, and 48 KiB (3072 terms) is the most a kernel declares statically on CUDA and on NVIDIA's Vulkan; the
    /// device's shared memory limits it further (<see cref="FftMaxLength"/>: 2048 on Metal and llvmpipe's 32 KiB, 1024 on 16 KiB devices).
    /// </summary>
    private const long MaxFftDftLength = 3072;

    /// <summary>Workgroup memory per transform term: a complex double-f32 value (float4).</summary>
    private const long FftBytesPerTerm = 16;

    /// <summary>Most threads of an FFT workgroup.</summary>
    private const int MaxFftThreads = 256;

    /// <summary>Twiddle tables of the FFT kernels by transform length (one constant buffer per length).</summary>
    private readonly Dictionary<long, TensorRef> _fftTwiddles = [];

    /// <summary>
    /// The longest workgroup FFT on a device with <paramref name="maxSharedMemory"/> bytes of workgroup memory (#1172): the row has to fit,
    /// at most <see cref="MaxFftDftLength"/>.
    /// </summary>
    internal static long FftMaxLength(long maxSharedMemory) => Math.Min(MaxFftDftLength, maxSharedMemory / FftBytesPerTerm);

    /// <summary>
    /// The radices of the FFT passes for a transform length (4 first, then 2, 3, 5, 7), or null when the length has another prime factor or
    /// is outside 2..<see cref="FftMaxLength"/> of <paramref name="maxSharedMemory"/> (those lengths keep the direct transform).
    /// </summary>
    internal static int[]? FftRadices(long length, long maxSharedMemory)
    {
        if (length < 2 || length > FftMaxLength(maxSharedMemory))
        {
            return null;
        }

        var radices = new List<int>();
        long rest = length;
        while (rest % 4 == 0)
        {
            radices.Add(4);
            rest /= 4;
        }

        foreach (int radix in new[] { 2, 3, 5, 7 })
        {
            while (rest % radix == 0)
            {
                radices.Add(radix);
                rest /= radix;
            }
        }

        return rest == 1 ? [.. radices] : null;
    }

    /// <summary>
    /// Dft as a self-sorting (Stockham) mixed-radix FFT: one workgroup per row loads the L input terms into workgroup memory (zero beyond
    /// the input, or the Hermitian extension of a one-sided spectrum for <c>real_output</c>, as the direct form reads them), runs one pass
    /// per radix (radix-2 / 4 butterflies multiply by ±i only, odd radices pair the terms r and R − r with constants), and writes the
    /// first <c>out_bins</c> bins. The twiddles come from a constant table of e^(2πi·t/L), t &lt; L, rounded from f64 once — no sin / cos on
    /// the device (#817: the builtins are hardware approximations on some backends).
    /// Every value is a double-f32 (hi + lo, TwoSum and fma TwoProduct with <c>precise</c> sums): in plain f32 the passes' roundings
    /// (~eps·‖x‖ per pass) put Whisper's quiet log-mel bins at 2.7e-5 against the 2.8e-5 bound on llvmpipe, worse than the compensated
    /// direct sum (#1022); in double-f32 the FFT is far below both, and still ~10x fewer operations than the direct sum at L = 400.
    /// </summary>
    private void LowerDftFft(Node n, TensorRef x, int[] radices)
    {
        var a = n.Attributes;
        var y = Produce(n.Output);
        long length = a.Get<long>("length");
        long outBins = a.Get<long>("out_bins");
        bool inverse = a.Get("inverse", false);
        bool realOutput = a.Get("real_output", false);
        long inLength = x.Shape[^2];
        long inComponents = x.Shape[^1];
        long outComponents = realOutput ? 1 : 2;
        long used = Math.Min(inLength, realOutput ? (length / 2) + 1 : length);
        long maxSpan = radices.Max(r => length / r);
        int threads = (int)Math.Min(MaxFftThreads, (maxSpan + 31) / 32 * 32);
        string sign = inverse ? "" : "-";

        var sb = new StringBuilder();
        sb.AppendLine("#include \"math_ext.slang\"");
        sb.AppendLine("struct Params { float* in0; uint* in1; float* out0; uint rows; };");
        // Complex double-f32 values as float4 (re.hi, re.lo, im.hi, im.lo).
        sb.AppendLine($"groupshared float4 buf[{length}];");
        sb.AppendLine($$"""
            float2 two_sum(float a, float b) {
              precise float s = a + b;
              precise float bb = s - a;
              precise float e = (a - (s - bb)) + (b - bb);
              return float2(s, e);
            }
            float2 fast_two_sum(float a, float b) {
              precise float s = a + b;
              precise float e = b - (s - a);
              return float2(s, e);
            }
            float2 dd_add(float2 x, float2 y) {
              float2 s = two_sum(x.x, y.x);
              precise float e = s.y + (x.y + y.y);
              return fast_two_sum(s.x, e);
            }
            float2 dd_mul(float2 x, float2 y) {
              precise float h = x.x * y.x;
              precise float e = fma(x.x, y.x, -h) + (x.x * y.y + x.y * y.x);
              return fast_two_sum(h, e);
            }
            float4 cadd(float4 u, float4 v) { return float4(dd_add(u.xy, v.xy), dd_add(u.zw, v.zw)); }
            float4 csub(float4 u, float4 v) { return float4(dd_add(u.xy, -v.xy), dd_add(u.zw, -v.zw)); }
            float4 cmul(float4 u, float4 v) {
              return float4(dd_add(dd_mul(u.xy, v.xy), -dd_mul(u.zw, v.zw)), dd_add(dd_mul(u.xy, v.zw), dd_mul(u.zw, v.xy)));
            }
            // u times a real double-f32 constant.
            float4 cscale(float4 u, float2 c) { return float4(dd_mul(u.xy, c), dd_mul(u.zw, c)); }
            // ±i·u (the transform's direction).
            float4 jmul(float4 u) { return float4({{(inverse ? "-u.zw, u.xy" : "u.zw, -u.xy")}}); }
            // e^(±2πi·t/L) from the table (cos hi, cos lo, sin hi, sin lo).
            float4 twiddle(Params p, uint t) {
              uint b = 4u * t;
              float4 w = float4(asfloat(p.in1[b]), asfloat(p.in1[b + 1u]), asfloat(p.in1[b + 2u]), asfloat(p.in1[b + 3u]));
              return float4(w.xy, {{sign}}w.zw);
            }
            [shader("compute")] [numthreads({{threads}}, 1, 1)]
            void main(uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID, uniform Params p) {
              uint row = gid.y * 65535u + gid.x;
              if (row >= p.rows) { return; }
              uint t = lt.x;
              uint xb = row * {{inLength * inComponents}}u;
              for (uint m = t; m < {{length}}u; m += {{threads}}u) {
                float re = 0.0, im = 0.0;
            {{FftLoad(length, used, inComponents, realOutput)}}
                buf[m] = float4(re, 0.0, im, 0.0);
              }
              GroupMemoryBarrierWithGroupSync();
            """);
        long ns = 1;
        foreach (int radix in radices)
        {
            sb.Append(FftPass(length, radix, ns, threads));
            ns *= radix;
        }

        string scale = inverse ? F(1f / length) : "1.0";
        sb.AppendLine($$"""
              uint ob = row * {{outBins * outComponents}}u;
              for (uint k = t; k < {{outBins}}u; k += {{threads}}u) {
                float4 v = buf[k];
                p.out0[ob + k * {{outComponents}}u] = v.x * {{scale}};
            {{(realOutput ? "" : $"    p.out0[ob + k * 2u + 1u] = v.z * {scale};")}}
              }
            }
            """);

        var kernel = _compiler.Compile("dft_fft.slang", sb.ToString(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        var table = FftTwiddles(length);
        long perSymbol = 1;
        foreach (long d in x.Shape[(x.Symbol is null ? 0 : 1)..^2])
        {
            perSymbol *= d;
        }

        string? symbol = x.Symbol;
        KernelArg rows = symbol is null ? new UIntArg((uint)perSymbol) : new SymbolArg(symbol, perSymbol);
        Emit($"dft_fft {n.Output.Name}", [n],
            [Always(kernel, b =>
            {
                long count = symbol is null ? perSymbol : b[symbol] * perSymbol;
                return new Grid((uint)Math.Clamp(count, 1, 65535), Grid.Div(count, 65535));
            })],
            [Pointer(x), Pointer(table), Pointer(y), rows], [x, table], [y]);
    }

    /// <summary>The statements loading input term m into (re, im): zero past the input, the Hermitian extension for a one-sided input.</summary>
    private static string FftLoad(long length, long used, long inComponents, bool realOutput)
    {
        string imLoad = inComponents == 2 ? "p.in0[xb + src * 2u + 1u]" : "0.0";
        if (!realOutput)
        {
            return $$"""
                    if (m < {{used}}u) {
                      uint src = m;
                      re = p.in0[xb + src * {{inComponents}}u];
                      im = {{imLoad}};
                    }
                """;
        }

        // Bin m of the Hermitian extension: the input bins below `used` (DC and Nyquist real), their conjugates mirrored.
        return $$"""
                uint src = m;
                bool conj = false;
                bool take = true;
                if (m >= {{used}}u) {
                  src = {{length}}u - m;
                  conj = true;
                  take = !(src == 0u || src >= {{used}}u || m <= src);
                }
                if (take) {
                  re = p.in0[xb + src * {{inComponents}}u];
                  im = {{imLoad}};
                  if (src == 0u{{(length % 2 == 0 ? $" || src == {length / 2}u" : "")}}) { im = 0.0; }
                  if (conj) { im = -im; }
                }
            """;
    }

    /// <summary>
    /// One Stockham pass of radix R after sub-transforms of length Ns: butterfly j &lt; L / R reads terms j + r·L/R, multiplies term r by
    /// e^(∓2πi·r·(j mod Ns)/(Ns·R)), transforms the R terms and writes them to (j / Ns)·Ns·R + (j mod Ns) + q·Ns. Every thread keeps its
    /// butterflies' results in registers between two barriers, so the pass runs in place in one workgroup buffer.
    /// </summary>
    private static string FftPass(long length, int radix, long ns, int threads)
    {
        long span = length / radix;
        long per = (span + threads - 1) / threads;
        long step = length / (ns * radix);
        var sb = new StringBuilder();
        sb.AppendLine(CultureInfo.InvariantCulture, $"  {{ // radix {radix}, sub-transforms of {ns}");
        sb.AppendLine(CultureInfo.InvariantCulture, $"    float4 v[{per * radix}];");
        sb.AppendLine(CultureInfo.InvariantCulture, $"    for (uint i = 0u; i < {per}u; i++) {{");
        sb.AppendLine(CultureInfo.InvariantCulture, $"      uint j = t + i * {threads}u;");
        sb.AppendLine(CultureInfo.InvariantCulture, $"      if (j < {span}u) {{");
        sb.AppendLine(CultureInfo.InvariantCulture, $"        uint k = j % {ns}u;");
        for (int r = 0; r < radix; r++)
        {
            string load = $"buf[j + {r * span}u]";
            string term = r == 0 || ns == 1 ? load : $"cmul({load}, twiddle(p, k * {r * step}u))";
            sb.AppendLine(CultureInfo.InvariantCulture, $"        float4 a{r} = {term};");
        }

        foreach (string line in FftButterfly(radix))
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"        {line}");
        }

        for (int q = 0; q < radix; q++)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"        v[i * {radix}u + {q}u] = y{q};");
        }

        sb.AppendLine("      }");
        sb.AppendLine("    }");
        sb.AppendLine("    GroupMemoryBarrierWithGroupSync();");
        sb.AppendLine(CultureInfo.InvariantCulture, $"    for (uint i = 0u; i < {per}u; i++) {{");
        sb.AppendLine(CultureInfo.InvariantCulture, $"      uint j = t + i * {threads}u;");
        sb.AppendLine(CultureInfo.InvariantCulture, $"      if (j < {span}u) {{");
        sb.AppendLine(CultureInfo.InvariantCulture, $"        uint o = (j / {ns}u) * {ns * radix}u + j % {ns}u;");
        for (int q = 0; q < radix; q++)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"        buf[o + {q * ns}u] = v[i * {radix}u + {q}u];");
        }

        sb.AppendLine("      }");
        sb.AppendLine("    }");
        sb.AppendLine("    GroupMemoryBarrierWithGroupSync();");
        sb.AppendLine("  }");
        return sb.ToString();
    }

    /// <summary>
    /// The R-point transform of a0..a(R−1) into y0..y(R−1). Radix 2 and 4 only add and multiply by ±i (exact); odd radices sum the pairs
    /// s = a_r + a_(R−r), d = ±i·(a_r − a_(R−r)) with the double-f32 constants cos(2π·qr/R) and sin(2π·qr/R).
    /// </summary>
    private static IEnumerable<string> FftButterfly(int radix)
    {
        switch (radix)
        {
            case 2:
                yield return "float4 y0 = cadd(a0, a1), y1 = csub(a0, a1);";
                yield break;
            case 4:
                yield return "float4 e0 = cadd(a0, a2), e1 = csub(a0, a2), o0 = cadd(a1, a3), o1 = jmul(csub(a1, a3));";
                yield return "float4 y0 = cadd(e0, o0), y1 = cadd(e1, o1), y2 = csub(e0, o0), y3 = csub(e1, o1);";
                yield break;
        }

        int half = radix / 2;
        for (int r = 1; r <= half; r++)
        {
            yield return $"float4 s{r} = cadd(a{r}, a{radix - r}), d{r} = jmul(csub(a{r}, a{radix - r}));";
        }

        string y0 = "a0";
        for (int r = 1; r <= half; r++)
        {
            y0 = $"cadd({y0}, s{r})";
        }

        yield return $"float4 y0 = {y0};";
        for (int q = 1; q <= half; q++)
        {
            // y_q = a0 + Σ s_r·cos(2π·qr/R) ± i·d_r·sin(2π·qr/R); y_(R−q) takes the opposite sine terms.
            string re = "a0";
            string im = "float4(0.0, 0.0, 0.0, 0.0)";
            for (int r = 1; r <= half; r++)
            {
                double turn = 2.0 * (q * r % radix) / radix;
                re = $"cadd({re}, cscale(s{r}, {DoubleF32(double.CosPi(turn))}))";
                im = $"cadd({im}, cscale(d{r}, {DoubleF32(double.SinPi(turn))}))";
            }

            yield return $"float4 c{q} = {re}, w{q} = {im};";
            yield return $"float4 y{q} = cadd(c{q}, w{q}), y{radix - q} = csub(c{q}, w{q});";
        }
    }

    /// <summary>A double as a double-f32 constant <c>float2(hi, lo)</c>.</summary>
    private static string DoubleF32(double value)
    {
        float hi = (float)value;
        return $"float2({F(hi)}, {F((float)(value - hi))})";
    }

    /// <summary>The constant table of e^(2πi·t/L) for t &lt; L as double-f32 (cos hi, cos lo, sin hi, sin lo), from f64 (exact at the quadrants).</summary>
    private TensorRef FftTwiddles(long length)
    {
        if (_fftTwiddles.TryGetValue(length, out var table))
        {
            return table;
        }

        var words = new uint[length * 4];
        for (long t = 0; t < length; t++)
        {
            double turn = 2.0 * t / length;
            double cos = double.CosPi(turn);
            double sin = double.SinPi(turn);
            float cosHi = (float)cos;
            float sinHi = (float)sin;
            words[4 * t] = BitConverter.SingleToUInt32Bits(cosHi);
            words[(4 * t) + 1] = BitConverter.SingleToUInt32Bits((float)(cos - cosHi));
            words[(4 * t) + 2] = BitConverter.SingleToUInt32Bits(sinHi);
            words[(4 * t) + 3] = BitConverter.SingleToUInt32Bits((float)(sin - sinHi));
        }

        table = ConstTable($"dft-twiddles {length}", words);
        _fftTwiddles[length] = table;
        return table;
    }
}
