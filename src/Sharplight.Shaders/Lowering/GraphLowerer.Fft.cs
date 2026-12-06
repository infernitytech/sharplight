using System.Globalization;
using System.Text;
using Sharplight.Graph;
using Sharplight.Tensors;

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

    /// <summary>Bluestein chirp tables by (length, inverse) and their convolution spectra by (length, inverse, size) (#1242).</summary>
    private readonly Dictionary<(long Length, bool Inverse, long Size), TensorRef> _fftChirps = [];

    /// <summary>
    /// The longest workgroup FFT on a device with <paramref name="maxSharedMemory"/> bytes of workgroup memory (#1172): the row has to fit,
    /// at most <see cref="MaxFftDftLength"/>.
    /// </summary>
    internal static long FftMaxLength(long maxSharedMemory) => Math.Min(MaxFftDftLength, maxSharedMemory / FftBytesPerTerm);

    /// <summary>
    /// The radices of the FFT passes for a transform length (4 first, then 2, 3, 5, 7), or null when the length has another prime factor
    /// or is below 2.
    /// </summary>
    internal static int[]? FftRadices(long length)
    {
        if (length < 2)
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
    /// How a Dft of one length runs as FFTs (#1242). <paramref name="Size"/> is the transform size: the length itself, or for
    /// <paramref name="Bluestein"/> the 2/3/5/7-smooth size ≥ 2L − 1 of the chirp-z convolution. <paramref name="Columns"/> is 0 when one
    /// workgroup holds a row of <paramref name="Size"/> terms; otherwise the size runs as a four-step FFT, Size = Columns · RowLength: column
    /// FFTs of <paramref name="Columns"/> terms (stride RowLength), the twiddle e^(∓2πi·n2·k1/Size), row FFTs of <paramref name="RowLength"/>
    /// terms, each step one kernel through a global scratch row.
    /// </summary>
    internal readonly record struct FftShape(long Size, long Columns, long RowLength, bool Bluestein);

    /// <summary>
    /// The FFT form of a Dft of <paramref name="length"/> points on a device with <paramref name="maxSharedMemory"/> bytes of workgroup
    /// memory, or null for the direct transform: 2/3/5/7-smooth lengths up to <see cref="FftMaxLength"/> in one workgroup (#1022, #1172),
    /// longer smooth lengths as a four-step FFT whose two factors fit a workgroup, other lengths as Bluestein's chirp-z transform over a
    /// smooth size (one workgroup or four-step) — #1242.
    /// </summary>
    internal static FftShape? FftShapeFor(long length, long maxSharedMemory)
    {
        long max = FftMaxLength(maxSharedMemory);
        if (length < 2 || length > MaxDeviceDftLength || max < 4)
        {
            return null;
        }

        bool bluestein = FftRadices(length) is null;
        long size = bluestein ? FftSmoothAtLeast((2 * length) - 1) : length;
        if (size <= max)
        {
            return new FftShape(size, 0, 0, bluestein);
        }

        long columns = FftSplit(size, max);
        return columns == 0 ? null : new FftShape(size, columns, size / columns, bluestein);
    }

    /// <summary>The smallest 2/3/5/7-smooth number ≥ <paramref name="n"/>.</summary>
    private static long FftSmoothAtLeast(long n)
    {
        for (long m = Math.Max(n, 2); ; m++)
        {
            if (FftRadices(m) is not null)
            {
                return m;
            }
        }
    }

    /// <summary>
    /// The column count of a four-step FFT of <paramref name="size"/> terms: the divisor d ≤ √size with both d and size / d at most
    /// <paramref name="max"/> that is closest to √size, or 0 when none exists.
    /// </summary>
    private static long FftSplit(long size, long max)
    {
        long best = 0;
        for (long d = 2; d * d <= size; d++)
        {
            if (size % d == 0 && d <= max && size / d <= max)
            {
                best = d;
            }
        }

        return best;
    }

    /// <summary>
    /// Dft as self-sorting (Stockham) mixed-radix FFTs (#1022). In one workgroup per row (<see cref="FftShape.Columns"/> 0) the kernel loads
    /// the L input terms into workgroup memory (zero beyond the input, or the Hermitian extension of a one-sided spectrum for
    /// <c>real_output</c>, as the direct form reads them), runs one pass per radix (radix-2 / 4 butterflies multiply by ±i only, odd radices
    /// pair the terms r and R − r with constants), and writes the first <c>out_bins</c> bins. Rows longer than the workgroup memory (#1242)
    /// run as a four-step FFT: one workgroup per (row, column) transforms the strided column, multiplies by e^(∓2πi·n2·k1/L) and stores it
    /// to a scratch row, then one workgroup per (row, k1) transforms the scratch row's k1-th contiguous run into bins k1 + L1·k2. Lengths with a
    /// prime factor above 7 run Bluestein's chirp-z: X_k = w_k · Σ_n (x_n·w_n) · conj(w_(k−n)) with w_n = e^(∓πi·n²/L), the cyclic
    /// convolution over a smooth size M ≥ 2L − 1 as FFT, a product with the convolution kernel's spectrum (an f64-rounded constant table,
    /// divided by M), and a second forward FFT of the conjugate (conj(FFT(conj(z))) is M times the inverse).
    /// The twiddles, the chirp and the kernel spectrum come from constant tables rounded from f64 once — no sin / cos on the device (#817:
    /// the builtins are hardware approximations on some backends).
    /// Every value is a double-f32 (hi + lo, TwoSum and fma TwoProduct with <c>precise</c> sums): in plain f32 the passes' roundings
    /// (~eps·‖x‖ per pass) put Whisper's quiet log-mel bins at 2.7e-5 against the 2.8e-5 bound on llvmpipe, worse than the compensated
    /// direct sum (#1022); in double-f32 the FFT is far below both, and still ~10x fewer operations than the direct sum at L = 400.
    /// </summary>
    private void LowerDftFft(Node n, TensorRef x, FftShape shape)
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
        long size = shape.Size;

        // The passes of a Bluestein transform run forward; its direction is in the chirp.
        bool passInverse = inverse && !shape.Bluestein;
        var twiddles = FftTwiddles(size);
        var chirp = shape.Bluestein ? FftChirp(length, inverse) : twiddles;
        var spectrum = shape.Bluestein ? FftChirpSpectrum(length, inverse, size) : twiddles;

        long perSymbol = 1;
        foreach (long d in x.Shape[(x.Symbol is null ? 0 : 1)..^2])
        {
            perSymbol *= d;
        }

        string? symbol = x.Symbol;
        long[] rowDims = x.Shape[..^2];
        var scratch = shape.Columns == 0 ? twiddles : Temp(DataType.F32, [.. rowDims, size * 4], symbol);
        var scratch2 = shape.Columns != 0 && shape.Bluestein ? Temp(DataType.F32, [.. rowDims, size * 4], symbol) : twiddles;
        var source = new StringBuilder();
        source.AppendLine("#include \"math_ext.slang\"");
        source.AppendLine("struct Params { float* in0; uint* tw; uint* chirp; uint* spec; float* s0; float* s1; float* out0; uint rows; };");
        source.Append(FftHelpers(passInverse));
        source.AppendLine($$"""
            float4 load_x(Params p, uint xb, uint m) {
              float re = 0.0, im = 0.0;
            {{FftLoad(length, used, inComponents, realOutput)}}
              return float4(re, 0.0, im, 0.0);
            }
            // Input term n times the chirp (zero past the length: the convolution's padding).
            float4 load_chirped(Params p, uint xb, uint n) {
              if (n >= {{length}}u) { return float4(0.0, 0.0, 0.0, 0.0); }
              return cmul(load_x(p, xb, n), table4(p.chirp, n));
            }
            void store_y(Params p, uint ob, uint k, float4 v) {
              if (k >= {{outBins}}u) { return; }
              p.out0[ob + k * {{outComponents}}u] = v.x * {{(inverse ? F(1f / length) : "1.0")}};
            {{(realOutput ? "" : $"  p.out0[ob + k * 2u + 1u] = v.z * {(inverse ? F(1f / length) : "1.0")};")}}
            }
            // Bin k of a Bluestein transform from the second FFT's term k: conj(·) · w_k (the spectrum carries the 1 / M).
            void store_chirped(Params p, uint ob, uint k, float4 v) {
              if (k >= {{outBins}}u) { return; }
              store_y(p, ob, k, cmul(conj4(v), table4(p.chirp, k)));
            }
            """);
        string header = source.ToString();

        var reads = new List<TensorRef> { x, twiddles };
        if (shape.Bluestein)
        {
            reads.Add(chirp);
            reads.Add(spectrum);
        }

        KernelArg rows = symbol is null ? new UIntArg((uint)perSymbol) : new SymbolArg(symbol, perSymbol);
        KernelArg[] args = [Pointer(x), Pointer(twiddles), Pointer(chirp), Pointer(spectrum), Pointer(scratch), Pointer(scratch2), Pointer(y), rows];
        void Kernel(string step, long terms, long groups, long twiddleScale, string load, string? middle, string store, TensorRef[] stepReads, TensorRef[] writes)
        {
            string code = header + FftKernelMain(terms, groups, twiddleScale, size, inLength * inComponents, outBins * outComponents, load, middle, store);
            var kernel = _compiler.Compile("dft_fft.slang", code, "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
            Emit($"dft_fft{step} {n.Output.Name}", [n],
                [Always(kernel, b =>
                {
                    long count = (symbol is null ? perSymbol : b[symbol] * perSymbol) * groups;
                    return new Grid((uint)Math.Clamp(count, 1, 65535), Grid.Div(count, 65535));
                })],
                args, stepReads, writes);
        }

        TensorRef[] inputs = [.. reads];
        if (shape.Columns == 0)
        {
            string load = shape.Bluestein ? "load_chirped(p, xb, m)" : "load_x(p, xb, m)";
            string? middle = shape.Bluestein ? "buf[k] = conj4(cmul(buf[k], table4(p.spec, k)));" : null;
            string store = shape.Bluestein ? "store_chirped(p, ob, k, v);" : "store_y(p, ob, k, v);";
            Kernel("", size, 1, 1, load, middle, store, inputs, [y]);
            return;
        }

        long columns = shape.Columns;
        long rowLength = shape.RowLength;
        string columnStore = $"s_set(p.s0, sb + k * {rowLength}u + g, cmul(v, twiddle(p, g * k)));";
        string rowLoad = $"s_get(p.s0, sb + g * {rowLength}u + m)";
        string bin = $"g + {columns}u * k";
        if (!shape.Bluestein)
        {
            Kernel(" columns", columns, rowLength, rowLength, $"load_x(p, xb, g + {rowLength}u * m)", null, columnStore, inputs, [scratch]);
            Kernel(" rows", rowLength, columns, columns, rowLoad, null, $"store_y(p, ob, {bin}, v);", [scratch, twiddles], [y]);
            return;
        }

        Kernel(" columns", columns, rowLength, rowLength, $"load_chirped(p, xb, g + {rowLength}u * m)", null, columnStore, inputs, [scratch]);
        Kernel(" rows", rowLength, columns, columns, rowLoad, null, $"s_set(p.s1, sb + {bin}, conj4(cmul(v, table4(p.spec, {bin}))));",
            [scratch, twiddles, spectrum], [scratch2]);
        Kernel(" columns2", columns, rowLength, rowLength, $"s_get(p.s1, sb + g + {rowLength}u * m)", null, columnStore, [scratch2, twiddles], [scratch]);
        Kernel(" rows2", rowLength, columns, columns, rowLoad, null, $"store_chirped(p, ob, {bin}, v);", [scratch, twiddles, chirp], [y]);
    }

    /// <summary>
    /// The entry point of one FFT kernel: workgroup (row, g) of <paramref name="groups"/> per row loads <paramref name="terms"/> terms
    /// (expression <paramref name="load"/> of m, g), runs the passes (twiddle index × <paramref name="twiddleScale"/> into the table of
    /// <paramref name="tableLength"/>), optionally a pointwise <paramref name="middle"/> statement of k and the passes once more, and runs
    /// <paramref name="store"/> for every term k (value v). xb / sb / ob are the row's input, scratch (in terms) and output offsets.
    /// </summary>
    private static string FftKernelMain(long terms, long groups, long twiddleScale, long tableLength, long inRow, long outRow, string load,
        string? middle, string store)
    {
        int[] radices = FftRadices(terms)!;
        long maxSpan = radices.Max(r => terms / r);
        int threads = (int)Math.Min(MaxFftThreads, (maxSpan + 31) / 32 * 32);
        var sb = new StringBuilder();
        sb.AppendLine($$"""
            groupshared float4 buf[{{terms}}];
            [shader("compute")] [numthreads({{threads}}, 1, 1)]
            void main(uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID, uniform Params p) {
              uint wg = gid.y * 65535u + gid.x;
              uint row = wg / {{groups}}u;
              uint g = wg % {{groups}}u;
              if (row >= p.rows) { return; }
              uint t = lt.x;
              uint xb = row * {{inRow}}u;
              uint sb = row * {{tableLength}}u;
              uint ob = row * {{outRow}}u;
              for (uint m = t; m < {{terms}}u; m += {{threads}}u) {
                buf[m] = {{load}};
              }
              GroupMemoryBarrierWithGroupSync();
            """);
        AppendFftPasses(sb, terms, radices, threads, twiddleScale);
        if (middle is not null)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"  for (uint k = t; k < {terms}u; k += {threads}u) {{");
            sb.AppendLine(CultureInfo.InvariantCulture, $"    {middle}");
            sb.AppendLine("  }");
            sb.AppendLine("  GroupMemoryBarrierWithGroupSync();");
            AppendFftPasses(sb, terms, radices, threads, twiddleScale);
        }

        sb.AppendLine($$"""
              for (uint k = t; k < {{terms}}u; k += {{threads}}u) {
                float4 v = buf[k];
                {{store}}
              }
            }
            """);
        return sb.ToString();
    }

    private static void AppendFftPasses(StringBuilder sb, long terms, int[] radices, int threads, long twiddleScale)
    {
        long ns = 1;
        foreach (int radix in radices)
        {
            sb.Append(FftPass(terms, radix, ns, threads, twiddleScale));
            ns *= radix;
        }
    }

    /// <summary>
    /// The double-f32 arithmetic of the FFT kernels: TwoSum / fma TwoProduct with <c>precise</c> sums, complex values as float4
    /// (re.hi, re.lo, im.hi, im.lo), the ±i multiply and twiddle read in the passes' direction, constant-table and scratch accessors.
    /// </summary>
    private static string FftHelpers(bool inverse) => $$"""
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
        float4 conj4(float4 u) { return float4(u.xy, -u.zw); }
        // u times a real double-f32 constant.
        float4 cscale(float4 u, float2 c) { return float4(dd_mul(u.xy, c), dd_mul(u.zw, c)); }
        // ±i·u (the passes' direction).
        float4 jmul(float4 u) { return float4({{(inverse ? "-u.zw, u.xy" : "u.zw, -u.xy")}}); }
        // Entry i of a double-f32 complex constant table (re hi, re lo, im hi, im lo).
        float4 table4(uint* tab, uint i) {
          uint b = 4u * i;
          return float4(asfloat(tab[b]), asfloat(tab[b + 1u]), asfloat(tab[b + 2u]), asfloat(tab[b + 3u]));
        }
        // e^(±2πi·t/N) from the table (cos hi, cos lo, sin hi, sin lo).
        float4 twiddle(Params p, uint t) {
          float4 w = table4(p.tw, t);
          return float4(w.xy, {{(inverse ? "" : "-")}}w.zw);
        }
        // Term i of a double-f32 complex scratch buffer.
        float4 s_get(float* s, uint i) {
          uint b = 4u * i;
          return float4(s[b], s[b + 1u], s[b + 2u], s[b + 3u]);
        }
        void s_set(float* s, uint i, float4 v) {
          uint b = 4u * i;
          s[b] = v.x;
          s[b + 1u] = v.y;
          s[b + 2u] = v.z;
          s[b + 3u] = v.w;
        }

        """;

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
    private static string FftPass(long length, int radix, long ns, int threads, long twiddleScale)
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
            string term = r == 0 || ns == 1 ? load : $"cmul({load}, twiddle(p, k * {r * step * twiddleScale}u))";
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
            StoreDoubleF32(words, t, double.CosPi(turn), double.SinPi(turn));
        }

        table = ConstTable($"dft-twiddles {length}", words);
        _fftTwiddles[length] = table;
        return table;
    }

    /// <summary>The Bluestein chirp w_n = e^(∓πi·n²/L), n &lt; L, as a double-f32 table; n² mod 2L keeps the f64 angle exact.</summary>
    private TensorRef FftChirp(long length, bool inverse)
    {
        if (_fftChirps.TryGetValue((length, inverse, 0), out var table))
        {
            return table;
        }

        var words = new uint[length * 4];
        for (long t = 0; t < length; t++)
        {
            (double re, double im) = FftChirpValue(length, inverse, t);
            StoreDoubleF32(words, t, re, im);
        }

        table = ConstTable($"dft-chirp {length}{(inverse ? " inverse" : "")}", words);
        _fftChirps[(length, inverse, 0)] = table;
        return table;
    }

    /// <summary>
    /// The spectrum of Bluestein's convolution kernel b_n = conj(w_n) (|n| &lt; L, wrapped to <paramref name="size"/>) divided by the size,
    /// computed in f64 on the host and rounded to double-f32 once.
    /// </summary>
    private TensorRef FftChirpSpectrum(long length, bool inverse, long size)
    {
        if (_fftChirps.TryGetValue((length, inverse, size), out var table))
        {
            return table;
        }

        var re = new double[size];
        var im = new double[size];
        for (long t = 0; t < length; t++)
        {
            (double cr, double ci) = FftChirpValue(length, inverse, t);
            re[t] = cr;
            im[t] = -ci;
            if (t > 0)
            {
                re[size - t] = cr;
                im[size - t] = -ci;
            }
        }

        (re, im) = HostFft(re, im);
        var words = new uint[size * 4];
        for (long k = 0; k < size; k++)
        {
            StoreDoubleF32(words, k, re[k] / size, im[k] / size);
        }

        table = ConstTable($"dft-chirp-spectrum {length}{(inverse ? " inverse" : "")} {size}", words);
        _fftChirps[(length, inverse, size)] = table;
        return table;
    }

    private static (double Re, double Im) FftChirpValue(long length, bool inverse, long t)
    {
        double turn = (double)(t * t % (2 * length)) / length;
        return (double.CosPi(turn), inverse ? double.SinPi(turn) : -double.SinPi(turn));
    }

    /// <summary>Entry <paramref name="t"/> of a double-f32 complex table (re hi, re lo, im hi, im lo).</summary>
    private static void StoreDoubleF32(uint[] words, long t, double re, double im)
    {
        float reHi = (float)re;
        float imHi = (float)im;
        words[4 * t] = BitConverter.SingleToUInt32Bits(reHi);
        words[(4 * t) + 1] = BitConverter.SingleToUInt32Bits((float)(re - reHi));
        words[(4 * t) + 2] = BitConverter.SingleToUInt32Bits(imHi);
        words[(4 * t) + 3] = BitConverter.SingleToUInt32Bits((float)(im - imHi));
    }

    /// <summary>
    /// Forward DFT (e^(−2πi·nk/N)) of a 2/3/5/7-smooth length in f64 on the host: recursive decimation in time by the smallest prime
    /// factor, twiddles from exact index products (for Bluestein's constant spectrum, #1242).
    /// </summary>
    internal static (double[] Re, double[] Im) HostFft(double[] re, double[] im)
    {
        int size = re.Length;
        if (size == 1)
        {
            return ([re[0]], [im[0]]);
        }

        int radix = 2;
        while (size % radix != 0)
        {
            radix++;
        }

        int sub = size / radix;
        var parts = new (double[] Re, double[] Im)[radix];
        for (int q = 0; q < radix; q++)
        {
            var pr = new double[sub];
            var pi = new double[sub];
            for (int j = 0; j < sub; j++)
            {
                pr[j] = re[(j * radix) + q];
                pi[j] = im[(j * radix) + q];
            }

            parts[q] = HostFft(pr, pi);
        }

        var outRe = new double[size];
        var outIm = new double[size];
        for (int k = 0; k < size; k++)
        {
            double sr = 0;
            double si = 0;
            for (int q = 0; q < radix; q++)
            {
                double turn = -2.0 * ((long)q * k % size) / size;
                double c = double.CosPi(turn);
                double s = double.SinPi(turn);
                double ar = parts[q].Re[k % sub];
                double ai = parts[q].Im[k % sub];
                sr += (ar * c) - (ai * s);
                si += (ar * s) + (ai * c);
            }

            outRe[k] = sr;
            outIm[k] = si;
        }

        return (outRe, outIm);
    }
}
