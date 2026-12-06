using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

// Discrete Fourier transforms too long for the importer's dense basis matmul.
internal sealed partial class GraphLowerer
{
    /// <summary>Longest DFT on the device: the twiddle index k·n mod L is formed in 32-bit integers.</summary>
    private const long MaxDeviceDftLength = 1 << 16;

    /// <summary>
    /// Dft (see <c>StandardOps.Dft</c>): FFTs (<see cref="LowerDftFft"/>, <see cref="FftShapeFor"/>) for every length up to
    /// <see cref="MaxDeviceDftLength"/> — in one workgroup where the row fits the device's workgroup memory (#1172), four-step through a global
    /// scratch row beyond that, Bluestein for prime factors above 7 (#1242) — and the direct transform (<see cref="LowerDftDirect"/>) with
    /// <c>SHARPLIGHT_DFT_DIRECT</c>, more output bins than the length or a four-step scratch beyond 32-bit float indices.
    /// </summary>
    private void LowerDft(Node n)
    {
        var x = AsDenseF32(Ref(n.Inputs[0]), "dft");
        if (!DiagnosticSwitches.DirectDft && FftShapeFor(n.Attributes.Get<long>("length"), _opt.MaxSharedMemory) is { } shape
            && n.Attributes.Get<long>("out_bins") <= n.Attributes.Get<long>("length") && (x.Symbol is null || x.Rank > 2)
            && (shape.Columns == 0 || ElementwiseCodegen.ElementCount(x.Shape[..^2]) * shape.Size * 4 <= uint.MaxValue))
        {
            LowerDftFft(n, x, shape);
            return;
        }

        LowerDftDirect(n, x);
    }

    /// <summary>
    /// Dft as a direct transform: one thread per (row, output bin) sums the L input terms with the twiddle
    /// angle 2π·(k·n mod L)/L (exact index arithmetic, quadrant-reduced angle, compensated f32 sums; the CPU provider runs an FFT in f64; #818:
    /// the unreduced angle and plain sums missed Whisper's log-mel bound on Metal in quiet low bins). The inverse of a one-sided
    /// spectrum (<c>real_output</c>) reads the Hermitian extension of the input bins on the fly, as numpy's irfft does.
    /// </summary>
    private void LowerDftDirect(Node n, TensorRef x)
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
        string scale = inverse ? F(1f / length) : "1.0";
        string load = inComponents == 2
            ? "float re = p.in0[xb + m * 2u], im = p.in0[xb + m * 2u + 1u];"
            : "float re = p.in0[xb + m], im = 0.0;";
        string term = realOutput
            ? $$"""
                  // Bin m of the Hermitian extension: the input bins below `used` (DC and Nyquist real), their conjugates mirrored.
                  uint src = m; bool conj = false;
                  if (m >= {{used}}u) { src = {{length}}u - m; conj = true; if (src == 0u || src >= {{used}}u || m <= src) { continue; } }
                  uint xm = src;
                  float re = p.in0[xb + xm * {{inComponents}}u];
                  float im = {{(inComponents == 2 ? $"p.in0[xb + xm * 2u + 1u]" : "0.0")}};
                  if (xm == 0u{{(length % 2 == 0 ? $" || xm == {length / 2}u" : "")}}) { im = 0.0; }
                  if (conj) { im = -im; }
            """
            : $$"""
                  if (m >= {{used}}u) { break; }
                  {{load}}
            """;
        string body = $$"""
              uint row = idx / {{outBins}}u, k = idx % {{outBins}}u;
              uint xb = row * {{inLength * inComponents}}u;
              precise float sr = 0.0, si = 0.0, cr = 0.0, ci = 0.0;
              for (uint m = 0u; m < {{length}}u; m++) {
            {{term}}
                // Twiddle e^(±2πi·r/L) from the quadrant q = round(4r / L) and φ = π·(4r − qL) / (2L), |φ| ≤ π/4: the integer part is exact
                // and the f32 angle error is a quarter of the unreduced one's (quiet bins of long frames resolve to ~1e-7).
                uint r4 = ((k * m) % {{length}}u) * 4u;
                uint q = (r4 + {{length / 2}}u) / {{length}}u;
                float phi = float(int(r4) - int(q * {{length}}u)) * {{F((float)(Math.PI / (2.0 * length)))}};
                // sin / cos of |φ| ≤ π/4 as Taylor polynomials (truncation < 2e-9, ~1 ulp in f32): the backends' builtins are not precise
                // everywhere (#817: NVIDIA's Vulkan driver maps them to the hardware approximation, Whisper's 3 s log-mel missed its bound).
                float p2 = phi * phi;
                float sp = phi * (1.0 + p2 * (-1.6666667e-1 + p2 * (8.3333333e-3 + p2 * (-1.9841270e-4 + p2 * 2.7557319e-6))));
                float cp = 1.0 + p2 * (-0.5 + p2 * (4.1666668e-2 + p2 * (-1.3888889e-3 + p2 * (2.4801587e-5 + p2 * -2.7557319e-7))));
                float c = cp, s = sp;
                if ((q & 3u) == 1u) { c = -sp; s = cp; }
                else if ((q & 3u) == 2u) { c = -cp; s = -sp; }
                else if ((q & 3u) == 3u) { c = sp; s = -cp; }
                {{(inverse ? "" : "s = -s;")}}
                // Compensated (Kahan) sums: quiet bins are a small remainder of large cancelling terms. `precise`: a reassociating
                // compiler folds (nr − sr) − tr to 0 (#817: NVIDIA's Vulkan driver did, Whisper's 47 s log-mel missed its bound).
                precise float tr = re * c - im * s - cr, ti = re * s + im * c - ci;
                precise float nr = sr + tr, ni = si + ti;
                cr = (nr - sr) - tr; ci = (ni - si) - ti;
                sr = nr; si = ni;
              }
              uint ob = idx * {{outComponents}}u;
              p.out0[ob] = sr * {{scale}};
            {{(realOutput ? "" : $"  p.out0[ob + 1u] = si * {scale};")}}
            """;
        EmitGen("dft", [n], y.Shape[..^1], y.Rank > 2 ? y.Symbol : null, [x], [y], body);
    }
}
