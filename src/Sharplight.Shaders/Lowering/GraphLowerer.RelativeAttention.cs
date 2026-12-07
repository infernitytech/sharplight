using System.Text;
using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

// RelativeAttention (Transformer-XL relative positions of conformer encoders) as a tiled flash kernel (#1123).
internal sealed partial class GraphLowerer
{
    /// <summary>Query rows of a tiled RelativeAttention workgroup.</summary>
    private const int RelativeTileRows = 64;

    /// <summary>Key rows per step of a tiled RelativeAttention workgroup.</summary>
    private const int RelativeTileKeys = 32;

    /// <summary>Head dimensions staged at once for the scores of a tiled RelativeAttention workgroup.</summary>
    private const int RelativeTileDepth = 16;

    /// <summary>Threads of a tiled RelativeAttention workgroup.</summary>
    private const int RelativeTileThreads = 4 * RelativeTileRows;

    /// <summary>Largest value head size of the tiled RelativeAttention kernel (each thread keeps 4 rows of ⌈Dv / 16⌉ outputs).</summary>
    private const int RelativeTileMaxValueDim = 128;

    /// <summary>
    /// Shared memory of the tiled RelativeAttention kernel: the staging area (the qc / qp / k chunks and the window of
    /// <see cref="RelativeTileRows"/> + <see cref="RelativeTileKeys"/> − 1 position rows of the scores, or the value rows of the
    /// weighted sum), the probabilities and the per-row statistics.
    /// </summary>
    /// <param name="valueDim">The value head size.</param>
    private static long RelativeTileSharedBytes(long valueDim)
        => 4 * (RelativeTileStage(valueDim) + (RelativeTileRows * (RelativeTileKeys + 1)) + (5 * RelativeTileRows) + 2);

    /// <summary>Floats of the staging area of the tiled RelativeAttention kernel.</summary>
    /// <param name="valueDim">The value head size.</param>
    private static long RelativeTileStage(long valueDim)
        => Math.Max((long)((3 * RelativeTileRows) + (2 * RelativeTileKeys) - 1) * (RelativeTileDepth + 1), RelativeTileKeys * valueDim);

    /// <summary>
    /// Whether RelativeAttention runs on the tiled kernel (<see cref="LowerTiledRelativeAttention"/>): value heads up to
    /// <see cref="RelativeTileMaxValueDim"/> whose tiles fit the shared memory; <c>SHARPLIGHT_RELATTN_TILED=0</c> keeps the
    /// one-workgroup-per-row kernel.
    /// </summary>
    /// <param name="valueDim">The value head size.</param>
    private bool RelativeAttentionTiled(long valueDim)
        => DiagnosticSwitches.RelativeAttentionTiled && valueDim <= RelativeTileMaxValueDim && RelativeTileSharedBytes(valueDim) <= _opt.MaxSharedMemory;

    /// <summary>
    /// RelativeAttention (see <c>StandardOps.RelativeAttention</c>) as a flash kernel: one workgroup of 4 x BQ threads per head and
    /// block of BQ = <see cref="RelativeTileRows"/> query rows walks the keys in blocks of 32. Each block's BQ x 32 scores are computed
    /// from shared tiles of the qc / qp rows, the key rows and the BQ + 31 position rows the block's distances use, staged
    /// <see cref="RelativeTileDepth"/> head dimensions at a time (each thread 2 rows x 4 keys, both terms); an online softmax rescales
    /// the running sums; the values are staged and each thread accumulates 4 rows x ⌈Dv / 16⌉ outputs. Compared with one workgroup
    /// per (row, head) computing every score twice from global memory, the q / k / p reads are shared by BQ rows and the scores
    /// computed once (#1123, docs/benchmarks/1123.md: 4.3 → 1.1 ms per Canary 1B layer at 368 rows on the Apple M6). With spans each
    /// row keeps its own key range (masked), the block walks their union.
    /// </summary>
    /// <param name="n">The RelativeAttention node.</param>
    /// <param name="qc">The content queries.</param>
    /// <param name="qp">The position queries.</param>
    /// <param name="k">The keys.</param>
    /// <param name="v">The values.</param>
    /// <param name="pos">The projected relative positions.</param>
    /// <param name="spans">The per-row key ranges, or null.</param>
    /// <param name="y">The output.</param>
    private void LowerTiledRelativeAttention(Node n, TensorRef qc, TensorRef qp, TensorRef k, TensorRef v, TensorRef pos, TensorRef? spans, TensorRef y)
    {
        const int BQ = RelativeTileRows;
        const int BK = RelativeTileKeys;
        const int DC = RelativeTileDepth;
        const int NT = RelativeTileThreads;
        const int Pitch = DC + 1;
        const int Window = BQ + BK - 1;
        long heads = qc.Shape[1];
        long dim = qc.Shape[2];
        long valueDim = v.Shape[2];
        long columns = (valueDim + 15) / 16;
        float scale = n.Attributes.Get("scale", 1f);
        long stage = RelativeTileStage(valueDim);
        int qpBase = BQ * Pitch;
        int kBase = 2 * BQ * Pitch;
        int pBase = ((2 * BQ) + BK) * Pitch;
        int stagedRows = (2 * BQ) + BK + Window;
        string range = spans is null
            ? "first = 0u; end = rows;"
            : "first = uint(p.in5[i * 2u]); end = min(rows, first + uint(p.in5[i * 2u + 1u]));";
        var sb = new StringBuilder();
        sb.AppendLine(spans is null
            ? "struct Params { float* in0; float* in1; float* in2; float* in3; float* in4; float* out0; uint rows; };"
            : "struct Params { float* in0; float* in1; float* in2; float* in3; float* in4; int* in5; float* out0; uint rows; };");
        sb.AppendLine($"groupshared float st[{stage}];");
        sb.AppendLine($"groupshared float sp[{BQ * (BK + 1)}];");
        sb.AppendLine($"groupshared float rowM[{BQ}];");
        sb.AppendLine($"groupshared float rowL[{BQ}];");
        sb.AppendLine($"groupshared float rowA[{BQ}];");
        sb.AppendLine($"groupshared uint rowFirst[{BQ}];");
        sb.AppendLine($"groupshared uint rowEnd[{BQ}];");
        sb.AppendLine("#ifndef SL_UNIFORM\n#define SL_UNIFORM(x) (x)\n#endif");
        sb.AppendLine("groupshared uint keyRange[2];");
        sb.AppendLine($$"""
            [shader("compute")] [numthreads({{NT}}, 1, 1)]
            void main(uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID, uniform Params p) {
              uint rows = p.rows;
              uint blocks = (rows + {{BQ - 1}}u) / {{BQ}}u;
              uint h = gid.x / blocks;
              uint i0 = (gid.x % blocks) * {{BQ}}u;
              uint t = lt.x;
              if (t < {{BQ}}u) {
                uint i = i0 + t;
                uint first = 0u;
                uint end = 0u;
                if (i < rows) { {{range}} }
                rowFirst[t] = first;
                rowEnd[t] = end;
                rowM[t] = -3.0e38;
                rowL[t] = 0.0;
              }
              GroupMemoryBarrierWithGroupSync();
              if (t == 0u) {
                uint lo = 0xffffffffu;
                uint hi = 0u;
                for (uint r = 0u; r < {{BQ}}u; r++) {
                  if (rowEnd[r] > rowFirst[r]) { lo = min(lo, rowFirst[r]); hi = max(hi, rowEnd[r]); }
                }
                keyRange[0] = lo;
                keyRange[1] = hi;
              }
              GroupMemoryBarrierWithGroupSync();
              uint jLo = SL_UNIFORM(keyRange[0]);   // bound the key loop around barriers: workgroup reads, non-uniform to WGSL (#2146)
              uint jHi = SL_UNIFORM(keyRange[1]);
              // Scores: rows sr, sr + 1 and keys sc .. sc + 3 of the block.
              uint sr = (t / 8u) * 2u;
              uint sc = (t % 8u) * 4u;
              // Weighted sum: rows orow .. orow + 3 and value columns ocol + 16 c.
              uint orow = (t / 16u) * 4u;
              uint ocol = t % 16u;
              float acc[{{4 * columns}}];
              [ForceUnroll] for (uint c = 0u; c < {{4 * columns}}u; c++) { acc[c] = 0.0; }
              uint posRows = 2u * rows - 1u;
              for (uint j0 = jLo; j0 < jHi; j0 += {{BK}}u) {
                // Position row of local query r and local key c: (rows - i0 - BQ + j0) + (BQ - 1 - r + c).
                int pw = int(rows) - int(i0) - {{BQ}} + int(j0);
                float s[8];
                [ForceUnroll] for (uint c = 0u; c < 8u; c++) { s[c] = 0.0; }
                for (uint d0 = 0u; d0 < {{dim}}u; d0 += {{DC}}u) {
                  for (uint e = t; e < {{stagedRows * DC}}u; e += {{NT}}u) {
                    uint r = e / {{DC}}u;
                    uint d = e % {{DC}}u;
                    float x = 0.0;
                    if (d0 + d < {{dim}}u) {
                      if (r < {{2 * BQ}}u) {
                        uint qr = i0 + (r % {{BQ}}u);
                        if (qr < rows) {
                          uint o = (qr * {{heads}}u + h) * {{dim}}u + d0 + d;
                          x = r < {{BQ}}u ? p.in0[o] : p.in1[o];
                        }
                      } else if (r < {{(2 * BQ) + BK}}u) {
                        uint kr = j0 + (r - {{2 * BQ}}u);
                        if (kr < rows) { x = p.in2[(kr * {{heads}}u + h) * {{dim}}u + d0 + d]; }
                      } else {
                        int pr = pw + int(r - {{(2 * BQ) + BK}}u);
                        if (pr >= 0 && uint(pr) < posRows) { x = p.in4[(uint(pr) * {{heads}}u + h) * {{dim}}u + d0 + d]; }
                      }
                    }
                    st[r * {{Pitch}}u + d] = x;
                  }
                  GroupMemoryBarrierWithGroupSync();
                  for (uint d = 0u; d < {{DC}}u; d++) {
                    float c0 = st[sr * {{Pitch}}u + d];
                    float c1 = st[(sr + 1u) * {{Pitch}}u + d];
                    float q0 = st[{{qpBase}}u + sr * {{Pitch}}u + d];
                    float q1 = st[{{qpBase}}u + (sr + 1u) * {{Pitch}}u + d];
                    float kv[4];
                    [ForceUnroll] for (uint c = 0u; c < 4u; c++) { kv[c] = st[{{kBase}}u + (sc + c) * {{Pitch}}u + d]; }
                    // Window rows BQ - 2 - sr + sc + u, u = 0..4: row sr + q with key sc + c uses u = 1 - q + c.
                    float pv[5];
                    [ForceUnroll] for (uint u = 0u; u < 5u; u++) { pv[u] = st[{{pBase}}u + ({{BQ - 2}}u - sr + sc + u) * {{Pitch}}u + d]; }
                    [ForceUnroll] for (uint c = 0u; c < 4u; c++) {
                      s[c] += c0 * kv[c] + q0 * pv[c + 1u];
                      s[4u + c] += c1 * kv[c] + q1 * pv[c];
                    }
                  }
                  GroupMemoryBarrierWithGroupSync();
                }
                [ForceUnroll] for (uint q = 0u; q < 2u; q++) {
                  uint r = sr + q;
                  [ForceUnroll] for (uint c = 0u; c < 4u; c++) {
                    uint j = j0 + sc + c;
                    bool live = j >= rowFirst[r] && j < rowEnd[r];
                    sp[r * {{BK + 1}}u + sc + c] = live ? s[q * 4u + c] * {{F(scale)}} : (-1.0 / 0.0);
                  }
                }
                for (uint e = t; e < {{BK * valueDim}}u; e += {{NT}}u) {
                  uint kr = j0 + e / {{valueDim}}u;
                  st[e] = kr < rows ? p.in3[(kr * {{heads}}u + h) * {{valueDim}}u + e % {{valueDim}}u] : 0.0;
                }
                GroupMemoryBarrierWithGroupSync();
                if (t < {{BQ}}u) {
                  float mOld = rowM[t];
                  float mx = mOld;
                  for (uint c = 0u; c < {{BK}}u; c++) { mx = max(mx, sp[t * {{BK + 1}}u + c]); }
                  float sum = 0.0;
                  for (uint c = 0u; c < {{BK}}u; c++) {
                    float w = exp(sp[t * {{BK + 1}}u + c] - mx);
                    sp[t * {{BK + 1}}u + c] = w;
                    sum += w;
                  }
                  float a = exp(mOld - mx);
                  rowA[t] = a;
                  rowL[t] = rowL[t] * a + sum;
                  rowM[t] = mx;
                }
                GroupMemoryBarrierWithGroupSync();
                [ForceUnroll] for (uint q = 0u; q < 4u; q++) {
                  float a = rowA[orow + q];
                  [ForceUnroll] for (uint c = 0u; c < {{columns}}u; c++) { acc[q * {{columns}}u + c] *= a; }
                }
                uint count = min({{BK}}u, jHi - j0);
                for (uint jj = 0u; jj < count; jj++) {
                  float w[4];
                  [ForceUnroll] for (uint q = 0u; q < 4u; q++) { w[q] = sp[(orow + q) * {{BK + 1}}u + jj]; }
                  [ForceUnroll] for (uint c = 0u; c < {{columns}}u; c++) {
                    uint col = ocol + c * 16u;
                    float x = col < {{valueDim}}u ? st[jj * {{valueDim}}u + col] : 0.0;
                    [ForceUnroll] for (uint q = 0u; q < 4u; q++) { acc[q * {{columns}}u + c] += w[q] * x; }
                  }
                }
                GroupMemoryBarrierWithGroupSync();
              }
              [ForceUnroll] for (uint q = 0u; q < 4u; q++) {
                uint i = i0 + orow + q;
                if (i < rows) {
                  float l = rowL[orow + q];
                  float inv = l > 0.0 ? 1.0 / l : 0.0;
                  [ForceUnroll] for (uint c = 0u; c < {{columns}}u; c++) {
                    uint col = ocol + c * 16u;
                    if (col < {{valueDim}}u) { p.out0[(i * {{heads}}u + h) * {{valueDim}}u + col] = acc[q * {{columns}}u + c] * inv; }
                  }
                }
              }
            }
            """);
        var kernel = _compiler.Compile("relattn_tiled.slang", sb.ToString(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        KernelArg rows = qc.Symbol is null ? new UIntArg((uint)qc.Shape[0]) : new SymbolArg(qc.Symbol, 1);
        string? symbol = qc.Symbol;
        long fixedRows = qc.Shape[0];
        Emit($"relattn {n.Output.Name}", [n],
            [Always(kernel, b => new Grid(Grid.Div(symbol is null ? fixedRows : b[symbol], BQ) * (uint)heads))],
            [Pointer(qc), Pointer(qp), Pointer(k), Pointer(v), Pointer(pos), .. spans is null ? [] : (KernelArg[])[Pointer(spans)], Pointer(y), rows],
            spans is null ? [qc, qp, k, v, pos] : [qc, qp, k, v, pos, spans], [y]);
    }
}
