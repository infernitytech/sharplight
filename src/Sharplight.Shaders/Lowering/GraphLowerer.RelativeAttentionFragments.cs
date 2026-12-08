using System.Text;
using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

// RelativeAttention on 8x8 f32 simdgroup matrices (Metal; #1421).
internal sealed partial class GraphLowerer
{
    /// <summary>SIMD-groups of a fragment RelativeAttention workgroup; each owns 8 query rows.</summary>
    private const int RelativeFragGroups = 8;

    /// <summary>Query rows of a fragment RelativeAttention workgroup.</summary>
    private const int RelativeFragRows = 8 * RelativeFragGroups;

    /// <summary>Key rows per step of a fragment RelativeAttention workgroup (the 4 score fragments of a SIMD-group).</summary>
    private const int RelativeFragKeys = 32;

    /// <summary>Head dimensions staged at once for the scores of a fragment RelativeAttention workgroup.</summary>
    private const int RelativeFragDepth = 32;

    /// <summary>Row pitch (floats) of the staged qc / qp / key / position chunks.</summary>
    private const int RelativeFragPitch = RelativeFragDepth + 4;

    /// <summary>Window rows of a SIMD-group's position product: 8 rows x 32 keys use 39 distances, 5 fragments.</summary>
    private const int RelativeFragWindow = 40;

    /// <summary>Row pitch (floats) of a SIMD-group's staged position product.</summary>
    private const int RelativeFragWindowPitch = RelativeFragWindow + 4;

    /// <summary>Floats of the staging area of the fragment kernel: the qc / qp / key / position chunks, or the value rows.</summary>
    /// <param name="valueDim">The value head size.</param>
    private static long RelativeFragStage(long valueDim)
        => Math.Max((long)Math.Max(2 * RelativeFragRows, RelativeFragRows + (2 * RelativeFragKeys)) * RelativeFragPitch, RelativeFragKeys * (valueDim + 4));

    /// <summary>Shared memory of the fragment RelativeAttention kernel (staging area, position products, row ranges).</summary>
    /// <param name="valueDim">The value head size.</param>
    private static long RelativeFragSharedBytes(long valueDim)
        => 4 * (RelativeFragStage(valueDim) + (RelativeFragGroups * 8 * RelativeFragWindowPitch) + (2 * RelativeFragRows) + 2);

    /// <summary>
    /// Whether the tiled RelativeAttention runs on 8x8 f32 simdgroup matrices (<see cref="LowerFragmentRelativeAttention"/>): Metal
    /// devices with simdgroup matrices (<see cref="DeviceFeatures.MatrixF16Small"/>, which Apple GPUs also have in f32), value heads
    /// that are a multiple of 8 up to <see cref="RelativeTileMaxValueDim"/>; <c>SHARPLIGHT_RELATTN_SG=0</c> keeps the scalar kernel.
    /// </summary>
    /// <param name="valueDim">The value head size.</param>
    private bool RelativeAttentionFragments(long valueDim)
        => DiagnosticSwitches.RelativeAttentionFragments && _opt.Target == ShaderTarget.Metal && _opt.Has(DeviceFeatures.MatrixF16Small)
            && valueDim % 8 == 0 && valueDim <= RelativeTileMaxValueDim && RelativeFragSharedBytes(valueDim) <= _opt.MaxSharedMemory;

    /// <summary>
    /// RelativeAttention as a flash kernel on 8x8 f32 simdgroup matrices (#1421, docs/benchmarks/1421.md): one workgroup of
    /// <see cref="RelativeFragGroups"/> SIMD-groups per head and block of 8 x <see cref="RelativeFragGroups"/> query rows walks the keys
    /// in steps of 32. Each SIMD-group first loads its 8 qc and qp rows as A fragments, held in registers for the whole walk (staging them
    /// per step cost as much as the products). Per step, the key rows and the block's position window are staged
    /// <see cref="RelativeFragDepth"/> dimensions at a time; each SIMD-group multiplies its qc rows with the 32 keys (4 fragments, the content
    /// term) and its qp rows with the 40 position rows its distances use (5 fragments, the position term as an 8 x 40 product T with
    /// T[r, u] = qp[r]·p[base + u]). Score (r, c) takes T[r, 7 − r + c], gathered through threadgroup memory (the relative shift). A lane's
    /// score elements share the row of its accumulator elements, so the online softmax runs in registers (4 lanes per row), and the
    /// probabilities become the A fragments of P·V as they are, against the staged value rows. Everything is f32 (operands, products,
    /// sums); every chunk's and every step's fragment products start from zero and are added to f32 registers (as matvec_mma, #907: a
    /// carried 8x8 accumulator lost ~1e-3 relative on the Apple M6).
    /// </summary>
    /// <param name="n">The RelativeAttention node.</param>
    /// <param name="qc">The content queries.</param>
    /// <param name="qp">The position queries.</param>
    /// <param name="k">The keys.</param>
    /// <param name="v">The values.</param>
    /// <param name="pos">The projected relative positions.</param>
    /// <param name="spans">The per-row key ranges, or null.</param>
    /// <param name="y">The output.</param>
    private void LowerFragmentRelativeAttention(Node n, TensorRef qc, TensorRef qp, TensorRef k, TensorRef v, TensorRef pos, TensorRef? spans, TensorRef y)
    {
        const int NSG = RelativeFragGroups;
        const int BQ = RelativeFragRows;
        const int BK = RelativeFragKeys;
        const int DC = RelativeFragDepth;
        const int P = RelativeFragPitch;
        const int TP = RelativeFragWindowPitch;
        const int NT = 32 * NSG;
        const int Window = BQ + BK;
        long heads = qc.Shape[1];
        long dim = qc.Shape[2];
        long valueDim = v.Shape[2];
        long vp = valueDim + 4;
        long frags = valueDim / 8;
        long chunks = (dim + DC - 1) / DC;
        long dimFrags = chunks * (DC / 8);
        int vec = dim % 4 == 0 ? 4 : 1;
        float scale = n.Attributes.Get("scale", 1f);
        long stage = RelativeFragStage(valueDim);
        int wBase = BK * P;
        string range = spans is null
            ? "first = 0u; end = rows;"
            : "first = uint(p.in5[i * 2u]); end = min(rows, first + uint(p.in5[i * 2u + 1u]));";
        string Load(string buffer, string offset) => vec == 4 ? $"*(float4*)({buffer} + {offset})" : $"{buffer}[{offset}]";
        string Stage(int stagedRows, string source) => $$"""
                    for (uint e = t; e < {{stagedRows * DC / vec}}u; e += {{NT}}u) {
                      uint r = e / {{DC / vec}}u;
                      uint d = (e % {{DC / vec}}u) * {{vec}}u;
                      {{(vec == 4 ? "float4" : "float")}} x = 0.0;
                      if (d0 + d < {{dim}}u) {
            {{source}}
                      }
                      {{(vec == 4 ? $"st[r * {P}u + d] = x.x; st[r * {P}u + d + 1u] = x.y; st[r * {P}u + d + 2u] = x.z; st[r * {P}u + d + 3u] = x.w;" : $"st[r * {P}u + d] = x;")}}
                    }
            """;
        string queries = Stage(2 * BQ, $$"""
                        uint qr = i0 + (r % {{BQ}}u);
                        if (qr < rows) {
                          uint gi = (qr * {{heads}}u + h) * {{dim}}u + d0 + d;
                          x = r < {{BQ}}u ? {{Load("p.in0", "gi")}} : {{Load("p.in1", "gi")}};
                        }
            """);
        string keys = Stage(BK + Window, $$"""
                        if (r < {{BK}}u) {
                          uint kr = j0 + r;
                          if (kr < rows) { x = {{Load("p.in2", $"(kr * {heads}u + h) * {dim}u + d0 + d")}}; }
                        } else {
                          int pr = pw + int(r - {{BK}}u);
                          if (pr >= 0 && uint(pr) < posRows) { x = {{Load("p.in4", $"(uint(pr) * {heads}u + h) * {dim}u + d0 + d")}}; }
                        }
            """);
        var sb = new StringBuilder();
        sb.AppendLine("using namespace linalg;");
        sb.AppendLine(spans is null
            ? "struct Params { float* in0; float* in1; float* in2; float* in3; float* in4; float* out0; uint rows; };"
            : "struct Params { float* in0; float* in1; float* in2; float* in3; float* in4; int* in5; float* out0; uint rows; };");
        sb.AppendLine($"groupshared float st[{stage}];");
        sb.AppendLine($"groupshared float ts[{NSG * 8 * TP}];");
        sb.AppendLine($"groupshared uint rowFirst[{BQ}];");
        sb.AppendLine($"groupshared uint rowEnd[{BQ}];");
        sb.AppendLine("groupshared uint keyRange[2];");
        sb.AppendLine($$"""
            typealias RfA = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixA>;
            typealias RfB = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixB>;
            typealias RfC = CoopMat<float, MemoryScope.Subgroup, 8, 8, CoopMatMatrixUse.MatrixAccumulator>;
            // The two elements lane l holds of an 8x8 simdgroup matrix: row rf_row(l), columns rf_col(l) and rf_col(l) + 1 (Apple's layout,
            // as matmul.slang's mm_row / mm_col); the 4 lanes of a row differ in bits 0 and 3.
            uint rf_row(uint l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
            uint rf_col(uint l) { return ((l >> 2) & 2) * 2 + (l & 1) * 2; }
            void rf_set_a(inout RfA m, float2 v)
            {
                __target_switch { case metal: __intrinsic_asm "(*reinterpret_cast<thread float2*>(&(*($0)).thread_elements())) = ($1)"; }
            }
            float2 rf_get(RfC m)
            {
                __target_switch { case metal: __intrinsic_asm "float2(*reinterpret_cast<thread float2*>(&($0).thread_elements()))"; }
            }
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
              uint sg = t / 32u;
              uint lane = t % 32u;
              uint r0 = sg * 8u;
              uint fr = rf_row(lane);
              uint fc = rf_col(lane);
              // The SIMD-group's qc / qp rows as A fragments, held in registers for the whole key walk.
              RfA qa[{{dimFrags}}];
              RfA pa[{{dimFrags}}];
              [ForceUnroll] for (uint ch = 0u; ch < {{chunks}}u; ch++) {
                uint d0 = ch * {{DC}}u;
                GroupMemoryBarrierWithGroupSync();
            {{queries}}
                GroupMemoryBarrierWithGroupSync();
                [ForceUnroll] for (uint s = 0u; s < {{DC / 8}}u; s++) {
                  qa[ch * {{DC / 8}}u + s] = RfA.Load<CoopMatMatrixLayout.RowMajor>(st, r0 * {{P}}u + s * 8u, {{P}}u);
                  pa[ch * {{DC / 8}}u + s] = RfA.Load<CoopMatMatrixLayout.RowMajor>(st, ({{BQ}}u + r0) * {{P}}u + s * 8u, {{P}}u);
                }
              }
              GroupMemoryBarrierWithGroupSync();
              uint jLo = keyRange[0];
              uint jHi = keyRange[1];
              uint myFirst = rowFirst[r0 + fr];
              uint myEnd = rowEnd[r0 + fr];
              // The SIMD-group's position rows: window rows wb .. wb + 39 (window row w is position row pw + w).
              uint wb = {{BQ - 8}}u - r0;
              uint tsBase = sg * {{8 * TP}}u + fr * {{TP}}u;
              float m = -3.0e38;
              float lsum = 0.0;
              float2 o[{{frags}}];
              [ForceUnroll] for (uint f = 0u; f < {{frags}}u; f++) { o[f] = float2(0.0); }
              uint posRows = 2u * rows - 1u;
              for (uint j0 = jLo; j0 < jHi; j0 += {{BK}}u) {
                // Position row of local query r and local key c: (rows - i0 - BQ + j0) + (BQ - 1 - r + c).
                int pw = int(rows) - int(i0) - {{BQ}} + int(j0);
                float2 sc[4];
                float2 sq[5];
                [ForceUnroll] for (uint f = 0u; f < 4u; f++) { sc[f] = float2(0.0); }
                [ForceUnroll] for (uint f = 0u; f < 5u; f++) { sq[f] = float2(0.0); }
                [ForceUnroll] for (uint ch = 0u; ch < {{chunks}}u; ch++) {
                  uint d0 = ch * {{DC}}u;
            {{keys}}
                  GroupMemoryBarrierWithGroupSync();
                  RfC tc[4];
                  RfC tq[5];
                  [ForceUnroll] for (uint f = 0u; f < 4u; f++) { tc[f] = RfC(0.0); }
                  [ForceUnroll] for (uint f = 0u; f < 5u; f++) { tq[f] = RfC(0.0); }
                  [ForceUnroll] for (uint s = 0u; s < {{DC / 8}}u; s++) {
                    [ForceUnroll] for (uint f = 0u; f < 4u; f++) {
                      RfB b = RfB.Load<CoopMatMatrixLayout.ColumnMajor>(st, f * {{8 * P}}u + s * 8u, {{P}}u);
                      tc[f] = coopMatMulAdd<float, false>(qa[ch * {{DC / 8}}u + s], b, tc[f]);
                    }
                    [ForceUnroll] for (uint f = 0u; f < 5u; f++) {
                      RfB b = RfB.Load<CoopMatMatrixLayout.ColumnMajor>(st, {{wBase}}u + (wb + f * 8u) * {{P}}u + s * 8u, {{P}}u);
                      tq[f] = coopMatMulAdd<float, false>(pa[ch * {{DC / 8}}u + s], b, tq[f]);
                    }
                  }
                  [ForceUnroll] for (uint f = 0u; f < 4u; f++) { sc[f] += rf_get(tc[f]); }
                  [ForceUnroll] for (uint f = 0u; f < 5u; f++) { sq[f] += rf_get(tq[f]); }
                  GroupMemoryBarrierWithGroupSync();
                }
                [ForceUnroll] for (uint f = 0u; f < 5u; f++) {
                  ts[tsBase + f * 8u + fc] = sq[f].x;
                  ts[tsBase + f * 8u + fc + 1u] = sq[f].y;
                }
                for (uint e = t; e < {{BK * valueDim / 4}}u; e += {{NT}}u) {
                  uint kr = j0 + e / {{valueDim / 4}}u;
                  uint col = (e % {{valueDim / 4}}u) * 4u;
                  float4 x = kr < rows ? *(float4*)(p.in3 + (kr * {{heads}}u + h) * {{valueDim}}u + col) : float4(0.0);
                  uint so = (e / {{valueDim / 4}}u) * {{vp}}u + col;
                  st[so] = x.x;
                  st[so + 1u] = x.y;
                  st[so + 2u] = x.z;
                  st[so + 3u] = x.w;
                }
                GroupMemoryBarrierWithGroupSync();
                // Scores of row r0 + fr, keys 8 f + fc + e: content + T[fr, 7 - fr + c] (the relative shift), masked outside the row's range.
                float s[8];
                float mx = m;
                [ForceUnroll] for (uint f = 0u; f < 4u; f++) {
                  [ForceUnroll] for (uint e = 0u; e < 2u; e++) {
                    uint c = f * 8u + fc + e;
                    uint j = j0 + c;
                    float x = ((e == 0u ? sc[f].x : sc[f].y) + ts[tsBase + 7u - fr + c]) * {{F(scale)}};
                    s[f * 2u + e] = j >= myFirst && j < myEnd ? x : asfloat(0xff800000u);
                    mx = max(mx, s[f * 2u + e]);
                  }
                }
                mx = max(mx, WaveReadLaneAt(mx, lane ^ 1u));
                mx = max(mx, WaveReadLaneAt(mx, lane ^ 8u));
                float a = exp(m - mx);
                float rs = 0.0;
                [ForceUnroll] for (uint q = 0u; q < 8u; q++) {
                  s[q] = exp(s[q] - mx);
                  rs += s[q];
                }
                rs += WaveReadLaneAt(rs, lane ^ 1u);
                rs += WaveReadLaneAt(rs, lane ^ 8u);
                lsum = lsum * a + rs;
                m = mx;
                RfC tv[{{frags}}];
                [ForceUnroll] for (uint f = 0u; f < {{frags}}u; f++) { tv[f] = RfC(0.0); }
                [ForceUnroll] for (uint ks = 0u; ks < 4u; ks++) {
                  RfA pa8;
                  rf_set_a(pa8, float2(s[ks * 2u], s[ks * 2u + 1u]));
                  [ForceUnroll] for (uint f = 0u; f < {{frags}}u; f++) {
                    RfB b = RfB.Load<CoopMatMatrixLayout.RowMajor>(st, ks * {{8 * vp}}u + f * 8u, {{vp}}u);
                    tv[f] = coopMatMulAdd<float, false>(pa8, b, tv[f]);
                  }
                }
                [ForceUnroll] for (uint f = 0u; f < {{frags}}u; f++) { o[f] = o[f] * a + rf_get(tv[f]); }
                GroupMemoryBarrierWithGroupSync();
              }
              uint i = i0 + r0 + fr;
              if (i < rows) {
                float inv = lsum > 0.0 ? 1.0 / lsum : 0.0;
                uint ob = (i * {{heads}}u + h) * {{valueDim}}u + fc;
                [ForceUnroll] for (uint f = 0u; f < {{frags}}u; f++) {
                  p.out0[ob + f * 8u] = o[f].x * inv;
                  p.out0[ob + f * 8u + 1u] = o[f].y * inv;
                }
              }
            }
            """);
        var kernel = _compiler.Compile("relattn_sg.slang", sb.ToString(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        KernelArg rows = qc.Symbol is null ? new UIntArg((uint)qc.Shape[0]) : new SymbolArg(qc.Symbol, 1);
        string? symbol = qc.Symbol;
        long fixedRows = qc.Shape[0];
        Emit($"relattn {n.Output.Name}", [n],
            [Always(kernel, b => new Grid(Grid.Div(symbol is null ? fixedRows : b[symbol], BQ) * (uint)heads))],
            [Pointer(qc), Pointer(qp), Pointer(k), Pointer(v), Pointer(pos), .. spans is null ? [] : (KernelArg[])[Pointer(spans)], Pointer(y), rows],
            spans is null ? [qc, qp, k, v, pos] : [qc, qp, k, v, pos, spans], [y]);
    }
}
