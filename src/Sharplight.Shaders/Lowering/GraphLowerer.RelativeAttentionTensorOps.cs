using System.Text;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

// RelativeAttention on Metal 4 tensor operations with single f16 products (#1481).
internal sealed partial class GraphLowerer
{
    /// <summary>Query rows of a tensor-op RelativeAttention workgroup (two halves of 32 rows, 4 SIMD-groups each).</summary>
    private const int RelativeTmRows = 64;

    /// <summary>Key rows per step of a tensor-op RelativeAttention workgroup.</summary>
    private const int RelativeTmKeys = 32;

    /// <summary>Zero rows before the position rows of the f16 copy (window rows start up to 63 rows before position row 0).</summary>
    private const int RelativeTmPosLead = 64;

    /// <summary>Zero rows after the query / key / value rows and after the position rows of the f16 copy.</summary>
    private const int RelativeTmPad = 64;

    /// <summary>
    /// Whether RelativeAttention runs on Metal 4 tensor operations with single f16 products (<see cref="LowerTensorOpRelativeAttention"/>):
    /// devices with <see cref="DeviceFeatures.MatrixTensorOps"/>, when f16 products are allowed (reduced or fast matrix precision, or the
    /// node's <see cref="StandardOps.F16ProductsAttribute"/>), head sizes that are multiples of 16 and value heads up to
    /// <see cref="RelativeTileMaxValueDim"/>; <c>SHARPLIGHT_RELATTN_TM=0</c> keeps the f32 simdgroup kernel. Strict precision keeps the f32
    /// kernel too: three split-f16 products per term (#999) would run at ~1.0-1.25x its score products before the split's own work
    /// (docs/benchmarks/1481.md).
    /// </summary>
    /// <param name="n">The RelativeAttention node.</param>
    /// <param name="dim">The query / key head size.</param>
    /// <param name="valueDim">The value head size.</param>
    private bool RelativeAttentionTensorOps(Node n, long dim, long valueDim)
        => DiagnosticSwitches.RelativeAttentionTensorOps && _opt.Target == ShaderTarget.Metal && _opt.Has(DeviceFeatures.MatrixTensorOps)
            && (HalfActivations || FastMatrixProducts || n.Attributes.Get(StandardOps.F16ProductsAttribute, false))
            && dim % 16 == 0 && valueDim % 16 == 0 && valueDim <= RelativeTileMaxValueDim;

    /// <summary>
    /// RelativeAttention on Metal 4 tensor operations (<c>matmul2d</c>) with single f16 products (#1481, docs/benchmarks/1481.md). A first
    /// launch writes f16 copies of qc, qp, k, v and the positions with zero rows around them (so the products' device-memory operands never
    /// need bounds). One workgroup of 8 SIMD-groups per head and block of <see cref="RelativeTmRows"/> query rows then walks the keys in
    /// steps of <see cref="RelativeTmKeys"/>: each half of 4 SIMD-groups multiplies its 32 qc rows with the 32 key rows (the content term)
    /// and its 32 qp rows with the 64 position rows their distances use (the position term T, T[r, u] = qp[r]·p[base + u]), both operands
    /// read from the f16 copies in device memory, into threadgroup memory as f32. The softmax reads score (r, c) as content + T[r, 31 − r + c]
    /// (the relative shift, rows local to the half), writes P · 2^14 as f16 (as <c>fa</c>'s FA_PH: keys far below the row's maximum keep
    /// their precision) and each row's correction factor; P·V runs on a cooperative tensor of 64 rows x value head whose elements are carried
    /// in registers between steps and rescaled per row before each product (as <c>fa</c>'s FA_TM).
    /// </summary>
    /// <param name="n">The RelativeAttention node.</param>
    /// <param name="qc">The content queries.</param>
    /// <param name="qp">The position queries.</param>
    /// <param name="k">The keys.</param>
    /// <param name="v">The values.</param>
    /// <param name="pos">The projected relative positions.</param>
    /// <param name="spans">The per-row key ranges, or null.</param>
    /// <param name="y">The output.</param>
    private void LowerTensorOpRelativeAttention(Node n, TensorRef qc, TensorRef qp, TensorRef k, TensorRef v, TensorRef pos, TensorRef? spans, TensorRef y)
    {
        const int BQ = RelativeTmRows;
        const int BK = RelativeTmKeys;
        const int NT = 256;
        const int SP = BK + 4;           // score row pitch (floats)
        const int TP = (2 * BK) + 4;     // position product row pitch (floats)
        const int PP = BK + 8;           // probability row pitch (halves)
        const float PH = 16384f;         // P · 2^14 in f16
        long heads = qc.Shape[1];
        long dim = qc.Shape[2];
        long valueDim = v.Shape[2];
        long hd = heads * dim;
        long hdv = heads * valueDim;
        long maxRows = qc.Shape[0];
        long rowsRegion = (maxRows + RelativeTmPad) * hd;
        long offQp = rowsRegion;
        long offK = 2 * rowsRegion;
        long offV = 3 * rowsRegion;
        long offPos = offV + ((maxRows + RelativeTmPad) * hdv);
        long total = offPos + ((RelativeTmPosLead + (2 * maxRows) - 1 + RelativeTmPad) * hd);
        // Elements per thread of the 64 x valueDim destination on 8 SIMD-groups (as fm's FMT_CAP; bench/results/s315/capacity.swift).
        long cap = BQ * ((valueDim + 63) / 64 * 64) / NT;
        float scale = n.Attributes.Get("scale", 1f);
        var half = Temp(DataType.F16, [total], null);
        KernelArg rows = qc.Symbol is null ? new UIntArg((uint)qc.Shape[0]) : new SymbolArg(qc.Symbol, 1);
        string? symbol = qc.Symbol;
        long fixedRows = qc.Shape[0];

        string copy = $$"""
            struct Params { float* in0; float* in1; float* in2; float* in3; float* in4; half* out0; uint rows; };
            void put(half* o, float4 x)
            {
                o[0] = half(x.x);
                o[1] = half(x.y);
                o[2] = half(x.z);
                o[3] = half(x.w);
            }
            [shader("compute")] [numthreads({{NT}}, 1, 1)]
            void main(uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID, uniform Params p) {
              uint rows = p.rows;
              uint r = gid.x;
              int pr = int(r) - {{RelativeTmPosLead}};
              for (uint e = lt.x * 4u; e < {{hd}}u; e += {{NT * 4}}u) {
                float4 x = pr >= 0 && uint(pr) < 2u * rows - 1u ? *(float4*)(p.in4 + uint(pr) * {{hd}}u + e) : float4(0.0);
                put(p.out0 + {{offPos}}u + r * {{hd}}u + e, x);
                if (r < rows + {{RelativeTmPad}}u) {
                  bool live = r < rows;
                  put(p.out0 + r * {{hd}}u + e, live ? *(float4*)(p.in0 + r * {{hd}}u + e) : float4(0.0));
                  put(p.out0 + {{offQp}}u + r * {{hd}}u + e, live ? *(float4*)(p.in1 + r * {{hd}}u + e) : float4(0.0));
                  put(p.out0 + {{offK}}u + r * {{hd}}u + e, live ? *(float4*)(p.in2 + r * {{hd}}u + e) : float4(0.0));
                }
              }
              if (r < rows + {{RelativeTmPad}}u) {
                for (uint e = lt.x * 4u; e < {{hdv}}u; e += {{NT * 4}}u) {
                  put(p.out0 + {{offV}}u + r * {{hdv}}u + e, r < rows ? *(float4*)(p.in3 + r * {{hdv}}u + e) : float4(0.0));
                }
              }
            }
            """;
        var copyKernel = _compiler.Compile("relattn_tm_f16.slang", copy, "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        Emit($"relattn-tm f16 {n.Output.Name}", [n],
            [Always(copyKernel, b => new Grid((uint)((2 * (symbol is null ? fixedRows : b[symbol])) - 1 + RelativeTmPosLead + RelativeTmPad)))],
            [Pointer(qc), Pointer(qp), Pointer(k), Pointer(v), Pointer(pos), Pointer(half), rows], [qc, qp, k, v, pos], [half]);

        string prelude = $$"""
            #include <metal_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            namespace sl_rat
            {
            typedef metal::tensor<device half, metal::dextents<int32_t, 2>, metal::tensor_inline> DH;
            typedef metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline> TH;
            typedef metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline> TF;
            using qk_op = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(32, {{BK}}, {{dim}}, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>>;
            using qp_op = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(32, {{2 * BK}}, {{dim}}, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>>;
            using pv_op = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor({{BQ}}, {{valueDim}}, {{BK}}, false, false, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), metal::execution_simdgroups<8>>;
            }
            // Half `sub` of the block: s[32 rows] = qc · kᵀ, t[32 rows] = qp · wᵀ over the 64 window rows w.
            template <size_t SN, size_t TN>
            static inline void sl_rat_scores(device half* qc, device half* qp, device half* k, device half* w, threadgroup metal::array<float, SN>& s,
                threadgroup metal::array<float, TN>& t, uint sub)
            {
                auto tq = sl_rat::DH(qc, metal::dextents<int32_t, 2>({{dim}}, 32), metal::array<int, 2>({1, {{hd}}}));
                auto tk = sl_rat::DH(k, metal::dextents<int32_t, 2>({{dim}}, {{BK}}), metal::array<int, 2>({1, {{hd}}}));
                auto ts = sl_rat::TF(&s[sub * {{32 * SP}}], metal::dextents<int32_t, 2>({{BK}}, 32), metal::array<int, 2>({1, {{SP}}}));
                sl_rat::qk_op mk;
                mk.run(tq, tk, ts);
                auto tp = sl_rat::DH(qp, metal::dextents<int32_t, 2>({{dim}}, 32), metal::array<int, 2>({1, {{hd}}}));
                auto tw = sl_rat::DH(w, metal::dextents<int32_t, 2>({{dim}}, {{2 * BK}}), metal::array<int, 2>({1, {{hd}}}));
                auto tt = sl_rat::TF(&t[sub * {{32 * TP}}], metal::dextents<int32_t, 2>({{2 * BK}}, 32), metal::array<int, 2>({1, {{TP}}}));
                sl_rat::qp_op mp;
                mp.run(tp, tw, tt);
            }
            // Elements past CAP get NaN instead of stale registers should a chip report a larger capacity (as sl_fat_cap_guard, #913).
            template <size_t CAP, typename C>
            static inline void sl_rat_cap_guard(thread C& c)
            {
                for (int i = int(CAP); i < int(c.get_capacity()); i++) c[i] = NAN;
            }
            // acc = diag(r) acc + p · v
            template <size_t PN, size_t RN, size_t CAP>
            static inline void sl_rat_pv(threadgroup metal::array<half, PN>& p, device half* v, threadgroup metal::array<float, RN>& r,
                thread metal::array<float, CAP>& acc)
            {
                sl_rat::pv_op mm;
                auto tp = sl_rat::TH(&p[0], metal::dextents<int32_t, 2>({{BK}}, {{BQ}}), metal::array<int, 2>({1, {{PP}}}));
                auto tv = sl_rat::DH(v, metal::dextents<int32_t, 2>({{valueDim}}, {{BK}}), metal::array<int, 2>({1, {{hdv}}}));
                auto c = mm.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
                int n = metal::min(int(CAP), int(c.get_capacity()));
                for (int i = 0; i < n; i++) c[i] = c.is_valid_element(i) ? acc[i] * r[c.get_multidimensional_index(i)[1]] : 0.0f;
                sl_rat_cap_guard<CAP>(c);
                mm.run(tp, tv, c);
                for (int i = 0; i < n; i++) acc[i] = c[i];
            }
            // o[row] = acc[row] * r[row] for the block's first `rows` rows
            template <size_t RN, size_t CAP>
            static inline void sl_rat_store(threadgroup metal::array<float, RN>& r, thread metal::array<float, CAP>& acc, device float* o, int rows)
            {
                sl_rat::pv_op mm;
                auto c = mm.template get_destination_cooperative_tensor<sl_rat::TH, sl_rat::DH, float>();
                int n = metal::min(int(CAP), int(c.get_capacity()));
                for (int i = 0; i < n; i++) c[i] = c.is_valid_element(i) ? acc[i] * r[c.get_multidimensional_index(i)[1]] : 0.0f;
                sl_rat_cap_guard<CAP>(c);
                auto to = metal::tensor(o, metal::dextents<int32_t, 2>({{valueDim}}, rows), metal::array<int, 2>({1, {{hdv}}}));
                c.store(to);
            }
            """;
        string range = spans is null
            ? "first = 0u; end = rows;"
            : "first = uint(p.in1[i * 2u]); end = min(rows, first + uint(p.in1[i * 2u + 1u]));";
        var sb = new StringBuilder();
        sb.AppendLine("#define RAT_PRELUDE R\"(");
        sb.AppendLine(prelude);
        sb.AppendLine(")\"");
        sb.AppendLine(spans is null
            ? "struct Params { half* in0; float* out0; uint rows; };"
            : "struct Params { half* in0; int* in1; float* out0; uint rows; };");
        sb.AppendLine($"groupshared float sS[{BQ * SP}];");
        sb.AppendLine($"groupshared float sT[{BQ * TP}];");
        sb.AppendLine($"groupshared half sP[{BQ * PP}];");
        sb.AppendLine($"groupshared float sR[{BQ}];");
        sb.AppendLine($"groupshared uint rowFirst[{BQ}];");
        sb.AppendLine($"groupshared uint rowEnd[{BQ}];");
        sb.AppendLine("groupshared uint keyRange[2];");
        sb.AppendLine($$"""
            void rat_scores(half* qc, half* qp, half* k, half* w, __constref groupshared float[{{BQ * SP}}] s, __constref groupshared float[{{BQ * TP}}] t, uint sub)
            {
                __target_switch { case metal: __requirePrelude(RAT_PRELUDE); __intrinsic_asm "sl_rat_scores($0, $1, $2, $3, *($4), *($5), $6)"; }
            }
            void rat_pv(__constref groupshared half[{{BQ * PP}}] pr, half* v, __constref groupshared float[{{BQ}}] r, inout float acc[{{cap}}])
            {
                __target_switch { case metal: __requirePrelude(RAT_PRELUDE); __intrinsic_asm "sl_rat_pv(*($0), $1, *($2), *($3))"; }
            }
            void rat_store(__constref groupshared float[{{BQ}}] r, inout float acc[{{cap}}], float* o, int rows)
            {
                __target_switch { case metal: __requirePrelude(RAT_PRELUDE); __intrinsic_asm "sl_rat_store(*($0), *($1), $2, $3)"; }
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
                for (uint q = 0u; q < {{BQ}}u; q++) {
                  if (rowEnd[q] > rowFirst[q]) { lo = min(lo, rowFirst[q]); hi = max(hi, rowEnd[q]); }
                }
                keyRange[0] = lo;
                keyRange[1] = hi;
              }
              GroupMemoryBarrierWithGroupSync();
              uint jLo = keyRange[0];
              uint jHi = keyRange[1];
              uint sg = t / 32u;
              uint lane = t % 32u;
              uint sub = sg / 4u;
              // Softmax: row r of the block, keys q * 8 .. q * 8 + 7 of the step (4 lanes per row).
              uint r = sg * 8u + lane / 4u;
              uint rl = r % 32u;
              uint q = lane % 4u;
              uint myFirst = rowFirst[r];
              uint myEnd = rowEnd[r];
              half* qcRows = p.in0 + (i0 + sub * 32u) * {{hd}}u + h * {{dim}}u;
              half* qpRows = p.in0 + {{offQp}}u + (i0 + sub * 32u) * {{hd}}u + h * {{dim}}u;
              float m = -3.0e38;
              float lsum = 0.0;
              float acc[{{cap}}];
              [ForceUnroll] for (uint e = 0u; e < {{cap}}u; e++) { acc[e] = 0.0; }
              for (uint j0 = jLo; j0 < jHi; j0 += {{BK}}u) {
                // Window rows of half `sub`: position rows pw + 32 (1 - sub) .. + 63, pw = rows - i0 - BQ + j0 (stored RelativeTmPosLead rows on).
                uint w0 = uint(int(rows) - int(i0) - {{BQ}} + int(j0) + int((1u - sub) * 32u) + {{RelativeTmPosLead}});
                rat_scores(qcRows, qpRows, p.in0 + {{offK}}u + j0 * {{hd}}u + h * {{dim}}u, p.in0 + {{offPos}}u + w0 * {{hd}}u + h * {{dim}}u, sS, sT, sub);
                GroupMemoryBarrierWithGroupSync();
                float s[8];
                float mx = m;
                [ForceUnroll] for (uint e = 0u; e < 8u; e++) {
                  uint c = q * 8u + e;
                  uint j = j0 + c;
                  float x = (sS[r * {{SP}}u + c] + sT[r * {{TP}}u + 31u - rl + c]) * {{F(scale)}};
                  s[e] = j >= myFirst && j < myEnd ? x : asfloat(0xff800000u);
                  mx = max(mx, s[e]);
                }
                mx = max(mx, WaveReadLaneAt(mx, lane ^ 1u));
                mx = max(mx, WaveReadLaneAt(mx, lane ^ 2u));
                float a = exp(m - mx);
                float rs = 0.0;
                [ForceUnroll] for (uint e = 0u; e < 8u; e++) {
                  s[e] = exp(s[e] - mx);
                  rs += s[e];
                  sP[r * {{PP}}u + q * 8u + e] = half(s[e] * {{F(PH)}});
                }
                rs += WaveReadLaneAt(rs, lane ^ 1u);
                rs += WaveReadLaneAt(rs, lane ^ 2u);
                lsum = lsum * a + rs;
                m = mx;
                if (q == 0u) { sR[r] = a; }
                GroupMemoryBarrierWithGroupSync();
                rat_pv(sP, p.in0 + {{offV}}u + j0 * {{hdv}}u + h * {{valueDim}}u, sR, acc);
              }
              GroupMemoryBarrierWithGroupSync();
              if (q == 0u) { sR[r] = lsum > 0.0 ? 1.0 / (lsum * {{F(PH)}}) : 0.0; }
              GroupMemoryBarrierWithGroupSync();
              if (i0 < rows) {
                rat_store(sR, acc, p.out0 + i0 * {{hdv}}u + h * {{valueDim}}u, int(min(rows - i0, {{BQ}}u)));
              }
            }
            """);
        var kernel = _compiler.Compile("relattn_tm.slang", sb.ToString(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        Emit($"relattn-tm {n.Output.Name}", [n],
            [Always(kernel, b => new Grid(Grid.Div(symbol is null ? fixedRows : b[symbol], BQ) * (uint)heads))],
            [Pointer(half), .. spans is null ? [] : (KernelArg[])[Pointer(spans)], Pointer(y), rows],
            spans is null ? [half] : [half, spans], [y]);
    }
}
