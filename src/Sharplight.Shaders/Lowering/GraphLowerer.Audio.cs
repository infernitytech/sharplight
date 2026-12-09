using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Models;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

// Sequence convolutions over a time axis (audio codecs, vocoders, speech encoders).
internal sealed partial class GraphLowerer
{
    private readonly Dictionary<Value, TensorRef> _lstmWeights = [];

    /// <summary>
    /// Conv1d (see <c>StandardOps.Conv1d</c>) as a generated kernel: one thread per output (position, channel) sums the taps of its group's
    /// input channels with zero padding. The input length is read at run time, so the time axis may be symbolic. Weights of any float type
    /// are read in place.
    /// </summary>
    private void LowerConv1d(Node n)
    {
        var a = n.Attributes;
        var x = AsDenseF32(Ref(n.Inputs[0]), "conv1d");
        var w = EnsureDense(Ref(n.Inputs[1]), "conv1d-w");
        var bias = n.Inputs.Length > 2 ? AsDenseF32(Ref(n.Inputs[2]), "conv1d-bias") : null;
        var y = Produce(n.Output);
        long stride = a.Get("stride", 1L);
        long padLeft = a.Get("pad_left", 0L);
        long dilation = a.Get("dilation", 1L);
        long groups = a.Get("groups", 1L);
        long channels = x.Shape[1];
        long outputs = w.Shape[0];
        long perGroup = w.Shape[1];
        long taps = w.Shape[2];
        long outPerGroup = outputs / groups;
        bool reflect = a.Get("pad_mode", "zeros") == "reflect";
        string weight = ToFloat(w.Type, $"p.in1[(o * {perGroup}u + c) * {taps}u + k]");
        // Reflect padding of a signal not longer than the padding mirrors it extended by zeros to padding + 1 samples (transformers' _pad1d).
        long reflectLength = Math.Max(padLeft, a.Get("pad_right", 0L)) + 1;
        string edge = reflect
            ? $"int tl = max(int(p.tin), {reflectLength}); if (ti < 0) {{ ti = -ti; }} else if (ti >= tl) {{ ti = 2 * (tl - 1) - ti; }} if (ti >= int(p.tin)) {{ continue; }}"
            : "if (ti < 0 || ti >= int(p.tin)) { continue; }";
        string biasInit = bias is null ? "0.0" : "p.in2[o]";
        string body = $$"""
              uint t = d0, o = d1;
              uint g = o / {{outPerGroup}}u;
              float acc = {{biasInit}};
              for (uint k = 0u; k < {{taps}}u; k++) {
                int ti = int(t) * {{stride}} - {{padLeft}} + int(k) * {{dilation}};
                {{edge}}
                uint xb = uint(ti) * {{channels}}u + g * {{perGroup}}u;
                for (uint c = 0u; c < {{perGroup}}u; c++) {
                  acc += p.in0[xb + c] * {{weight}};
                }
              }
              p.out0[idx] = acc;
            """;
        KernelArg tin = x.Symbol is null ? new UIntArg((uint)x.Shape[0]) : new SymbolArg(x.Symbol, 1);
        TensorRef[] inputs = bias is null ? [x, w] : [x, w, bias];
        // Constant kernels only: the GEMMs read weights (a kernel computed by the graph keeps the direct form).
        long? gemmRows = groups == 1 && n.Inputs[1].Kind is ValueKind.Weight or ValueKind.Constant ? Conv1dGemmRows(y, outputs, channels * taps, w.Type) : null;
        var outer = _launchCondition;
        if (gemmRows is { } fromRows)
        {
            _launchCondition = b => (outer?.Invoke(b) ?? true) && Rows(b, y) < fromRows;
        }

        if (gemmRows is not { } first || y.Symbol is not null && first > 1)
        {
            EmitGen($"conv1d {n.Output.Name}", [n], y.Shape, y.Symbol, inputs, [y], body, scalars: [("tin", tin)]);
        }

        _launchCondition = outer;
        if (gemmRows is { } minRows)
        {
            LowerConv1dGemm(n, x, w, bias, y, tin, minRows, reflect);
        }
    }

    /// <summary>Output rows of a dense (one group) Conv1d below which the direct kernel stays (#939), for products under <see cref="Conv1dMidRowMinProduct"/>.</summary>
    private const long Conv1dGemmDefaultMinRows = 16;

    /// <summary>
    /// Metal's bound in place of <see cref="Conv1dGemmDefaultMinRows"/> (#1860, Apple M6, docs/benchmarks/1860.md): below
    /// <see cref="Conv1dMidRowMinProduct"/> the direct kernel takes about the same time per layer from 16 to 96 rows (32 ↔ 32 k3 4.4-4.6 µs),
    /// and the im2col GEMM's time steps up from 48 rows (5.1 → 7.3 µs), so at 48-96 rows the GEMM is 1.1-1.6x slower on every 32-channel shape.
    /// From 128 rows the direct kernel's time steps up too and the GEMM wins or ties (32 ↔ 64 k3 1.42x, 32 ↔ 32 k5 1.48x, 32 ↔ 32 k3 1.00x at
    /// 128 rows, 1.4-2.3x at 256). At 16-32 rows the GEMM is 4-22 % faster on 32 ↔ 64 k3 and 32 ↔ 32 k5 / k7 but 13 % slower on 32 ↔ 32 k3:
    /// a single bound gives up the former for the 48-96-row losses.
    /// </summary>
    private const long Conv1dMetalSmallMinRows = 128;

    /// <summary>
    /// Weight elements (outputs · channels · taps) from which a dense Conv1d takes the im2col form at every row count (#985): below 16 rows
    /// its product runs on the matvec kernels (up to 8 rows) or the split-K GEMM, which read the weight once for all rows, while the direct
    /// kernel reads it once per row. RTX 5090, CUDA (#1045, docs/benchmarks/1045.md): from 2^16 the im2col form wins at 1 row too
    /// (128 → 128 k4 15-16 vs 8-10 µs, 1280 → 1280 k3 118 vs 11 µs), below it a single row stays faster on the direct kernel
    /// (64 → 64 k7 5.0 vs 9-11 µs, 96 → 96 k7 6.8-7.1 vs 8.7-9.0 µs).
    /// </summary>
    private const long Conv1dFewRowMinProduct = 1L << 16;

    /// <summary>
    /// Weight elements from which a dense Conv1d below <see cref="Conv1dFewRowMinProduct"/> takes the im2col form from
    /// <see cref="Conv1dMidRowMinRows"/> output rows instead of <see cref="Conv1dGemmDefaultMinRows"/> (#1045, RTX 5090, CUDA): at 4-12 rows
    /// the direct kernel is 1.4-3.6x slower from 64 → 64 k3 (12,288 elements: 17.9 vs 10.7 µs at 4 rows) up to 96 → 96 k7, while
    /// 32 → 64 k3 (6,144) and 32 → 32 k3 (3,072) stay faster direct (10.4 vs 12.8 µs at 4 rows).
    /// </summary>
    private const long Conv1dMidRowMinProduct = 1L << 13;

    /// <summary>
    /// The fewest output rows of the im2col form for products in [<see cref="Conv1dMidRowMinProduct"/>, <see cref="Conv1dFewRowMinProduct"/>):
    /// a single row stays on the direct kernel, from 2 rows im2col wins on every such shape (direct vs im2col at 2 rows: 128 → 128 k3
    /// 26.9 vs 7.4 µs, 64 → 128 k3 15.0 vs 6.8, 64 → 64 k3 9.0 vs 6.6, 64 → 64 k7 8.9 vs 7.6).
    /// </summary>
    private const long Conv1dMidRowMinRows = 2;

    /// <summary>
    /// The fewest output rows from which dense Conv1d <paramref name="y"/> ([T, <paramref name="outputs"/>], reduction
    /// <paramref name="reduction"/> = channels · taps) runs as im2col + GEMM (<see cref="LowerConv1dGemm"/>), or null when it never does: too narrow
    /// a product for a GEMM tile, a reduction the weight kernels cannot walk, or batches that stay below the bound.
    /// </summary>
    private long? Conv1dGemmRows(TensorRef y, long outputs, long reduction, DataType weightType)
    {
        long product = outputs * reduction;
        long first = DiagnosticSwitches.Conv1dGemmMinRows
            ?? (product >= Conv1dFewRowMinProduct ? 1
                : product >= Conv1dMidRowMinProduct ? Conv1dMidRowMinRows
                : _opt.Target == ShaderTarget.Metal ? Conv1dMetalSmallMinRows
                : Conv1dGemmDefaultMinRows);
        if (first <= 0 || outputs < 32 || reduction < 64 || reduction % 32 != 0 || WeightFormat(weightType) is null)
        {
            return null;
        }

        first = Math.Max(first, 1);
        return y.Shape[0] >= first ? first : null;
    }

    /// <summary>
    /// Conv1d <paramref name="n"/> (one group) for batches of <paramref name="minRows"/> output rows and more: one launch copies the taps of
    /// every output row into a scratch row in the weight's own [channel][tap] order (zero or reflect padding), then the dense GEMMs multiply it
    /// with the [O, C·K] view of the kernel, as any matmul of that weight type (#939: Whisper large-v3-turbo's second conv, 1500 × 3840 →
    /// 1280, took 503 ms of the M6's 1.2 s encoder pass on the direct kernel). The bias is added by its own launch.
    /// From <paramref name="minRows"/> ≤ 8 the plan keeps the matmul's few-row kernels (matvecs, Metal's <c>matvec_mma</c>; #985): rows that would
    /// mostly leave a GEMM tile empty read the weight once instead of running an unsplit GEMM.
    /// </summary>
    private void LowerConv1dGemm(Node n, TensorRef x, TensorRef w, TensorRef? bias, TensorRef y, KernelArg tin, long minRows, bool reflect)
    {
        var a = n.Attributes;
        long stride = a.Get("stride", 1L);
        long padLeft = a.Get("pad_left", 0L);
        long dilation = a.Get("dilation", 1L);
        long channels = x.Shape[1];
        long outputs = w.Shape[0];
        long taps = w.Shape[2];
        long k = channels * taps;
        var outer = _launchCondition;
        _launchCondition = b => (outer?.Invoke(b) ?? true) && Rows(b, y) >= minRows;
        var columns = Temp(DataType.F32, [y.Shape[0], k], y.Symbol);
        // Reflect padding as the direct kernel's (transformers' _pad1d when the signal is not longer than the padding).
        long reflectLength = Math.Max(padLeft, a.Get("pad_right", 0L)) + 1;
        string edge = reflect
            ? $"int tl = max(int(p.tin), {reflectLength}); if (ti < 0) {{ ti = -ti; }} else if (ti >= tl) {{ ti = 2 * (tl - 1) - ti; }} if (ti >= int(p.tin)) {{ v = 0.0; }} else"
            : "if (ti < 0 || ti >= int(p.tin)) { v = 0.0; } else";
        // One thread per (row, channel): reads of x are coalesced over the channels, each writes the channel's taps.
        string body = $$"""
              uint t = d0, c = d1;
              uint ob = t * {{k}}u + c * {{taps}}u;
              for (uint j = 0u; j < {{taps}}u; j++) {
                int ti = int(t) * {{stride}} - {{padLeft}} + int(j) * {{dilation}};
                float v;
                {{edge}}
                { v = p.in0[uint(ti) * {{channels}}u + c]; }
                p.out0[ob + j] = v;
              }
            """;
        EmitGen($"conv1d-im2col {n.Output.Name}", [n], [y.Shape[0], channels], y.Symbol, [x], [columns], body, scalars: [("tin", tin)]);
        var weight = w with { Shape = [outputs, k], Strides = [k, 1] };
        var plan = PlanMatMul(n, columns, weight, gemmOnly: minRows > MatvecMaxRows);
        // Rows 9-16 on Metal's two-tile matvec_mma, as LowerMatMul's (#1897: the GEMMs' f16 copy starts above them).
        EmitWideFewRowMma(plan);
        EmitMatMulLaunches(plan, half: null);
        _launchCondition = b => (outer?.Invoke(b) ?? true) && Rows(b, y) >= minRows;
        if (bias is not null)
        {
            EmitGen($"conv1d-bias {n.Output.Name}", [n], y.Shape, y.Symbol, [bias], [y], "p.out0[idx] = p.out0[idx] + p.in0[d1];", outsAreReads: true);
        }

        _launchCondition = outer;
    }

    /// <summary>
    /// SequenceConv2d (see <c>StandardOps.SequenceConv2d</c>) as a generated kernel: one thread per output (time step, channel, feature
    /// position) sums the taps of its group's input channels with zero padding; the input length is read at run time.
    /// </summary>
    private void LowerSequenceConv2d(Node n)
    {
        var a = n.Attributes;
        var x = AsDenseF32(Ref(n.Inputs[0]), "seqconv2d");
        var w = EnsureDense(Ref(n.Inputs[1]), "seqconv2d-w");
        var bias = n.Inputs.Length > 2 ? AsDenseF32(Ref(n.Inputs[2]), "seqconv2d-bias") : null;
        var y = Produce(n.Output);
        var strides = a.Get("strides", new long[] { 1, 1 });
        var pads = a.Get("pads", new long[] { 0, 0, 0, 0 });
        long groups = a.Get("groups", 1L);
        if (PointwiseSequenceConv2dGemm(n, w, strides, pads, groups))
        {
            LowerPointwiseSequenceConv2d(n, x, w, bias, y);
            return;
        }

        long channels = x.Shape[1];
        long width = x.Shape[2];
        long outputs = w.Shape[0];
        long perGroup = w.Shape[1];
        long kt = w.Shape[2];
        long kw = w.Shape[3];
        long outPerGroup = outputs / groups;
        string weight = ToFloat(w.Type, $"p.in1[((o * {perGroup}u + c) * {kt}u + i) * {kw}u + j]");
        string biasInit = bias is null ? "0.0" : "p.in2[o]";
        string body = $$"""
              uint t = d0, o = d1, u = d2;
              uint g = o / {{outPerGroup}}u;
              float acc = {{biasInit}};
              for (uint i = 0u; i < {{kt}}u; i++) {
                int ti = int(t) * {{strides[0]}} - {{pads[0]}} + int(i);
                if (ti < 0 || ti >= int(p.tin)) { continue; }
                for (uint j = 0u; j < {{kw}}u; j++) {
                  int wi = int(u) * {{strides[1]}} - {{pads[1]}} + int(j);
                  if (wi < 0 || wi >= {{width}}) { continue; }
                  for (uint c = 0u; c < {{perGroup}}u; c++) {
                    acc += p.in0[(uint(ti) * {{channels}}u + g * {{perGroup}}u + c) * {{width}}u + uint(wi)] * {{weight}};
                  }
                }
              }
              p.out0[idx] = acc;
            """;
        KernelArg tin = x.Symbol is null ? new UIntArg((uint)x.Shape[0]) : new SymbolArg(x.Symbol, 1);
        TensorRef[] inputs = bias is null ? [x, w] : [x, w, bias];
        EmitGen($"seqconv2d {n.Output.Name}", [n], y.Shape, y.Symbol, inputs, [y], body, scalars: [("tin", tin)]);
    }

    /// <summary>
    /// True when SequenceConv2d <paramref name="n"/> is a pointwise (1×1, stride 1, no padding, one group) convolution of a constant kernel
    /// the matmul kernels can read (#1420): output channels for a GEMM tile, input channels in 32-value blocks. <c>SHARPLIGHT_SEQCONV2D_GEMM=0</c>
    /// keeps the direct kernel.
    /// </summary>
    private static bool PointwiseSequenceConv2dGemm(Node n, TensorRef w, long[] strides, long[] pads, long groups)
        => DiagnosticSwitches.SequenceConv2dGemm && groups == 1 && w.Shape[2] == 1 && w.Shape[3] == 1 && strides.All(s => s == 1) && pads.All(p => p == 0)
           && n.Inputs[1].Kind is ValueKind.Weight or ValueKind.Constant && w.Shape[0] >= 32 && w.Shape[1] >= 64 && w.Shape[1] % 32 == 0
           && WeightFormat(w.Type) is not null;

    /// <summary>
    /// Pointwise SequenceConv2d <paramref name="n"/> (<see cref="PointwiseSequenceConv2dGemm"/>) as one GEMM over every (time step, feature
    /// position) (#1420): y[t, o, u] = Σ_c w[o, c] · x[t, c, u] + b[o]. One launch transposes x [T, C, W] to rows [T, W, C], the matmul kernels
    /// of the weight's type multiply them with the [O, C] view of the kernel into [T, W, O], and one launch transposes that back to [T, O, W]
    /// with the bias. FastConformer's second subsampling convolution (256 → 256 over [735, 256, 32], 3.1 GFLOP) took 9.5 ms of the M6's
    /// encoder on the direct kernel.
    /// </summary>
    private void LowerPointwiseSequenceConv2d(Node n, TensorRef x, TensorRef w, TensorRef? bias, TensorRef y)
    {
        long channels = x.Shape[1];
        long width = x.Shape[2];
        long outputs = w.Shape[0];
        var rows = Temp(DataType.F32, [x.Shape[0], width, channels], x.Symbol);
        EmitGen($"seqconv2d-rows {n.Output.Name}", [n], rows.Shape, rows.Symbol, [x], [rows],
            $"p.out0[idx] = p.in0[(d0 * {channels}u + d2) * {width}u + d1];");
        var product = Temp(DataType.F32, [y.Shape[0], width, outputs], y.Symbol);
        var weight = w with { Shape = [outputs, channels], Strides = [channels, 1] };
        var plan = WithDenseOutput(PlanMatMul(n, rows, weight, gemmOnly: width > MatvecMaxRows), product);
        // Rows 9-16 on Metal's two-tile matvec_mma, as LowerMatMul's (#1897: the GEMMs' f16 copy starts above them).
        var outer = _launchCondition;
        EmitWideFewRowMma(plan);
        EmitMatMulLaunches(plan, half: null);
        _launchCondition = outer;
        string biasTerm = bias is null ? "" : " + p.in1[d1]";
        TensorRef[] inputs = bias is null ? [product] : [product, bias];
        EmitGen($"seqconv2d-cols {n.Output.Name}", [n], y.Shape, y.Symbol, inputs, [y],
            $"p.out0[idx] = p.in0[(d0 * {width}u + d2) * {outputs}u + d1]{biasTerm};");
    }

    /// <summary>
    /// RelativeAttention (see <c>StandardOps.RelativeAttention</c>): Metal 4 tensor operations with f16 products where those are allowed (<see cref="RelativeAttentionTensorOps"/>), the 8x8 f32 simdgroup-matrix kernel on Metal (<see cref="RelativeAttentionFragments"/>), else the tiled kernel where it applies (<see cref="RelativeAttentionTiled"/>),
    /// otherwise one workgroup per (query row, head). The scores are computed twice
    /// (once for the softmax maximum and sum, once per tile of keys whose weights the threads then apply to their output dimensions), so
    /// nothing scales with the row count but the loop trip counts.
    /// </summary>
    private void LowerRelativeAttention(Node n)
    {
        const int Threads = 64;
        if (n.Inputs[0].Shape.Rank == 3 && n.Inputs[3].Shape.Rank == 3 && !n.Inputs[0].Shape[2].IsSymbolic && !n.Inputs[3].Shape[2].IsSymbolic
            && RelativeAttentionTensorOps(n, n.Inputs[0].Shape[2].Fixed, n.Inputs[3].Shape[2].Fixed))
        {
            // The operands as f16 rows (#1837: written by their producers where they can), not the f32 copies below.
            LowerTensorOpRelativeAttention(n, n.Inputs.Length > 5 ? DenseInput(n.Inputs[5], "relattn-spans") : null, Produce(n.Output));
            return;
        }

        var qc = AsDenseF32(Ref(n.Inputs[0]), "relattn-qc");
        var qp = AsDenseF32(Ref(n.Inputs[1]), "relattn-qp");
        var k = AsDenseF32(Ref(n.Inputs[2]), "relattn-k");
        var v = AsDenseF32(Ref(n.Inputs[3]), "relattn-v");
        var pos = AsDenseF32(Ref(n.Inputs[4]), "relattn-p");
        var spans = n.Inputs.Length > 5 ? DenseInput(n.Inputs[5], "relattn-spans") : null;
        var y = Produce(n.Output);
        if (RelativeAttentionFragments(v.Shape[2]))
        {
            LowerFragmentRelativeAttention(n, qc, qp, k, v, pos, spans, y);
            return;
        }

        if (RelativeAttentionTiled(v.Shape[2]))
        {
            LowerTiledRelativeAttention(n, qc, qp, k, v, pos, spans, y);
            return;
        }

        long heads = qc.Shape[1];
        long dim = qc.Shape[2];
        long valueDim = v.Shape[2];
        long slots = (valueDim + Threads - 1) / Threads;
        float scale = n.Attributes.Get("scale", 1f);
        var sb = new StringBuilder();
        sb.AppendLine("#include \"math_ext.slang\"");
        sb.AppendLine(spans is null
            ? "struct Params { float* in0; float* in1; float* in2; float* in3; float* in4; float* out0; uint rows; };"
            : "struct Params { float* in0; float* in1; float* in2; float* in3; float* in4; int* in5; float* out0; uint rows; };");
        sb.AppendLine($"groupshared float red[{Threads}];");
        sb.AppendLine($"groupshared float red2[{Threads}];");
        sb.AppendLine($"groupshared float tile[{Threads}];");
        string range = spans is null
            ? "uint jFirst = 0u; uint jEnd = rows;"
            : "uint jFirst = uint(p.in5[i * 2u]); uint jEnd = min(rows, jFirst + uint(p.in5[i * 2u + 1u]));";
        sb.AppendLine($$"""
            float score(Params p, uint i, uint h, uint j) {
              uint rows = p.rows;
              uint q = (i * {{heads}}u + h) * {{dim}}u;
              uint kb = (j * {{heads}}u + h) * {{dim}}u;
              uint pb = ((rows - 1u - i + j) * {{heads}}u + h) * {{dim}}u;
              float s = 0.0;
              for (uint d = 0u; d < {{dim}}u; d++) {
                s += p.in0[q + d] * p.in2[kb + d] + p.in1[q + d] * p.in4[pb + d];
              }
              return s * {{F(scale)}};
            }
            [shader("compute")] [numthreads({{Threads}}, 1, 1)]
            void main(uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID, uniform Params p) {
              uint rows = p.rows;
              uint i = gid.x / {{heads}}u;
              uint h = gid.x % {{heads}}u;
              if (i >= rows) return;
              uint t = lt.x;
              {{range}}
              float m = -3.0e38;
              float l = 0.0;
              for (uint j = jFirst + t; j < jEnd; j += {{Threads}}u) {
                float s = score(p, i, h, j);
                float mn = max(m, s);
                l = l * exp(m - mn) + exp(s - mn);
                m = mn;
              }
              red[t] = m;
              red2[t] = l;
              GroupMemoryBarrierWithGroupSync();
              for (uint w = {{Threads / 2}}u; w > 0u; w >>= 1) {
                if (t < w) {
                  float ma = red[t], mb = red[t + w];
                  float mn = max(ma, mb);
                  red2[t] = red2[t] * exp(ma - mn) + red2[t + w] * exp(mb - mn);
                  red[t] = mn;
                }
                GroupMemoryBarrierWithGroupSync();
              }
              float M = red[0];
              float L = red2[0];
              float acc[{{slots}}];
              for (uint r = 0u; r < {{slots}}u; r++) { acc[r] = 0.0; }
              for (uint j0 = jFirst; j0 < jEnd; j0 += {{Threads}}u) {
                uint j = j0 + t;
                tile[t] = j < jEnd ? exp(score(p, i, h, j) - M) : 0.0;
                GroupMemoryBarrierWithGroupSync();
                uint count = min({{Threads}}u, jEnd - j0);
                for (uint jj = 0u; jj < count; jj++) {
                  float wgt = tile[jj];
                  uint vb = ((j0 + jj) * {{heads}}u + h) * {{valueDim}}u;
                  for (uint r = 0u; r < {{slots}}u; r++) {
                    uint d = t + r * {{Threads}}u;
                    if (d < {{valueDim}}u) { acc[r] += wgt * p.in3[vb + d]; }
                  }
                }
                GroupMemoryBarrierWithGroupSync();
              }
              uint ob = (i * {{heads}}u + h) * {{valueDim}}u;
              for (uint r = 0u; r < {{slots}}u; r++) {
                uint d = t + r * {{Threads}}u;
                if (d < {{valueDim}}u) { p.out0[ob + d] = L > 0.0 ? acc[r] / L : 0.0; }
              }
            }
            """);
        var kernel = _compiler.Compile("relattn.slang", sb.ToString(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        KernelArg rows = qc.Symbol is null ? new UIntArg((uint)qc.Shape[0]) : new SymbolArg(qc.Symbol, 1);
        string? symbol = qc.Symbol;
        long fixedRows = qc.Shape[0];
        Emit($"relattn {n.Output.Name}", [n],
            [Always(kernel, b => new Grid((uint)((symbol is null ? fixedRows : b[symbol]) * heads)))],
            [Pointer(qc), Pointer(qp), Pointer(k), Pointer(v), Pointer(pos), .. spans is null ? [] : (KernelArg[])[Pointer(spans)], Pointer(y), rows],
            spans is null ? [qc, qp, k, v, pos] : [qc, qp, k, v, pos, spans], [y]);
    }

    /// <summary>
    /// ConvTranspose1d (see <c>StandardOps.ConvTranspose1d</c>): dense ones of a constant kernel as a GEMM and an overlap-add
    /// (<see cref="LowerConvTranspose1dGemm"/>, #1869), others as a generated kernel: one thread per output (position, channel) gathers the input
    /// positions whose taps land on it.
    /// </summary>
    private void LowerConvTranspose1d(Node n)
    {
        var a = n.Attributes;
        var x = AsDenseF32(Ref(n.Inputs[0]), "convt1d");
        var w = EnsureDense(Ref(n.Inputs[1]), "convt1d-w");
        var bias = n.Inputs.Length > 2 ? AsDenseF32(Ref(n.Inputs[2]), "convt1d-bias") : null;
        var y = Produce(n.Output);
        long stride = a.Get("stride", 1L);
        long cropLeft = a.Get("crop_left", 0L);
        long groups = a.Get("groups", 1L);
        long channels = x.Shape[1];
        long perGroup = channels / groups;
        long outPerGroup = w.Shape[1];
        long taps = w.Shape[2];
        KernelArg tin = x.Symbol is null ? new UIntArg((uint)x.Shape[0]) : new SymbolArg(x.Symbol, 1);
        if (ConvTranspose1dGemm(n, channels, outPerGroup * taps, groups))
        {
            LowerConvTranspose1dGemm(n, x, bias, y, tin, stride, cropLeft, outPerGroup, taps);
            return;
        }

        string weight = ToFloat(w.Type, $"p.in1[((g * {perGroup}u + c) * {outPerGroup}u + oi) * {taps}u + k]");
        string biasInit = bias is null ? "0.0" : "p.in2[o]";
        string body = $$"""
              uint u = d0, o = d1;
              uint g = o / {{outPerGroup}}u;
              uint oi = o % {{outPerGroup}}u;
              float acc = {{biasInit}};
              for (uint k = 0u; k < {{taps}}u; k++) {
                int num = int(u) + {{cropLeft}} - int(k);
                if (num < 0 || (num % {{stride}}) != 0) { continue; }
                int ti = num / {{stride}};
                if (ti >= int(p.tin)) { continue; }
                uint xb = uint(ti) * {{channels}}u + g * {{perGroup}}u;
                for (uint c = 0u; c < {{perGroup}}u; c++) {
                  acc += p.in0[xb + c] * {{weight}};
                }
              }
              p.out0[idx] = acc;
            """;
        TensorRef[] inputs = bias is null ? [x, w] : [x, w, bias];
        EmitGen($"convt1d {n.Output.Name}", [n], y.Shape, y.Symbol, inputs, [y], body, scalars: [("tin", tin)]);
    }

    /// <summary>
    /// True when ConvTranspose1d <paramref name="n"/> runs as a GEMM and an overlap-add (<see cref="LowerConvTranspose1dGemm"/>): one group, a
    /// constant f32 / f16 / bf16 kernel, input channels the matmul kernels can walk (≥ 64, in 32-value blocks), ≥ 32 product columns
    /// (output channels · taps) and a product of at least <see cref="Conv1dMidRowMinProduct"/> weight elements (smaller ones keep the direct
    /// kernel, as a Conv1d's few rows). <c>SHARPLIGHT_CONVT1D_GEMM=0</c> keeps the direct kernel.
    /// </summary>
    private static bool ConvTranspose1dGemm(Node n, long channels, long columns, long groups)
    {
        var weight = n.Inputs[1];
        return DiagnosticSwitches.ConvTranspose1dGemm && groups == 1 && weight.Kind is ValueKind.Weight or ValueKind.Constant
            && (weight.Type == DataType.F32 || weight.Type == DataType.F16 || weight.Type == DataType.BF16)
            && channels >= 64 && channels % 32 == 0 && columns >= 32 && channels * columns >= Conv1dMidRowMinProduct;
    }

    /// <summary>
    /// Dense ConvTranspose1d <paramref name="n"/> (<see cref="ConvTranspose1dGemm"/>) as the CPU's form (#1433): the matmul kernels of the
    /// weight's type multiply the input rows [T, C] with the kernel viewed as [C, O·K] into a scratch Z [T, O·K] (through its transpose
    /// [O·K, C], derived on the host at upload like the Lstm's), and one launch adds every Z[t, o·K + k] to output row t·stride + k − crop_left
    /// (one thread per output value, K / stride taps each) with the bias. The direct kernel read the weight strided once per output row:
    /// Mimi's first decoder transposed convolution (1024 → 512, K 16, stride 8) took 2.4 ms per streaming frame and 634 ms for a 112-frame
    /// window on the M6 (#1869).
    /// </summary>
    private void LowerConvTranspose1dGemm(Node n, TensorRef x, TensorRef? bias, TensorRef y, KernelArg tin, long stride, long cropLeft, long outputs, long taps)
    {
        long channels = x.Shape[1];
        long columns = outputs * taps;
        var weight = ConvTranspose1dColumnWeight(n.Inputs[1], channels, columns);
        var z = Temp(DataType.F32, [x.Shape[0], columns], x.Symbol);
        var plan = WithDenseOutput(PlanMatMul(n, x, weight), z);
        // Rows 9-16 on Metal's two-tile matvec_mma, as LowerMatMul's (#1897: the GEMMs' f16 copy starts above them).
        var outer = _launchCondition;
        EmitWideFewRowMma(plan);
        EmitMatMulLaunches(plan, half: null);
        _launchCondition = outer;
        // Output u takes the taps k ≡ u + crop_left (mod stride) of input rows t = (u + crop_left − k) / stride, t falling as k rises (k ≤ u + crop_left keeps t ≥ 0).
        string biasInit = bias is null ? "0.0" : "p.in1[o]";
        string body = $$"""
              uint u = d0, o = d1;
              int num = int(u) + {{cropLeft}};
              float acc = {{biasInit}};
              for (int k = num % {{stride}}; k < {{taps}} && k <= num; k += {{stride}}) {
                int ti = (num - k) / {{stride}};
                if (ti >= int(p.tin)) { continue; }
                acc += p.in0[uint(ti) * {{columns}}u + o * {{taps}}u + uint(k)];
              }
              p.out0[idx] = acc;
            """;
        TensorRef[] inputs = bias is null ? [z] : [z, bias];
        EmitGen($"convt1d-add {n.Output.Name}", [n], y.Shape, y.Symbol, inputs, [y], body, scalars: [("tin", tin)]);
    }

    /// <summary>
    /// The kernel [C, O, K] of a dense ConvTranspose1d as the [O·K, C] matmul weight (its [C, O·K] view transposed), in its own type, transposed
    /// on the host when uploaded (<see cref="DerivedWeightCache"/>: once per process for a model weight).
    /// </summary>
    private TensorRef ConvTranspose1dColumnWeight(Value weight, long channels, long columns)
    {
        var type = weight.Type;
        byte[] Transposed()
        {
            byte[] source;
            if (weight.Kind == ValueKind.Constant)
            {
                source = weight.ConstantData!;
            }
            else
            {
                source = new byte[type.ByteSize(channels * columns)];
                weight.Weight!.Source.Read(0, source);
            }

            int element = (int)type.ByteSize(1);
            var result = new byte[source.Length];
            for (long c = 0; c < channels; c++)
            {
                for (long j = 0; j < columns; j++)
                {
                    source.AsSpan((int)(((c * columns) + j) * element), element).CopyTo(result.AsSpan((int)(((j * channels) + c) * element), element));
                }
            }

            return result;
        }

        WeightInfo Create() => new()
        {
            Name = $"{weight.Name}:{type.Name}:convt1d-columns",
            Type = type,
            Shape = new Shape(columns, channels),
            Source = new TransientWeightSource(type.ByteSize(channels * columns), Transposed, weight.Kind == ValueKind.Weight ? weight.Weight!.Source : null),
        };

        var info = weight.Kind == ValueKind.Weight ? DerivedWeightCache.Get(weight.Weight!, ("convt1d-columns", type.Name, channels, columns), Create) : Create();
        return new TensorRef(NewBuffer(BufferKind.Weight, info.Name, info.ByteSize, w: info), 0, type, [columns, channels], [channels, 1], null);
    }

    /// <summary>Interpolate1d (see <c>StandardOps.Interpolate1d</c>) as a generated kernel: one thread per output (position, channel).</summary>
    private void LowerInterpolate1d(Node n)
    {
        var a = n.Attributes;
        var x = AsDenseF32(Ref(n.Inputs[0]), "interp1d");
        var y = Produce(n.Output);
        long up = a.Get("up", 1L);
        long down = a.Get("down", 1L);
        long channels = x.Shape[1];
        string body = a.Get("mode", "nearest") == "linear"
            ? $$"""
              uint j = d0, c = d1;
              int64_t num = int64_t(2 * j + 1) * {{down}} - {{up}};
              int i0 = 0;
              float frac = 0.0;
              if (num > 0) {
                int64_t den = 2 * {{up}};
                i0 = int(num / den);
                frac = float(num - int64_t(i0) * den) / float(den);
              }
              int i1 = min(i0 + 1, int(p.tin) - 1);
              i0 = min(i0, int(p.tin) - 1);
              float a0 = p.in0[uint(i0) * {{channels}}u + c];
              float a1 = p.in0[uint(i1) * {{channels}}u + c];
              p.out0[idx] = a0 + (a1 - a0) * frac;
            """
            : $$"""
              uint j = d0, c = d1;
              uint i = min(uint(((uint64_t(j) * {{down}}ul) / {{up}}ul)), p.tin - 1u);
              p.out0[idx] = p.in0[i * {{channels}}u + c];
            """;
        KernelArg tin = x.Symbol is null ? new UIntArg((uint)x.Shape[0]) : new SymbolArg(x.Symbol, 1);
        EmitGen($"interp1d {n.Output.Name}", [n], y.Shape, y.Symbol, [x], [y], body, scalars: [("tin", tin)]);
    }

    /// <summary>
    /// Lstm (see <c>StandardOps.Lstm</c>): one workgroup walks the time steps (<c>lstm.slang</c>); with spans one workgroup per sequence.
    /// The kernel reads the recurrent weights transposed (<see cref="LstmRecurrentWeights"/>), so the threads of a step read adjacent
    /// columns (#1858). On CUDA and NVIDIA Vulkan a launch with no more sequences than SMs splits each step's recurrent product over twice
    /// the threads (<see cref="LstmKSplit"/>, #1894, #1921).
    /// </summary>
    private void LowerLstm(Node n)
    {
        var gates = AsDenseF32(Ref(n.Inputs[0]), "lstm-gates");
        var w = LstmRecurrentWeights(n.Inputs[1]);
        var spans = n.Inputs.Length > 2 ? DenseInput(n.Inputs[2], "lstm-spans") : null;
        var y = Produce(n.Output);
        long h = w.Shape[0];
        CompiledKernel Kernel(int ks) => Lib("lstm.slang", "lstm", Macros(("H", h), ("REVERSE", n.Attributes.Get("reverse", false)), ("PER", (h + 255) / 256),
            ("SPANS", spans is not null), ("WF16", w.Type == DataType.F16), ("KS", ks)));
        long Sequences(Bindings b) => spans is null ? 1 : Rows(b, spans);
        Grid LstmGrid(Bindings b) => new((uint)Sequences(b));
        long most = spans is null ? 1 : spans.Shape[0];
        int split = DiagnosticSwitches.LstmKSplit ?? LstmKSplit(w.Type);
        KernelVariant[] variants = DiagnosticSwitches.LstmKSplit is null && split > 1 && most > _opt.ComputeUnits
            ? [new(b => Sequences(b) <= _opt.ComputeUnits, Kernel(split), LstmGrid), new(b => Sequences(b) > _opt.ComputeUnits, Kernel(1), LstmGrid)]
            : [Always(Kernel(split), LstmGrid)];
        Emit($"lstm {n.Output.Name}", [n], variants,
            [Pointer(gates), Pointer(w), Pointer(y), .. spans is null ? [] : (KernelArg[])[Pointer(spans)], TokenArg(gates)],
            spans is null ? [gates, w] : [gates, w, spans], [y]);
    }

    /// <summary>
    /// The K split of <c>lstm.slang</c> for launches with at most <see cref="LoweringOptions.ComputeUnits"/> sequences (#1894): 2 on CUDA,
    /// where one workgroup per SM is latency-bound on its step's recurrent product and 512 threads halve it (RTX 5090, gliner_small's
    /// H = 256: 230 → 121 µs per launch at 1-64 sequences, H = 512 8 x 40: 2.65 → 1.05 ms), while more sequences than SMs need a second
    /// wave of the larger workgroups and lose (220 x 17: 281 → 394 µs), so they keep 1. 2 on NVIDIA Vulkan (<see cref="Runtime.DeviceFeatures.MatrixMmaLayout"/>)
    /// for f16 weights only (#1921, RTX 4090, 128 SMs: H = 256 1-64 x 17 1.4-1.6x, H = 512 8 x 40 1.28x, about even at 128 sequences; f32
    /// weights gain nothing, 0-8 % slower). 1 elsewhere (the Apple M6 lost with it, #1858). <c>SHARPLIGHT_LSTM_KS</c> overrides it for every launch
    /// (<see cref="LowerLstm"/>).
    /// </summary>
    private int LstmKSplit(DataType weights) => _opt.ComputeUnits > 0 && (_opt.Target is ShaderTarget.CudaSource or ShaderTarget.Ptx
        || _opt.Target == ShaderTarget.SpirV && _opt.Has(Runtime.DeviceFeatures.MatrixMmaLayout) && weights == DataType.F16) ? 2 : 1;

    /// <summary>
    /// The recurrent weights of an Lstm ([4H, H]) as the dense [H, 4H] transpose <c>lstm.slang</c> reads, f32 or f16: a weight or constant
    /// is transposed on the host when uploaded (f16 stays f16, f32 / bf16 become f32, or f16 under <see cref="Runtime.MatrixPrecision.Reduced"/>),
    /// a computed value by a copy kernel (f32).
    /// </summary>
    private TensorRef LstmRecurrentWeights(Value weight)
    {
        if (_lstmWeights.TryGetValue(weight, out var cached))
        {
            return cached;
        }

        TensorRef r;
        if (weight.Kind is ValueKind.Weight or ValueKind.Constant && weight.Type.BlockSize == 1 && weight.Shape.Rank == 2
            && (weight.Type == DataType.F32 || weight.Type == DataType.F16 || weight.Type == DataType.BF16))
        {
            long rows = weight.Shape[0].Fixed;
            long columns = weight.Shape[1].Fixed;
            var sourceType = weight.Type;
            // f16 weights stay f16; f32 / bf16 ones become f16 only under MatrixPrecision.Reduced: they feed the recurrent state, which the
            // other precisions keep f32-accurate (as ConvValueBf16).
            var type = sourceType == DataType.F16 || _opt.Compile.AllowReducedPrecision ? DataType.F16 : DataType.F32;
            byte[] Original()
            {
                if (weight.Kind == ValueKind.Constant)
                {
                    return weight.ConstantData!;
                }

                var bytes = new byte[sourceType.ByteSize(rows * columns)];
                weight.Weight!.Source.Read(0, bytes);
                return bytes;
            }

            byte[] Transposed()
            {
                var source = Original();
                if (type != sourceType)
                {
                    var values = WeightValues.Decode(sourceType, source);
                    source = type == DataType.F16
                        ? MemoryMarshal.AsBytes(values.Select(v => (Half)Math.Clamp(v, -65504f, 65504f)).ToArray().AsSpan()).ToArray()
                        : MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
                }

                int element = type.BlockBytes;
                var result = new byte[source.Length];
                for (long row = 0; row < rows; row++)
                {
                    for (long c = 0; c < columns; c++)
                    {
                        source.AsSpan((int)((row * columns + c) * element), element).CopyTo(result.AsSpan((int)((c * rows + row) * element), element));
                    }
                }

                return result;
            }

            WeightInfo Create() => new()
            {
                Name = $"{weight.Name}:{type.Name}:lstm-transposed",
                Type = type,
                Shape = new Shape(columns, rows),
                Source = new TransientWeightSource(type.ByteSize(rows * columns), Transposed, weight.Kind == ValueKind.Weight ? weight.Weight!.Source : null),
            };

            var info = weight.Kind == ValueKind.Weight ? DerivedWeightCache.Get(weight.Weight!, ("lstm-transposed", type.Name, rows, columns), Create) : Create();
            r = new TensorRef(NewBuffer(BufferKind.Weight, info.Name, info.ByteSize, w: info), 0, type, [columns, rows], [rows, 1], null);
        }
        else
        {
            var w = Ref(weight);
            var view = w with { Shape = [w.Shape[1], w.Shape[0]], Strides = [w.Strides[1], w.Strides[0]] };
            r = Temp(DataType.F32, view.Shape, null);
            EmitCopy(view, r, "lstm-w-transpose");
        }

        _lstmWeights[weight] = r;
        return r;
    }
}
