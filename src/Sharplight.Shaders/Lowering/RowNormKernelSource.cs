using System.Text;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Generates the Slang source of a row-normalization kernel fused with elementwise work before it (computing the
/// normalized value) and/or after it (consuming <c>nrm</c>), one workgroup per row. Pass 1 evaluates the pre statements,
/// writes the pass-1 outputs and reduces the sum of squares; pass 2 re-evaluates the pre statements (cheaper than keeping
/// a row in shared memory), forms <c>nrm</c>, runs the post statements and writes the pass-2 outputs. With a head norm
/// (<see cref="HeadNormExpression"/>) a first pass reduces the sum of squares of the head norm's input, and both later passes form
/// <c>nrmh</c>, the head norm's value, before the pre statements: a row norm, an elementwise group and a row norm in one launch (e.g. a
/// post-norm, the residual add and the next pre-norm).
/// </summary>
internal sealed class RowNormKernelSource
{
    /// <summary>Threads per workgroup (one workgroup per row): 256, or up to 1024 for long rows.</summary>
    public int Threads { get; init; } = 256;

    /// <summary>
    /// Lanes of the reduction order (0: <see cref="Threads"/>): the sums of squares are formed as by a workgroup of this many threads (one
    /// partial per lane over the values lane + j * lanes, in order of j; subgroup sums of 32 lanes; the subgroup sums added in order), whatever
    /// the threads. A multiple of <see cref="Threads"/>; each thread keeps lanes / threads partials. The 256-thread norm of rows that also
    /// take 1024-thread workgroups (decode steps) sums in the wide form's order, so a row's norm does not depend on the step's rows (#1453:
    /// the two forms differed in the last bit). Needs subgroup operations and one workgroup per row.
    /// </summary>
    public int ReductionLanes { get; init; }

    /// <summary>Partial sums per thread (<see cref="ReductionLanes"/> / <see cref="Threads"/>, at least 1).</summary>
    private int Parts => ReductionLanes > Threads ? ReductionLanes / Threads : 1;

    /// <summary>Unrolling (all loads issued first) is used up to this many elements per thread.</summary>
    public const long MaxUnrolledIterations = 32;

    /// <summary>
    /// Rows per workgroup of the subgroup-row layout (#1215), or 0 for one workgroup per row. Each 32-lane subgroup owns one row, lane l
    /// holding its values l + 32 j in registers: the sums of squares are subgroup sums (no shared memory, no barriers), and the E4M3 rows
    /// of <see cref="Fp8Output"/> are quantized from those registers (each 128-value group is four of a lane's values, its scale a
    /// subgroup maximum, so the codes and scales are quantize_fp8's) and stored a byte per value. <see cref="Threads"/> must be
    /// 32 x this. Requires subgroup operations with 32 lanes (CUDA), a row length that is a multiple of 32 (of 128 with
    /// <see cref="Fp8Output"/>) and at most <see cref="MaxSubgroupRowLength"/>, and no <see cref="Q8Output"/> or <see cref="Fp4Output"/>.
    /// </summary>
    public int SubgroupRows { get; init; }

    /// <summary>Longest row of the subgroup-row layout: eight values per lane.</summary>
    public const long MaxSubgroupRowLength = 256;

    private readonly StringBuilder _sb = new();
    private long[] _pitches = [];
    private long _rowLength;
    private long _iterations;
    private bool _unroll;

    /// <summary>Broadcast shape of the elementwise work; the last axis is the normalized one.</summary>
    public required long[] Shape { get; init; }

    /// <summary>Tensors read by the statements, as <c>a0 .. aN</c>.</summary>
    public required List<TensorRef> Inputs { get; init; }

    /// <summary>
    /// f32 inputs (by index) that hold bf16 values instead while the step's row count <c>p.rows</c> is at least the given one (#1229): their
    /// writer then stores element e as the 16-bit word e of the input's bytes, so the norm loads half the bytes (see <c>out_store</c> in
    /// state16.slang). Such inputs are dense in <see cref="Shape"/>.
    /// </summary>
    public IReadOnlyDictionary<int, long> Bf16Inputs { get; init; } = new Dictionary<int, long>();

    /// <summary>
    /// Load expressions of inputs (by index) replacing the elementwise load (#1148: views of bf16 planes, see
    /// <c>GraphLowerer.ElementwiseBf16Loads</c>, with their step condition on <c>p.rows</c>).
    /// </summary>
    public IReadOnlyDictionary<int, string> CustomLoads { get; init; } = new Dictionary<int, string>();

    /// <summary>Statements evaluated in both passes before the norm.</summary>
    public required List<string> PreStatements { get; init; }

    /// <summary>Expression whose square is accumulated.</summary>
    public required string NormExpression { get; init; }

    /// <summary>Outputs written in pass 1.</summary>
    public required List<(TensorRef Ref, string Expr)> Pass1Outputs { get; init; }

    /// <summary>True when the kernel leaves out the pass-1 stores (another launch stored those values, <see cref="RowNormStoredForm"/>).</summary>
    public bool SkipPass1Stores { get; init; }

    /// <summary>Statements evaluated in pass 2 after <c>nrm</c> is known.</summary>
    public required List<string> PostStatements { get; init; }

    /// <summary>Outputs written in pass 2.</summary>
    public required List<(TensorRef Ref, string Expr)> Pass2Outputs { get; init; }

    /// <summary>
    /// Pass-2 outputs (by index) written only while the step's row count <c>p.rows</c> satisfies the given Slang condition;
    /// others are always written. f16 outputs store the value rounded as <c>f32tof16</c> does.
    /// </summary>
    public IReadOnlyDictionary<int, string> Pass2Guards { get; init; } = new Dictionary<int, string>();

    /// <summary>
    /// Pass-2 f16 outputs (by index) that are row-ranged copies (common.slang, <c>f16_range_scale</c>) of an unbounded value (#1147: a gated
    /// norm's product norm · silu(z)): the norm stores the value unscaled (as a plain f16 output, under its guard), raises the reader row's
    /// flag (output <c>Flags</c>, u32 per reader row of <c>Group</c> norm rows: atomic max of the bits of the magnitudes from 2^15 on) and
    /// stores the f32 value into output <c>Source</c> wherever its f16 value reaches 2^15 (even where that output's own guard leaves the f32
    /// rows out), so that <c>f16_range_fixup</c> (<c>FIXUP_FROM_HALF</c>) completes the flagged rows after the launch. The flags output gets no
    /// store of its own.
    /// </summary>
    public IReadOnlyDictionary<int, (int Source, int Flags, long Group)> RangedHalfOutputs { get; init; } = new Dictionary<int, (int, int, long)>();

    /// <summary>
    /// Pass-2 f16 outputs (by index) that are complete row-ranged copies (common.slang, <c>f16_range_scale</c>) of an unbounded value
    /// (#2349: the residual sum a Gemma 4 layer's per-layer-input gate GEMM reads): pass 2 keeps the row's values in registers, the row's
    /// largest magnitude is reduced across the workgroup, then the values are stored times the row's range scale and thread 0 stores the
    /// scale word at byte offset <c>ScaleOffset</c> of the output (row r's word at ScaleOffset + 4 r), all while the Slang condition
    /// <c>Guard</c> on <c>p.rows</c> holds: the bytes <c>to_f16_ranged</c> writes, without flags or a fixup launch. Needs the unrolled
    /// one-workgroup-per-row form (no subgroup rows) and subgroup operations.
    /// </summary>
    public IReadOnlyDictionary<int, (long ScaleOffset, string Guard)> CompleteRangedHalfOutputs { get; init; } = new Dictionary<int, (long, string)>();

    /// <summary>
    /// A pass-2 output (by index) that receives the value as E4M3 activation rows of the fp8 GEMM (per row: the codes, then one
    /// f32 scale per 128 values, as <c>quantize_fp8</c> writes them) for steps of <c>MinRows</c> rows or more. The row's values
    /// pass through shared memory, so that each subgroup quantizes 128 consecutive ones; the arithmetic is quantize_fp8's.
    /// Requires 32-lane subgroups and a row length that is a multiple of 128. <c>Group</c> norm rows form one reader row (#1117: per-head
    /// norms read as one row by the output projection): norm row r is part r % Group of reader row r / Group (its codes after
    /// those of the earlier parts, its scales after theirs); MinRows then counts norm rows.
    /// </summary>
    public (int Index, long MinRows, long Group)? Fp8Output { get; init; }

    /// <summary>
    /// Row capacity of the dense copy of the <see cref="Fp8Output"/> scales (<c>[row length / 128][capacity]</c> f32 after that many
    /// rows, read by the hand-written FP8 GEMM), or 0 for none.
    /// </summary>
    public long Fp8DenseScaleCapacity { get; init; }

    /// <summary>
    /// A pass-2 output (by index) that receives the value as the q8_1 activation rows of the integer-dot matvecs (per reader row of
    /// <c>ReaderRow</c> values, a multiple of the row length: the int8 codes, then per 32 values the f32 pair (d, d * sum of codes), as
    /// <c>quantize_q8_1</c> writes them) while the Slang condition <c>Guard</c> on <c>p.rows</c> holds. The row's values pass through
    /// shared memory, so that eight lanes quantize 32 consecutive ones; the arithmetic is quantize_q8_1's, so the rows are the same.
    /// Requires subgroup operations and a row length that is a multiple of 32. Not with <see cref="Fp8Output"/>.
    /// </summary>
    public (int Index, long ReaderRow, string Guard)? Q8Output { get; init; }

    /// <summary>
    /// With <see cref="Q8Output"/>: the values are integers in [-128, 127] (the int8 codes of a static quantization, #1702), stored as they
    /// are with block scale 1, as <c>quantize_q8_1</c>'s <c>Q8_INTEGER</c> form does.
    /// </summary>
    public bool Q8Integer { get; init; }

    /// <summary>
    /// With <see cref="Q8Integer"/> for rows read whole (<c>ReaderRow</c> = the row length) on 32-lane subgroups: pass 2 stores each code
    /// byte where it computes it and the block sums are subgroup sums, since a subgroup's lanes hold 32 consecutive values of the row, one
    /// q8_1 block (no shared row, no barrier). Set by <see cref="Build"/>.
    /// </summary>
    private bool Q8Direct => Q8Integer && Q8Output is { } q8 && q8.ReaderRow == Shape[^1] && SubgroupSize32 && Threads % 32 == 0;

    /// <summary>True when the target's subgroups have 32 lanes (<see cref="Q8Integer"/>'s direct stores).</summary>
    public bool SubgroupSize32 { get; init; }

    /// <summary>
    /// A pass-2 output (by index, as 32-bit words) that receives the value as the FP4 GEMM's activation rows (<c>ActivationCode.Fp4</c>, the
    /// planar layout of <c>quantize_fp4.cu</c>: groups of 128 rows, each its rows' K / 2 code bytes, a scale plane of 1 KB per 128 values and the
    /// rows' f32 global scales) for steps of <c>MinRows</c> rows or more (#1126). The row's values pass through shared memory; the row maximum
    /// is reduced across the workgroup, then each thread codes 16-value groups with quantize_fp4's arithmetic (<c>fp4_group</c> in e4m3.slang).
    /// Requires 32-lane subgroups and a row length that is a multiple of 256. Not with <see cref="Fp8Output"/> or <see cref="Q8Output"/>.
    /// </summary>
    public (int Index, long MinRows)? Fp4Output { get; init; }

    /// <summary>
    /// With <see cref="Fp4Output"/>: code each 16-value group on four threads (<c>fp4_quad</c> in e4m3.slang, quad shuffles) instead of one,
    /// when the workgroup has a thread per four values of the row (#1209: the 1024-thread "wide" decode workgroups, which code a
    /// 4096-value row in one round instead of on a quarter of their threads). Only set where the kernel codes rows: compiled in but unused,
    /// the quad form still costs the 16-row decode step of Qwen3-8B-FP4 0.03 ms (RTX PRO 6000).
    /// </summary>
    public bool Fp4QuadCoding { get; init; }

    /// <summary>
    /// A pass-2 output (by index, as 32-bit words) that receives the value as the split-f16 GEMM's activation rows (<c>split_rows</c>' layout,
    /// data.slang: per row K hi halves, K lo halves (<c>Halves</c> 1: none) and the f32 1 / split_scale of the row's largest magnitude) for
    /// steps of <c>MinRows</c> rows or more (#1352). The row's values pass through shared memory; the row maximum is reduced across the
    /// workgroup, then each thread splits eight values as split_rows does (<c>split8_scaled</c>), so the rows are bit-identical to its.
    /// Requires subgroup operations and a row length that is a multiple of 32. Not with <see cref="Fp8Output"/>, <see cref="Q8Output"/> or
    /// <see cref="Fp4Output"/>.
    /// </summary>
    public (int Index, long MinRows, int Halves)? SplitOutput { get; init; }

    /// <summary>True when a per-column f32 weight scales the normalized value.</summary>
    public required bool HasWeight { get; init; }

    /// <summary>
    /// The head norm's input expression (or null for none): reduced in a first pass, its normalized value <c>nrmh</c> (times the head
    /// weight <c>p.wh</c> with <see cref="HeadHasWeight"/>) defined before the pre statements of both later passes.
    /// </summary>
    public string? HeadNormExpression { get; init; }

    /// <summary>True when a per-column f32 weight scales the head norm's value.</summary>
    public bool HeadHasWeight { get; init; }

    /// <summary>The head norm's mode (see <see cref="Mode"/>).</summary>
    public int HeadMode { get; init; }

    /// <summary>The head norm's epsilon.</summary>
    public float HeadEpsilon { get; init; }

    /// <summary>
    /// 0 for RMS norm (mean of squares), 1 for L2 norm (sum of squares), <see cref="NoNorm"/> for none: no first pass and no
    /// <c>nrm</c>, only the post statements and the pass-2 outputs (#1148: an elementwise group in the row form, so that it writes its
    /// GEMM readers' quantized rows).
    /// </summary>
    public required int Mode { get; init; }

    /// <summary><see cref="Mode"/> of a row kernel without a norm.</summary>
    public const int NoNorm = 2;

    /// <summary>
    /// <see cref="Mode"/> of a LayerNorm (#1702): the row's mean in a first pass, the mean of the squared deviations in a second (as
    /// <c>layernorm_wg</c>), then <c>nrm = (x - mean) · rsqrt(var + eps)</c> times the weight plus the bias (<see cref="HasBias"/>). Not as a head norm.
    /// </summary>
    public const int LayerNormMode = 3;

    /// <summary>True when a per-column f32 bias (<c>p.b</c>) is added to the normalized, weighted value (<see cref="LayerNormMode"/> only).</summary>
    public bool HasBias { get; init; }

    /// <summary>The pass being generated: false for the sums of squares (or a LayerNorm's mean), true for a LayerNorm's deviations.</summary>
    private bool _deviationPass;

    /// <summary>Epsilon added before the reciprocal square root.</summary>
    public required float Epsilon { get; init; }

    /// <summary>
    /// True when the subgroup reduction keeps one partial sum per 4 lanes (subgroups have at least 4) instead of one per thread: a small
    /// array keeps the kernel's shared memory within what a programmatic dependent finds next to a running kernel without any (CUDA:
    /// 1 KB plus the driver's reservation; benchmarks.md section 100.3). Targets without dependent launches keep the per-thread array.
    /// </summary>
    public bool CompactReduction { get; init; }

    /// <summary>True when subgroup arithmetic may be used for the reduction.</summary>
    public required bool UseSubgroupOps { get; init; }

    /// <summary>Builds the kernel source.</summary>
    public string Build()
    {
        _pitches = ElementwiseCodegen.Pitches(Shape);
        _rowLength = Shape[^1];
        // Fixed trip count per thread. Short rows (decode: one workgroup per row, latency bound) are fully
        // unrolled with every load issued before any store: inputs and outputs are plain pointers that may alias, so
        // an interleaved load/store loop would serialize one memory round trip per element. The loaded values stay in
        // registers for the second pass.
        _iterations = SubgroupRows > 0 ? _rowLength / 32 : (_rowLength + Threads - 1) / Threads;
        _unroll = SubgroupRows > 0 || _iterations <= MaxUnrolledIterations;
        if (SubgroupRows > 0 && (Threads != 32 * SubgroupRows || !UseSubgroupOps || _rowLength % (Fp8Output is null ? 32 : 128) != 0
            || _rowLength > MaxSubgroupRowLength || (Q8Output is not null && !Q8Direct) || Fp4Output is not null
            || SplitOutput is not null))
        {
            throw new InvalidOperationException($"Row norm: no subgroup-row layout for {_rowLength}-value rows on {Threads} threads.");
        }

        if (SplitOutput is not null && (!UseSubgroupOps || _rowLength % 32 != 0 || Fp8Output is not null || Q8Output is not null || Fp4Output is not null))
        {
            throw new InvalidOperationException($"Row norm: no split rows for {_rowLength}-value rows next to other quantized rows or without subgroup operations.");
        }

        if (CompleteRangedHalfOutputs.Count > 0 && (!_unroll || SubgroupRows > 0 || !UseSubgroupOps))
        {
            throw new InvalidOperationException($"Row norm: no complete ranged f16 copy of {_rowLength}-value rows on {Threads} threads.");
        }

        if (Parts > 1 && (ReductionLanes % Threads != 0 || SubgroupRows > 0 || !UseSubgroupOps))
        {
            throw new InvalidOperationException($"Row norm: no {ReductionLanes}-lane reduction order on {Threads} threads.");
        }

        if (Mode == NoNorm && HeadNormExpression is not null)
        {
            throw new InvalidOperationException("Row norm: a head norm needs a norm after it.");
        }

        if (HasBias && Mode != LayerNormMode)
        {
            throw new InvalidOperationException("Row norm: a bias only with a LayerNorm.");
        }

        AppendParams();
        if (SubgroupRows == 0)
        {
            // One entry per subgroup of the reduction order's lanes at least (32 of 1024 with 256 threads).
            _sb.AppendLine($"groupshared float red[{Math.Max(UseSubgroupOps && CompactReduction ? Math.Max(1, Threads / 4) : Threads, ReductionLanes / 4)}];");
        }

        if (SubgroupRows == 0 && (Fp8Output is not null || (Q8Output is not null && !Q8Direct) || Fp4Output is not null || SplitOutput is not null))
        {
            // One padding word per 32 values: the quantization's lanes read four consecutive values each (a stride of four words),
            // which without it fall into the same banks four ways.
            _sb.AppendLine($"groupshared float qrow[{_rowLength + _rowLength / 32}];");
        }

        _sb.AppendLine($"[shader(\"compute\")] [numthreads({Threads}, 1, 1)]");
        _sb.AppendLine("void main(uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID, uniform Params p) {");
        // Subgroup rows: every lane of a subgroup has the same row, so a subgroup past the last row leaves as a whole (no barriers follow).
        _sb.AppendLine(SubgroupRows > 0
            ? $"  uint row = gid.x * {SubgroupRows}u + (lt.x >> 5); if (row >= p.rows) return; uint lane = lt.x & 31u;"
            : "  uint row = gid.x; if (row >= p.rows) return;");
        if (_unroll)
        {
            AppendUnrolledLoads();
        }

        if (HeadNormExpression is not null)
        {
            _sb.AppendLine(PartialDeclaration("ssh"));
            AppendHeadPass();
            AppendReduction("ssh", "toth");
            _sb.AppendLine(HeadMode == 0
                ? $"  float hscale = rsqrt(toth / {GraphLowerer.F((float)_rowLength)} + {GraphLowerer.F(HeadEpsilon)});"
                : $"  float hscale = rsqrt(toth + {GraphLowerer.F(HeadEpsilon)});");
            if (SubgroupRows == 0)
            {
                _sb.AppendLine("  GroupMemoryBarrierWithGroupSync();");   // every thread has read the head sums before red is reused
            }
        }

        if (Mode == LayerNormMode)
        {
            // The mean, then the mean of the squared deviations (red is reused: every thread has read the first sums before).
            _sb.AppendLine(PartialDeclaration("sm"));
            AppendPass(second: false);
            AppendReduction("sm", "tots");
            _sb.AppendLine($"  float mean = tots / {GraphLowerer.F((float)_rowLength)};");
            if (SubgroupRows == 0)
            {
                _sb.AppendLine("  GroupMemoryBarrierWithGroupSync();");
            }

            _deviationPass = true;
            _sb.AppendLine(PartialDeclaration("ss"));
            AppendPass(second: false);
            _deviationPass = false;
            AppendReduction("ss", "tot");
            _sb.AppendLine($"  float scale = rsqrt(tot / {GraphLowerer.F((float)_rowLength)} + {GraphLowerer.F(Epsilon)});");
        }
        else if (Mode != NoNorm)
        {
            _sb.AppendLine(PartialDeclaration("ss"));
            AppendPass(second: false);
            AppendReduction("ss", "tot");
            _sb.AppendLine(Mode == 0
                ? $"  float scale = rsqrt(tot / {GraphLowerer.F((float)_rowLength)} + {GraphLowerer.F(Epsilon)});"
                : $"  float scale = rsqrt(tot + {GraphLowerer.F(Epsilon)});");
        }

        if (SubgroupRows > 0 && Fp8Output is not null)
        {
            _sb.AppendLine($"  float qv[{_iterations}];");
        }

        foreach (int c in CompleteRangedHalfOutputs.Keys)
        {
            _sb.AppendLine($"  float rc{c}[{_iterations}]; float rcm{c} = 0;");
        }

        AppendPass(second: true);
        AppendFp8Quantization();
        AppendQ8Quantization();
        AppendFp4Quantization();
        AppendSplitRows();
        AppendCompleteRangedHalves();
        _sb.AppendLine("}");
        return _sb.ToString();
    }

    /// <summary>The q8_1 rows of <see cref="Q8Output"/> from the values pass 2 left in <c>qrow</c>, as <c>quantize_q8_1</c> computes them.</summary>
    private void AppendQ8Quantization()
    {
        if (Q8Output is not { } q8 || Q8Direct)
        {
            return;
        }

        long quads = _rowLength / 4;
        long readerWords = (q8.ReaderRow + q8.ReaderRow / 4) / 4;
        long rowsPerReader = q8.ReaderRow / _rowLength;
        int output = Pass1Outputs.Count + q8.Index;
        _sb.AppendLine($"  if ({q8.Guard}) {{");
        _sb.AppendLine("    GroupMemoryBarrierWithGroupSync();");
        _sb.AppendLine($"    uint* qr = (uint*)p.out{output} + (row / {rowsPerReader}u) * {readerWords}u;");
        _sb.AppendLine($"    uint part = row % {rowsPerReader}u;");
        _sb.AppendLine("    uint lane = WaveGetLaneIndex();");
        _sb.AppendLine($"    for (uint c0 = 0; c0 < {quads}u; c0 += {Threads}u) {{");
        _sb.AppendLine("      uint c = c0 + lt.x;");
        _sb.AppendLine($"      bool live = c < {quads}u;");
        _sb.AppendLine($"      float4 v = live ? {QuadLoad} : float4(0.0, 0.0, 0.0, 0.0);");
        if (Q8Integer)
        {
            _sb.AppendLine("      float d = 1.0;");
            _sb.AppendLine("      int4 q = int4(v);");
        }
        else
        {
            _sb.AppendLine("      float amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));");
            _sb.AppendLine("      [ForceUnroll] for (uint m = 1; m < 8; m <<= 1) amax = max(amax, WaveReadLaneAt(amax, lane ^ m));");
            _sb.AppendLine("      float d = amax / 127.0;");
            _sb.AppendLine("      float id = d > 0 ? 1.0 / d : 0.0;");
            _sb.AppendLine("      int4 q = int4(round(v * id));");
        }

        _sb.AppendLine("      int s = q.x + q.y + q.z + q.w;");
        _sb.AppendLine("      [ForceUnroll] for (uint m = 1; m < 8; m <<= 1) s += WaveReadLaneAt(s, lane ^ m);");
        _sb.AppendLine("      if (live) {");
        _sb.AppendLine($"        qr[part * {quads}u + c] = (uint(q.x) & 0xFF) | ((uint(q.y) & 0xFF) << 8) | ((uint(q.z) & 0xFF) << 16) | (uint(q.w) << 24);");
        _sb.AppendLine($"        if ((c & 7u) == 0) {{ uint b = {q8.ReaderRow / 4}u + (part * {_rowLength / 32}u + c / 8u) * 2u; qr[b] = asuint(d); qr[b + 1] = asuint(d * float(s)); }}");
        _sb.AppendLine("      }");
        _sb.AppendLine("    }");
        _sb.AppendLine("  }");
    }

    /// <summary>Values 4c .. 4c + 3 of the row from <c>qrow</c> (value i at word i + i / 32).</summary>
    private static string QuadLoad => "float4(qrow[c * 4 + c / 8], qrow[c * 4 + 1 + c / 8], qrow[c * 4 + 2 + c / 8], qrow[c * 4 + 3 + c / 8])";

    /// <summary>The E4M3 rows of <see cref="Fp8Output"/> from the values pass 2 left in <c>qrow</c>.</summary>
    private void AppendFp8Quantization()
    {
        if (Fp8Output is not { } fp8)
        {
            return;
        }

        // A reader row holds fp8.Group norm rows: this row is its part row % Group (values, then the scales of every part).
        long group = fp8.Group;
        long readerLength = _rowLength * group;
        long words = readerLength / 4 + readerLength / 128;
        int output = Pass1Outputs.Count + fp8.Index;
        if (SubgroupRows > 0)
        {
            AppendSubgroupFp8Quantization(fp8, readerLength, words, output);
            return;
        }

        _sb.AppendLine($"  if (p.rows >= {fp8.MinRows}u) {{");
        _sb.AppendLine("    GroupMemoryBarrierWithGroupSync();");
        _sb.AppendLine($"    uint readerRow = row / {group}u, part = row % {group}u;");
        _sb.AppendLine($"    uint* qr = (uint*)p.out{output} + readerRow * {words}u;");
        // Unrolled where every lane has the same quads (4096-wide rows: four), so the groups' subgroup maxima overlap.
        long quads = _rowLength / 4;
        _sb.AppendLine(quads % Threads == 0
            ? $"    [ForceUnroll] for (uint q = 0; q < {quads / Threads}u; q++) {{ uint c = lt.x + q * {Threads}u;"
            : $"    for (uint c = lt.x; c < {quads}u; c += {Threads}u) {{");
        _sb.AppendLine($"      float4 v = {QuadLoad};");
        _sb.AppendLine("      float d = e4m3_group_scale(v);");
        _sb.AppendLine($"      qr[part * {quads}u + c] = e4m3_pack4(v, d);");
        _sb.AppendLine($"      if ((c & 31u) == 0) qr[{readerLength / 4}u + part * {_rowLength / 128}u + c / 32u] = asuint(d);");
        if (Fp8DenseScaleCapacity > 0)
        {
            long dense = Fp8DenseScaleCapacity * words;
            _sb.AppendLine($"      if ((c & 31u) == 0) ((uint*)p.out{output})[{dense}u + (part * {_rowLength / 128}u + c / 32u) * {Fp8DenseScaleCapacity}u + readerRow] = asuint(d);");
        }
        _sb.AppendLine("    }");
        _sb.AppendLine("  }");
    }

    /// <summary>
    /// The E4M3 rows of <see cref="Fp8Output"/> in the subgroup-row layout from the lanes' values <c>qv</c>: group g of 128 values is
    /// qv[4g .. 4g + 3] of every lane (value lane + 32 j), its scale e4m3_group_scale's subgroup maximum and its codes e4m3_pack4's
    /// arithmetic, one byte store per value (32 consecutive bytes per store of a subgroup).
    /// </summary>
    private void AppendSubgroupFp8Quantization((int Index, long MinRows, long Group) fp8, long readerLength, long words, int output)
    {
        long groups = _rowLength / 128;
        _sb.AppendLine($"  if (p.rows >= {fp8.MinRows}u) {{");
        _sb.AppendLine($"    uint readerRow = row / {fp8.Group}u, part = row % {fp8.Group}u;");
        _sb.AppendLine($"    uint* qr = (uint*)p.out{output} + readerRow * {words}u;");
        _sb.AppendLine($"    uint8_t* qb = (uint8_t*)qr + part * {_rowLength}u;");
        _sb.AppendLine($"    [ForceUnroll] for (uint g = 0; g < {groups}u; g++) {{");
        _sb.AppendLine("      float d = e4m3_group_scale(float4(qv[g * 4], qv[g * 4 + 1], qv[g * 4 + 2], qv[g * 4 + 3]));");
        _sb.AppendLine("      float id = d > 0 ? 1.0 / d : 0.0;");
        _sb.AppendLine("      [ForceUnroll] for (uint k = 0; k < 4; k++) qb[g * 128u + k * 32u + lane] = uint8_t(e4m3_code(qv[g * 4 + k] * id));");
        _sb.AppendLine($"      if (lane == 0) qr[{readerLength / 4}u + part * {groups}u + g] = asuint(d);");
        if (Fp8DenseScaleCapacity > 0)
        {
            long dense = Fp8DenseScaleCapacity * words;
            _sb.AppendLine($"      if (lane == 0) ((uint*)p.out{output})[{dense}u + (part * {groups}u + g) * {Fp8DenseScaleCapacity}u + readerRow] = asuint(d);");
        }

        _sb.AppendLine("    }");
        _sb.AppendLine("  }");
    }

    /// <summary>The FP4 rows of <see cref="Fp4Output"/> from the values pass 2 left in <c>qrow</c>, as <c>quantize_fp4</c> computes them.</summary>
    private void AppendFp4Quantization()
    {
        if (Fp4Output is not { } fp4)
        {
            return;
        }

        long k = _rowLength;
        long groups = k / 16;
        int output = Pass1Outputs.Count + fp4.Index;
        // Word offsets in a group of 128 rows (18 K + 128 words): codes (K / 8 words per row), the scale plane from word 16 K (256 words per 128
        // values of K, 2 per row), the global scales from word 18 K.
        _sb.AppendLine($"  if (p.rows >= {fp4.MinRows}u) {{");
        _sb.AppendLine("    GroupMemoryBarrierWithGroupSync();");
        _sb.AppendLine("    uint lane = WaveGetLaneIndex();");
        _sb.AppendLine("    float fm = 0;");
        bool quads = Fp4QuadCoding && Threads >= 4 * groups;
        if (quads)
        {
            _sb.AppendLine($"    [ForceUnroll] for (uint i0 = 0; i0 < {k}u; i0 += {Threads}u) {{ uint i = i0 + lt.x; if (i < {k}u) fm = max(fm, abs(qrow[i + (i >> 5)])); }}");
        }
        else
        {
            _sb.AppendLine($"    for (uint g = lt.x; g < {groups}u; g += {Threads}u) {{");
            _sb.AppendLine("      [ForceUnroll] for (uint e = 0; e < 16u; e++) fm = max(fm, abs(qrow[g * 16u + e + (g >> 1)]));");
            _sb.AppendLine("    }");
        }

        _sb.AppendLine("    fm = wave_max_f(fm);");
        _sb.AppendLine("    if (wave_first_lane()) red[lt.x / 32u] = fm;");
        _sb.AppendLine("    GroupMemoryBarrierWithGroupSync();");
        _sb.AppendLine($"    float m = 0; for (uint w = 0; w < {Threads / 32}u; w++) m = max(m, red[w]);");
        _sb.AppendLine("    float gx = m > 0 ? m * (1.0 / 2688.0) : 1.0;");
        _sb.AppendLine("    float toScale = m > 0 ? 448.0 / m : 0.0;");
        _sb.AppendLine($"    uint* qr = (uint*)p.out{output} + (row / 128u) * {18 * k + 128}u;");
        _sb.AppendLine("    uint r = row % 128u;");
        if (!quads)
        {
            // One thread per group (the 256-thread prefill workgroups: a group's 16 values in one thread code faster than four rounds
            // of quads with their shuffles).
            _sb.AppendLine($"    for (uint g0 = 0; g0 < {groups}u; g0 += {Threads}u) {{");
            _sb.AppendLine("      uint g = g0 + lt.x;");
            _sb.AppendLine($"      bool live = g < {groups}u;");
            _sb.AppendLine("      float v[16]; float amax = 0;");
            _sb.AppendLine("      [ForceUnroll] for (uint e = 0; e < 16u; e++) { v[e] = live ? qrow[g * 16u + e + (g >> 1)] : 0.0; amax = max(amax, abs(v[e])); }");
            _sb.AppendLine("      uint lo, hi, code;");
            _sb.AppendLine("      fp4_group(v, amax, toScale, gx, lo, hi, code);");
            _sb.AppendLine($"      if (live) {{ qr[r * {k / 8}u + g * 2u] = lo; qr[r * {k / 8}u + g * 2u + 1u] = hi; }}");
            // The 8 scales of groups 8a .. 8a + 7 (8 consecutive lanes) as two words, stored by the lane of group 8a.
            _sb.AppendLine("      uint b = code << ((lane & 3u) * 8u);");
            _sb.AppendLine("      b |= WaveReadLaneAt(b, lane ^ 1u);");
            _sb.AppendLine("      b |= WaveReadLaneAt(b, lane ^ 2u);");
            _sb.AppendLine("      uint b4 = WaveReadLaneAt(b, lane ^ 4u);");
            _sb.AppendLine($"      if (live && (g & 7u) == 0) {{ uint s = {16 * k}u + (g / 8u) * 256u + r * 2u; qr[s] = b; qr[s + 1u] = b4; }}");
            _sb.AppendLine("    }");
        }
        else
        {
            // Four threads per 16-value group (#1209: a 1024-thread decode workgroup codes a 4096-value row in one round instead of on a quarter
            // of its threads): thread j of the quad codes values 2j, 2j + 1, 2j + 8, 2j + 9, i.e. code bytes 2j and 2j + 1 (fp4_quad); a warp
            // covers groups 8a .. 8a + 7, one block of the scale plane.
            _sb.AppendLine($"    for (uint i0 = 0; i0 < {4 * groups}u; i0 += {Threads}u) {{");
            _sb.AppendLine("      uint i = i0 + lt.x, g = i >> 2, j = i & 3u;");
            _sb.AppendLine($"      bool live = g < {groups}u;");
            _sb.AppendLine("      uint o = g * 16u + (g >> 1) + 2u * j;");
            _sb.AppendLine("      float v[4];");
            _sb.AppendLine("      v[0] = live ? qrow[o] : 0.0; v[1] = live ? qrow[o + 1u] : 0.0; v[2] = live ? qrow[o + 8u] : 0.0; v[3] = live ? qrow[o + 9u] : 0.0;");
            _sb.AppendLine("      uint bits, code;");
            _sb.AppendLine("      fp4_quad(v, toScale, gx, lane, bits, code);");
            // Code bytes 0-3 / 4-7 of the group as words, stored by quad threads 0 / 2.
            _sb.AppendLine("      uint wd = bits << ((j & 1u) * 16u);");
            _sb.AppendLine("      wd |= WaveReadLaneAt(wd, lane ^ 1u);");
            _sb.AppendLine($"      if (live && (j & 1u) == 0) qr[r * {k / 8}u + g * 2u + (j >> 1)] = wd;");
            // The 8 scales of groups 8a .. 8a + 7 as two words, stored by lane 0 (the scales of groups 8a + 4 .. 8a + 7 from lane 16).
            _sb.AppendLine("      uint b = code << (((lane >> 2) & 3u) * 8u);");
            _sb.AppendLine("      b |= WaveReadLaneAt(b, lane ^ 4u);");
            _sb.AppendLine("      b |= WaveReadLaneAt(b, lane ^ 8u);");
            _sb.AppendLine("      uint b4 = WaveReadLaneAt(b, lane ^ 16u);");
            _sb.AppendLine($"      if (live && lane == 0) {{ uint s = {16 * k}u + (g / 8u) * 256u + r * 2u; qr[s] = b; qr[s + 1u] = b4; }}");
            _sb.AppendLine("    }");
        }

        _sb.AppendLine($"    if (lt.x == 0) qr[{18 * k}u + r] = asuint(gx);");
        _sb.AppendLine("  }");
    }

    /// <summary>The split rows of <see cref="SplitOutput"/> from the values pass 2 left in <c>qrow</c>, as <c>split_rows</c> computes them.</summary>
    private void AppendSplitRows()
    {
        if (SplitOutput is not { } split)
        {
            return;
        }

        long k = _rowLength;
        long rowWords = (2 * split.Halves * k + 16) / 4;
        int output = Pass1Outputs.Count + split.Index;
        _sb.AppendLine($"  if (p.rows >= {split.MinRows}u) {{");
        _sb.AppendLine("    GroupMemoryBarrierWithGroupSync();");
        _sb.AppendLine("    float fm = 0;");
        _sb.AppendLine($"    for (uint i = lt.x; i < {k}u; i += {Threads}u) fm = max(fm, abs(qrow[i + (i >> 5)]));");
        // The norm's reduction read red before pass 2's barrier above, so it is free again.
        _sb.AppendLine("    fm = wave_max_f(fm);");
        _sb.AppendLine("    uint sgLanes = WaveGetLaneCount();");
        _sb.AppendLine("    if (wave_first_lane()) red[lt.x / sgLanes] = fm;");
        _sb.AppendLine("    GroupMemoryBarrierWithGroupSync();");
        _sb.AppendLine($"    float m = 0; for (uint w = 0; w < {Threads}u / sgLanes; w++) m = max(m, red[w]);");
        _sb.AppendLine("    float s = split_scale(m);");
        _sb.AppendLine($"    uint* sr = (uint*)p.out{output} + uint64_t(row) * {rowWords}u;");
        _sb.AppendLine($"    for (uint c = lt.x; c < {k / 8}u; c += {Threads}u) {{");
        // Eight consecutive values never cross a padding word (32-value blocks).
        _sb.AppendLine("      uint o = c * 8u + (c >> 2);");
        _sb.AppendLine("      float v[8] = { qrow[o], qrow[o + 1u], qrow[o + 2u], qrow[o + 3u], qrow[o + 4u], qrow[o + 5u], qrow[o + 6u], qrow[o + 7u] };");
        _sb.AppendLine("      uint4 lo;");
        _sb.AppendLine("      uint4 hi = split8_scaled(v, s, lo);");
        _sb.AppendLine("      *(uint4*)(sr + c * 4u) = hi;");
        if (split.Halves == 2)
        {
            _sb.AppendLine($"      *(uint4*)(sr + {k / 2}u + c * 4u) = lo;");
        }

        _sb.AppendLine("    }");
        _sb.AppendLine($"    if (lt.x == 0) sr[{split.Halves * k / 2}u] = asuint(1.0 / s);");
        _sb.AppendLine("  }");
    }

    /// <summary>
    /// The stores of <see cref="CompleteRangedHalfOutputs"/> from the values pass 2 left in registers (<c>rc</c>, largest magnitude <c>rcm</c>
    /// per thread): the row maximum as <c>f16_range_row</c> forms it (a maximum, so in any order), the scaled f16 values, the scale word.
    /// </summary>
    private void AppendCompleteRangedHalves()
    {
        foreach (var (c, (scaleOffset, guard)) in CompleteRangedHalfOutputs)
        {
            int output = Pass1Outputs.Count + c;
            _sb.AppendLine($"  if ({guard}) {{");
            // Every thread has read red (the norm's sums) and any earlier copy's maxima before it is reused.
            _sb.AppendLine("    GroupMemoryBarrierWithGroupSync();");
            _sb.AppendLine($"    float rm{c} = wave_max_f(rcm{c});");
            _sb.AppendLine($"    uint rl{c} = WaveGetLaneCount();");
            _sb.AppendLine($"    if (wave_first_lane()) red[lt.x / rl{c}] = rm{c};");
            _sb.AppendLine("    GroupMemoryBarrierWithGroupSync();");
            _sb.AppendLine($"    rm{c} = 0; for (uint w = 0; w < {Threads}u / rl{c}; w++) rm{c} = max(rm{c}, red[w]);");
            _sb.AppendLine($"    float rs{c} = f16_range_scale(rm{c});");
            var body = new StringBuilder();
            AppendIndices("    ", body);
            body.AppendLine($"    p.out{output}[{ElementwiseCodegen.Offset(Pass2Outputs[c].Ref, Shape)}] = f2h(rc{c}[j] * rs{c});");
            AppendUnrolledLoop(body.ToString());
            _sb.AppendLine($"    if (lt.x == 0) *(uint*)((uint8_t*)p.out{output} + {scaleOffset}ull + uint64_t(row) * 4u) = rs{c} == 1.0 ? 0u : asuint(1.0 / rs{c});");
            _sb.AppendLine("  }");
        }
    }

    /// <summary>The load expression of input <paramref name="i"/> (see <see cref="Bf16Inputs"/>).</summary>
    private string LoadInput(int i)
    {
        if (CustomLoads.TryGetValue(i, out var custom))
        {
            return custom;
        }

        string load = ElementwiseCodegen.Load(Inputs[i], i, Shape);
        return Bf16Inputs.TryGetValue(i, out long minRows)
            ? $"(p.rows >= {minRows}u ? bf2f(((uint16_t*)p.in{i})[{ElementwiseCodegen.Offset(Inputs[i], Shape)}]) : {load})"
            : load;
    }

    private void AppendParams()
    {
        _sb.AppendLine("#include \"math_ext.slang\"");
        _sb.AppendLine("struct Params {");
        for (int i = 0; i < Inputs.Count; i++)
        {
            _sb.AppendLine($"  {ElementwiseCodegen.PointerType(Inputs[i].Type)}* in{i};");
        }

        _sb.AppendLine("  float* w;");
        if (HasBias)
        {
            _sb.AppendLine("  float* b;");
        }

        if (HeadNormExpression is not null)
        {
            _sb.AppendLine("  float* wh;");
        }

        foreach (var (output, i) in Pass1Outputs.Concat(Pass2Outputs).Select((o, i) => (o.Ref, i)))
        {
            _sb.AppendLine($"  {ElementwiseCodegen.PointerType(output.Type)}* out{i};");
        }

        _sb.AppendLine("  uint rows;");
        _sb.AppendLine("};");
    }

    /// <summary>Workgroup sum of <paramref name="partial"/> into <paramref name="total"/>.</summary>
    private void AppendReduction(string partial, string total)
    {
        if (SubgroupRows > 0)
        {
            _sb.AppendLine($"  float {total} = wave_sum_f({partial});");
            return;
        }

        if (Parts > 1)
        {
            // In the order of ReductionLanes threads: thread t's partial k is lane t + k * Threads's, in its subgroup (t + k * Threads) / 32.
            _sb.AppendLine($"  uint lanes_{partial} = WaveGetLaneCount();");
            for (int k = 0; k < Parts; k++)
            {
                _sb.AppendLine($"  float ws_{partial}{k} = wave_sum_f({partial}[{k}]);");
                _sb.AppendLine($"  if (wave_first_lane()) red[(lt.x + {k * Threads}u) / lanes_{partial}] = ws_{partial}{k};");
            }

            _sb.AppendLine("  GroupMemoryBarrierWithGroupSync();");
            _sb.AppendLine($"  float {total} = 0; for (uint k = 0; k < {ReductionLanes}u / lanes_{partial}; k++) {total} += red[k];");
            return;
        }

        if (UseSubgroupOps)
        {
            // Subgroup sums, then one barrier and a short serial sum over the subgroups.
            _sb.AppendLine($"  float ws_{partial} = wave_sum_f({partial});");
            _sb.AppendLine($"  uint lanes_{partial} = WaveGetLaneCount();");
            _sb.AppendLine($"  if (wave_first_lane()) red[lt.x / lanes_{partial}] = ws_{partial};");
            _sb.AppendLine("  GroupMemoryBarrierWithGroupSync();");
            _sb.AppendLine($"  float {total} = 0; for (uint k = 0; k < {Threads}u / lanes_{partial}; k++) {total} += red[k];");
            return;
        }

        _sb.AppendLine($"  red[lt.x] = {partial};");
        _sb.AppendLine("  GroupMemoryBarrierWithGroupSync();");
        _sb.AppendLine($"  for (uint s = {Threads / 2}u; s > 0; s >>= 1) {{ if (lt.x < s) red[lt.x] += red[lt.x + s]; GroupMemoryBarrierWithGroupSync(); }}");
        _sb.AppendLine($"  float {total} = red[0];");
    }

    /// <summary>The head norm's pass: the sum of squares of its input into <c>ssh</c>.</summary>
    private void AppendHeadPass()
    {
        var body = new StringBuilder();
        AppendIndices("    ", body);
        for (int i = 0; i < Inputs.Count; i++)
        {
            body.AppendLine(_unroll ? $"    float a{i} = ar{i}[j];" : $"    float a{i} = {LoadInput(i)};");
        }

        body.AppendLine(SquareSum($"ssh{PartIndex}", $"({HeadNormExpression})"));
        if (_unroll)
        {
            AppendUnrolledLoop(body.ToString());
            return;
        }

        AppendLoopHead(accumulates: true);
        _sb.Append(body);
        AppendLoopTail(accumulates: true);
    }

    private void AppendPass(bool second)
    {
        if (_unroll)
        {
            AppendUnrolledPass(second);
            return;
        }

        AppendLoopHead(accumulates: !second);
        AppendIndices("    ");
        for (int i = 0; i < Inputs.Count; i++)
        {
            _sb.AppendLine($"    float a{i} = {LoadInput(i)};");
        }

        AppendPassBody(second, weightExpression: "p.w[i]", headWeightExpression: "p.wh[i]");
        AppendLoopTail(accumulates: !second);
    }

    /// <summary>
    /// The statement adding the square of <paramref name="value"/> to the partial sum <paramref name="sum"/>. With <see cref="ReductionLanes"/>
    /// an explicit fused multiply-add (#1472): NVRTC contracts <c>s += v * v</c> as it likes, and the 1024-thread form of a 4096-value row
    /// summed <c>fma(v0, v0, v1 * v1)</c> where the 256-thread form summed <c>fma(v1, v1, v0 * v0)</c>, so the two forms' norms still
    /// differed in the last bit (Qwen3-8B-FP8 prompt logits 0.44 apart between a step below and above the SM count).
    /// </summary>
    private string SquareSum(string sum, string value)
        => ReductionLanes > 0 ? $"    {sum} = fma({value}, {value}, {sum});" : $"    {sum} += {value} * {value};";

    /// <summary>The declaration of the partial sum <paramref name="name"/>: one per thread, or <see cref="Parts"/> of them.</summary>
    private string PartialDeclaration(string name)
        => Parts > 1 ? $"  float {name}[{Parts}]; [ForceUnroll] for (uint k = 0; k < {Parts}u; k++) {name}[k] = 0;" : $"  float {name} = 0;";

    /// <summary>
    /// The index of the partial sum a value accumulates into (empty for one partial per thread): unrolled, iteration j's value lt.x + j *
    /// Threads is lane lt.x + (j % Parts) * Threads's; in the loop of <see cref="AppendLoopHead"/> the inner index k.
    /// </summary>
    private string PartIndex => Parts == 1 ? "" : _unroll ? $"[j % {Parts}u]" : "[k]";

    /// <summary>
    /// Opens the loop over a thread's values of the row (<c>i</c>); a pass that accumulates with several partials per thread takes them in
    /// groups of <see cref="Parts"/> (inner index k, value i0 + k * Threads), so each partial adds its values in order.
    /// </summary>
    private void AppendLoopHead(bool accumulates)
    {
        if (accumulates && Parts > 1)
        {
            _sb.AppendLine($"  for (uint i0 = lt.x; i0 < {_rowLength}u; i0 += {(long)Threads * Parts}u) {{");
            _sb.AppendLine($"  [ForceUnroll] for (uint k = 0; k < {Parts}u; k++) {{ uint i = i0 + k * {Threads}u; if (i < {_rowLength}u) {{");
            return;
        }

        _sb.AppendLine($"  for (uint i = lt.x; i < {_rowLength}u; i += {Threads}u) {{");
    }

    /// <summary>Closes the loop of <see cref="AppendLoopHead"/>.</summary>
    private void AppendLoopTail(bool accumulates) => _sb.AppendLine(accumulates && Parts > 1 ? "  } } }" : "  }");

    /// <summary>The row (and weights) loaded into registers before the first pass; the passes reuse them.</summary>
    private void AppendUnrolledLoads()
    {
        for (int i = 0; i < Inputs.Count; i++)
        {
            _sb.AppendLine($"  float ar{i}[{_iterations}];");
        }

        if (HasWeight)
        {
            _sb.AppendLine($"  float wr[{_iterations}];");
        }

        if (HasBias)
        {
            _sb.AppendLine($"  float br[{_iterations}];");
        }

        bool headWeight = HeadNormExpression is not null && HeadHasWeight;
        if (headWeight)
        {
            _sb.AppendLine($"  float whr[{_iterations}];");
        }

        var loads = new StringBuilder();
        AppendIndices("    ", loads);
        for (int i = 0; i < Inputs.Count; i++)
        {
            loads.AppendLine($"    ar{i}[j] = {LoadInput(i)};");
        }

        if (HasWeight)
        {
            loads.AppendLine("    wr[j] = p.w[i];");
        }

        if (HasBias)
        {
            loads.AppendLine("    br[j] = p.b[i];");
        }

        if (headWeight)
        {
            loads.AppendLine("    whr[j] = p.wh[i];");
        }

        AppendUnrolledLoop(loads.ToString());
    }

    private void AppendUnrolledPass(bool second)
    {
        var body = new StringBuilder();
        AppendIndices("    ", body);
        for (int i = 0; i < Inputs.Count; i++)
        {
            body.AppendLine($"    float a{i} = ar{i}[j];");
        }

        AppendPassBody(second, weightExpression: "wr[j]", headWeightExpression: "whr[j]", body);
        AppendUnrolledLoop(body.ToString());
    }

    private void AppendUnrolledLoop(string body)
    {
        _sb.AppendLine($"  [ForceUnroll] for (uint j = 0; j < {_iterations}u; j++) {{");
        _sb.AppendLine(SubgroupRows > 0 ? "    uint i = lane + j * 32u;" : $"    uint i = lt.x + j * {Threads}u;");
        bool guarded = SubgroupRows == 0 && _rowLength % Threads != 0;
        if (guarded)
        {
            _sb.AppendLine($"    if (i < {_rowLength}u) {{");
        }

        _sb.Append(body);
        if (guarded)
        {
            _sb.AppendLine("    }");
        }

        _sb.AppendLine("  }");
    }

    private void AppendIndices(string indent, StringBuilder? target = null)
    {
        var sb = target ?? _sb;
        sb.AppendLine($"{indent}uint idx = row * {_rowLength}u + i;");
        ElementwiseCodegen.AppendCoordinates(sb, indent, Shape, _pitches);
    }

    /// <summary>Pre statements, then pass 1 (outputs and sum of squares) or pass 2 (normalize, post statements, outputs).</summary>
    private void AppendPassBody(bool second, string weightExpression, string headWeightExpression, StringBuilder? target = null)
    {
        var sb = target ?? _sb;
        if (HeadNormExpression is not null)
        {
            sb.AppendLine($"    float nrmh = ({HeadNormExpression}) * hscale{(HeadHasWeight ? " * " + headWeightExpression : "")};");
        }

        foreach (var statement in PreStatements)
        {
            sb.AppendLine("    " + statement);
        }

        if (!second && _deviationPass)
        {
            sb.AppendLine($"    float dev = ({NormExpression}) - mean;");
            sb.AppendLine(SquareSum($"ss{PartIndex}", "dev"));
            return;
        }

        if (!second)
        {
            for (int i = 0; i < Pass1Outputs.Count && !SkipPass1Stores; i++)
            {
                sb.AppendLine($"    p.out{i}[{ElementwiseCodegen.Offset(Pass1Outputs[i].Ref, Shape)}] = {Pass1Outputs[i].Expr};");
            }

            sb.AppendLine(Mode == LayerNormMode ? $"    sm{PartIndex} += {NormExpression};" : SquareSum($"ss{PartIndex}", NormExpression));
            return;
        }

        if (Mode == LayerNormMode)
        {
            string bias = weightExpression == "wr[j]" ? "br[j]" : "p.b[i]";
            sb.AppendLine($"    float nrm = (({NormExpression}) - mean) * scale{(HasWeight ? " * " + weightExpression : "")}{(HasBias ? " + " + bias : "")};");
        }
        else if (Mode != NoNorm)
        {
            sb.AppendLine($"    float nrm = {NormExpression} * scale{(HasWeight ? " * " + weightExpression : "")};");
        }

        foreach (var statement in PostStatements)
        {
            sb.AppendLine("    " + statement);
        }

        for (int i = 0; i < Pass2Outputs.Count; i++)
        {
            var (output, expression) = Pass2Outputs[i];
            if (Fp8Output is { } fp8 && fp8.Index == i)
            {
                sb.AppendLine(SubgroupRows > 0 ? $"    qv[j] = {expression};" : $"    if (p.rows >= {fp8.MinRows}u) qrow[i + (i >> 5)] = {expression};");
                continue;
            }

            if (Fp4Output is { } fp4 && fp4.Index == i)
            {
                sb.AppendLine($"    if (p.rows >= {fp4.MinRows}u) qrow[i + (i >> 5)] = {expression};");
                continue;
            }

            if (SplitOutput is { } split && split.Index == i)
            {
                sb.AppendLine($"    if (p.rows >= {split.MinRows}u) qrow[i + (i >> 5)] = {expression};");
                continue;
            }

            if (Q8Output is { } q8 && q8.Index == i)
            {
                if (Q8Direct)
                {
                    // Lanes of a subgroup: values 32 b .. 32 b + 31 of the row (block b); lane 0 stores the block's (1, sum of codes).
                    sb.AppendLine($"    if ({q8.Guard}) {{");
                    sb.AppendLine($"      uint* qr = (uint*)p.out{Pass1Outputs.Count + i} + row * {(_rowLength + _rowLength / 4) / 4}u;");
                    sb.AppendLine($"      int qc = int({expression});");
                    sb.AppendLine("      ((uint8_t*)qr)[i] = uint8_t(uint(qc) & 0xFFu);");
                    sb.AppendLine("      int qs = WaveActiveSum(qc);");
                    sb.AppendLine($"      if ((i & 31u) == 0) {{ uint b = {_rowLength / 4}u + (i >> 5) * 2u; qr[b] = asuint(1.0); qr[b + 1] = asuint(float(qs)); }}");
                    sb.AppendLine("    }");
                    continue;
                }

                sb.AppendLine($"    if ({q8.Guard}) qrow[i + (i >> 5)] = {expression};");
                continue;
            }

            if (CompleteRangedHalfOutputs.ContainsKey(i))
            {
                sb.AppendLine($"    rc{i}[j] = {expression}; rcm{i} = max(rcm{i}, abs(rc{i}[j]));");
                continue;
            }

            if (RangedHalfOutputs.Values.Any(r => r.Flags == i))
            {
                continue;   // written by the ranged copy's stores below
            }

            string guard = Pass2Guards.TryGetValue(i, out var condition) ? $"if ({condition}) " : "";
            if (RangedHalfOutputs.TryGetValue(i, out var ranged))
            {
                int first = Pass1Outputs.Count;
                string offset = ElementwiseCodegen.Offset(output, Shape);
                sb.AppendLine($"    {guard}{{");
                sb.AppendLine($"      float rv = {expression}; uint16_t rh = f2h(rv);");
                sb.AppendLine($"      p.out{first + i}[{offset}] = rh;");
                sb.AppendLine($"      if (abs(f16tof32(uint(rh))) >= 32768.0) p.out{first + ranged.Source}[{ElementwiseCodegen.Offset(Pass2Outputs[ranged.Source].Ref, Shape)}] = rv;");
                sb.AppendLine($"      if (abs(rv) >= 32768.0) InterlockedMax(p.out{first + ranged.Flags}[row / {ranged.Group}u], asuint(abs(rv)));");
                sb.AppendLine("    }");
                continue;
            }

            sb.AppendLine($"    {guard}p.out{Pass1Outputs.Count + i}[{ElementwiseCodegen.Offset(output, Shape)}] = {ElementwiseCodegen.Store(output.Type, expression)};");
        }
    }
}
