using Sharplight.Tensors;

namespace Sharplight.Graph;

/// <summary>
/// The built-in operator set. The set is intentionally small and architecture-neutral: primitives
/// (elementwise, views, matmul, reductions) plus a handful of composite ops that backends are
/// expected to implement efficiently (attention, rope, recurrent rules). New architectures can add
/// ops through <see cref="OpRegistry.Register"/> without touching the core.
/// </summary>
/// <remarks>
/// Conventions: shapes are outermost-first. The token/batch axis is the (possibly symbolic) outermost
/// axis. Reductions and normalizations operate on the innermost axis.
/// </remarks>
public static partial class StandardOps
{
    // ---- elementwise ----------------------------------------------------------------------

    /// <summary>
    /// Names of the registered one-operand elementwise ops. Each takes x (any shape) and returns f32 of the same shape (i32 for an i32
    /// input of <see cref="IntegerPreservingUnaryNames"/>);
    /// the attributes some of them read (alpha, beta, gamma) are listed next to the name. Mask-valued ops
    /// (<c>Not</c>, <c>IsNaN</c>, <c>IsInf</c>) produce and consume f32 0/1 masks.
    /// </summary>
    public static readonly IReadOnlyList<string> UnaryNames =
        ["Neg", "Exp", "Log", "Sqrt", "Rsqrt", "Sigmoid", "Silu", "Gelu", "GeluTanh", "Tanh", "Softplus", "Relu", "Abs", "Square", "Recip",
         "Erf", "HardSwish", "HardSigmoid" /* attrs alpha (0.2), beta (0.5) */,
         "Sin", "Cos", "Tan", "Asin", "Acos", "Atan", "Sinh", "Cosh", "Asinh", "Acosh", "Atanh",
         "Floor", "Ceil", "Round" /* half to even */, "Sign", "Softsign", "Mish",
         "Elu" /* alpha (1) */, "Celu" /* alpha (1) */, "Selu" /* alpha (1.67326), gamma (1.0507) */,
         "LeakyRelu" /* alpha (0.01) */, "ThresholdedRelu" /* alpha (1) */,
         // Mask-producing / mask-consuming (masks are f32 0/1; non-zero means true):
         "Not", "IsNaN", "IsInf"];
    /// <summary>
    /// Names of the registered two-operand elementwise ops. Each takes a and b with numpy-style broadcasting and returns
    /// f32 of the broadcast shape (i32 for two i32 inputs of <see cref="IntegerPreservingBinaryNames"/>); comparison and logic ops
    /// return f32 0/1 masks.
    /// </summary>
    public static readonly IReadOnlyList<string> BinaryNames =
        ["Add", "Sub", "Mul", "Div", "Max", "Min", "Pow",
         "Mod" /* attr fmod (bool): C fmod vs. Python-style sign of divisor */,
         "PRelu" /* x, slope */,
         // Comparisons and logic produce f32 masks (1 = true, 0 = false):
         "Equal", "NotEqual", "Less", "LessEqual", "Greater", "GreaterEqual", "And", "Or", "Xor",
         "Atan2" /* atan2(a, b): the angle of the point (x = b, y = a) */];

    /// <summary>y = x * scale + bias. Input: x (any shape). Attributes: scale (float), bias (float). Output: f32, shape of x.</summary>
    public static readonly OpSchema Scale = new("Scale", OpCategory.Elementwise, 1, 1, Same, "y = x*scale + bias");

    /// <summary>Element type conversion. Input: x. Attribute: type (string, a <see cref="DataType"/> name). Output: the given type, shape of x.</summary>
    public static readonly OpSchema Cast = new("Cast", OpCategory.Elementwise, 1, 1,
        (i, a) => [new TensorType(DataType.Get(a.Get<string>("type")), i[0].Shape)]);

    // ---- views ----------------------------------------------------------------------------
    /// <summary>
    /// Reshape (row-major). Attribute: shape (long[]; -1 = infer, 0 = keep symbolic outer dim). Optional attribute
    /// <c>outer_symbol</c> (string): the first entry of <c>shape</c> is ignored and the outer dimension is that symbol or expression.
    /// An expression over the input's symbols must preserve the element count (<c>[N, 12, 16] → [12*N, 16]</c>); a symbol unrelated to
    /// the input's (e.g. N patches → M = N/4 merged tokens) must be bound consistently by the caller.
    /// </summary>
    public static readonly OpSchema Reshape = new("Reshape", OpCategory.View, 1, 1, InferReshape);

    /// <summary>
    /// Zero-copy slice along one axis. Input: x. Attributes: axis (int, negative counts from the end), start (long), length (long).
    /// Output: x with <c>length</c> entries on that axis. On the symbolic outer axis only a prefix (start 0) is allowed; its extent is
    /// <c>min(n, length)</c>.
    /// </summary>
    public static readonly OpSchema Slice = new("Slice", OpCategory.View, 1, 1, (i, a) =>
    {
        int axis = a.Get<int>("axis");
        if (axis < 0)
        {
            axis += i[0].Rank;
        }

        long len = a.Get<long>("length");
        if (axis == 0 && i[0].Shape[0].IsSymbolic)
        {
            // A prefix of the symbolic axis: the first min(n, length) rows.
            return a.Get<long>("start") == 0
                ? [new TensorType(i[0].Type, i[0].Shape.WithDim(0, Dim.Min(i[0].Shape[0], len)))]
                : throw new NotSupportedException("Slicing the symbolic axis at an offset is not supported.");
        }

        return [new TensorType(i[0].Type, i[0].Shape.WithDim(axis, len))];
    });

    /// <summary>Axis permutation as a lazy view. Input: x. Attribute: perm (int[], output axis i is input axis perm[i]). Output: permuted shape.</summary>
    public static readonly OpSchema Permute = new("Permute", OpCategory.View, 1, 1, (i, a) =>
    {
        var perm = a.Get<int[]>("perm");
        return [new TensorType(i[0].Type, new Shape(perm.Select(p => i[0].Shape[p])))];
    });

    /// <summary>
    /// Control dependency: y is x itself (a view, nothing is copied), available only once <c>after</c> has been computed. Inputs: x (any),
    /// after (any; only its completion matters, its values are not read). Output: x's type and shape. Backends that order independent work
    /// by dependency level rather than graph order (the shared GPU lowering) otherwise start every independent chunk of a chunked or tiled
    /// computation at once; chaining each chunk's first input after the previous chunk's result keeps them sequential, so the activation
    /// memory of one chunk is reused by the next.
    /// </summary>
    public static readonly OpSchema After = new("After", OpCategory.View, 2, 2, Same);

    /// <summary>Materializes a (possibly strided) view into a dense row-major tensor. Input: x. Output: same type and shape.</summary>
    public static readonly OpSchema Contiguous = new("Contiguous", OpCategory.Data, 1, 1, Same);

    /// <summary>
    /// Concatenates 2 to 64 operands along an axis. Inputs: tensors with equal type and equal shape except on that axis.
    /// Attribute: axis (int, negative counts from the end). Output: the summed extent on that axis; along the outer axis the operands may
    /// be symbolic and the extent is the sum expression (operands are placed at their run-time offsets).
    /// </summary>
    public static readonly OpSchema Concat = new("Concat", OpCategory.Data, 2, 64, (i, a) =>
    {
        int axis = a.Get<int>("axis");
        if (axis < 0)
        {
            axis += i[0].Rank;
        }

        // Along the outer axis the inputs may be symbolic: the extent is the sum expression.
        var sum = axis == 0 ? i.Aggregate(Dim.Of(0), (s, v) => s + v.Shape[0]) : Dim.Of(i.Sum(v => v.Shape[axis].Fixed));
        return [new TensorType(i[0].Type, i[0].Shape.WithDim(axis, sum))];
    });

    /// <summary>Row gather: table [V, ...], indices i32 [N] → [N, ...] (dequantizes to f32).</summary>
    public static readonly OpSchema Gather = new("Gather", OpCategory.Data, 2, 2, (i, a) =>
    {
        var t = i[0].Shape;
        var dims = new List<Dim> { i[1].Shape[0] };
        for (int d = 1; d < t.Rank; d++)
        {
            dims.Add(t[d]);
        }
        // Rows are decoded into the activation type (f32 unless "out_type" says otherwise), whatever the table format.
        return [new TensorType(a.Get("out_type", DataType.F32), new Shape(dims))];
    });

    // ---- linear algebra -------------------------------------------------------------------
    /// <summary>
    /// MatMul attribute (bool, default false): x takes part in f32, so backends do not quantize it to int8 for integer dot
    /// products unless <see cref="Runtime.CompileOptions.AllowReducedPrecision"/> is set. Importers set it where the source
    /// format promises f32 activation math (e.g. ONNX MatMulNBits without accuracy_level 4).
    /// </summary>
    public const string F32ActivationsAttribute = "f32_activations";

    /// <summary>
    /// MatMul attribute (bool, default true): false keeps x out of the products that quantize activations to 8 bits or fewer (the q8_1
    /// blocks of the integer-dot matvec and the int8 GEMMs, the E2M1 values of the FP4 GEMM) unless
    /// <see cref="Runtime.CompileOptions.AllowReducedPrecision"/> is set or <see cref="Runtime.PerformanceOptions.QuantizedDenoiserActivations"/>
    /// asks for them; unlike <see cref="F32ActivationsAttribute"/> the f16 tensor-core GEMMs on dequantized weights stay. Diffusion denoisers
    /// set it on every product (#2558): a sampler feeds each step's error into the next, and the int8 activations of the K-quant / Q8_0
    /// prompt GEMMs were 2-6x the first step's error of f16 activations (MiniMax H3, docs/benchmarks/2558.md).
    /// </summary>
    public const string QuantizedActivationsAttribute = "quantized_activations";

    /// <summary>
    /// Conv attribute (bool, default false; #1709): x holds integers inside [-128, 127] (the codes of a static int8 quantization) and every
    /// output channel's weight row is int8 codes times one f32 scale, so backends may compute the product with int8 operands and apply the
    /// row scales after it. Written by the optimizer's static int8 pass for QDQ files; the values are those of the plain f32 convolution.
    /// </summary>
    public const string Int8CodesAttribute = "int8_codes";

    /// <summary>
    /// Attribute of a bidirectional <see cref="CachedAttention"/>: the window counts back from each query row's own position, later rows of its run
    /// stay visible (see <see cref="CachedAttention"/>).
    /// </summary>
    public const string RowWindowAttribute = "row_window";

    /// <summary>Why a <see cref="CachedAttention"/> node's <see cref="RowWindowAttribute"/> is not valid, or null (also when it is absent).</summary>
    public static string? RowWindowConflict(Attributes a)
        => !a.Get(RowWindowAttribute, false) ? null
            : a.Get("causal", true) || a.Get("window", 0) <= 0 || a.Get("chunk", 0) > 0 || a.Get("selection", false) || a.Has("compression") || a.Get("lookahead", false)
                ? "CachedAttention: row_window needs causal false and a window, without chunk, selection, compression or lookahead"
                : null;

    /// <summary>
    /// Attention attribute (bool, default false): the op may run with f16 products and f32 accumulation (tensor-core kernels) as
    /// <see cref="Runtime.CompileOptions.AllowReducedPrecision"/> would allow, whatever the compile options. Set by adapters of models
    /// that are trained and evaluated in bf16 / f16 (diffusion transformers), whose attention gains nothing from exact f32 products.
    /// </summary>
    public const string F16ProductsAttribute = "f16_products";

    /// <summary>
    /// y = x · Wᵀ. x: [..., K] (f32), W: [N, K] (any float or quantized format) → [..., N].
    /// This is the "Linear" layout used by GGUF/PyTorch weights. Attribute: <see cref="F32ActivationsAttribute"/>.
    /// </summary>
    public static readonly OpSchema MatMul = new("MatMul", OpCategory.MatMul, 2, 2, (i, a) =>
    {
        var x = i[0].Shape;
        var w = i[1].Shape;
        if (w.Rank != 2)
        {
            throw new ArgumentException("MatMul weight must be rank 2 [N, K].");
        }

        if (x[-1] != w[1])
        {
            throw new ArgumentException($"MatMul K mismatch: x{x} w{w}.");
        }

        return [new TensorType(DataType.F32, x.WithLast(w[0]))];
    });

    // ---- reductions / normalization -------------------------------------------------------
    /// <summary>RMS normalization over the last axis; optional weight [D]. Attribute: eps.</summary>
    public static readonly OpSchema RmsNorm = new("RmsNorm", OpCategory.Reduction, 1, 2, SameF32);
    /// <summary>x / sqrt(sum(x²) + eps) over the last axis. Attribute: eps.</summary>
    public static readonly OpSchema L2Norm = new("L2Norm", OpCategory.Reduction, 1, 1, SameF32);
    /// <summary>Layer normalization over the last axis; optional weight and bias [D]. Attribute: eps.</summary>
    public static readonly OpSchema LayerNorm = new("LayerNorm", OpCategory.Reduction, 1, 3, SameF32);
    /// <summary>Softmax over the last axis. Attributes: scale (applied before exp, default 1), log (bool: LogSoftmax).</summary>
    public static readonly OpSchema Softmax = new("Softmax", OpCategory.Reduction, 1, 1, SameF32);
    /// <summary>Sum over the last axis. Input: x. Output: f32, last dimension 1.</summary>
    public static readonly OpSchema ReduceSum = new("ReduceSum", OpCategory.Reduction, 1, 1, (i, a) => [new(DataType.F32, i[0].Shape.WithLast(1))]);
    /// <summary>Maximum over the last axis. Input: x. Output: f32, last dimension 1.</summary>
    public static readonly OpSchema ReduceMax = new("ReduceMax", OpCategory.Reduction, 1, 1, (i, a) => [new(DataType.F32, i[0].Shape.WithLast(1))]);
    /// <summary>Index of the maximum along the last axis → i32 [..., 1].</summary>
    public static readonly OpSchema ArgMax = new("ArgMax", OpCategory.Reduction, 1, 1, (i, a) => [new(DataType.I32, i[0].Shape.WithLast(1))]);

    // ---- composite ------------------------------------------------------------------------
    /// <summary>
    /// Rotary position embedding on x [T, H, D] with positions i32 [T, A] (A position axes; A=1 for
    /// plain RoPE, &gt;1 for multi-axis / M-RoPE). Attributes:
    /// <c>dims</c> (rotated dims, ≤ D), <c>base</c>, <c>style</c> ("neox" pairs (i, i+dims/2), "gptj" pairs (2i, 2i+1)),
    /// <c>sections</c> (int[] per-axis frequency sections, optional), <c>interleaved</c> (bool, Qwen3-VL style), <c>sections_per_element</c>
    /// (bool, XD-RoPE: the sections partition the rotated elements two by two rather than the rotation pairs, element e taking the axis of
    /// pair section e / 2, so the two elements of a neox pair can follow different axes),
    /// <c>freq_scale</c> (float, default 1), <c>attn_factor</c> (float, default 1: cos and sin of the rotated dimensions are multiplied by it, the YaRN magnitude; dimensions beyond <c>dims</c> stay unscaled). Optional third input: f32 [dims/2] per-frequency divisors
    /// (θᵢ = position · base^(-2i/dims) · freq_scale / factorᵢ; llama3 / yarn / longrope scaling, see <c>RopeScaling</c>).
    /// </summary>
    public static readonly OpSchema Rope = new("Rope", OpCategory.Composite, 2, 3, SameF32);

    /// <summary>
    /// Scaled dot-product attention against a KV cache.
    /// q [T, Hq, D]; kcache/vcache: State [Ctx, Hkv, D]/[Ctx, Hkv, Dv]. Query t attends cache rows
    /// [0, offset + t] (causal) where offset is the runtime scalar named by attribute <c>offset</c>
    /// (default "n_past"). Attributes: scale; optional <c>window</c> (int &gt; 0: a query only sees its last <c>window</c> keys,
    /// sliding-window attention), <c>chunk</c> (int &gt; 0: a query at position p only sees keys [p − p mod chunk, p], chunked
    /// attention) and <c>softcap</c> (float &gt; 0: scores = softcap · tanh(scores / softcap)).
    /// Attribute <c>alibi_slopes</c> (float[Hq]): ALiBi, every score gets <c>−slopes[h] · |key position − query position|</c> added before the softmax (BLOOM, MPT;
    /// the bidirectional form serves jina-bert-v2).
    /// Attributes <c>position_bias</c> (float[Hq · (2R + 1)]) and <c>position_bias_range</c> (int R): a learned relative position bias, every score of head h
    /// gets <c>position_bias[h · (2R + 1) + clamp(key position − query position, −R, R) + R]</c> added before the softmax (T5's bucketed bias, expanded per
    /// distance by the adapter; distances beyond R share the bucket of ±R).
    /// Attribute <c>causal</c> (bool, default true): false makes the attention bidirectional over the rows of the step, query t attending cache rows
    /// [0, offset + T − 1] (multi-sequence form: its slot's rows up to the last row of its run; a window then counts from that row).
    /// Attribute <c>row_window</c> (bool, <see cref="RowWindowAttribute"/>; needs <c>causal</c> false and a <c>window</c>): the window counts back from each
    /// query row's own position p instead (keys k with p − k &lt; window), while the later rows of its run stay visible: llama.cpp's standard sliding-window
    /// mask of a non-causal batch (DSpark's DeepSeek-V4 drafter blocks). In the multi-sequence form a row's own position comes from the runs table
    /// (first position + row − first row of its run). Not combined with <c>chunk</c>, <c>selection</c>, <c>compression</c> or <c>lookahead</c>.
    /// Attribute <c>sinks</c> (bool): the input after V is <c>sinks</c> (f32 [Hq]), a learned per-head logit that joins the softmax denominator but has no value (attention sinks);
    /// or f32 [T, Hq], one such logit per query row and head (sinks computed from the tokens, Inkling 2).
    /// Attribute <c>v_dims</c> (int &gt; 0): the values are the first <c>v_dims</c> entries of each vcache row, so Dv = v_dims and
    /// vcache may be the very same state as kcache (multi-head latent attention: one latent row per token serves as key and,
    /// through its prefix, as value).
    /// Attribute <c>selection</c> (bool): sparse attention. The input after V (and after the sinks when present) is i32 [T, K] or [T, Hs, K]: the key positions
    /// query row t attends (per selection head; query head h uses selection head h / (Hq / Hs)) (as positions of its own sequence, e.g. from <see cref="IndexerTopK"/>); entries below 0 and positions the row cannot
    /// see are skipped. Not combined with <c>window</c> or <c>chunk</c> (unless the selection lists compressed entries, below).
    /// Attribute <c>compression</c> (int r &gt;= 1, its presence enables it): compressed attention. The input after V (and after the sinks when
    /// present) is a compressed KV cache (<see cref="Models.StateDefinition.Compression"/> = r; r = 1: an ordinary cache of one entry per position; rows laid out like the K cache, values read like V, so with <c>v_dims</c> their
    /// prefix): a query at position p attends its visible rows of the K/V caches (with <c>window</c>, the last <c>window</c> positions) and,
    /// in the same softmax, the compressed entries [0, (p + 1) / r) (complete windows only). With <c>selection</c> the selection lists compressed
    /// entries instead of cache positions (the K/V caches are then attended densely).
    /// Attribute <c>relative_bias</c> (int E &gt; 0): a query-conditioned relative position bias. The input after the selection (after V, the sinks,
    /// the compressed cache and the selection when present) is f32 [T, Hq, E]; the score of query row t, head h and a key at distance
    /// d = query position − key position gets <c>bias[t, h, d]</c> added after the scale (and soft cap) when 0 ≤ d &lt; E, nothing otherwise (Inkling).
    /// Not combined with <c>compression</c>.
    /// Attribute <c>lookahead</c> (bool): rows that also see later rows of the same pass (Gemma 3's image rows attend to every row of their image).
    /// The input after the relative bias (after V, the sinks, the compressed cache, the selection and the relative bias when present) is i32 [A]
    /// (<see cref="Models.InputRole.AttentionLookahead"/>): with A = T, query row t at position p attends keys up to position p + lookahead[t]
    /// (those rows must be rows of the same pass and sequence). The entries form blocks: row t + lookahead[t] never decreases with t, and the rows whose
    /// limits reach t (the first such row starts t's block) see each other. With <c>window</c>, a row's window counts back from p, also over its block
    /// (transformers' "window AND (causal OR block)", Gemma 3 / 4); with attribute <c>lookahead_block</c> (bool) the row also sees the earlier rows of its
    /// block beyond the window ("(causal AND window) OR block", PaliGemma 2's prefix). With A = 1 the entry is ignored (plain causal rows).
    /// Causal attention only; not combined with <c>chunk</c>, <c>selection</c> or <c>compression</c>.
    /// Output [T, Hq, Dv]. Hq must be a multiple of Hkv (GQA).
    /// Multi-sequence form (see <see cref="MultiSequence"/>): the last two inputs (after the optional sinks, selection, relative bias and lookahead) = sequence rows [T, 4] / runs [U, 4], attribute <c>slots</c>
    /// = S; the cache holds S contiguous slot contexts of Ctx/S rows, and row t attends rows [0, position] of its slot (bidirectional: the rows table
    /// is the <see cref="Models.InputRole.SequenceRunEndRows"/> table, whose position is that of the run's last row).
    /// Paged form: attribute <c>block_size</c> = B and a last input, the block table [S, blocks per slot] i32
    /// (<see cref="Models.InputRole.KvBlockTable"/>); position p of slot s is cache row table[s, p / B] · B + p % B. A compressed cache with r
    /// positions per row keeps ceil(B / r) rows per block: entry e of slot s is row table[s, e·r / B] · ceil(B / r) + (e·r mod B) / r.
    /// </summary>
    public static readonly OpSchema CachedAttention = new("CachedAttention", OpCategory.Composite, 3, 11, (i, a) =>
    {
        var q = i[0].Shape;
        var v = i[2].Shape;
        long valueDims = a.Get("v_dims", 0L);
        if (valueDims > 0 && !v[2].IsSymbolic && valueDims > v[2].Fixed)
        {
            throw new ArgumentException($"CachedAttention v_dims {valueDims} exceeds the value cache rows {v}.");
        }

        return [new(DataType.F32, new Shape(q[0], q[1], valueDims > 0 ? Dim.Of(valueDims) : v[2]))];
    });

    /// <summary>
    /// Lightning-indexer key selection (DeepSeek sparse attention and its block / pooled variants): scores the visible keys of a key cache for
    /// every query row and returns the positions of the best <c>k</c>. Score of key position j for row t: <c>Σ_h w[t, h] · relu(q[t, h] · key[j])</c>.
    /// Inputs: q [T, H, D] f32, kcache State [Ctx, 1, D] (f32 or f16), w [T, H] f32. Query t sees positions [0, offset + t] (attribute <c>offset</c>,
    /// the runtime scalar, default "n_past"). Attribute <c>k</c> (int &gt; 0).
    /// Output i32 [T, k]: the positions whose score exceeds the k-th best score in ascending order, then those equal to it in ascending order
    /// (ties go to lower positions) up to k entries; a row that sees at most k positions gets all of them in ascending order followed by −1.
    /// Group selection (attribute <c>group</c> = G &gt; 1, k a multiple of G): the candidates are the aligned groups of positions [g·G, (g + 1)·G),
    /// the best k / G groups are picked as above (by group index) and listed with all their positions (−1 for positions the row cannot see):
    /// <list type="bullet">
    /// <item><c>group_score</c> "max" (default): a group's score is the best score of its visible positions; every group with a visible position
    /// is a candidate (MiniMax block-sparse attention).</item>
    /// <item><c>group_score</c> "pooled": the cache rows hold [key | gate] (2·D values) and an extra input after w, the position gate [G, D] f32,
    /// pools each group to one key, per channel d <c>Σ_i softmax_i(gate[i, d] + position_gate[i, d]) · key[i, d]</c> over its members; only
    /// complete groups are candidates. Attribute <c>tail</c> (bool) appends the row's visible positions of its incomplete group (G − 1 entries,
    /// −1 padded), so the output is [T, k + G − 1] (GLM-5.3 k-pool indexer). With <c>pool_norm_eps</c> &gt; 0 the pooled key is RMS-normed (an
    /// extra input after the position gate, the norm weight [D] f32) and with <c>pool_rope_dims</c> rotated as for "mean" (Hunyuan v4 Flash:
    /// the cache rows hold [value | gate] of the token keys).</item>
    /// <item><c>group_score</c> "mean": a group's key is the mean of its members' cache rows, RMS-normed when attribute <c>pool_norm_eps</c> &gt; 0
    /// (then an extra input after w, the norm weight [D] f32) and, with <c>pool_rope_dims</c> = R &gt; 0, its first R channels rotated (neox
    /// pairs, base <c>pool_rope_base</c>) at the group's first position; only complete groups are candidates, <c>tail</c> as for "pooled"
    /// (Qwen QSA block selection). Attributes <c>pool_rope_style</c> ("neox" default, or "gptj": interleaved pairs) and <c>pool_rope_last</c>
    /// (bool: the last R channels instead of the first) place the rotated channels (pooled groups only on the GPU).</item>
    /// </list>
    /// Attribute <c>pool_rope_sections</c> (int[4], with <c>pool_rope_dims</c>, pooled or mean groups): M-RoPE pooled keys (Hunyuan v4 Flash
    /// after an image, llama.cpp's <c>pool_pos</c>): an extra input after the pool inputs (and the candidates), the position cache f32 [ctx, 1, 4]
    /// (the positions [time, row, column, extra] each cache row was rotated at, written by a CacheWrite next to the key cache; same rows, slots
    /// and blocks), and a group's key rotates at its first row's positions, rotated pair i taking the axis of the <c>Rope</c> op's sections
    /// (attribute <c>pool_rope_interleaved</c> as its <c>interleaved</c>) instead of the group's first position on every pair.
    /// Attribute <c>own_group</c> (bool, with <c>tail</c>, pooled or mean groups): the row's own group is never a candidate, even when complete;
    /// the tail lists all its visible positions (G entries), so the output is [T, k + G] (Hunyuan v4 Flash: the best k / G earlier pools plus the
    /// query's own pool).
    /// Attribute <c>local</c> (int, default 0): the row's latest <c>local</c> groups (its own and the ones before it) are always picked.
    /// Attribute <c>per_head</c> (bool): there is no w input; every head selects for itself with the score <c>q[t, h] · key[j]</c> (no relu) and
    /// the output is [T, H, width] (one selection per head, e.g. per key-value group for <see cref="CachedAttention"/>).
    /// Attribute <c>compression</c> (int r &gt; 1, plain selection only): the key cache is a compressed cache (<see cref="Models.StateDefinition.Compression"/>)
    /// and a query at position p scores its entries [0, (p + 1) / r); the output lists entries.
    /// Attribute <c>candidate_group</c> (int C &gt; 0, plain selection): an extra input after w, the candidates i32 [T, M] (M a multiple of C), a
    /// group selection's output (the positions of picked aligned groups of C positions, −1 for positions the row cannot see; every listed group
    /// starts with a visible one). Only the visible positions of the listed groups are candidates: the output is the plain selection over
    /// them (the k best, or all of them in ascending order followed by −1 when there are at most k), e.g. DeepSeek-V4.1's second-level
    /// selection inside an earlier layer's candidate blocks. With <c>sink</c> or <c>local</c> the always picked positions are candidates whether
    /// their group is listed or not (Kolibri 1.1: the sink and latest positions next to the pool of an earlier layer's block selection).
    /// Attribute <c>sink</c> (int S, plain selections, default 0): the row's positions [0, S) are always picked, like the <c>local</c> latest ones
    /// (with groups of one position <c>local</c> counts positions); both count towards <c>k</c>.
    /// Attribute <c>nvfp4</c> (bool, not with "pooled"): the key cache rows hold [NVFP4-rounded key | raw key] (2·D values); positions are scored
    /// with the rounded half, and "mean" groups average the raw half and round the mean to NVFP4 (groups of 16 channels, see <see cref="RoundNvfp4"/>)
    /// before an optional norm and rotation (Kolibri 1.1's block summaries).
    /// Multi-sequence and paged forms as <see cref="CachedAttention"/> (sequence rows [T, 4], runs [U, 4], optional block table; attributes
    /// <c>slots</c>, <c>block_size</c>): row t sees the positions [0, position] of its slot.
    /// </summary>
    public static readonly OpSchema IndexerTopK = new("IndexerTopK", OpCategory.Composite, 2, 9, (i, a) =>
    {
        var selection = IndexerSelection.From(a);
        var rows = i[0].Shape[0];
        return [new(DataType.I32, selection.PerHead ? new Shape(rows, i[0].Shape[1], Dim.Of(selection.Width)) : new Shape(rows, Dim.Of(selection.Width)))];
    });

    /// <summary>
    /// NVFP4 fake quantization (Kolibri 1.1; transformers' <c>nvfp4_fake_quantize</c>, ggml's <c>ggml_round_nvfp4</c>): f32 input of any rank whose last
    /// dimension is a multiple of 16, f32 output of the same shape. For every group of 16 consecutive values of the last dimension,
    /// <c>scale = e4m3(clamp(amax / 6, 2^-9, 448))</c> (amax = max |x|; round-to-nearest-even to float8 E4M3FN and back, 2^-9 being its smallest
    /// subnormal) and <c>y = sign(x) · e2m1(|x| / scale) · scale</c>, where e2m1 rounds to the nearest of {0, 0.5, 1, 1.5, 2, 3, 4, 6} with ties to
    /// even and saturates at 6 (|v| ≤ 0.25 → 0, &lt; 0.75 → 0.5, ≤ 1.25 → 1, &lt; 1.75 → 1.5, ≤ 2.5 → 2, &lt; 3.5 → 3, ≤ 5 → 4, else 6). The quotient
    /// is the correctly rounded f32 division x / scale.
    /// </summary>
    public static readonly OpSchema RoundNvfp4 = new("RoundNvfp4", OpCategory.Reduction, 1, 1, (i, a) =>
    {
        if (i[0].Shape.Rank == 0 || i[0].Shape[-1] is not { IsSymbolic: false } last || last.Fixed % 16 != 0)
        {
            throw new ArgumentException($"RoundNvfp4 needs a fixed last dimension that is a multiple of 16, got {i[0].Shape}.");
        }

        return [new(DataType.F32, i[0].Shape)];
    });

    /// <summary>
    /// Bidirectional/causal attention without cache (e.g. vision encoders): q [T,Hq,D], k [S,Hkv,D], v [S,Hkv,Dv].
    /// Attributes: scale, causal (bool), optional softcap (float &gt; 0), <c>alibi_slopes</c> and <c>position_bias</c> / <c>position_bias_range</c> (see <see cref="CachedAttention"/>; with i32 spans
    /// the distances are row distances) and <c>window</c> (int &gt; 0: a query only sees keys less than <c>window</c> positions away; with <c>causal</c> that
    /// is its last <c>window</c> keys, without it the symmetric window of bidirectional sliding-window encoders such as ModernBERT and EmbeddingGemma).
    /// Optional fourth input, by type:
    /// <list type="bullet">
    /// <item>f32 [T, S]: additive mask added to the scaled scores; f32 [S]: one additive bias per key row for every query (a
    /// key-padding mask).</item>
    /// <item>i32 [T, 2] spans (packed sequences, see <see cref="Models.InputRole.RowSpans"/>): query row t sees key rows
    /// [first, first + count) of its span; with <c>causal</c> additionally only rows ≤ t (self-attention, so q and k rows
    /// coincide). An empty span yields zeros. Lets one pass attend independently within many concatenated sequences.</item>
    /// <item>i32 [T, 4] prefix spans (see <see cref="PrefixSpans"/>, #2074): (prefix first row, count, own first row, count); query row t sees the
    /// key rows of both spans (with <c>causal</c> only rows ≤ t), so packed sequences share rows placed once in the pass. The spans of a row do not
    /// overlap; no window, ALiBi, position bias, disentangled bias or batched form.</item>
    /// </list>
    /// With attribute <c>disentangled_index</c> a last input follows: DeBERTa's disentangled relative position bias (see
    /// <see cref="DisentangledAttention"/>), beside spans or an f32 mask.
    /// Batched form (attributes <c>sequence_rows</c> = R &gt; 0 and <c>sequence_keys</c> = L &gt; 0, bidirectional, without spans,
    /// window or ALiBi): the T query rows are T / R sequences of R rows and the S key rows the same number of
    /// sequences of L rows; query rows [b·R, (b+1)·R) see only key rows [b·L, (b+1)·L). Batched encoders (B images or
    /// sentences) run as one op over [B·R, H, D] queries this way. Its f32 mask is [S] (per key row), [T, S] (per query row, each reading
    /// its sequence's columns), [T, L] (per query row, the keys of its own sequence) or [Hq, R, L] (per query head, shared by every
    /// sequence: query row t of head h adds row t mod R of head h, e.g. ESMFold's pair bias, #1919). Distances are row distances within each sequence: query row t
    /// is at position t mod R, key row j at j mod L, so <c>position_bias</c> adds the entry of (j mod L) − (t mod R). The disentangled bias
    /// takes the batched form with R = L (self-attention): its rows are [B·R, H, 2W], one per query (= key) row of every sequence.
    /// </summary>
    public static readonly OpSchema Attention = new("Attention", OpCategory.Composite, 3, 5, (i, a) =>
    {
        var q = i[0].Shape;
        var v = i[2].Shape;
        return [new(DataType.F32, new Shape(q[0], q[1], v[2]))];
    });

    /// <summary>
    /// Writes x [T, ...] into rows [offset, offset+T) of a state tensor [Ctx, ...] (converting type).
    /// Inputs: state, x. Attribute: offset (runtime scalar name, default "n_past"). No outputs; side effect.
    /// Multi-sequence form: third input = sequence rows [T, 4], attribute <c>slots</c>; row t goes to row (slot · Ctx/S + position).
    /// Paged form: attribute <c>block_size</c> and a fourth input, the block table (see <see cref="CachedAttention"/>).
    /// Attribute <c>compression</c> (int r &gt; 1): the state is a compressed cache (<see cref="Models.StateDefinition.Compression"/>); only the rows at
    /// positions p with (p + 1) mod r = 0 are written, to entry (p + 1) / r − 1 (the other rows are ignored).
    /// </summary>
    public static readonly OpSchema CacheWrite = new("CacheWrite", OpCategory.Data, 2, 4, (i, a) => []);

    /// <summary>
    /// Causal depthwise 1-D convolution with carried state (Mamba / DeltaNet short conv).
    /// x [T, C], weight [C, K], state State [K-1, C] → y [T, C]. The state is updated with the last
    /// K-1 inputs. Optional 4th input: bias [C] (added before the activation), flagged by attribute <c>bias</c> (bool) or by a non-i32 type.
    /// Attribute: activation ("none" | "silu").
    /// Multi-sequence form: trailing i32 input = sequence runs [U, 4], state [S, K-1, C]; each run continues its slot's state.
    /// Snapshot form (<see cref="RecurrentSnapshots"/>): then the snapshots table. Rollback form (<see cref="RecurrentRollback"/>): then the
    /// commits table and the record state.
    /// </summary>
    public static readonly OpSchema CausalConv1d = new("CausalConv1d", OpCategory.Composite, 3, 8, (i, a) => [new(DataType.F32, i[0].Shape)]);

    /// <summary>
    /// Gated delta rule recurrence (Gated DeltaNet, Kimi delta attention) and gated linear attention.
    /// q,k [T, Hk, Dk]; v [T, Hv, Dv]; g: log decay, [T, Hv] (one per head), [T, Hv, Dk] (one per key channel, Kimi delta attention) or
    /// [Hv] (time-invariant, e.g. lightning attention's fixed slopes); beta [T, Hv] or [Hv] (time-invariant); state State [Hv, Dv, Dk].
    /// Head h uses q/k head (h mod Hk). Per token, with D = diag(exp(g)) over the key channels (or the scalar exp(g)):
    /// rule "delta" (default): S = D·S; S += k ⊗ (v − Sᵀk)·beta; rule "additive": S = D·S + k ⊗ v·beta (no delta correction);
    /// then o = Sᵀq·scale. Attributes: scale, rule. Output [T, Hv, Dv].
    /// Multi-sequence form: seventh input = sequence runs [U, 4], state [S, Hv, Dv, Dk]; each run continues its slot's state.
    /// Snapshot form (<see cref="RecurrentSnapshots"/>): then the snapshots table. Rollback form (<see cref="RecurrentRollback"/>): then the
    /// commits table and the record state.
    /// </summary>
    public static readonly OpSchema GatedDeltaRule = new("GatedDeltaRule", OpCategory.Composite, 6, 10, (i, a) => [new(DataType.F32, i[2].Shape)]);

    /// <summary>
    /// Softmax-gated pooling of windows of positions with carried state (the compressor of compressed KV caches). Inputs: values [T, C] f32,
    /// scores [T, C] f32, position bias [r, C] f32, positions i32 [T, A] (axis 0 is used), state State [P, 2C]. Attributes <c>ratio</c> (r) and
    /// <c>overlap</c> (bool). Window w covers positions [w·r, (w + 1)·r); the row at a position p with (p + 1) mod r = 0 closes window
    /// w = (p + 1) / r − 1 and outputs, per channel d, <c>Σ_q softmax_q(scores[q, d] + bias[q mod r, d]) · values[q, d]</c> over its positions q;
    /// every other row outputs zeros. Output [T, C] f32. With <c>overlap</c> the windows overlap by r positions and the output is [T, C/2]: channel
    /// d of window w pools channel d of the positions [(w − 1)·r, w·r) together with channel C/2 + d of [w·r, (w + 1)·r) in one softmax over 2r
    /// entries (positions before 0 are left out). The state is a ring of the last P = r (2r with <c>overlap</c>) rows: row q mod P holds
    /// [values[q] | scores[q] + bias[q mod r]] of position q, so a window can span several passes; the rows of a pass continue the positions of
    /// the previous one.
    /// Multi-sequence form (<see cref="MultiSequence"/>): then sequence rows [T, 4] and runs [U, 4]; the state is [S, P, 2C] and a run reads the
    /// ring of its slot for the positions before its first one.
    /// </summary>
    public static readonly OpSchema WindowPool = new("WindowPool", OpCategory.Composite, 5, 7, (i, a) =>
        [new(DataType.F32, new Shape(i[0].Shape[0], a.Get("overlap", false) ? i[0].Shape[1].FloorDiv(2) : i[0].Shape[1]))]);

    /// <summary>
    /// Pools consecutive row ranges of x [T, D] (packed sequences): spans i32 [B, 2] of (first row, row count) → [B, D] f32.
    /// Attribute <c>mode</c>: "mean" (default), "sum", "max", "first", "last". An empty span yields zeros.
    /// </summary>
    public static readonly OpSchema SequencePool = new("SequencePool", OpCategory.Reduction, 2, 2, (i, a) =>
        [new(DataType.F32, new Shape(i[1].Shape[0], i[0].Shape[-1]))]);

    /// <summary>
    /// Hashed n-gram row ids (n-gram hash embeddings). Input: window f32 [T, N]: per token, column j holds the token j positions
    /// back plus one (column 0 is the token itself; 0 = no token, e.g. before the sequence start or a token without a hash id). A missing
    /// token, an end-of-sequence (stop token) predecessor and everything before them read as the stop token; with <c>stop_cuts</c> false
    /// (default true) a stop-token predecessor is hashed like any other token and only missing tokens cut the window. For every order n = 2..N and each of its
    /// <c>heads_per_order</c> heads h: mixed = XOR over j &lt; n of (token_j · multipliers[j]) in uint64 arithmetic, and
    /// id = mixed mod head_sizes[h] + head_offsets[h]. Attributes: <c>multipliers</c> (long[N]), <c>head_sizes</c> and
    /// <c>head_offsets</c> (long[(N-1)·heads_per_order]), <c>heads_per_order</c> (long), <c>stop_token</c> (long), <c>stop_cuts</c> (bool).
    /// Output i32 [T, (N-1)·heads_per_order], heads of order 2 first.
    /// </summary>
    public static readonly OpSchema NGramHash = new("NGramHash", OpCategory.Data, 1, 1, (i, a) =>
        [new(DataType.I32, new Shape(i[0].Shape[0], a.Get<long[]>("head_sizes").Length))]);

    /// <summary>Copies a value between devices (inserted by the partitioner).</summary>
    public static readonly OpSchema Transfer = new("Transfer", OpCategory.Data, 1, 1, Same);

    internal static void RegisterAll()
    {
        foreach (var n in UnaryNames.Except(IntegerPreservingUnaryNames))
        {
            OpRegistry.Register(new OpSchema(n, OpCategory.Elementwise, 1, 1, SameF32));
        }

        foreach (var n in BinaryNames.Except(IntegerPreservingBinaryNames))
        {
            OpRegistry.Register(new OpSchema(n, OpCategory.Elementwise, 2, 2, Broadcast));
        }

        RegisterNumeric();

        foreach (var f in typeof(StandardOps).GetFields())
        {
            if (f.GetValue(null) is OpSchema s)
            {
                OpRegistry.Register(s);
            }
        }
    }

    // ---- inference helpers ----------------------------------------------------------------
    private static IReadOnlyList<TensorType> Same(IReadOnlyList<Value> i, Attributes a) => [new(i[0].Type, i[0].Shape)];
    private static IReadOnlyList<TensorType> SameF32(IReadOnlyList<Value> i, Attributes a) => [new(DataType.F32, i[0].Shape)];

    internal static Shape BroadcastShapes(Shape a, Shape b)
    {
        int rank = Math.Max(a.Rank, b.Rank);
        var dims = new Dim[rank];
        for (int k = 0; k < rank; k++)
        {
            int ia = a.Rank - rank + k;
            int ib = b.Rank - rank + k;
            Dim da = ia >= 0 ? a.Dims[ia] : 1;
            Dim db = ib >= 0 ? b.Dims[ib] : 1;
            if (da == db)
            {
                dims[k] = da;
            }
            else if (!da.IsSymbolic && da.Fixed == 1)
            {
                dims[k] = db;
            }
            else if (!db.IsSymbolic && db.Fixed == 1)
            {
                dims[k] = da;
            }
            else
            {
                throw new ArgumentException($"Shapes {a} and {b} are not broadcast-compatible.");
            }
        }

        return new Shape(dims);
    }

    private static IReadOnlyList<TensorType> Broadcast(IReadOnlyList<Value> i, Attributes a) =>
        [new(DataType.F32, BroadcastShapes(i[0].Shape, i[1].Shape))];

    private static Shape ReshapeToOuterSymbol(Shape src, long[] req, Dim outer)
    {
        if (src.Rank == 0 || !src[0].IsSymbolic || req.Length < 1 || req.Skip(1).Any(d => d < 0))
        {
            throw new ArgumentException("Reshape outer_symbol needs a symbolic outer input dimension and fixed inner target dimensions.");
        }

        var dims = new Dim[req.Length];
        dims[0] = outer;
        long inner = 1;
        for (int k = 1; k < req.Length; k++)
        {
            dims[k] = req[k];
            inner *= req[k];
        }

        var source = src[0].Expression * src.InnerElements;
        var target = outer.Expression * inner;
        bool related = outer.Expression.Atoms().All(s => source.Atoms().Contains(s));
        if (related && !source.Equals(target))
        {
            throw new ArgumentException($"Reshape {src} → [{outer}, {string.Join(",", req.Skip(1))}] changes the element count ({source} vs {target}).");
        }

        return new Shape(dims);
    }

    private static IReadOnlyList<TensorType> InferReshape(IReadOnlyList<Value> i, Attributes a)
    {
        var src = i[0].Shape;
        var req = a.Get<long[]>("shape");
        var dims = new Dim[req.Length];
        if (a.Get("outer_symbol", "") is { Length: > 0 } outer)
        {
            return [new(i[0].Type, ReshapeToOuterSymbol(src, req, Dim.Sym(outer)))];
        }

        long known = 1;
        int infer = -1;
        bool srcSym = src.Rank > 0 && src[0].IsSymbolic;
        for (int k = 0; k < req.Length; k++)
        {
            if (req[k] == 0 && k == 0 && srcSym)
            {
                dims[k] = src[0];
                continue;
            }

            if (req[k] == 0 && k == 0 && src.Rank > 0)
            {
                // A fixed outer dim kept with 0 (graphs written for a symbolic token axis built for a fixed one).
                dims[k] = src[0];
                known *= src[0].Fixed;
                continue;
            }

            if (req[k] == -1)
            {
                if (infer >= 0)
                {
                    throw new ArgumentException("Only one -1 allowed in reshape.");
                }

                infer = k;
                continue;
            }

            dims[k] = req[k];
            known *= req[k];
        }
        long total = srcSym ? src.InnerElements : src.Elements();
        if (srcSym && !(req.Length > 0 && req[0] == 0))
        {
            throw new ArgumentException("Reshape of a tensor with a symbolic outer dim must keep it (use 0 as first dim).");
        }

        if (infer >= 0)
        {
            dims[infer] = total / known;
        }
        else if (known != total)
        {
            throw new ArgumentException($"Reshape {src} → [{string.Join(",", req)}] changes element count.");
        }

        return [new(i[0].Type, new Shape(dims))];
    }
}
