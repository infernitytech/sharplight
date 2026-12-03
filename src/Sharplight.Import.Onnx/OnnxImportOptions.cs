namespace Sharplight.Import.Onnx;

/// <summary>
/// Options for importing and translating an ONNX model. Instances are read during translation and are not modified by it;
/// they may be shared between imports.
/// </summary>
public sealed class OnnxImportOptions
{
    /// <summary>
    /// Full-shape overrides per graph input name, e.g. <c>["pixel_values"] = [-1, 3, 384, 384]</c>.
    /// Use a negative value for the (symbolic) batch axis. Needed when the model has dynamic spatial dimensions. A 0 is a zero extent: the
    /// input is then an empty tensor known at import time (an empty KV cache, an empty set), which is not a graph input of the result.
    /// </summary>
    public IDictionary<string, long[]> InputShapes { get; set; } = new Dictionary<string, long[]>(StringComparer.Ordinal);

    /// <summary>
    /// Graph inputs pinned to compile-time constants (flat values, shape from <see cref="InputShapes"/> or the declared dims), e.g.
    /// <c>["sr"] = [16000]</c> or an <c>orig_im_size</c> that determines output shapes. They are not runtime inputs of the compiled graph.
    /// </summary>
    public IDictionary<string, double[]> ConstantInputs { get; set; } = new Dictionary<string, double[]>(StringComparer.Ordinal);

    /// <summary>
    /// Number of elements of sequence-typed graph inputs. Every element becomes a graph input of its own named
    /// <see cref="OnnxGraphAdapter.SequenceElementName"/>, whose shape <see cref="InputShapes"/> gives under that name (and which
    /// <see cref="ConstantInputs"/> can pin).
    /// </summary>
    public IDictionary<string, int> SequenceInputLengths { get; set; } = new Dictionary<string, int>(StringComparer.Ordinal);

    /// <summary>Optional-typed graph inputs that are empty; every other optional input holds a value (a tensor or a sequence).</summary>
    public ISet<string> AbsentInputs { get; set; } = new HashSet<string>(StringComparer.Ordinal);

    /// <summary>
    /// Declared upper bounds of the values of integer graph inputs (all values in <c>[0, bound]</c>), e.g. <c>["text_lengths"] = 512</c>.
    /// They let a <c>Range</c> whose limit is computed from such an input get a bounded dynamic length; a value outside the
    /// declared range at run time yields a truncated result.
    /// </summary>
    public IDictionary<string, long> InputValueBounds { get; set; } = new Dictionary<string, long>(StringComparer.Ordinal);

    /// <summary>Makes the outermost dimension of every input symbolic ("N") even if it is fixed in the file.</summary>
    public bool ForceSymbolicBatch { get; set; }

    /// <summary>
    /// Largest trip count of a <c>Loop</c> or <c>Scan</c> whose body depends on runtime tensors that is unrolled into the graph
    /// (bodies that only compute constants are evaluated at import time regardless, up to <see cref="MaxLoopIterations"/>).
    /// </summary>
    public int MaxUnrolledLoop { get; set; } = 64;

    /// <summary>Upper limit on the iterations of a <c>Loop</c> evaluated or unrolled at import time.</summary>
    public int MaxLoopIterations { get; set; } = 100_000;

    /// <summary>
    /// Upper bound on the iterations of a runtime <c>Loop</c> whose iteration count is not known at import time (a runtime trip count or
    /// condition) and that has scan outputs: their buffers are sized for it, and a run that needs more iterations fails.
    /// </summary>
    public int RuntimeLoopScanBound { get; set; } = 4096;

    /// <summary>
    /// Upper bound on the substrings of one string produced by a <c>StringSplit</c> without <c>maxsplit</c>: its output is sized for it,
    /// and a run that needs more fails.
    /// </summary>
    public int StringSplitBound { get; set; } = 256;

    /// <summary>
    /// Lets block-quantized weights (<c>MatMulNBits</c>) whose f32 block scales are not exactly representable in f16 be stored
    /// in the 4.5 / 8.5-bit block formats with the scales rounded to f16 (relative error at most 2⁻¹¹ per block, about 5e-4
    /// relative RMS on BERT outputs). Off by default: such weights are then dequantized to f32 (exact, 7x the memory traffic).
    /// Weights with f16 scales are always kept in block form, since that is exact.
    /// </summary>
    public bool AllowHalfBlockScales { get; set; }

    /// <summary>
    /// Translates attention written out as <c>MatMul → [scale] → [mask Add] → Softmax → MatMul</c> as one fused Attention op,
    /// which providers run as flash attention (default true). The result matches the decomposed form within f32 rounding
    /// (the softmax is evaluated online); false keeps the elementary ops.
    /// </summary>
    public bool FuseAttention { get; set; } = true;

    /// <summary>
    /// Translates several MatMuls of one activation by constant weights of the same input size (an encoder's Q, K and V
    /// projections, with their bias Adds) as one MatMul over the concatenated weights followed by slices (default true). The
    /// result is the same as the separate products; false keeps them separate.
    /// </summary>
    public bool FuseProjections { get; set; } = true;

    /// <summary>Placement group size: number of compute-heavy ops (Conv/MatMul/Gemm/BatchMatMul) per group; values below 1 act as 1.</summary>
    public int GroupSize { get; set; } = 8;

    /// <summary>
    /// Image sizes <c>[height, width]</c> of <c>ImageDecoder</c> nodes with runtime bytes, by the node's output name. Such an output is a
    /// fixed <c>[height, width, channels]</c> tensor every op accepts, and a run whose image has another size fails. A decoder output whose
    /// height and width are declared in the model (value_info or graph output shape) gets that size without an entry here. Without either,
    /// the output's shape is data dependent (see <see cref="MaxImagePixels"/>).
    /// </summary>
    public IDictionary<string, long[]> ImageSizes { get; set; } = new Dictionary<string, long[]>(StringComparer.Ordinal);

    /// <summary>
    /// Upper bound on the pixels (height · width) of an image decoded at run time by an <c>ImageDecoder</c> of unknown size (not in
    /// <see cref="ImageSizes"/>): its output buffer is sized for it (4 bytes per sample), and a larger image fails. Default 4 194 304
    /// (2048 x 2048). Such an output is the flattened image: only graph outputs, <c>Identity</c>, <c>Cast</c>, unary elementwise ops and
    /// binary elementwise ops with a scalar or per-channel (1-D) constant accept it.
    /// </summary>
    public long MaxImagePixels { get; set; } = 4_194_304;

    /// <summary>The <see cref="InputShapes"/> entry of <paramref name="name"/>, or <see langword="null"/>.</summary>
    internal long[]? InputShape(string name) => InputShapes.TryGetValue(name, out var shape) ? shape : null;
}
