using Sharplight.Graph;

namespace Sharplight.Import.Onnx;

/// <summary>An ONNX value during translation: either known at import time (<see cref="C"/>) or a dynamic IR value (<see cref="V"/>).</summary>
internal sealed class TranslatedTensor
{
    /// <summary>The IR value of a dynamic tensor; null for constants.</summary>
    public Value? V { get; init; }

    /// <summary>The compile-time constant; null for dynamic tensors.</summary>
    public OnnxConst? C { get; init; }

    /// <summary>
    /// ONNX element type of a dynamic tensor (<see cref="OnnxType"/>), 0 until the translator assigned one; constants carry theirs in
    /// <see cref="C"/>. The IR value may use a wider transport type (see OnnxTranslator.ElemTypeOf).
    /// </summary>
    public int ElemType { get; set; }

    /// <summary>The f32 view of a dynamic non-f32 tensor or of a constant, created on first use.</summary>
    public Value? CachedValue { get; set; }

    /// <summary>The i32 view of a dynamic non-i32 tensor (index or integer operand), created on first use.</summary>
    public Value? CachedIndex { get; set; }

    /// <summary>Logically rank-0 (an ONNX scalar graph input); physically a one-element vector.</summary>
    public bool Scalar { get; set; }

    /// <summary>
    /// Unit dims in front of a symbolic dim (ONNX shape <c>[1, ..., 1, N, ...]</c>): the IR value <see cref="V"/> has the shape without them,
    /// because only the outermost IR dim may be symbolic. Only ops that know about them accept such a tensor.
    /// </summary>
    public int LeadingUnits { get; set; }

    /// <summary>
    /// The IR value holds the transpose of the ONNX tensor: NonZero yields ONNX <c>[rank, count]</c>, stored as <c>[count, rank]</c> so that
    /// the data-dependent count is the outer dim. Only Transpose, Gather of a row, Squeeze, Shape, Cast and Identity accept it.
    /// </summary>
    public bool TransposedNonZero { get; set; }

    /// <summary>
    /// The IR value holds the ONNX tensor with a data-dependent inner axis moved to the front: the ONNX tensor is the IR value transposed by
    /// this permutation (Unique along an inner axis). Only a graph output accepts it (see <see cref="OnnxOutputLayout"/>).
    /// </summary>
    public int[]? OnnxPermutation { get; set; }

    /// <summary>
    /// The IR value holds an ONNX <c>[height, width, channels]</c> image of data-dependent size flattened to <c>[height · width, channels]</c>
    /// (ImageDecoder of runtime bytes); the two entries are the dynamic symbols of the height and the width. Only a graph output and ops that
    /// do not depend on the layout (unary, Cast, binary with a scalar or 1-D constant) accept it.
    /// </summary>
    public string[]? ImageSides { get; set; }

    /// <summary>
    /// A sequence whose structure is known at import time: its elements (tensors or constants). Null for every other kind of value.
    /// </summary>
    public IReadOnlyList<TranslatedTensor>? Sequence { get; init; }

    /// <summary>
    /// A sequence whose length is only known at run time: <see cref="V"/> holds its same-shaped elements stacked along the outermost axis
    /// (the length is that axis' extent, usually a dynamic symbol).
    /// </summary>
    public bool Stacked { get; init; }

    /// <summary>An empty optional (an optional that holds a value is represented by the value itself).</summary>
    public bool IsNone { get; init; }

    /// <summary>
    /// The keys of a map (a 1-D tensor of int64 or string keys, constant or dynamic), with its values in <see cref="MapValues"/>. In a
    /// sequence of maps whose length is only known at run time (<see cref="Stacked"/>, ZipMap) every map has these keys and
    /// <see cref="MapValues"/> holds the maps' values stacked along the outermost axis. Null for every other kind of value.
    /// </summary>
    public TranslatedTensor? MapKeys { get; init; }

    /// <summary>The values of a map, in the order of <see cref="MapKeys"/> (stacked for a stacked sequence of maps); null for other values.</summary>
    public TranslatedTensor? MapValues { get; init; }

    /// <summary>A map, or a stacked sequence of maps (<see cref="Stacked"/>).</summary>
    public bool HasMaps => MapKeys is not null;

    /// <summary>A plain tensor (dynamic or constant), not a sequence, a map or an empty optional.</summary>
    public bool IsTensor => Sequence is null && !Stacked && !IsNone && MapKeys is null;

    /// <summary>True when the value is known at import time.</summary>
    public bool IsConst => C is not null;

    /// <summary>Wraps a runtime value.</summary>
    public static TranslatedTensor Dyn(Value v) => new() { V = v };

    /// <summary>Wraps a compile-time constant.</summary>
    public static TranslatedTensor Const(OnnxConst c) => new() { C = c };

    /// <summary>A sequence with the given elements.</summary>
    public static TranslatedTensor Seq(IReadOnlyList<TranslatedTensor> elements) => new() { Sequence = elements };

    /// <summary>A map with the given keys and values (1-D tensors of one length).</summary>
    public static TranslatedTensor Map(TranslatedTensor keys, TranslatedTensor values) => new() { MapKeys = keys, MapValues = values };

    /// <summary>A sequence of maps that share <paramref name="keys"/> ([C]); <paramref name="values"/> ([N, C]) holds one map per row.</summary>
    public static TranslatedTensor StackedMaps(TranslatedTensor keys, TranslatedTensor values) => new() { MapKeys = keys, MapValues = values, Stacked = true };

    /// <summary>An empty optional.</summary>
    public static TranslatedTensor None() => new() { IsNone = true };
}
