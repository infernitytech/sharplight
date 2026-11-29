using Sharplight.Tensors;

namespace Sharplight.Graph;

// Ops with symbolic or data-dependent output sizes (see docs/dynamic-shapes.md).
//  * Fill has no inputs; its outer extent may be any symbolic expression (Range / ConstantOfShape over a symbolic size).
//  * NonZero, NonMaxSuppression and Unique produce a data-dependent number of rows: the outer output dimension is the dynamic
//    symbol named by attribute "count_symbol" (created with GraphBuilder.DynamicSymbol); the op writes its value into
//    RunParameters.Symbols when it runs.
public static partial class StandardOps
{
    /// <summary>
    /// Generates <c>y[i, ...] = start + i · delta</c> (constant over the inner axes), without inputs: ONNX Range (delta ≠ 0) and
    /// ConstantOfShape (delta 0) over a possibly symbolic size. Attributes: <c>shape</c> (long[]; entry 0 is ignored when
    /// <c>outer_symbol</c> is set), <c>outer_symbol</c> (string, optional: symbol or expression of the outer dimension),
    /// <c>start</c>, <c>delta</c> (float), <c>type</c> (a <see cref="DataType"/> name, default f32).
    /// </summary>
    public static readonly OpSchema Fill = new("Fill", OpCategory.Data, 0, 0, (i, a) =>
    {
        var shape = a.Get<long[]>("shape");
        var dims = shape.Select(d => (Dim)d).ToArray();
        if (a.Get("outer_symbol", "") is { Length: > 0 } outer)
        {
            dims[0] = Dim.Sym(outer);
        }

        return [new(DataType.Get(a.Get("type", "f32")), new Shape(dims))];
    });

    /// <summary>
    /// Coordinates of the non-zero elements of x (any rank ≥ 1) in row-major order → i32 <c>[count, rank]</c>, the transpose of the ONNX
    /// layout so that the data-dependent count is the outer dimension. Attribute <c>count_symbol</c>: the dynamic symbol of the count.
    /// </summary>
    public static readonly OpSchema NonZero = new("NonZero", OpCategory.Data, 1, 1, (i, a) =>
        [new(DataType.I32, new Shape(Dim.Sym(a.Get<string>("count_symbol")), i[0].Rank))]);

    /// <summary>
    /// ONNX NonMaxSuppression: boxes f32 [B, S, 4], scores f32 [B, C, S] → selected i32 <c>[count, 3]</c> rows (batch, class, box), ordered by
    /// batch, class and descending score; boxes [S, 4] with scores [S] are one batch and class (S may be symbolic). Attributes: <c>count_symbol</c>, <c>max_per_class</c> (long), <c>iou_threshold</c> (float),
    /// <c>score_threshold</c> (float, default -inf: no threshold), <c>center_point_box</c> (bool: boxes are [cx, cy, w, h] instead of corners).
    /// </summary>
    public static readonly OpSchema NonMaxSuppression = new("NonMaxSuppression", OpCategory.Data, 2, 2, (i, a) =>
        [new(DataType.I32, new Shape(Dim.Sym(a.Get<string>("count_symbol")), 3))]);

    /// <summary>
    /// ONNX Unique over the flattened input x → values [count] (x's type), first-occurrence indices i32 [count], inverse indices i32 [n]
    /// (n = elements of x) and counts i32 [count]. Attributes: <c>count_symbol</c>, <c>sorted</c> (bool, default true: ascending values;
    /// otherwise first-occurrence order), <c>slices</c> (bool, default false: when set, the unique elements are the slices
    /// <c>x[i, ...]</c> along the outermost axis, compared and sorted lexicographically; values are then [count, inner dims of x] and n is
    /// the outer extent of x).
    /// </summary>
    public static readonly OpSchema Unique = new("Unique", OpCategory.Data, 1, 1, (i, a) =>
    {
        var count = Dim.Sym(a.Get<string>("count_symbol"));
        if (a.Get("slices", false))
        {
            Dim[] valueDims = [count, .. i[0].Shape.Dims.Skip(1)];
            return [new(i[0].Type, new Shape(valueDims)), new(DataType.I32, new Shape(count)), new(DataType.I32, new Shape(i[0].Shape[0])),
                new(DataType.I32, new Shape(count))];
        }

        var n = i[0].Shape.Rank == 0 ? Dim.Of(1) : i[0].Shape[0] * i[0].Shape.InnerElements;
        return [new(i[0].Type, new Shape(count)), new(DataType.I32, new Shape(count)), new(DataType.I32, new Shape(n)), new(DataType.I32, new Shape(count))];
    });

    /// <summary>
    /// Decodes one encoded image file (bytes as i32 values 0..255, a 1-D tensor of any length) on the host → i32 pixels in HWC order
    /// (values 0..255). Attribute <c>channels</c> (long, 1 or 3) and <c>pixel_format</c> (string: <c>rgb</c>, <c>bgr</c> or
    /// <c>grayscale</c>; the provider's codecs define the supported file formats). With <c>height</c> and <c>width</c> (long) the output is
    /// <c>[height, width, channels]</c> and a run whose image has another size fails. Otherwise both sides are data dependent and the output
    /// is the flattened <c>[count, channels]</c> (<c>count</c> = height · width, the dynamic symbol <c>count_symbol</c>); the op also
    /// publishes the decoded height and width as the dynamic symbols <c>height_symbol</c> and <c>width_symbol</c>, which no shape uses.
    /// </summary>
    public static readonly OpSchema ImageDecode = new("ImageDecode", OpCategory.Data, 1, 1, (i, a) =>
    {
        long channels = a.Get<long>("channels");
        if (a.Get("count_symbol", "") is { Length: > 0 } count)
        {
            return [new(DataType.I32, new Shape(Dim.Sym(count), channels))];
        }

        return [new(DataType.I32, new Shape(a.Get<long>("height"), a.Get<long>("width"), channels))];
    });
}
