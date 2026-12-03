using Sharplight.Graph;
using Sharplight.ImageCodecs;

namespace Sharplight.Import.Onnx;

// ImageDecoder of runtime bytes: the IR ImageDecode op (a CPU kernel; the CPU provider decodes with its IImageDecoder, OnnxImageDecoder over Sharplight.ImageCodecs). Constant bytes fold at import
// (OnnxFold.Image.cs). The decoded height and width are both data dependent, but only the outermost IR dim may be symbolic: with a known
// size (OnnxImportOptions.ImageSizes, or the declared output shape) the output is a fixed [H, W, C]; otherwise it is the flattened
// [H·W, C] with the height and width published as dynamic symbols (TranslatedTensor.ImageSides, OnnxOutputLayout.OuterSymbols).
internal sealed partial class OnnxTranslator
{
    /// <summary>Ops that accept a flattened image (<see cref="TranslatedTensor.ImageSides"/>) because they ignore the layout.</summary>
    private static readonly HashSet<string> s_imageLayoutFree = ["Identity", "Cast"];

    private void ImageDecoder(OnnxNode n, TranslatedTensor?[] ins)
    {
        var encoded = ins[0]!;
        if (ElemTypeOf(encoded) != OnnxType.UInt8)
        {
            throw new InvalidDataException($"ImageDecoder expects uint8 bytes, got {OnnxType.Name(ElemTypeOf(encoded))}");
        }

        var bytes = Idx(encoded);
        if (bytes.Rank != 1)
        {
            throw new InvalidDataException($"ImageDecoder expects 1-D encoded bytes, got rank {bytes.Rank}");
        }

        var format = OnnxFold.ImageDecoderPixelFormat(n);
        long channels = format == ImagePixelFormat.Grayscale ? 1 : 3;
        string pixelFormat = format switch
        {
            ImagePixelFormat.Bgr => "bgr",
            ImagePixelFormat.Grayscale => "grayscale",
            _ => "rgb",
        };
        if (ImageDecoderSize(n.Outputs[0]) is [long height, long width])
        {
            var attributes = Attributes.From(("pixel_format", pixelFormat), ("channels", channels), ("height", height), ("width", width));
            _env[n.Outputs[0]] = Typed(Emit("ImageDecode", [bytes], attributes, Nm(n)), OnnxType.UInt8);
            return;
        }

        long bound = _opts.MaxImagePixels;
        if (bound < 1)
        {
            throw new InvalidDataException($"OnnxImportOptions.MaxImagePixels must be positive, got {bound}");
        }

        string count = NewDynamicSymbol("image_pixels", bound);
        string heightSymbol = NewDynamicSymbol("image_height", bound);
        string widthSymbol = NewDynamicSymbol("image_width", bound);
        var flat = Attributes.From(("pixel_format", pixelFormat), ("channels", channels), ("count_symbol", count), ("height_symbol", heightSymbol),
            ("width_symbol", widthSymbol));
        var result = Typed(Emit("ImageDecode", [bytes], flat, Nm(n)), OnnxType.UInt8);
        result.ImageSides = [heightSymbol, widthSymbol];
        _env[n.Outputs[0]] = result;
    }

    /// <summary>The <c>[height, width]</c> of an ImageDecoder output from the options or the model's declared shape, else null.</summary>
    private long[]? ImageDecoderSize(string output)
    {
        if (_opts.ImageSizes.TryGetValue(output, out var size))
        {
            return size is [> 0, > 0]
                ? size
                : throw new InvalidDataException($"OnnxImportOptions.ImageSizes['{output}'] must be [height, width] with positive sides");
        }

        var declared = _graph.ValueInfo.Concat(_graph.Outputs).FirstOrDefault(v => v.Name == output && v.Shape is { Count: 3 });
        if (declared?.Shape is [{ IsKnown: true } h, { IsKnown: true } w, _])
        {
            return [h.Value!.Value, w.Value!.Value];
        }

        return null;
    }

    /// <summary>
    /// Translates a node with a flattened-image input (<see cref="TranslatedTensor.ImageSides"/>) when its result keeps that layout:
    /// Identity, Cast, unary elementwise ops, and binary elementwise ops whose other operand is a scalar or 1-D (per-channel) constant,
    /// which broadcast the same over <c>[H·W, C]</c> as over <c>[H, W, C]</c>. The outputs carry the input's sides.
    /// </summary>
    private void FlatImageConsumer(OnnxNode n, TranslatedTensor?[] ins)
    {
        var image = ins.First(t => t is { ImageSides: not null })!;
        bool layoutFree = s_imageLayoutFree.Contains(n.OpType) || s_unary.ContainsKey(n.OpType)
            || (s_binary.ContainsKey(n.OpType) && ins.Length == 2 && ins.All(t => ReferenceEquals(t, image) || t is { IsConst: true, C.Rank: <= 1 }));
        if (!layoutFree)
        {
            throw new NotSupportedException(
                $"{n.OpType} of an ImageDecoder output of data-dependent size (only graph outputs and layout-independent ops accept it); " +
                "give the image size through OnnxImportOptions.ImageSizes");
        }

        Dynamic(n, ins);
        AssignElemTypes(n, ins);
        foreach (var output in n.Outputs)
        {
            if (output != "" && _env.TryGetValue(output, out var result))
            {
                result.ImageSides = image.ImageSides;
            }
        }
    }
}
