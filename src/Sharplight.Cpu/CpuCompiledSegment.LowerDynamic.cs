using System.Runtime.CompilerServices;
using Sharplight.Graph;
using Sharplight.ImageCodecs;

namespace Sharplight.Cpu;

// Ops with symbolic or data-dependent output sizes: the data-dependent ones publish their count symbol when they run.
internal sealed unsafe partial class CpuCompiledSegment
{
    private void LowerFill(Node n)
    {
        var y = NewDense(n.Output);
        AddStep(new FillOp(y, n.Attributes.Get("start", 0.0), n.Attributes.Get("delta", 0.0)), y);
        _refs[n.Output] = y;
    }

    private void LowerNonZero(Node n)
    {
        var x = Dense(Ref(n.Inputs[0]));
        var y = NewDense(n.Output);
        AddStep(new NonZeroOp(x, y, n.Attributes.Get<string>("count_symbol")), x, y);
        _refs[n.Output] = y;
    }

    private void LowerNonMaxSuppression(Node n)
    {
        var a = n.Attributes;
        var boxes = Dense(RefF32(n.Inputs[0]));
        var scores = Dense(RefF32(n.Inputs[1]));
        var y = NewDense(n.Output);
        var op = new NonMaxSuppressionOp(boxes, scores, y, a.Get<string>("count_symbol"), a.Get<long>("max_per_class"), a.Get("iou_threshold", 0f),
            a.Get("score_threshold", float.NegativeInfinity), a.Get("center_point_box", false));
        AddStep(op, boxes, scores, y);
        _refs[n.Output] = y;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void LowerUnique(Node n)
    {
        var x = Dense(Ref(n.Inputs[0]));
        var outputs = n.Outputs.Select(NewDense).ToArray();
        long sliceLength = n.Attributes.Get("slices", false) ? n.Inputs[0].Shape.InnerElements : 1;
        AddStep(new UniqueOp(x, outputs[0], outputs[1], outputs[2], outputs[3], n.Attributes.Get<string>("count_symbol"), n.Attributes.Get("sorted", true), sliceLength),
            [x, .. outputs]);
        for (int i = 0; i < outputs.Length; i++)
        {
            _refs[n.Outputs[i]] = outputs[i];
        }
    }

    private void LowerImageDecode(Node n)
    {
        var a = n.Attributes;
        var x = Dense(Ref(n.Inputs[0]));
        var y = NewDense(n.Output);
        var format = a.Get<string>("pixel_format") switch
        {
            "rgb" => ImagePixelFormat.Rgb,
            "bgr" => ImagePixelFormat.Bgr,
            "grayscale" => ImagePixelFormat.Grayscale,
            var other => throw new NotSupportedException($"ImageDecode pixel_format {other}"),
        };
        string? count = a.Get("count_symbol", "") is { Length: > 0 } symbol ? symbol : null;
        string? height = count is null ? null : a.Get<string>("height_symbol");
        string? width = count is null ? null : a.Get<string>("width_symbol");
        AddStep(new ImageDecodeOp(x, y, format, count, height, width), x, y);
        _refs[n.Output] = y;
    }
}
