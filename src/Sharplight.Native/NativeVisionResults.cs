using Sharplight.Vision;

namespace Sharplight.Native;

/// <summary>Writes the result structs of the vision functions (#1487), each in one allocation (<see cref="NativeBlock"/>).</summary>
internal static unsafe class NativeVisionResults
{
    /// <summary>A <c>sharplight_image_classification_result</c>: the labels best first.</summary>
    public static NativeImageClassificationResult* Classification(ImageClassificationResult classification, TimeSpan total)
    {
        var predictions = classification.Predictions;
        var block = new NativeBlock();
        int header = block.Reserve<NativeImageClassificationResult>(1);
        int labels = block.Reserve<NativeLabelScore>(predictions.Count);
        var names = predictions.Select(prediction => block.Reserve(prediction.Label)).ToArray();
        block.Allocate();
        var scores = block.At<NativeLabelScore>(labels);
        for (int i = 0; i < predictions.Count; i++)
        {
            scores[i] = new NativeLabelScore
            {
                StructSize = (uint)sizeof(NativeLabelScore),
                Index = predictions[i].Index,
                Score = predictions[i].Score,
                Logit = predictions[i].Logit,
                Label = block.Put(names[i], predictions[i].Label),
            };
        }

        var result = block.At<NativeImageClassificationResult>(header);
        *result = new NativeImageClassificationResult
        {
            StructSize = (uint)sizeof(NativeImageClassificationResult),
            LabelSize = (uint)sizeof(NativeLabelScore),
            LabelCount = (nuint)predictions.Count,
            TotalMs = total.TotalMilliseconds,
            Labels = scores,
        };
        return result;
    }

    /// <summary>A <c>sharplight_embedding_result</c> of image or text embeddings (no tokens counted).</summary>
    public static NativeEmbeddingResult* Embeddings(IReadOnlyList<ReadOnlyMemory<float>> rows, TimeSpan total, NativeOutput output)
    {
        int count = rows.Count;
        int dimensions = count > 0 ? rows[0].Length : 0;
        if (rows.Any(row => row.Length != dimensions))
        {
            throw new InvalidOperationException("The model returned embeddings of different lengths in one call.");
        }

        var block = new NativeBlock(output);
        int header = block.Reserve<NativeEmbeddingResult>(1);
        int values = block.ReserveOutput<float>(checked(count * dimensions));
        int tokens = block.Reserve<int>(count);
        block.Allocate();
        var floats = block.At<float>(values);
        for (int i = 0; i < count; i++)
        {
            rows[i].Span.CopyTo(new Span<float>(floats + ((long)i * dimensions), dimensions));
        }

        var result = block.At<NativeEmbeddingResult>(header);
        *result = new NativeEmbeddingResult
        {
            StructSize = (uint)sizeof(NativeEmbeddingResult),
            Dimensions = (uint)dimensions,
            Count = (nuint)count,
            TotalMs = total.TotalMilliseconds,
            Embeddings = floats,
            TokenCounts = block.At<int>(tokens),
        };
        return result;
    }

    /// <summary>A <c>sharplight_detection_result</c>: boxes as left / top / width / height, masks as gray images.</summary>
    public static NativeDetectionResult* Detection(ObjectDetectionResult detection, TimeSpan total, NativeOutput output)
    {
        var objects = detection.Objects;
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeDetectionResult>(1);
        int entries = block.Reserve<NativeDetectedObject>(objects.Count);
        var masks = objects.Select(o => o.Mask is { } mask ? NativeImages.Reserve(block, mask.Width, mask.Height, NativeImages.Gray8) : -1).ToArray();
        var names = objects.Select(o => block.Reserve(o.Label)).ToArray();
        block.Allocate();
        var first = block.At<NativeDetectedObject>(entries);
        for (int i = 0; i < objects.Count; i++)
        {
            var found = objects[i];
            first[i] = new NativeDetectedObject
            {
                StructSize = (uint)sizeof(NativeDetectedObject),
                ClassIndex = found.ClassIndex,
                Score = found.Score,
                X = found.Box.X1,
                Y = found.Box.Y1,
                Width = found.Box.Width,
                Height = found.Box.Height,
                ReadingOrder = found.ReadingOrder ?? -1,
                Label = block.Put(names[i], found.Label),
                Mask = found.Mask is { } mask ? Mask(block, masks[i], mask) : default,
            };
        }

        var result = block.At<NativeDetectionResult>(header);
        *result = new NativeDetectionResult
        {
            StructSize = (uint)sizeof(NativeDetectionResult),
            ObjectSize = (uint)sizeof(NativeDetectedObject),
            ObjectCount = (nuint)objects.Count,
            TotalMs = total.TotalMilliseconds,
            Objects = first,
        };
        return result;
    }

    /// <summary>A <c>sharplight_depth_result</c>.</summary>
    public static NativeDepthResult* Depth(DepthMap depth, TimeSpan total, NativeOutput output)
    {
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeDepthResult>(1);
        int values = block.ReserveOutput<float>(depth.Values.Length);
        block.Allocate();
        var floats = block.At<float>(values);
        depth.Values.Span.CopyTo(new Span<float>(floats, depth.Values.Length));
        var result = block.At<NativeDepthResult>(header);
        *result = new NativeDepthResult
        {
            StructSize = (uint)sizeof(NativeDepthResult),
            Width = depth.Width,
            Height = depth.Height,
            Min = depth.Min,
            Max = depth.Max,
            TotalMs = total.TotalMilliseconds,
            Values = floats,
        };
        return result;
    }

    /// <summary>A <c>sharplight_segmentation_result</c>: the candidate masks best first.</summary>
    public static NativeSegmentationResult* Segmentation(ImageSegmentationResult segmentation, TimeSpan total, NativeOutput output)
    {
        var masks = segmentation.Masks.OrderByDescending(mask => mask.Score).ToArray();
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeSegmentationResult>(1);
        int entries = block.Reserve<NativeSegmentMask>(masks.Length);
        var pixels = masks.Select(mask => NativeImages.Reserve(block, mask.Width, mask.Height, NativeImages.Gray8)).ToArray();
        block.Allocate();
        var first = block.At<NativeSegmentMask>(entries);
        for (int i = 0; i < masks.Length; i++)
        {
            first[i] = new NativeSegmentMask
            {
                StructSize = (uint)sizeof(NativeSegmentMask),
                Score = masks[i].Score,
                Area = (ulong)Math.Max(0, masks[i].Area),
                Mask = Mask(block, pixels[i], masks[i]),
            };
        }

        var result = block.At<NativeSegmentationResult>(header);
        *result = new NativeSegmentationResult
        {
            StructSize = (uint)sizeof(NativeSegmentationResult),
            MaskSize = (uint)sizeof(NativeSegmentMask),
            MaskCount = (nuint)masks.Length,
            TotalMs = total.TotalMilliseconds,
            ObjectScore = segmentation.ObjectScore,
            Masks = first,
        };
        return result;
    }

    /// <summary>A <c>sharplight_semantic_result</c>: the class map, the class names, logits and alpha when the model gave them.</summary>
    public static NativeSemanticResult* Semantic(SemanticSegmentationResult segmentation, TimeSpan total, NativeOutput output)
    {
        int classCount = Math.Max(segmentation.ClassCount, segmentation.ClassNames.Count);
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeSemanticResult>(1);
        int classes = block.ReserveOutput<int>(segmentation.Labels.Length);
        int logits = block.ReserveOutput<float>(segmentation.Logits.Length);
        int alpha = block.ReserveOutput<float>(segmentation.Alpha.Length);
        int namePointers = segmentation.ClassNames.Count > 0 ? block.Reserve<nint>(classCount) : -1;
        var names = segmentation.ClassNames.Select(name => block.Reserve(name)).ToArray();
        block.Allocate();
        var classValues = block.At<int>(classes);
        segmentation.Labels.Span.CopyTo(new Span<int>(classValues, segmentation.Labels.Length));
        var logitValues = block.At<float>(logits);
        segmentation.Logits.Span.CopyTo(new Span<float>(logitValues, segmentation.Logits.Length));
        var alphaValues = block.At<float>(alpha);
        segmentation.Alpha.Span.CopyTo(new Span<float>(alphaValues, segmentation.Alpha.Length));
        var pointers = block.At<nint>(namePointers);
        for (int i = 0; i < names.Length; i++)
        {
            pointers[i] = (nint)block.Put(names[i], segmentation.ClassNames[i]);
        }

        var result = block.At<NativeSemanticResult>(header);
        *result = new NativeSemanticResult
        {
            StructSize = (uint)sizeof(NativeSemanticResult),
            Width = segmentation.Width,
            Height = segmentation.Height,
            ClassCount = classCount,
            TotalMs = total.TotalMilliseconds,
            Classes = classValues,
            ClassNames = (byte**)pointers,
            Logits = logitValues,
            LogitsWidth = logitValues == null ? 0 : segmentation.LogitsWidth,
            LogitsHeight = logitValues == null ? 0 : segmentation.LogitsHeight,
            Alpha = alphaValues,
        };
        return result;
    }

    /// <summary>A <c>sharplight_text_recognition_result</c>.</summary>
    public static NativeTextRecognitionResult* TextRecognition(TextRecognitionResult recognition, TimeSpan total)
    {
        var regions = recognition.Regions;
        var block = new NativeBlock();
        int header = block.Reserve<NativeTextRecognitionResult>(1);
        int entries = block.Reserve<NativeTextRegion>(regions.Count);
        int text = block.Reserve(recognition.Text);
        var texts = regions.Select(region => block.Reserve(region.Text)).ToArray();
        block.Allocate();
        var first = block.At<NativeTextRegion>(entries);
        for (int i = 0; i < regions.Count; i++)
        {
            var region = regions[i];
            var box = region.Box ?? default;
            first[i] = new NativeTextRegion
            {
                StructSize = (uint)sizeof(NativeTextRegion),
                Flags = (region.Box is null ? 0u : 1u) | (region.Confidence is null ? 0u : 2u),
                X = box.X1,
                Y = box.Y1,
                Width = box.Width,
                Height = box.Height,
                Confidence = region.Confidence ?? 0f,
                Text = block.Put(texts[i], region.Text),
            };
        }

        var result = block.At<NativeTextRecognitionResult>(header);
        *result = new NativeTextRecognitionResult
        {
            StructSize = (uint)sizeof(NativeTextRecognitionResult),
            RegionSize = (uint)sizeof(NativeTextRegion),
            RegionCount = (nuint)regions.Count,
            TotalMs = total.TotalMilliseconds,
            Text = block.Put(text, recognition.Text),
            Regions = first,
        };
        return result;
    }

    /// <summary>A <c>sharplight_upscale_result</c>.</summary>
    public static NativeUpscaleResult* Upscale(RgbImage image, int scale, TimeSpan total, NativeOutput output)
    {
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeUpscaleResult>(1);
        int pixels = NativeImages.Reserve(block, image);
        block.Allocate();
        var result = block.At<NativeUpscaleResult>(header);
        *result = new NativeUpscaleResult
        {
            StructSize = (uint)sizeof(NativeUpscaleResult),
            Scale = scale,
            TotalMs = total.TotalMilliseconds,
            Image = NativeImages.Put(block, pixels, image),
        };
        return result;
    }

    /// <summary>A mask as a gray image: 255 inside, 0 outside.</summary>
    private static NativeImage Mask(NativeBlock block, int offset, SegmentMask mask)
    {
        // Written straight into the result (#1518): no intermediate byte array.
        var inside = mask.Pixels.Span;
        var image = NativeImages.Put(block, offset, mask.Width, mask.Height, NativeImages.Gray8, ReadOnlySpan<byte>.Empty, fill: false);
        var target = new Span<byte>(image.Pixels, inside.Length);
        for (int i = 0; i < inside.Length; i++)
        {
            target[i] = inside[i] ? (byte)255 : (byte)0;
        }

        return image;
    }
}
