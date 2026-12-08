using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Native;

/// <summary>
/// The vision functions of <c>include/sharplight.h</c> (#1487): image classification (also zero-shot), image and text embeddings of image
/// embedding models, object detection, depth, promptable (also on an image encoded once, #1499) and semantic segmentation, OCR, upscaling. They only translate between the C structs
/// and the task clients (<see cref="NativeEngine.OnTask{TClient, T}"/>).
/// </summary>
internal static unsafe partial class Exports
{
    /// <summary>Flags <c>SHARPLIGHT_VISION_*</c>.</summary>
    private const uint VisionScoreThreshold = 1;
    private const uint VisionNoNormalize = 2;
    private const uint VisionNoMasks = 4;
    private const uint VisionClassAgnosticNms = 8;
    private const uint VisionModelSize = 16;
    private const uint VisionLogits = 32;
    private const uint VisionSingleMask = 64;
    private const uint VisionFlags = VisionScoreThreshold | VisionNoNormalize | VisionNoMasks | VisionClassAgnosticNms | VisionModelSize | VisionLogits | VisionSingleMask;

    /// <summary>Flag <c>SHARPLIGHT_SEGMENT_BOX</c>.</summary>
    private const uint SegmentBox = 1;

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_classify_image", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelClassifyImage(nint model, void* image, byte** candidates, nuint candidateCount, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var input = NativeImages.Read(image, "image");
            string[]? labels = candidates == null && candidateCount == 0 ? null : ReadTexts(candidates, candidateCount, "candidates");
            var read = ReadVisionOptions(options);
            if (read.TopK < -1)
            {
                throw NativeApiException.InvalidArgument($"options.top_k {read.TopK} is not -1 (every label), 0 (the default) or positive.");
            }

            var classification = new ImageClassificationOptions { TopK = read.TopK switch { 0 => null, -1 => 0, _ => read.TopK } };
            var cancellation = Cancellation(read.Cancellation);
            if (labels is null)
            {
                OnModel(model, (e, m) => *result = e.OnTask<IImageClassifier, nint>(m, ModelKinds.ImageClassification, cancellation, (classifier, token)
                    => (nint)NativeVisionResults.Classification(classifier.ClassifyAsync(input, classification, token).GetAwaiter().GetResult(), Stopwatch.GetElapsedTime(started))));
            }
            else
            {
                OnModel(model, (e, m) => *result = e.OnTask<IImageEmbedder, nint>(m, ModelKinds.ImageEmbedding, cancellation, (embedder, token) =>
                {
                    RequireText(embedder, "zero-shot classification over candidates");
                    var ranked = embedder.ClassifyZeroShotAsync(input, labels, classification, token).GetAwaiter().GetResult();
                    return (nint)NativeVisionResults.Classification(ranked, Stopwatch.GetElapsedTime(started));
                }));
            }
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_embed_images", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelEmbedImages(nint model, void** images, nuint count, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            if (count == 0)
            {
                throw NativeApiException.InvalidArgument("count is 0: there are no images.");
            }

            if (count > MaxImages)
            {
                throw NativeApiException.InvalidArgument($"count {count} is more than {MaxImages} images in one call.");
            }

            if (images == null)
            {
                throw NativeApiException.InvalidArgument("images is NULL.");
            }

            var inputs = new RgbImage[(int)count];
            for (int i = 0; i < inputs.Length; i++)
            {
                inputs[i] = NativeImages.Read(images[i], $"images[{i}]");
            }

            var read = ReadVisionOptions(options);
            var embedding = new ImageEmbeddingOptions { Normalize = (read.Flags & VisionNoNormalize) == 0 };
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IImageEmbedder, nint>(m, ModelKinds.ImageEmbedding, cancellation, (embedder, token) =>
            {
                // The results own pooled vectors: copied into the native block, then returned to the pool (#1514).
                var results = new ImageEmbeddingResult[inputs.Length];
                try
                {
                    var rows = new ReadOnlyMemory<float>[inputs.Length];
                    for (int i = 0; i < rows.Length; i++)
                    {
                        results[i] = embedder.EmbedImageAsync(inputs[i], embedding, token).GetAwaiter().GetResult();
                        rows[i] = results[i].Embedding;
                    }

                    return (nint)NativeVisionResults.Embeddings(rows, Stopwatch.GetElapsedTime(started), output);
                }
                finally
                {
                    foreach (var owned in results)
                    {
                        owned?.Dispose();
                    }
                }
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_embed_image_texts", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelEmbedImageTexts(nint model, byte** texts, nuint count, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var inputs = ReadTexts(texts, count, "texts");
            var read = ReadVisionOptions(options);
            var embedding = new ImageEmbeddingOptions { Normalize = (read.Flags & VisionNoNormalize) == 0 };
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IImageEmbedder, nint>(m, ModelKinds.ImageEmbedding, cancellation, (embedder, token) =>
            {
                RequireText(embedder, "text embeddings");
                // The results own pooled vectors: copied into the native block, then returned to the pool (#1514).
                var results = new ImageEmbeddingResult[inputs.Length];
                try
                {
                    var rows = new ReadOnlyMemory<float>[inputs.Length];
                    for (int i = 0; i < rows.Length; i++)
                    {
                        results[i] = embedder.EmbedTextAsync(inputs[i], embedding, token).GetAwaiter().GetResult();
                        rows[i] = results[i].Embedding;
                    }

                    return (nint)NativeVisionResults.Embeddings(rows, Stopwatch.GetElapsedTime(started), output);
                }
                finally
                {
                    foreach (var owned in results)
                    {
                        owned?.Dispose();
                    }
                }
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_detect_objects", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelDetectObjects(nint model, void* image, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var input = NativeImages.Read(image, "image");
            var read = ReadVisionOptions(options);
            if (read.MaxDetections < -1)
            {
                throw NativeApiException.InvalidArgument($"options.max_detections {read.MaxDetections} is not -1 (no limit), 0 (the default) or positive.");
            }

            if ((read.Flags & VisionScoreThreshold) != 0 && !(read.ScoreThreshold is >= 0f and <= 1f))
            {
                throw NativeApiException.InvalidArgument($"options.score_threshold {read.ScoreThreshold} is not between 0 and 1.");
            }

            if (!(read.NmsIou is >= 0f and <= 1f))
            {
                throw NativeApiException.InvalidArgument($"options.nms_iou {read.NmsIou} is not between 0 and 1 (0 = the model's default).");
            }

            var detection = new ObjectDetectionOptions
            {
                ScoreThreshold = (read.Flags & VisionScoreThreshold) != 0 ? read.ScoreThreshold : null,
                MaxDetections = read.MaxDetections switch { 0 => null, -1 => 0, _ => read.MaxDetections },
                NmsIouThreshold = read.NmsIou > 0 ? read.NmsIou : null,
                ClassAgnosticNms = (read.Flags & VisionClassAgnosticNms) != 0,
                IncludeMasks = (read.Flags & VisionNoMasks) == 0,
            };
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IObjectDetector, nint>(m, ModelKinds.ObjectDetection, cancellation, (detector, token) =>
            {
                using var detected = detector.DetectAsync(input, detection, token).GetAwaiter().GetResult();
                return (nint)NativeVisionResults.Detection(detected, Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_estimate_depth", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelEstimateDepth(nint model, void* image, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var input = NativeImages.Read(image, "image");
            var read = ReadVisionOptions(options);
            var depth = new DepthEstimationOptions { ResizeToInput = (read.Flags & VisionModelSize) == 0 };
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IDepthEstimator, nint>(m, ModelKinds.DepthEstimation, cancellation, (estimator, token) =>
            {
                using var estimated = estimator.EstimateAsync(input, depth, token).GetAwaiter().GetResult();
                return (nint)NativeVisionResults.Depth(estimated, Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_segment_image", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelSegmentImage(nint model, void* image, void* prompt, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var input = NativeImages.Read(image, "image");
            var segmentPrompt = ReadSegmentPrompt(prompt);
            var read = ReadVisionOptions(options);
            var segmentation = new ImageSegmentationOptions { MultipleMasks = (read.Flags & VisionSingleMask) == 0 };
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IPromptableSegmenter, nint>(m, ModelKinds.ImageSegmentation, cancellation, (segmenter, token) =>
            {
                using var segmented = segmenter.SegmentAsync(input, segmentPrompt, segmentation, token).GetAwaiter().GetResult();
                return (nint)NativeVisionResults.Segmentation(segmented, Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_encode_image", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelEncodeImage(nint model, void* image, void* options, nint* encoded, byte** error)
    {
        return Guard(error, encoded, "encoded", () =>
        {
            var input = NativeImages.Read(image, "image");
            var read = ReadVisionOptions(options);
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) =>
            {
                var created = new NativeSegmentationImage(m);
                e.EncodeSegmentationImage(created, input, cancellation);
                var handle = NativeHandles.SegmentationImages.Add(created);
                e.TrackSegmentationImage(handle);
                *encoded = handle;
            });
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_segmentation_image_segment", CallConvs = [typeof(CallConvCdecl)])]
    public static int SegmentationImageSegment(nint encoded, void* prompt, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var segmentPrompt = ReadSegmentPrompt(prompt);
            var read = ReadVisionOptions(options);
            var segmentation = new ImageSegmentationOptions { MultipleMasks = (read.Flags & VisionSingleMask) == 0 };
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            NativeHandles.SegmentationImages.Use(encoded, image =>
            {
                var (encoder, encoding) = image.Get();
                NativeHandles.Engines.Use(image.Engine, e => *result = e.OnTask<IPromptableSegmenter, nint>(image.Model, ModelKinds.ImageSegmentation, cancellation,
                    (segmenter, token) =>
                    {
                        if (!ReferenceEquals(segmenter, encoder))
                        {
                            throw new NativeApiException(NativeStatus.InvalidState,
                                "The model was reloaded after the image was encoded; encode the image again (sharplight_model_encode_image).");
                        }

                        return (nint)NativeVisionResults.Segmentation(segmenter.SegmentAsync(encoding, segmentPrompt, segmentation, token).GetAwaiter().GetResult(),
                            Stopwatch.GetElapsedTime(started), output);
                    }));
            });
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_segmentation_image_size", CallConvs = [typeof(CallConvCdecl)])]
    public static int SegmentationImageSize(nint encoded, int* width, int* height, byte** error)
    {
        return Guard(error, () =>
        {
            if (width == null || height == null)
            {
                throw NativeApiException.InvalidArgument("width or height is NULL.");
            }

            NativeHandles.SegmentationImages.Use(encoded, image =>
            {
                var encoding = image.Get().Image;
                *width = encoding.Width;
                *height = encoding.Height;
            });
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_segmentation_image_destroy", CallConvs = [typeof(CallConvCdecl)])]
    public static int SegmentationImageDestroy(nint encoded, byte** error)
    {
        return Guard(error, () =>
        {
            if (encoded == 0)
            {
                return;
            }

            var removed = NativeHandles.SegmentationImages.Remove(encoded);
            NativeHandles.Engines.TryGet(removed.Engine)?.ForgetSegmentationImage(encoded);
            NativeEngine.DetachSegmentationImage(removed);
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_segment_semantic", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelSegmentSemantic(nint model, void* image, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var input = NativeImages.Read(image, "image");
            var read = ReadVisionOptions(options);
            var segmentation = new SemanticSegmentationOptions
            {
                ResizeToInput = (read.Flags & VisionModelSize) == 0,
                IncludeLogits = (read.Flags & VisionLogits) != 0,
            };
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<ISemanticSegmenter, nint>(m, ModelKinds.SemanticSegmentation, cancellation, (segmenter, token) =>
            {
                using var segmented = segmenter.SegmentAsync(input, segmentation, token).GetAwaiter().GetResult();
                return (nint)NativeVisionResults.Semantic(segmented, Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_recognize_text", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelRecognizeText(nint model, void* image, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var input = NativeImages.Read(image, "image");
            var read = ReadVisionOptions(options);
            if (read.MaxTokens < 0)
            {
                throw NativeApiException.InvalidArgument($"options.max_tokens {read.MaxTokens} is negative.");
            }

            var mode = Utf8.Read(read.Mode, "options.mode");
            var text = Utf8.Read(read.Input, "options.input");
            var recognition = new TextRecognitionOptions
            {
                MaxTokens = read.MaxTokens > 0 ? read.MaxTokens : null,
                Mode = string.IsNullOrWhiteSpace(mode) ? null : mode,
                Input = string.IsNullOrEmpty(text) ? null : text,
            };
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<ITextRecognizer, nint>(m, ModelKinds.Ocr, cancellation, (recognizer, token) =>
            {
                if (recognition.Mode is { } name && recognizer.Modes.Count > 0 && !recognizer.Modes.Contains(name, StringComparer.Ordinal))
                {
                    throw NativeApiException.InvalidArgument($"options.mode '{name}' is not a mode of the model ({string.Join(", ", recognizer.Modes)}).");
                }

                return (nint)NativeVisionResults.TextRecognition(recognizer.RecognizeAsync(input, recognition, token).GetAwaiter().GetResult(), Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_upscale_image", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelUpscaleImage(nint model, void* image, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var input = NativeImages.Read(image, "image");
            var read = ReadVisionOptions(options);
            if (read.TileSize < 0)
            {
                throw NativeApiException.InvalidArgument($"options.tile_size {read.TileSize} is negative.");
            }

            if (read.TilePadding < -1)
            {
                throw NativeApiException.InvalidArgument($"options.tile_padding {read.TilePadding} is not -1 (none), 0 (the default) or positive.");
            }

            var upscaling = new ImageUpscalingOptions
            {
                TileSize = read.TileSize > 0 ? read.TileSize : null,
                TilePadding = read.TilePadding switch { 0 => null, -1 => 0, _ => read.TilePadding },
            };
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IImageUpscaler, nint>(m, ModelKinds.ImageUpscaling, cancellation, (upscaler, token) =>
            {
                using var upscaled = upscaler.UpscaleAsync(input, upscaling, null, token).GetAwaiter().GetResult();
                return (nint)NativeVisionResults.Upscale(upscaled, upscaler.Scale, Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    /// <summary>Reads <c>sharplight_vision_options</c> (NULL = the defaults) and checks what every function shares.</summary>
    private static NativeVisionOptions ReadVisionOptions(void* options)
    {
        var read = options == null ? default : ReadSized<NativeVisionOptions>(options, *(uint*)options, "sharplight_vision_options");
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("options.reserved is not 0.");
        }

        if ((read.Flags & ~VisionFlags) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        return read;
    }

    /// <summary>Reads a <c>sharplight_segment_prompt</c>: points and / or a box, at least one.</summary>
    private static SegmentationPrompt ReadSegmentPrompt(void* prompt)
    {
        if (prompt == null)
        {
            throw NativeApiException.InvalidArgument("prompt is NULL.");
        }

        var read = ReadSized<NativeSegmentPrompt>(prompt, *(uint*)prompt, "sharplight_segment_prompt");
        if ((read.Flags & ~SegmentBox) != 0)
        {
            throw NativeApiException.InvalidArgument($"prompt.flags 0x{read.Flags:x} has unknown flags.");
        }

        if (read.PointCount > MaxImages)
        {
            throw NativeApiException.InvalidArgument($"prompt.point_count {read.PointCount} is more than {MaxImages}.");
        }

        if (read.PointCount > 0 && read.Points == null)
        {
            throw NativeApiException.InvalidArgument("prompt.points is NULL.");
        }

        var points = new SegmentationPoint[(int)read.PointCount];
        for (int i = 0; i < points.Length; i++)
        {
            var point = read.Points[i];
            if (point.Reserved != 0 || point.Positive is not (0 or 1))
            {
                throw NativeApiException.InvalidArgument($"prompt.points[{i}]: positive must be 0 or 1 and reserved 0.");
            }

            if (!float.IsFinite(point.X) || !float.IsFinite(point.Y))
            {
                throw NativeApiException.InvalidArgument($"prompt.points[{i}] is not a finite position.");
            }

            points[i] = new SegmentationPoint(point.X, point.Y, point.Positive == 1);
        }

        BoundingBox? box = null;
        if ((read.Flags & SegmentBox) != 0)
        {
            if (!(float.IsFinite(read.BoxX1) && float.IsFinite(read.BoxY1) && float.IsFinite(read.BoxX2) && float.IsFinite(read.BoxY2))
                || read.BoxX2 <= read.BoxX1 || read.BoxY2 <= read.BoxY1)
            {
                throw NativeApiException.InvalidArgument($"prompt box ({read.BoxX1}, {read.BoxY1}) - ({read.BoxX2}, {read.BoxY2}) is empty or not finite.");
            }

            box = new BoundingBox(read.BoxX1, read.BoxY1, read.BoxX2, read.BoxY2);
        }

        if (points.Length == 0 && box is null)
        {
            throw NativeApiException.InvalidArgument("prompt has neither points nor a box (SHARPLIGHT_SEGMENT_BOX).");
        }

        return new SegmentationPrompt { Points = points, Box = box };
    }

    /// <summary>Fails for an image embedding model without a text side (DINOv2).</summary>
    private static void RequireText(IImageEmbedder embedder, string what)
    {
        if (!embedder.SupportsText)
        {
            throw new NativeApiException(NativeStatus.ModelUnsupported, $"The model embeds only images, it has no text side for {what} (CLIP and SigLIP have one).");
        }
    }
}
