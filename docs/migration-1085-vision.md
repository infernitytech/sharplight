**Vision results named `{Kind}Result` (#1085)**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `Sharplight.Vision.ImageClassification` | `ImageClassificationResult` | source / binary |
| `Sharplight.Vision.ObjectDetection` | `ObjectDetectionResult` | source / binary |
| `Sharplight.Vision.TextRecognition` | `TextRecognitionResult` | source / binary |
| `Sharplight.Vision.ImageSegmentation` | `ImageSegmentationResult` | source / binary |
| `Sharplight.Vision.SemanticSegmentation` | `SemanticSegmentationResult` | source / binary |
| `Sharplight.Vision.PanopticSegmentation` | `PanopticSegmentationResult` | source / binary |
| `IImageEmbedder.EmbedImageAsync` / `EmbedTextAsync` → `Task<ReadOnlyMemory<float>>` | → `Task<ImageEmbeddingResult>` (`result.Embedding`) | source / binary |

**Vision options: unset = default (#1085)**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `ObjectDetectionOptions.ScoreThreshold` `float` (0.5) / `MaxDetections` `int` (100) | `float?` / `int?`, null = the default (0.5 / 100) | source / binary |
| `ObjectDetectionOptions.NmsIouThreshold` null = no suppression | null = the model's default: none for set-based detectors, 0.7 for dense (YOLO) detectors (the behavior was already this) | doc |
| `ImageUpscalingOptions.TileSize` `int` (192) / `TilePadding` `int` (16) | `int?` / `int?`, null = the default (192 / 16; 0 still runs the whole image) | source / binary |
| `ImageClassificationOptions.TopK` `int` (5) | `int?`, null = 5 (0 still returns every class) | source / binary |
| `PanopticSegmentationOptions.ScoreThreshold` / `MaskThreshold` / `OverlapThreshold` `float` (0.5 / 0.5 / 0.8) | `float?`, null = the default | source / binary |
| `TextRecognitionOptions.MaxTokens` `int` (128) | `int?`, null = 128 | source / binary |
| `DocumentReaderOptions.ScoreThreshold` `float` (0.5) / `MaxTokensPerRegion` `int` (1024) / `Padding` `int` (4) | `float?` (null = the layout detector's default) / `int?` (null = 1024) / `int?` (null = 4) | source / binary |

**OCR modes (#1085)**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `TextRecognitionOptions.Task` | `TextRecognitionOptions.Mode` | source / binary / named arguments |
| `ITextRecognizer.Tasks` | `ITextRecognizer.Modes` | source / binary |
| `DocumentRegion.Task` (positional parameter `Task`) | `DocumentRegion.Mode` (parameter `Mode`) | source / binary / named arguments |
| `DocumentReaderOptions.TaskByLabel` | `DocumentReaderOptions.ModeByLabel` | source / binary |

**Segmenters (#1085)**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `IImageSegmenter` (prompted, SAM 2) | `IPromptableSegmenter` | source / binary |
| `services.AddImageSegmenter(...)` | `services.AddPromptableSegmenter(...)` | source / binary |
| `IUniversalSegmenter.SegmentInstancesAsync(image, options)` | `DetectAsync(image, options)` (the same instances with masks; `IUniversalSegmenter` is an `IObjectDetector`) | source / binary |
| `SegmentMask(int, int, bool[], float)`, `SegmentMask.Pixels` `bool[]` | `SegmentMask(int, int, ReadOnlyMemory<bool>, float)`, `Pixels` `ReadOnlyMemory<bool>` (`.Span` to read) | source / binary |

**Video input of vision-language chats (#1085)**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `Sharplight.Vision.VideoInput(frames, framesPerSecond = 2)` | `Sharplight.Video.VideoClip(frames, framesPerSecond)` (the rate is required; the Qwen2-VL processors assume 2), `Audio` as before | source / binary |
| `VideoInput.DefaultFramesPerSecond` | removed (pass 2.0) | source / binary |
| `VideoData.Frames` / `VideoData.FromFrames(VideoInput)` | `VideoClip` | source / binary |
| `ModelServiceOptions.VideoDecoder` `Func<VideoData, VideoInput>` | `Func<VideoData, VideoClip>` | source / binary |
| `ImagePrompts.WithImages(request, images, IReadOnlyList<VideoInput>?, ...)` | `IReadOnlyList<VideoClip>?` | source / binary |

**Image decoding: one API, one pixel container (#1085)**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `ImageCodec.Decode(bytes, maxPixels)` → `DecodedImage` (gray or RGB as stored) | `ImageCodec.Decode(bytes, maxPixels)` → `ImageInput` (8-bit RGB, gray replicated) | source / binary |
| `ImageCodec.Decode(bytes, ImagePixelFormat, maxPixels)` → `DecodedImage` | removed from the public API (internal, the ONNX `ImageDecoder` op); use `ImageCodec.Decode(bytes)` | source / binary |
| `Sharplight.ImageCodecs.DecodedImage`, `ImagePixelFormat` | internal | source / binary |
| `PngCodec.Decode(png)` / `PngCodec.Read(path)` | `ImageCodec.Decode(bytes)` / `ImageCodec.Read(path)` (package `Sharplight.ImageCodecs`, every format) | source / binary |
| `PngCodec.Decode(png, out alpha)` | `ImageCodec.Decode(bytes, out alpha)` | source / binary |
| — | `Sharplight.ImageCodecs` now depends on `Sharplight.Core` (for `ImageInput`) | package |

**Vision-language plumbing internal (#1085)**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `IMultimodalArchitecture`, `MultimodalContext`, `MultimodalPrompt`, `VisionPreprocessor`, `PreprocessedImage`, `PreprocessedVideo`, `VisionParameters`, `SamParameters`, `Qwen35Multimodal` | internal (importers and tests reach them through `InternalsVisibleTo`) | source / binary |
| `services.AddMultimodalArchitecture<T>()`, `ArchitectureCatalog.TryFindMultimodal` | internal | source / binary |
| `new ArchitectureCatalog(adapters, multimodal, auxiliaryOnly, composites)` | `new ArchitectureCatalog(adapters, auxiliaryOnly, composites)` (multimodal handlers come from the DI registration) | source / binary / named arguments |
| `VisionEncoder.Parameters` / `Preprocessor` / `Multimodal` / `Preprocess(ImageInput)` / `Encode(PreprocessedImage)` | internal; `VisionEncoder.ImageToken` (new) gives the template's image placeholder, `Encode(ImageInput)` stays | source / binary |
| `InferenceSession.Process(MultimodalPrompt, IReadOnlyList<float[]>)` | internal | source / binary |
