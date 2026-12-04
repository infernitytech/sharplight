# Buffer inventory: Vision, image generation, video and 3D (`Tasks/Vision`, `Imaging`, `ImageGeneration`, `VideoGeneration`, `VideoEnhancement`, `ThreeD`, `Video`, ImageCodecs)

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1514. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
| `BoxUtilities.NonMaxSuppression(IReadOnlyList<BoundingBox>, IReadOnlyList<float>, float, IReadOnlyList<int>?)` | `int[]` | keep | kept box indices, small |
| `CameraParameters.Extrinsic` | `ReadOnlyMemory<float>` | keep | 12 floats |
| `CameraParameters.PoseEncoding` | `ReadOnlyMemory<float>` | keep | 9 floats |
| `DepthMap.ToGrayscale()` | `byte[]` | owner | pooled owner or `ToGrayscale(Span<byte>)` (width x height) |
| `DepthMap.Values` | `ReadOnlyMemory<float>` | owner | pooled, `DepthMap` becomes `IDisposable` |
| `ImageDecodeResult.Pixels` | `ReadOnlyMemory<byte>` | owner | decoded image: pooled pixels, `ImageDecodeResult` becomes `IDisposable` |
| `ImageEmbeddingResult.Embedding` | `ReadOnlyMemory<float>` | owner | pooled embedding; the result becomes `IDisposable` |
| `ImageGenerationOptions.InitialNoise` | `ReadOnlyMemory<float>` | input | caller-supplied noise |
| `ImageResampling.AntialiasedBicubic(int, int)` | `float[]` | keep | resampling weights of one axis, small |
| `ImageResampling.AntialiasedLanczos(int, int)` | `float[]` | keep | resampling weights of one axis, small |
| `ImageResampling.Linear(int, int)` | `float[]` | keep | resampling weights of one axis, small |
| `Mesh3D.Colors` | `ReadOnlyMemory<byte>` | owner | pooled with the mesh |
| `Mesh3D.ComputeNormals()` | `float[]` | owner | pooled owner (or into `Span<float>` of `Positions.Length`) |
| `Mesh3D.Indices` | `ReadOnlyMemory<int>` | owner | pooled with the mesh |
| `Mesh3D.Normals` | `ReadOnlyMemory<float>` | owner | pooled with the mesh |
| `Mesh3D.Positions` | `ReadOnlyMemory<float>` | owner | mesh results: pooled, `Mesh3D` becomes `IDisposable` |
| `MeshGenerationView.ForegroundAlpha` | `ReadOnlyMemory<byte>` | owner | pooled with the view |
| `NoiseSchedule.AlphasCumulative()` | `float[]` | keep | one value per training step (~1000) |
| `NoiseSchedule.Sigmas()` | `float[]` | keep | one value per step |
| `PanopticSegmentationResult.Mask(int)` | `byte[]` | caller-buffer | `Mask(int, Span<byte>)` (width x height) plus a pooled owner |
| `PanopticSegmentationResult.SegmentIds` | `ReadOnlyMemory<int>` | owner | pooled map; the result becomes `IDisposable` |
| `PngCodec.Encode(RgbImage, CompressionLevel)` | `byte[]` | owner | encoded file: pooled owner plus an `IBufferWriter<byte>` overload (template: `IAudioFileEncoder`) |
| `PngCodec.EncodeRgba(RgbImage, ReadOnlySpan<byte>, CompressionLevel)` | `byte[]` | owner | as `Encode` |
| `ProcessedImage.Patchify(int)` | `float[]` | owner | pooled owner |
| `ProcessedImage.Planes` | `ReadOnlyMemory<float>` | owner | preprocessed planes: pooled, `ProcessedImage` becomes `IDisposable` |
| `ReconstructedView.Depth` | `ReadOnlyMemory<float>` | owner | pooled with the view |
| `ReconstructedView.DepthConfidence` | `ReadOnlyMemory<float>` | owner | pooled with the view |
| `ReconstructedView.PointConfidence` | `ReadOnlyMemory<float>` | owner | pooled with the view |
| `ReconstructedView.Rgb` | `ReadOnlyMemory<byte>` | owner | per-view maps: pooled, `ReconstructedView` becomes `IDisposable` |
| `ReconstructedView.WorldPoints` | `ReadOnlyMemory<float>` | owner | pooled with the view |
| `RgbImage.Rgb` | `ReadOnlyMemory<byte>` | owner | `RgbImage` results (generation, decode, upscaling) become `IDisposable` owners of pooled pixels; images built from caller arrays keep working |
| `SegmentMask.Pixels` | `ReadOnlyMemory<bool>` | owner | pooled with the mask |
| `SemanticSegmentationResult.Alpha` | `ReadOnlyMemory<float>` | owner | pooled with the result |
| `SemanticSegmentationResult.Labels` | `ReadOnlyMemory<int>` | owner | pooled maps; the result becomes `IDisposable` |
| `SemanticSegmentationResult.Logits` | `ReadOnlyMemory<float>` | owner | pooled with the result |
| `SemanticSegmentationResult.Mask(int)` | `byte[]` | caller-buffer | `Mask(int, Span<byte>)` plus a pooled owner |
| `TrackedPoints.Confidence` | `ReadOnlyMemory<float>` | owner | pooled with the points |
| `TrackedPoints.ImagePositions` | `ReadOnlyMemory<Vector2>` | owner | pooled with the points |
| `TrackedPoints.Positions` | `ReadOnlyMemory<Vector2>` | owner | pooled, `TrackedPoints` becomes `IDisposable` |
| `TrackedPoints.Visibility` | `ReadOnlyMemory<float>` | owner | pooled with the points |
| `VideoEnhancementOptions.EncoderNoise` | `ReadOnlyMemory<float>` | input | caller-supplied noise |
| `VideoEnhancementOptions.InitialNoise` | `ReadOnlyMemory<float>` | input | caller-supplied noise |
| `VideoFrame.Data` | `ReadOnlyMemory<byte>` | owner | decoded frames: pooled, `VideoFrame` becomes `IDisposable` (decoders reuse buffers) |
| `VideoGenerationOptions.InitialNoise` | `ReadOnlyMemory<float>` | input | caller-supplied noise |
<!-- inventory:end -->
