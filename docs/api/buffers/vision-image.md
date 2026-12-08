# Buffer inventory: Vision, image generation, video and 3D (`Tasks/Vision`, `Images`, `ImageGeneration`, `VideoGeneration`, `VideoEnhancement`, `ThreeD`, `Video`, Sharplight.Images)

Rules and classes: [../buffers.md](../buffers.md). Converted in #1514: the result types are `IDisposable` owners of pooled buffers, so their
memory members are borrowed views (valid until `Dispose`); `PngCodec.Encode` / `EncodeRgba`, `DepthMap.ToGrayscale`, `Mask`, `Patchify` and
`Mesh3D.ComputeNormals` return `PooledBuffer<T>` (plus `Span<T>` / `IBufferWriter<byte>` overloads) and left the scan. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
| `BoxUtilities.NonMaxSuppression(IReadOnlyList<BoundingBox>, IReadOnlyList<float>, float, IReadOnlyList<int>?)` | `int[]` | keep | kept box indices, small |
| `CameraParameters.Extrinsic` | `ReadOnlyMemory<float>` | keep | 12 floats |
| `CameraParameters.PoseEncoding` | `ReadOnlyMemory<float>` | keep | 9 floats |
| `DepthMap.Values` | `ReadOnlyMemory<float>` | borrowed | view of the map's pooled values; `DepthMap` is `IDisposable` (#1514), valid until `Dispose` |
| `ImageDecodeResult.Pixels` | `ReadOnlyMemory<byte>` | borrowed | view of the decoder's pooled pixels; `ImageDecodeResult` is `IDisposable` (#1514) |
| `ImageEmbeddingResult.Embedding` | `ReadOnlyMemory<float>` | borrowed | view of the pooled vector; the result is `IDisposable` (#1514) |
| `ImageGenerationOptions.InitialNoise` | `ReadOnlyMemory<float>` | input | caller-supplied noise |
| `ImageResampling.AntialiasedBicubic(int, int)` | `float[]` | keep | resampling weights of one axis, small |
| `ImageResampling.AntialiasedLanczos(int, int)` | `float[]` | keep | resampling weights of one axis, small |
| `ImageResampling.Linear(int, int)` | `float[]` | keep | resampling weights of one axis, small |
| `Mesh3D.Colors` | `ReadOnlyMemory<byte>` | borrowed | view; `Mesh3D` is `IDisposable` and owns its pooled buffers (#1514) |
| `Mesh3D.Indices` | `ReadOnlyMemory<int>` | borrowed | view; owned by the mesh |
| `Mesh3D.Normals` | `ReadOnlyMemory<float>` | borrowed | view; owned by the mesh (`WithNormals` rents them) |
| `Mesh3D.Positions` | `ReadOnlyMemory<float>` | borrowed | view; owned by the mesh |
| `MeshGenerationView.ForegroundAlpha` | `ReadOnlyMemory<byte>` | input | caller-supplied cut-out of a request view; the engine reads it during the call |
| `NoiseSchedule.AlphasCumulative()` | `float[]` | keep | one value per training step (~1000) |
| `NoiseSchedule.Sigmas()` | `float[]` | keep | one value per step |
| `PanopticSegmentationResult.SegmentIds` | `ReadOnlyMemory<int>` | borrowed | view of the pooled map; the result is `IDisposable` (#1514) |
| `ProcessedImage.Planes` | `ReadOnlyMemory<float>` | borrowed | view of the pooled planes; `ProcessedImage` is `IDisposable` (#1514) |
| `ReconstructedView.Depth` | `ReadOnlyMemory<float>` | borrowed | view of a pooled map; disposed with the `SceneReconstructionResult` (#1514) |
| `ReconstructedView.DepthConfidence` | `ReadOnlyMemory<float>` | borrowed | as `Depth` |
| `ReconstructedView.PointConfidence` | `ReadOnlyMemory<float>` | borrowed | as `Depth` |
| `ReconstructedView.Rgb` | `ReadOnlyMemory<byte>` | borrowed | the prepared view; valid while the view is not disposed |
| `ReconstructedView.WorldPoints` | `ReadOnlyMemory<float>` | borrowed | as `Depth` |
| `RgbImage.Rgb` | `ReadOnlyMemory<byte>` | borrowed | view of the pixels; engine-produced images are `IDisposable` owners of pooled pixels (#1514), images built from caller memory own nothing |
| `SegmentMask.Pixels` | `ReadOnlyMemory<bool>` | borrowed | view of the pooled mask; disposed with the detection / segmentation result (#1514) |
| `SemanticSegmentationResult.Alpha` | `ReadOnlyMemory<float>` | borrowed | view of a pooled map; the result is `IDisposable` (#1514) |
| `SemanticSegmentationResult.Labels` | `ReadOnlyMemory<int>` | borrowed | view of a pooled map; the result is `IDisposable` (#1514) |
| `SemanticSegmentationResult.Logits` | `ReadOnlyMemory<float>` | borrowed | view of a pooled map; the result is `IDisposable` (#1514) |
| `TrackedPoints.Confidence` | `ReadOnlyMemory<float>` | keep | one value per query point (a few hundred at most) |
| `TrackedPoints.ImagePositions` | `ReadOnlyMemory<Vector2>` | keep | one position per query point |
| `TrackedPoints.Positions` | `ReadOnlyMemory<Vector2>` | keep | one position per query point; too small to pool |
| `TrackedPoints.Visibility` | `ReadOnlyMemory<float>` | keep | one value per query point |
| `VideoEnhancementOptions.EncoderNoise` | `ReadOnlyMemory<float>` | input | caller-supplied noise |
| `VideoEnhancementOptions.InitialNoise` | `ReadOnlyMemory<float>` | input | caller-supplied noise |
| `VideoFrame.Data` | `ReadOnlyMemory<byte>` | borrowed | view of the decoder's pooled frame; `VideoFrame` is `IDisposable` (#1514), `DetachImage()` moves the pixels into an image |
| `VideoGenerationOptions.InitialNoise` | `ReadOnlyMemory<float>` | input | caller-supplied noise |
<!-- inventory:end -->
