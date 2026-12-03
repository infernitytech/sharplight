**3D (`Sharplight.ThreeD`, #1085)**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `IMeshGenerator.GenerateAsync` returns `Task<Mesh3D>` | returns `Task<MeshGenerationResult>` (`Mesh`, `Seed`; `Seed` is 0 for models that draw no noise) | source / binary |
| `MeshGeneratorCapabilities` | `MeshGenerationCapabilities` | source / binary |
| `MeshGeneratorCapabilities.AcceptsImage` / `AcceptsPrompt` / `HasColors` / `Denoises` | `MeshGenerationCapabilities.SupportsImage` / `SupportsPrompt` / `SupportsColors` / `SupportsDenoising` (also constructor parameter names) | source / named arguments |
| `MeshGeneratorCapabilities.DefaultSteps` / `DefaultGuidanceScale` / `DefaultResolution` | new `MeshGenerationDefaults` (`Steps`, `GuidanceScale`, `Resolution`) on the new `IMeshGenerator.Defaults` | source / binary |
| `MeshGenerationRequest.Image`, `Images`, `Views` (computed), `ViewAlpha(int)` | `MeshGenerationRequest.Views` (`IReadOnlyList<MeshGenerationView>`, settable); `MeshGenerationRequest.FromImage(image, alpha)` for one image | source / binary |
| `MeshGenerationRequest.ForegroundAlpha` (`byte[]?`), `ForegroundAlphas` (`IReadOnlyList<byte[]?>`) | `MeshGenerationView.ForegroundAlpha` (`ReadOnlyMemory<byte>`, empty = none) per view | source / binary |
| `MeshGenerationRequest.Sides` | `MeshGenerationView.Side` (`ObjectSide?`) per view; set it on every view or on none | source / binary |
| `MeshGenerationOptions.Steps` / `GuidanceScale` / `Seed` | `MeshGenerationOptions.Diffusion` (`MeshDiffusionOptions.Steps` / `GuidanceScale` / `Seed`) | source / binary |
| `MeshGenerationOptions.ConfidencePercentile` / `PointSource` / `ViewFit` | `MeshGenerationOptions.Reconstruction` (`SceneReconstructionOptions.ConfidencePercentile` / `PointSource` / `ViewFit`) | source / binary |
| `ISceneReconstructor.ReconstructAsync(request, MeshGenerationOptions? ...)` returning `SceneReconstruction` | `ReconstructAsync(request, SceneReconstructionOptions? ...)` returning `SceneReconstructionResult` | source / binary |
| `SceneReconstruction` | `SceneReconstructionResult` | source / binary |
| `CameraParameters(float[] Extrinsic, ..., float[] PoseEncoding)` | `CameraParameters(ReadOnlyMemory<float> Extrinsic, ..., ReadOnlyMemory<float> PoseEncoding)` (arrays still convert implicitly on construction; reading needs `.Span` / `.ToArray()`) | source / binary |
| `ReconstructedView(..., byte[] Rgb, float[] Depth, float[] DepthConfidence, float[] WorldPoints, float[] PointConfidence, ...)` | the same members as `ReadOnlyMemory<byte>` / `ReadOnlyMemory<float>` | source / binary |

**`MeshFiles`**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `MeshFiles.ToPly(mesh)` / `ToGlb(mesh)` (bytes), `ToObj(mesh)` (string) | removed: `WritePly(mesh, stream)` / `WriteGlb(mesh, stream)` / `WriteObj(mesh, stream)` into a `MemoryStream` | source / binary |
| `MeshFiles.WriteObj(Mesh3D, TextWriter)` | `MeshFiles.WriteObj(Mesh3D, Stream)` (UTF-8 without byte-order mark; the stream stays open) | source / binary |
