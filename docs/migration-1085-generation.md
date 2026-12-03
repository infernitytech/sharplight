# #1085 area A: image / video / audio generation, video enhancement, Sharplight.Video

Rows for docs/migration.md, section "0.5 → 0.6" (the coordinator merges them).

**Image generation: defaults and capabilities**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `ImageGenerationDefaults(Width, Height, Steps, GuidanceScale, Sampler, ClassifierFreeGuidance, ReferenceImages, ImageGuidanceScale, AestheticScore, TinyAutoencoder, ControlNet)` | `ImageGenerationDefaults(Width, Height, Steps, GuidanceScale, Sampler, ImageGuidanceScale, AestheticScore)` (default values only) | source |
| `ImageGenerationDefaults.ClassifierFreeGuidance` | `ImageGenerationCapabilities.SupportsClassifierFreeGuidance` (`IImageGenerator.Capabilities`) | source |
| `ImageGenerationDefaults.ReferenceImages` | `ImageGenerationCapabilities.MaxReferenceImages` | source |
| `ImageGenerationDefaults.ImageGuidanceScale > 0` (as "is an InstructPix2Pix editor") | `ImageGenerationCapabilities.SupportsImageGuidance` (the default value stays `ImageGenerationDefaults.ImageGuidanceScale`) | source |
| `ImageGenerationDefaults.AestheticScore > 0` (as "is conditioned on an aesthetic score") | `ImageGenerationCapabilities.SupportsAestheticScore` (the default value stays `ImageGenerationDefaults.AestheticScore`) | source |
| `ImageGenerationDefaults.TinyAutoencoder` | `ImageGenerationCapabilities.SupportsTinyAutoencoder` | source |
| `ImageGenerationDefaults.ControlNet` | `ImageGenerationCapabilities.SupportsControl` | source |
| `ImageGenerationDefaults.ControlNets` | `ImageGenerationCapabilities.ControlNets` | source |
| `ImageGenerationDefaults.ControlModes` | `ImageGenerationCapabilities.ControlModes` | source |
| (new) | `IImageGenerator.Capabilities` (implementations of `IImageGenerator` must add it) | source |

**Image generation: control images, sampler, refiner, strength**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `ImageGenerationRequest.ControlImage` | `ImageGenerationRequest.Controls = [new ControlCondition(image)]` | source |
| `ImageGenerationOptions.ControlScale` | `ControlCondition.Scale` (per condition; `null` = 1) | source |
| `ImageGenerationOptions.ControlStart` / `ControlEnd` | `ControlCondition.Start` / `End` (per condition; `null` = 0 / 1) | source |
| `ImageGenerationOptions.ControlMode` | `ControlCondition.Mode` (required for union ControlNets) | source |
| SD3 inpainting ControlNet: `ControlScale` / `ControlStart` / `ControlEnd` on the options | one `ControlCondition` whose `Image` is the request's `Image` instance, with `Scale` / `Start` / `End` | source |
| `ImageGenerationOptions.Scheduler` | `ImageGenerationOptions.Sampler` | source |
| `ImageGenerationOptions.Refiner = refiner` | `generator.WithRefiner(refiner)` (`ImageGeneratorExtensions`; returns an `IImageGenerator` that does not own the two; `RefinerStart` stays on the options) | source |
| `ImageGenerationRequest.Strength` (`float`, 0.75) | `ImageGenerationRequest.Strength` (`float?`, `null` = `ImageGenerationRequest.DefaultStrength`, 0.75) | source |

**Video generation**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `VideoGenerationDefaults(Width, Height, Frames, FramesPerSecond, Steps, GuidanceScale, Sampler, SizeMultiple, FrameStep, SupportsImage, NegativePrompt, RequiresImage, SupportsLastImage, DynamicGuidance)` | `VideoGenerationDefaults(Width, Height, Frames, FramesPerSecond, Steps, GuidanceScale, Sampler, NegativePrompt, DynamicGuidance)` | source |
| `VideoGenerationDefaults.SupportsImage` / `RequiresImage` / `SupportsLastImage` | `VideoGenerationCapabilities.SupportsImage` / `RequiresImage` / `SupportsLastImage` (`IVideoGenerator.Capabilities`) | source |
| `VideoGenerationDefaults.SizeMultiple` / `FrameStep` | `VideoGenerationCapabilities.SizeMultiple` / `FrameStep` | source |
| (new) | `IVideoGenerator.Capabilities` (implementations must add it) | source |
| `VideoGenerationOptions.Scheduler` | `VideoGenerationOptions.Sampler` | source |
| `VideoGenerationResult(IReadOnlyList<ImageInput> Frames, double FramesPerSecond, long Seed)` | `VideoGenerationResult(VideoClip Video, long Seed)` | source |
| `VideoGenerationResult.Frames` / `FramesPerSecond` / `Duration` | `VideoGenerationResult.Video.Frames` / `.FramesPerSecond` / `.Duration` | source |
| `VideoGenerationResult.ToClip()` | `VideoGenerationResult.Video` | source |
| `VideoGenerationUpdate(Phase, Step, TotalSteps, Result, IReadOnlyList<ImageInput>? Preview, IReadOnlyList<ImageInput>? Frames)` | `VideoGenerationUpdate(Phase, Step, TotalSteps, Result, VideoClip? Preview)` | source |
| `VideoGenerationUpdate.Preview` (denoising preview frames) | `VideoGenerationUpdate.Preview.Frames` on `Denoising` updates (a `VideoClip` at the latent frame rate) | source |
| `VideoGenerationUpdate.Frames` (decoded frames) | `VideoGenerationUpdate.Preview.Frames` on `Decoding` updates (the final frames of the update) | source |

**Video enhancement**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `VideoEnhancementDefaults(Scale, SizeMultiple, FrameMultiple, ColorCorrection, FramesPerBatch)` | `VideoEnhancementDefaults(Scale, ColorCorrection, FramesPerBatch)` | source |
| `VideoEnhancementDefaults.SizeMultiple` / `FrameMultiple` | `VideoEnhancementCapabilities.SizeMultiple` / `FrameMultiple` (`IVideoEnhancer.Capabilities`) | source |
| (new) | `IVideoEnhancer.Capabilities` (implementations must add it) | source |
| `VideoEnhancementResult(IReadOnlyList<ImageInput> Frames, double FramesPerSecond, long Seed)` | `VideoEnhancementResult(VideoClip Video, long Seed)` | source |
| `VideoEnhancementResult.Frames` / `FramesPerSecond` / `Width` / `Height` | `VideoEnhancementResult.Video.Frames` / `.FramesPerSecond` / `.Width` / `.Height` | source |
| `VideoEnhancementResult.ToClip()` | `VideoEnhancementResult.Video` | source |

**Audio generation and audio embeddings**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `AudioGenerationDefaults(Steps, GuidanceScale, SupportsLyrics, SupportsNegativePrompt, SupportsShift)` | `AudioGenerationDefaults(Steps, GuidanceScale)` | source |
| `AudioGenerationDefaults.SupportsLyrics` / `SupportsNegativePrompt` / `SupportsShift` | `AudioGenerationCapabilities.SupportsLyrics` / `SupportsNegativePrompt` / `SupportsShift` (`IAudioGenerator.Capabilities`) | source |
| (new) | `IAudioGenerator.Capabilities` (implementations must add it) | source |
| (new) | `AudioGenerationOptions.PreviewInterval` (`int`, 0 = none; the built-in diffusion generators make no previews) | source |
| `AudioGenerationUpdate(Step, TotalSteps, Result, AudioBuffer? Audio)` / `AudioGenerationUpdate.Audio` | `AudioGenerationUpdate(Step, TotalSteps, Result, AudioBuffer? Preview)` / `AudioGenerationUpdate.Preview` | source |
| `Task<ReadOnlyMemory<float>> IAudioEmbedder.EmbedAudioAsync(...)` | `Task<AudioEmbeddingResult> IAudioEmbedder.EmbedAudioAsync(...)` (the vector is `AudioEmbeddingResult.Embedding`) | source |
| `Task<ReadOnlyMemory<float>> IAudioEmbedder.EmbedTextAsync(...)` | `Task<AudioEmbeddingResult> IAudioEmbedder.EmbedTextAsync(...)` | source |

**Video files (Sharplight.Core `Sharplight.Video`, Sharplight.Video)**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `VideoDecoderCatalog.TryGet(out IVideoDecoder?)` | `VideoDecoderCatalog.TryFind(out IVideoDecoder?)` | source |
| `VideoEncoderCatalog.FindForPath(path)` | `VideoEncoderCatalog.TryFindForPath(path, out IVideoEncoder? encoder)` | source |
| `VideoFrame.Data` (`byte[]`) | `VideoFrame.Data` (`ReadOnlyMemory<byte>`) | source |
| `GifVideoEncoder`, `ApngVideoEncoder` (public) | internal: resolve the encoders through `VideoEncoderCatalog` (`AddVideoEncoders()`) | source |
| `FfmpegVideoEncoder` (public, incl. `Formats`, `BundledPriority`), `FfmpegVideoDecoder` (public) | internal: `AddSharplightVideo()` registers them; resolve them through `VideoEncoderCatalog` / `VideoDecoderCatalog` | source |
