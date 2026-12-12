# Public API overview

This is a short tour of the types an application uses. Every public type and member carries XML documentation (shipped as
`*.xml` next to the assemblies), which is the reference; this page shows how the pieces fit together.

## Assemblies

The core engine and everything an application calls to run a model live in `Sharplight.Core`, including the graph generation for
model architectures (adapters, namespace `Sharplight.Architectures`) and the `.slm` package format (namespace `Sharplight.Package`).
Model formats (importers) are separate assemblies, so the core never knows a file format: format names (GGUF, safetensors, ONNX,
diffusers, whisper.cpp, ...) appear only in `Sharplight.Import.*`. Most applications reference only the `Sharplight` package and
call `services.AddSharplight()`.

| Assembly | Role | Main entry points |
|---|---|---|
| `Sharplight.Core` | Graph IR, model definition and description, runtime and provider abstractions; the task layer on top of compiled models: text generation (the former `Sharplight.Llm`: sessions, sampling, the generation engine seam, chat, structured output, embeddings, reranking), speech recognition and synthesis, image generation; tokenizers and Jinja chat templates; audio (WAV, resampling) and image (PNG, planar tensors) I/O | `LlmModel`, `ITextGenerator`, `TaskModel`, `TaskClientProvider`, `ISpeechRecognizer`, `ISpeechSynthesizer`, `IImageGenerator`, `ModelDescription`, `IGenerationEngine`, `ModelService`, `ITextEmbedder`, `ITextReranker`, `IAudioFileDecoder`, `PngCodec` |
| `Sharplight.Import.Gguf`, `.HuggingFace`, `.Onnx`, `.WhisperCpp`, `.Diffusers`, `.PyTorch`, `.Kokoro`, `.Snac`, `.Chatterbox`, `.CosyVoice`, `.F5Tts`, `.Xtts`, `.SileroVad`, `.Ultralytics` | Format importers into the canonical model source | `GgufImporter`, `HuggingFaceImporter`, `OnnxImporter`, `WhisperCppImporter`, `DiffusersImporter`, `services.AddXxxImporter()` |
| `Sharplight.Video` | Video encoding and decoding through Sharplight's own LGPL FFmpeg build (shared libraries shipped with the package, bound with FFmpeg.AutoGen): MP4, WebM, MOV, Matroska, GIF, APNG; H.264, AV1, VP9, VP8, ProRes, FFV1 and the machine's hardware encoders; the core adds managed animated PNG and GIF as the fallback | `VideoEncoderCatalog`, `VideoDecoderCatalog`, `IVideoEncoder`, `IVideoDecoder`, `VideoClip`, `services.AddSharplightVideo()` |
| `Sharplight.Cpu`, `Sharplight.Vulkan`, `Sharplight.Metal`, `Sharplight.Cuda` (+ `Sharplight.Shaders`) | Execution providers (Metal: Apple GPUs on macOS, the same Slang kernels compiled to MSL; CUDA: NVIDIA GPUs through the driver API, the Slang kernels compiled to PTX with NVRTC from `Sharplight.Cuda.Runtime`, bf16 GEMMs optionally on cuBLASLt from `Sharplight.Cuda.Blas.<rid>`, see [cuda.md](cuda.md)) | `CpuProvider`, `VulkanProvider`, `MetalProvider`, `CudaProvider` |
| `Sharplight.Vulkan.MoltenVK` | MoltenVK for the Vulkan provider on macOS (native library only; inactive elsewhere) | none (opt-in: Mac applications that run the Vulkan provider add it; `Sharplight.Vulkan` does not reference it, #661) |
| `Sharplight.Audio` | Native audio: decoders (WAV, FLAC, MP3, Ogg Vorbis, Ogg Opus), encoders (WAV, Ogg Opus), playback and capture devices | `IAudioFileDecoder`, `IAudioFileEncoder`, `IAudioDeviceProvider`, `services.AddSharplightAudio()` |
| `Sharplight` | One registration entry point that wires up everything above | `services.AddSharplight()`, `SharplightDefaults.CreateServiceProvider()` |
| `Sharplight.Hosting` | Model hosting for servers and apps: a `ModelHost` from options or JSON (chat, embedding, reranker and task models on shared devices), placement, fit planning, status for health checks and cluster coordinators ([hosting.md](hosting.md)) | `IModelHostManager`, `SharplightHostingOptions`, `HostedModelOptions`, `ModelHostingJson`, `HostStatus`, `FitPlanner`, `services.AddSharplightHosting()` |
| `Sharplight.AspNetCore` | OpenAI- and Anthropic-compatible HTTP endpoints for ASP.NET Core | `AddSharplightServer`, `UseSharplightServer`, `MapSharplightServer`, `AddSharplightTextEmbedder`, `AddSharplightTextReranker`, `AddSharplightSpeechRecognizer` |
| `Sharplight.Hub` | Search and pull Hugging Face models into a local store ([model-hub.md](model-hub.md)) | `HubClient`, `ModelPuller`, `ModelStore` |
| `Sharplight.Extensions.AI` | `Microsoft.Extensions.AI` adapters | `SharplightChatClient`, `SharplightEmbeddingGenerator`, `SharplightSpeechToTextClient`, `SharplightTextToSpeechClient`, `SharplightImageGenerator` |

## Registration

Composition goes through Microsoft.Extensions.DependencyInjection; there is no static registry and no process-wide wiring. Every
library ships `IServiceCollection` extensions (C# 14 extension blocks, in the `Microsoft.Extensions.DependencyInjection` namespace, so
they need no extra `using`):

| package | registration | registers |
|---|---|---|
| `Sharplight.Core` | `AddSharplightTasks()` | `TaskClientProvider`, the built-in factories (text generation, speech recognition: prompted encoder-decoders such as Whisper, Moonshine and Canary, and frame-aligned CTC / transducer models such as Parakeet, image classification/embedding, object detection, depth estimation, latent-diffusion image generation, video diffusion generation), the `ModelLoader`, the WAV audio codecs (`AddWavAudioCodecs()`) and the video codec catalogs (`AddVideoCodecCatalogs()`). Not the formats and architectures: add `AddSharplightImporters()` (or single importers) and `AddSharplightArchitectures()` |
| | `AddModelImporter<T>()`, `AddModelAdapter<T>()`, `AddCompositeModelAdapter<T>()` (each also with a `Func<IServiceProvider, T>` factory), `AddMultimodalArchitecture<T>()`, `AddAuxiliaryArchitecture(arch, role)` | one format / architecture (for importer and architecture packages); each also adds the `ModelLoader` and the `PackageTools` |
| | `AddTaskClientFactory<TFactory>()`, `AddTaskClientFactory(factory)`, `AddTaskClientDelegate<TClient>(kind, create, canCreate)` | one task implementation (for architecture packages): a factory type, a factory instance, or delegates |
| | `AddExecutionProvider<T>()` (also with a `Func<IServiceProvider, T>` factory) | one execution provider (for provider packages) |
| | `AddTaskClient<TClient>(o => ...)`, `AddTextGenerator`, `AddSpeechRecognizer`, `AddSpeechSynthesizer`, `AddImageClassifier`, `AddImageEmbedder`, `AddObjectDetector`, `AddDepthEstimator`, `AddPromptableSegmenter`, `AddSemanticSegmenter`, `AddTextRecognizer`, `AddImageUpscaler`, `AddImageGenerator`, `AddVideoGenerator`, `AddVideoEnhancer`, `AddAudioCodec`, `AddVoiceActivityDetector`, `AddSpokenLanguageIdentifier`, `AddAudioEmbedder`, `AddAudioSeparator`, `AddAudioGenerator`, `AddMusicGenerator`, `AddTextEmbedder`, `AddTextReranker`, `AddMultiVectorEmbedder`, `AddSparseEmbedder`, `AddTextClassifier`, `AddZeroShotTextClassifier`, `AddTokenClassifier`, `AddEntityExtractor` (one form each: `(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)`) | a task client for one configured model; settings that need other services go through the options builder of `TaskLoadOptions.NameFor<TClient>(serviceKey)` (below) |
| `Sharplight.Core` (`Sharplight.Architectures`) | `AddSharplightArchitectures()` | the built-in adapters (incl. image encoders, image-text, DETR/RT-DETR, depth, latent diffusion, SeedVR2 video enhancement with its `IVideoEnhancer` factory), Qwen-VL prompt assembly, OuteTTS (composite adapter + speech-synthesis factory, WavTokenizer as its vocoder), the drafter architectures |
| `Sharplight.Import.Gguf` / `.HuggingFace` / `.Onnx` | `AddGgufImporter()`, `AddHuggingFaceImporter(o => ...)`, `AddOnnxImporter()` | the format (ONNX also its graph adapter and `OnnxImageDecoder` as the `IImageDecoder` that `AddCpuProvider()` hands to the CPU provider for the IR `ImageDecode` op) |
| `Sharplight.Import.WhisperCpp` | `AddWhisperCppImporter()` | whisper.cpp `ggml` model files |
| `Sharplight.Import.Kokoro` | `AddKokoroImporter()` | Kokoro-82M checkpoint folders (`config.json`, `.pth` with weight normalization, `voices/*.pt`, `lexicon/*.json`) |
| `Sharplight.Import.Snac` | `AddSnacImporter()` | SNAC audio codec checkpoint folders (the decoding half; auxiliary `vocoder` of Orpheus) |
| `Sharplight.Import.Diffusers` | `AddDiffusersImporter()` | diffusers folders and single-file Stable Diffusion checkpoints (ranks above the generic importers: `IModelImporter.Priority`) |
| `Sharplight.Import.StableAudio` | `AddStableAudioImporter()` | Stable Audio 3 checkpoint folders (`model_config.json`, `model.safetensors`, the T5Gemma folder) |
| `Sharplight.Import.Chatterbox`, `.CosyVoice`, `.F5Tts`, `.VoxCpm`, `.Xtts` | `AddChatterboxImporter()`, `AddCosyVoiceImporter()`, `AddF5TtsImporter()`, `AddVoxCpmImporter()`, `AddXttsImporter()` | the text-to-speech checkpoint layouts (F5-TTS also its Vocos vocoder, VoxCPM its AudioVAE `audiovae.pth`) |
| `Sharplight.Import.SileroVad` | `AddSileroVadImporter()` | Silero VAD checkpoints (voice activity detection) |
| `Sharplight.Import.Ultralytics` | `AddUltralyticsImporter()` | Ultralytics YOLO checkpoints and their graph adapter (AGPL-3.0 weights: see the model's license) |
| `Sharplight.Import.PyTorch` | `AddSuperResolutionImporter()`, `AddTripoSrImporter()`, `AddEvo2Importer()`, `AddEsm3Importer()`, `AddSpeechBrainLanguageIdImporter()` | the RRDBNet `.pth`, TripoSR, Evo 2 (`evo2_*.pt`, #1850), ESM3-open (`esm3_*.pth`, sequence track, #1852) and SpeechBrain ECAPA language-identifier (`lang-id-voxlingua107-ecapa` folders, #2872) formats. The restricted-unpickler limits (`TorchCheckpointOptions`) of every importer that reads pickle checkpoints (Hugging Face `pytorch_model*.bin` shards, Kokoro, XTTS, Chatterbox, ...) are configured once with `services.Configure<TorchCheckpointOptions>(o => ...)` |
| `Sharplight.Import.Safetensors` | (none; a reader, no importer) | the zero-copy safetensors reader (single files, sharded checkpoints with their index, Mistral's consolidated export) that the Hugging Face, diffusers and text-to-speech importers share; it also presents PyTorch checkpoints through the same tensor view |
| `Sharplight.Core` (`Sharplight.Package`) | `AddPackageImporter()` | the `.slm` importer |
| `Sharplight.Cpu`, `Sharplight.Vulkan`, `Sharplight.Metal`, `Sharplight.Cuda` | `AddCpuProvider()`, `AddVulkanProvider(o => ...)`, `AddMetalProvider(o => ...)`, `AddCudaProvider(o => ...)` | the provider (register GPUs first: discovery keeps the order; `AddSharplightProviders()` registers Metal, Vulkan, CPU, so Apple silicon prefers Metal (Vulkan there only with the opt-in `Sharplight.Vulkan.MoltenVK`, else unavailable with the reason); the CUDA provider is a package of its own (`Sharplight.Cuda`, not part of `Sharplight`), opt-in and registered after Vulkan, which stays the default on NVIDIA GPUs) |
| `Sharplight.Audio` | `AddSharplightAudio(o => ...)` | native audio (own C library over miniaudio, libopus, libogg, opusfile, libvorbis): `IAudioFileDecoder` (WAV, FLAC, MP3, Ogg Vorbis, Ogg Opus), `IAudioFileEncoder` (WAV, Ogg Opus), `IAudioDeviceProvider` (playback and capture streams); replaces the WAV-only `AddWavAudioCodecs()` services of the core, which stay the fallback when the native library cannot be loaded |
| `Sharplight.Core` | `AddWavAudioCodecs()` (also called by `AddSharplightTasks()`) | the WAV-only `IAudioFileDecoder` / `IAudioFileEncoder`, unless another implementation is registered |
| `Sharplight.Core` | `AddVideoCodecCatalogs()` (also called by `AddSharplightTasks()`) | the `VideoEncoderCatalog` with the managed animated PNG and GIF encoders, and the (empty) `VideoDecoderCatalog` ([Video encoding](#video-encoding)) |
| `Sharplight.Video` | `AddSharplightVideo(o => ...)` | one bundled FFmpeg `IVideoEncoder` per format (MP4, WebM, MOV, Matroska, GIF, APNG; preferred over the managed encoders) and the FFmpeg `IVideoDecoder` (`SharplightVideoOptions.EnableHardwareEncoders`), plus everything of `AddVideoCodecCatalogs()`; the concrete encoder and decoder types are internal: resolve them through the catalogs |
| `Sharplight.Core` | `AddSharplightStorage()`, `AddSharplightStorage(layout)` | the `StorageLayout` (portable, system or custom location of configuration, data, models, caches and logs; [storage.md](storage.md)) |
| `Sharplight` | `AddSharplightImporters()` | the importers of every format the package ships (GGUF, Hugging Face with the PyTorch checkpoint importers, ONNX, whisper.cpp, diffusers, the TTS / audio formats, Silero VAD, Ultralytics, SeedVR2, `.slm`); importers only |
| `Sharplight` | `AddSharplightProviders()` | Metal, Vulkan, CPU (in that order) |
| `Sharplight` | `AddSharplight(o => ...)` | all of the above: `AddSharplightStorage()`, `AddSharplightImporters()`, `AddSharplightArchitectures()`, the Metal / Vulkan / CPU providers, `AddSharplightTasks()`, `AddSharplightAudio()`, `AddSharplightVideo()`. `SharplightOptions` turns parts off (`Metal`, `Vulkan`, `Audio`, `Video`; all on by default). CUDA: reference `Sharplight.Cuda` and call `AddCudaProvider()` |
| `Sharplight.Extensions.AI` | `AddSharplightChatClient(o => ...)` (`LlmLoadOptions` named `TaskLoadOptions.NameFor<IChatClient>(key)`), `AddSharplightEmbeddingGenerator(o => ...)`, `AddSharplightSpeechToTextClient()`, ... | Microsoft.Extensions.AI adapters |
| `Sharplight.Hosting` | `AddSharplightHosting(o => ...)`, `AddSharplightHosting("hosting.json")` | the `IModelHostManager` and its `ModelHost`, the `DeviceInventory`, the placement policy, the chat / embedding / reranker / task loader factories and the startup loader ([hosting.md](hosting.md)) |
| `Sharplight.AspNetCore` | `AddSharplightServer(host, o => ...)`, `AddSharplightServer(o => ...)` (the container's `ModelHost`), `AddSharplightTextEmbedder`, `AddSharplightTextReranker` | the HTTP server (then `app.UseSharplightServer()`, `app.MapSharplightServer()`) |

## Video encoding

`VideoClip` (frames as `RgbImage`, frames per second, optional `Audio` track) is what video generation produces; `IVideoEncoder` writes it
in one file format and `VideoEncoderCatalog` (resolved from the container) picks the encoder by format id or file extension: the available
one with the highest `Priority`, so the bundled FFmpeg encoders win and the managed GIF / APNG encoders are the fallback when the FFmpeg
libraries are missing.

| format (`VideoFormats`) | extensions | codecs (`VideoCodecs`, default first) | audio |
|---|---|---|---|
| `mp4` | `.mp4`, `.m4v` | `h264` (OpenH264), `av1` (SVT-AV1), `vp9`; `h264-nvenc`, `hevc-nvenc`, `av1-nvenc`, `h264-videotoolbox`, `hevc-videotoolbox`, `h264-mf`, `hevc-mf` where they work | `aac`, `opus` |
| `webm` | `.webm` | `vp9`, `av1`, `vp8`; `av1-nvenc` | `opus` |
| `mov` | `.mov` | `prores` (proxy / lt / standard / hq as presets, 4:2:2 or 4:4:4 10-bit), `h264`, `ffv1`; VideoToolbox / NVENC | `aac`, `pcm` |
| `matroska` | `.mkv` | `h264`, `av1`, `vp9`, `ffv1` (lossless), `prores`; hardware encoders | `opus`, `aac`, `flac` |
| `gif` | `.gif` | FFmpeg `palettegen` / `paletteuse` (one optimized palette); the managed GIF encoder as the fallback | |
| `apng` | `.apng`, `.png` | FFmpeg APNG (lossless); the managed APNG encoder as the fallback | |

```csharp
var services = new ServiceCollection().AddSharplight().BuildServiceProvider();   // or AddSharplightVideo() alone
var videos = services.GetRequiredService<VideoEncoderCatalog>();
var clip = new VideoClip(frames, framesPerSecond: 24) { Audio = soundTrack };      // frames: IReadOnlyList<RgbImage>, all the same size
await videos.SaveAsync(clip, "out.mp4", new VideoEncodeOptions { Codec = VideoCodecs.Av1, Preset = VideoPresets.Slow, Quality = 85 });
if (videos.TryFindForPath("out.mp4", out IVideoEncoder? mp4))
{
    IReadOnlyList<VideoCodecInfo> choices = mp4.Codecs;                            // codecs, presets, pixel formats of this machine
}

var reader = services.GetRequiredService<VideoDecoderCatalog>();
VideoClip input = await reader.ReadClipAsync("in.mov", new VideoDecodeOptions { Start = TimeSpan.FromSeconds(2), FramesPerSecond = 16 });
```

`VideoEncodeOptions` is immutable: `Quality` (0 to 100, mapped to the codec's rate factor; dithering of GIF, effort of APNG),
`ConstantRateFactor` (the codec's own scale), `BitrateKilobitsPerSecond`, `Codec`, `Preset` (`VideoPresets` or the codec's own, see
`VideoCodecInfo.Presets`), `PixelFormat`, `FramesPerSecond` (retime), `KeyframeInterval`, `IncludeAudio` / `AudioCodec` /
`AudioBitrateKilobitsPerSecond`, `Loop` (GIF / APNG) and `MaxThreads`. A non-seekable output stream gets a fragmented MP4 / MOV.
`IVideoDecoder` (`VideoDecoderCatalog.TryFind`, or `ReadClipAsync` for a whole clip) probes files (`VideoInfo`), streams frames
(`VideoFrame`, pixels as `ReadOnlyMemory<byte>`) as RGB or I420 with timestamps (`VideoDecodeOptions`: range, frame limit, frame-rate
resampling, scaling) and decodes the audio track to an `AudioBuffer`. All work runs on the thread pool.

The FFmpeg libraries (avutil, swresample, swscale, avcodec, avformat, avfilter of FFmpeg 9.0) are built by `native/ffmpeg/build.sh` (LGPL
only, see `src/Sharplight.Video/THIRD-PARTY-NOTICES.md`), shipped as `runtimes/<rid>/native/` assets for win-x64, win-arm64, linux-x64,
linux-arm64 and osx-arm64, and loaded by full path (`BundledFfmpeg`; `SharplightVideoOptions.FfmpegDirectory`, else `SHARPLIGHT_FFMPEG_DIR`, points at another build
of the same major versions; FFmpeg loads once per process, so set it before the first encoder or decoder). A system FFmpeg is never used.

All registrations are idempotent. Options are Microsoft.Extensions.Options with settable properties (`TaskLoadOptions`,
`LlmLoadOptions`, `VulkanProviderOptions`, `HuggingFaceImportOptions`, `TorchCheckpointOptions`, `SharplightServerOptions`, ...), so they
also bind from configuration. What the container hands out:

- `ModelLoader` is the one public way to open and build a model: `Open(path, auxiliary)` and `OpenHeader(path, auxiliary)` (the start of
  the files, e.g. of a partial download) give a `ModelSourceSet`, `Build(sources, adapterOptions, log)` its `ModelDefinition`. Its
  `Importers` (`ModelImporterCatalog`: `TryFind`, `FindCompanions`, `DescribeCompanions`) and `Architectures` (`ArchitectureCatalog`:
  `TryFindAdapter`, `TryFindMultimodal`) only look up formats and architectures.
  `ModelImporterCatalog.Inspect` (#1089) tells what a model is before opening it, from the importer that reads it (`IModelImporter.Inspect`):
  a `ModelInspection` with the architecture, kind, support level, quantization, the problems the import would hit, stored weight types,
  dimensions and whether it is a companion (mmproj, audio tower) or a drafter. Sources: a path (`ModelInspectionSource.FromPath`), the first
  bytes of files read before a download (`FromFiles`, e.g. HTTP range requests of a GGUF header or a `config.json`) or an architecture name
  alone (`FromArchitecture`). Format ids are one kebab-case vocabulary, `ModelFormats` (`gguf`, `safetensors`, `pytorch`, `onnx`, `diffusers`,
  `single-file`, `whisper-cpp`, `slm`; family importers name their own, e.g. `gliner`). Every load takes it: `TaskModel.Load(loader, options)`
  (the one model load; `LlmModel` is constructed from the `TaskModel`), `new LlmChatModelLoader(loader, ...)`.
- `ExecutionProviderCatalog` lists the providers (`Discover()` → `DiscoveredProvider(Provider, Availability)`, `TryFind(name)`,
  `TryFindForProfile(profile, out provider)` for offline precompilation); the container owns the providers.
- `PackageTools` holds every package operation (convert, optimize, quantize, rebuild, precompile, add / remove artifact sets, strip,
  compact; progress through `IProgress<PackageProgress>`); `ModelPuller` (Sharplight.Hub) takes one.

```csharp
var services = new ServiceCollection()
    .AddSharplight()                                                    // or pick: .AddGgufImporter().AddSharplightArchitectures().AddCpuProvider().AddSharplightTasks()
    .Configure<VulkanProviderOptions>(o => o.EnableValidation = true)
    .AddTextGenerator(o => o.ModelPath = "qwen3-4b-q4_k_m.gguf");
// Settings that need other services: the options builder of the registration's options name.
services.AddOptions<TaskLoadOptions>(TaskLoadOptions.NameFor<ITextGenerator>())
    .Configure<ExecutionProviderCatalog>((o, providers) =>
    {
        var gpu = providers.Discover().First(d => d.Availability.IsAvailable).Provider;
        o.Devices = [new DeviceSlot { Device = gpu.OpenDevice(gpu.GetDevices()[0]) }];
    });
await using var provider = services.BuildServiceProvider();
var generator = provider.GetRequiredService<ITextGenerator>();

// The lower-level model objects take the loader explicitly:
var loader = provider.GetRequiredService<ModelLoader>();
using var model = new LlmModel(TaskModel.Load(loader, new LlmLoadOptions { ModelPath = "qwen3-4b-q4_k_m.gguf", Devices = [slot], ContextLength = 8192 }));
var definition = loader.Build(loader.Open("model.onnx"));   // only the definition, nothing loaded for devices
```

Scripts, samples and tests without a host of their own use `SharplightDefaults.CreateServiceProvider()` (a disposable container with
`AddSharplight()`); a single-format tool can also build a loader by hand, e.g.
`new ModelLoader(new ModelImporterCatalog([]), new ArchitectureCatalog([new OnnxGraphAdapter()])).Build(new ModelSourceSet { Primary = OnnxImporter.Open(path) })`. The only
process-wide state left is the Vulkan instance (`VulkanProvider` remarks: devices opened by any provider object share it, and drivers
leak when instances are created repeatedly), so only the options of the provider that creates it take effect.

### Migrating from the static registries

| before | after |
|---|---|
| `GgufImporter.Register()`, `HuggingFaceImporter.Register()`, `OnnxImporter.Register()`, `ModelPackageImporter.Register()` | `services.AddGgufImporter()`, `.AddHuggingFaceImporter()`, `.AddOnnxImporter()`, `.AddPackageImporter()` (a new format: `services.AddModelImporter<MyImporter>()`) |
| `BuiltinAdapters.RegisterAll()`, `ModelAdapterRegistry.Register(a)`, `ModelAdapterRegistry.RegisterAuxiliaryOnly(arch, role)`, `MultimodalRegistry.Register(m)` | `services.AddSharplightArchitectures()`, `.AddModelAdapter<T>()`, `.AddAuxiliaryArchitecture(arch, role)`, `.AddMultimodalArchitecture<T>()` |
| `ModelAdapterRegistry.RegisterComposite(a)` (an `IModelAdapter` with `CanLoad(ModelSourceSet)`) | `services.AddCompositeModelAdapter<T>()` with `T : ICompositeModelAdapter` (`CanLoad(sources)`, `Build(sources, options, architectures)`: component models are built with the catalog it gets) |
| `services.AddSharplightSpeechSynthesis()` (now in Sharplight.Core) | part of `services.AddSharplightArchitectures()` |
| `CpuProvider.Register()`, `ProviderRegistry.Register(() => new VulkanProvider())`, `VulkanProvider.EnableValidation = true` | `services.AddCpuProvider()`, `.AddVulkanProvider(o => o.EnableValidation = true)` |
| `ModelImporterRegistry.Open/OpenSet(path)`, `ModelAdapterRegistry.Build(sources)` | `loader.Open(path, auxiliary)`, `loader.Build(sources)` |
| `ProviderRegistry.Discover()` (tuples), `ProviderRegistry.ForProfile(p)`, `devicePool.Open("vulkan", 0)` | `providers.Discover()` (`DiscoveredProvider`), `providers.TryFindForProfile(p, out var provider)`, `devicePool.Open(providers, "vulkan", 0)` |
| `DiffusersImporter.Register()`, `WhisperCppImporter.Register()` | `services.AddDiffusersImporter()`, `.AddWhisperCppImporter()` |
| `MultimodalRegistry.Find(arch)` | `model.Architectures.TryFindMultimodal(arch, out var m)`, or `visionEncoder.Multimodal` |
| `LlmModel.Load(path, o)`, `SpanScorer.Load`, `TaskModel.Load(o)` | `TaskModel.Load(loader, o)` (path in `o.ModelPath`), then `new LlmModel(model)`; decision models through the `ISpanScorer` task client (0.6, see migration.md) |
| `ModelConverter.Convert(...)` (static), `new ModelPuller(hub, downloader, store)`, `PackagePrecompiler.Precompile(path, profile, o)` | `packages.Convert(...)` (`PackageTools` service), `new ModelPuller(hub, downloader, store, packages)`, `packages.PrecompileAsync(path, [PrecompileTarget.Profile(provider, profile)], o, progress, ct)` |
| `Auxiliary = [("mmproj", path)]` | `Auxiliary = { [AuxiliaryRoles.Mmproj] = path }` (a dictionary, so it binds from configuration) |
| `services.AddSharplight(host, ...)`, `app.UseSharplight()`, `app.MapSharplight()` (AspNetCore) | `services.AddSharplightServer(host, ...)`, `app.UseSharplightServer()`, `app.MapSharplightServer()` |
| `services.AddSharplightChatClient(path, load, ...)` | `services.AddSharplightChatClient(o => { o.ModelPath = path; o.Devices = [...]; }, client => ...)` |

### Registration names in 0.6 (#1083)

| before (0.5) | after (0.6) |
|---|---|
| `services.AddSharplightModelFormats()` (importers, architectures and video enhancement) | `services.AddSharplightImporters().AddSharplightArchitectures()` (`AddSharplight()` calls both; SeedVR2 is a built-in architecture since #1338) |
| `services.AddBuiltinArchitectures()` | `services.AddSharplightArchitectures()` |
| `services.AddWavAudio()` | `services.AddWavAudioCodecs()` (`AddSharplightTasks()` calls it) |
| `services.AddVideoEncoders()` | `services.AddVideoCodecCatalogs()` (`AddSharplightTasks()` calls it) |
| `services.AddModelLoader()` | internal: every importer / architecture registration and `AddSharplightTasks()` add the loader |
| `services.AddPackageImporter()` also adding `ModelConverter` | `PackageTools` (the renamed `ModelConverter`) is registered by `AddPackageImporter()` and by every importer / architecture registration |
| `services.AddTextGenerator((o, sp) => ...)` (every task-client adder, `AddTaskClient<T>`, `AddSharplightChatClient`, `AddSharplightEmbeddingGenerator`) | `services.AddTextGenerator(o => ...)`; for services: `services.AddOptions<TaskLoadOptions>(TaskLoadOptions.NameFor<ITextGenerator>(key)).Configure<TDep>((o, dep) => ...)` (`LlmLoadOptions` / `NameFor<IChatClient>` for the chat client) |
| `services.AddTaskClientFactory<TClient>(kind, create, canCreate)` | `services.AddTaskClientDelegate<TClient>(kind, create, canCreate)` |
| `services.AddSharplight()` with no switches | `services.AddSharplight(o => { o.Vulkan = false; o.Audio = false; ... })` (`SharplightOptions`) |

## Tasks: one model concept, one client pattern

Every model kind is the same thing to the engine: a `ModelDefinition` with graphs and weights plus a `ModelDescription` (kind and
components, see [model-format.md](model-format.md)), loaded through one load path (importer, then adapter, or the prebuilt definition
of an `.slm` package) into a `TaskModel`. What an application calls is a **task client**, and all kinds follow the same pattern:

| kind (`ModelKinds`) | client | whole result | streaming | request options | result |
|---|---|---|---|---|---|
| `text-generation` | `ITextGenerator` | `GenerateAsync(prompt)` | `GenerateStreamingAsync` → `GeneratedToken` | `TextGenerationOptions` | `TextGenerationResult` |
| `speech-recognition` | `ISpeechRecognizer` | `TranscribeAsync(AudioBuffer)` | `TranscribeStreamingAsync` → `TranscriptionSegment` (a recording, segment by segment); `TranscribeLiveAsync(IAsyncEnumerable<AudioBuffer>)` → `SpeechRecognitionUpdate` (live audio in, partial and final text out; model-support section 13 "Live transcription") | `SpeechRecognitionOptions` | `SpeechRecognitionResult` |
| `speech-synthesis` | `ISpeechSynthesizer` | `SynthesizeAsync(text)` | `SynthesizeStreamingAsync` → `AudioBuffer` | `SpeechSynthesisOptions` | `SpeechSynthesisResult` |
| `speech-to-speech` | `ISpeechConversation` | `RespondAsync(AudioBuffer)` (the model's audio on the input's timeline, its text) | `RespondStreamingAsync(IAsyncEnumerable<AudioBuffer>)` → `SpeechConversationUpdate` (audio and text chunk by chunk while the user's audio streams in) | `SpeechConversationOptions` (audio / text sampling, listening time after the input, chunk frames) | `SpeechConversationResult` |
| `image-generation` | `IImageGenerator` | `GenerateAsync(ImageGenerationRequest)` | `GenerateStreamingAsync` → `ImageGenerationUpdate` | `ImageGenerationOptions` | `ImageGenerationResult` |
| `video-generation` | `IVideoGenerator` | `GenerateAsync(VideoGenerationRequest)` | `GenerateStreamingAsync` → `VideoGenerationUpdate` | `VideoGenerationOptions` | `VideoGenerationResult` |
| `video-enhancement` | `IVideoEnhancer` | `EnhanceAsync(VideoEnhancementRequest)`, `EnhanceImageAsync(RgbImage)` | `EnhanceStreamingAsync` → `VideoEnhancementUpdate` (finished frames batch by batch as a `Preview` clip) | `VideoEnhancementOptions` (size or scale, frames per batch, colour correction, seed) | `VideoEnhancementResult` |
| `image-classification` | `IImageClassifier` | `ClassifyAsync(RgbImage)` | - (one image, one result) | `ImageClassificationOptions` | `ImageClassificationResult` |
| `image-embedding` | `IImageEmbedder` | `EmbedImageAsync(RgbImage)`, `EmbedTextAsync`, `ClassifyZeroShotAsync` | - | `ImageEmbeddingOptions` | `ImageEmbeddingResult` (`Embedding`), `ImageClassificationResult` |
| `depth-estimation` | `IDepthEstimator` | `EstimateAsync(RgbImage)` | - | `DepthEstimationOptions` | `DepthMap` (per-pixel values, `ToGrayscale()`) |
| `object-detection` | `IObjectDetector` | `DetectAsync(RgbImage)` | - | `ObjectDetectionOptions` (score threshold, max detections, optional NMS) | `ObjectDetectionResult` (`DetectedObject`: class, label, score, `BoundingBox` in pixels, `Mask` for instance segmentation models, `ReadingOrder` for document layout models: the objects then come back in reading order; `ObjectDetectionOptions.IncludeMasks`) |
| `image-segmentation` | `IPromptableSegmenter` | `EncodeImageAsync(RgbImage)` once per image, then `SegmentAsync(SegmentationImage, SegmentationPrompt)` per prompt (or `SegmentAsync(RgbImage, SegmentationPrompt)`) | - | `ImageSegmentationOptions` (all candidate masks or the best one) | `ImageSegmentationResult` (`SegmentMask`: per-pixel mask at the image size, predicted IoU, area; object score) |
| `ocr` | `ITextRecognizer` | `RecognizeAsync(RgbImage)` | - | `TextRecognitionOptions` (max tokens, `Mode`, `Input`) | `TextRecognitionResult` (text, `TextRegion`s with optional boxes); `Modes` lists a prompted model's modes; also implemented by decoder-only vision-language recognizers (GLM-OCR: modes `text`, `formula`, `table`; GOT-OCR 2.0: `text`, `format`). `DocumentReader(IObjectDetector layout, ITextRecognizer recognizer).ReadAsync(page)` runs layout, then OCR per region in reading order, and returns a `DocumentPage` of `DocumentRegion`s |
| `image-upscaling` | `IImageUpscaler` | `UpscaleAsync(RgbImage)` | - (`IProgress<double>` reports finished tiles) | `ImageUpscalingOptions` (tile size, tile padding) | `RgbImage` at `Scale` times the size |
| `audio-codec` | `IAudioCodec` | `EncodeAsync(AudioBuffer)` → codes, `DecodeAsync(CodecCodes)` → `AudioBuffer` | - | `AudioCodecOptions` (number of codebooks) | `CodecCodes` (codebook-major i32 codes, per-chunk `Scales` of normalizing codecs) |
| `voice-activity` | `IVoiceActivityDetector` | `DetectAsync(AudioBuffer)` → segments, `GetProbabilitiesAsync`, `CreateStream` → `IVoiceActivityStream` (live audio, frame by frame) | - | `VoiceActivityDetectionOptions` (thresholds, minimum speech and silence, padding, maximum segment) | `SpeechSegment` (start and end sample, `Start`, `End`) |
| `spoken-language-identification` | `ISpokenLanguageIdentifier` | `IdentifyAsync(AudioBuffer)` | - | `SpokenLanguageIdentificationOptions` (candidate languages, top k) | `SpokenLanguageIdentification` (`Language`, `Probability`, ranked `LabelScore`s) |
| `image-segmentation-semantic` | `ISemanticSegmenter` | `SegmentAsync(RgbImage)` | - | `SemanticSegmentationOptions` (resize to the input, logits) | `SemanticSegmentationResult` (label map, `ClassNames`, `Mask(classId)`, `Alpha` for matting models) |
| `audio-embedding` | `IAudioEmbedder` | `EmbedAudioAsync(AudioBuffer)`, `EmbedTextAsync`, `ClassifyZeroShotAsync` | - | `AudioEmbeddingOptions`, `AudioClassificationOptions` | `AudioEmbeddingResult` (`Embedding`), `AudioClassification` |
| `audio-separation` | `IAudioSeparator` | `SeparateAsync(AudioBuffer)` | - (`IProgress<double>` reports the fraction done) | `AudioSeparationOptions` (chunk overlap) | `SeparatedStem`s (one per `Stems` entry) |
| `audio-generation` | `IAudioGenerator` | `GenerateAsync(AudioGenerationRequest)` | `GenerateStreamingAsync` → `AudioGenerationUpdate` (denoising steps) | `AudioGenerationOptions` (steps, guidance, shift, seed, `PreviewInterval` as for images and videos; the built-in diffusion models make no previews); `Defaults` → `AudioGenerationDefaults`, `Capabilities` → `AudioGenerationCapabilities` | `AudioGenerationResult` (audio, seed) |
| `music-generation` | `IMusicGenerator` | `GenerateAsync(MusicGenerationRequest)` | `GenerateStreamingAsync` → `AudioGenerationUpdate` (code frames, audio pieces) | `MusicGenerationOptions` (guidance, sampling, seed); `Defaults` → `MusicGenerationDefaults`, `Capabilities` → `MusicGenerationCapabilities` | `AudioGenerationResult` |
| `text-embedding` | `ITextEmbedder` | `EmbedAsync(texts)`, `EmbedTokensAsync` | - | `TextEmbeddingOptions` (query / document `InputType`, prompt, dimensions, truncation) | `TextEmbeddingResult` (`Embeddings`) |
| `text-reranking` | `ITextReranker` | `RerankAsync(query, documents)` | - | `TextRerankingOptions` (instruction, truncation, per-document token cap) | `TextRerankingResult` |
| `multi-vector-embedding` | `IMultiVectorEmbedder` (also `ITextReranker`) | `EmbedAsync(texts)` (queries with `InputType = EmbeddingInputType.Query`); visual models `IVisualDocumentEmbedder.EmbedImagesAsync(images)` | - | `MultiVectorEmbeddingOptions` (query / document `InputType`, truncation) | `MultiVectorEmbeddingResult` (`LateInteraction.MaxSim`) |
| `sparse-embedding` | `ISparseEmbedder` | `EmbedAsync(texts)` | - | `SparseEmbeddingOptions` (query / document `InputType`, truncation, pruning) | `SparseEmbeddingResult` (`SparseVector`) |
| `span-scoring` | `ISpanScorer` | `ScoreAsync(PromptSegment[])` (questions and their options in one prompt), `DecideAsync(DecisionRequest)` (typed questions) | - | `SpanScoringOptions` (special-token parsing) | `SpanScoringResult` (one score per option, `Best(question)`, `Probabilities()`) |
| `3d-generation` | `IMeshGenerator`; multi-view reconstruction models also `ISceneReconstructor` | `GenerateAsync(MeshGenerationRequest)` → `MeshGenerationResult` (the `Mesh3D` and the seed used; the request holds `Views` of `MeshGenerationView` (image, cut-out, side) up to `Capabilities.MaxImages`, and/or a prompt; `Capabilities` says what the model takes, `Defaults` (`MeshGenerationDefaults`) its steps, guidance and grid); `ISceneReconstructor.ReconstructAsync` → `SceneReconstructionResult` (per view `ReconstructedView`: depth, world points, both confidences, `CameraParameters` with the OpenCV [R \| t], focal lengths and the pose encoding; plus the point cloud) | - (`IProgress<double>` reports the stages) | `MeshGenerationOptions` (surface grid resolution, background removal, foreground ratio; `Diffusion` (`MeshDiffusionOptions`: steps, guidance, seed) for diffusion models; `Reconstruction` (`SceneReconstructionOptions`: confidence percentile, point source, view fit) for reconstruction models) | `Mesh3D` (positions, triangle indices or none for a point cloud, vertex colours, normals); `MeshFiles` writes PLY, OBJ and binary glTF (`Write*` to a `Stream`) and reads PLY. TripoSR (`triposr`, image → coloured mesh; model-support section 36), VGGT (`vggt`, 1-32 views → cameras, depth, point maps, coloured point cloud; section 42), Hunyuan3D 2.0 / 2mini / 2mv / 2.1 (`hunyuan3d`, image → uncoloured mesh by diffusion; 2mv takes up to 4 views of the object's sides, `MeshGenerationView.Side` (`ObjectSide`) and per-view cut-outs (`MeshGenerationView.ForegroundAlpha`); section 43); TRELLIS is planned |
| `time-series` | `ITimeSeriesForecaster` | `ForecastAsync(TimeSeriesForecastRequest)` (targets and covariates; NaN = missing), helpers `ForecastSeriesAsync(history)` and `ForecastSeriesBatchAsync(histories)` | - | `TimeSeriesForecastOptions` (horizon, quantile levels; samples, temperature, top-k, seed for sampling models) | `TimeSeriesForecastResult` (per target a `TimeSeriesForecast`: per quantile level the forecast of every step, `Mean`) |
| `robot-action` | `IRobotActionPredictor` | `PredictAsync(RobotObservation)` (camera `Images` (one per name in `Cameras`), `Instruction`, `State` of `StateDimension` values when the model takes one) | - | `RobotActionOptions` (`Dataset`: whose action statistics un-normalize the output, one of `Datasets`; `Seed` / `InitialNoise`: the flow-matching start noise of pi0) | `RobotActionResult` (`Horizon` x `Dimension` `Actions` in the robot's units, `NormalizedActions`, the action `Tokens`; `Action(step)`). OpenVLA (`openvla`, one image → one 7-D end-effector action; model-support/29.md); pi0 (`pi0`, LeRobot `PI0Policy`: several cameras + state → a 50-action chunk by flow matching; model-support/1805.md); pi0-FAST (`pi0_fast`, LeRobot `PI0FastPolicy`: cameras + state → a chunk decoded autoregressively as FAST tokens, which `Tokens` holds; model-support/1906.md); OpenVLA-OFT (`openvla` with an L1-regression head: cameras + state → an 8-action chunk in one parallel-decoding pass) and openvla-v01 (model-support/1807.md); MiniVLA (Prismatic training runs on Qwen2.5-0.5B: one image, or two with a frame history / wrist camera → one action, or an 8-action chunk from residual-VQ codes; model-support/1911.md) |

Conventions shared by all task clients: each is registered with `services.Add<Client>(o => ...)` (or `AddTaskClient<TClient>`), every
method is `...Async` and takes a `CancellationToken` last; per-request options are immutable records (derive variants with `with`) whose
unset values take the model's defaults, which generators and enhancers report as a typed `Defaults` property
(`ImageGenerationDefaults`, `VideoGenerationDefaults`, `VideoEnhancementDefaults`); generation that produces intermediate output streams
it through a `...StreamingAsync` method, and long single-result operations take an optional `IProgress<T>` before the cancellation token.

`SpeechSynthesisOptions` carries the voice as one `Voice` of type `SpeechVoice`: `SpeechVoice.Named("af_heart")` for a built-in voice (a string converts
implicitly, so `Voice = "af_heart"` works), `SpeechVoice.FromRecording(audio, text)` for a recording (voice cloning; `text` is the words spoken in it, optional, for models
that align them: F5-TTS, CosyVoice 3 zero-shot) and `SpeechVoice.FromProfile(profile)` for a saved voice (a `VoiceProfile` converts implicitly); the properties are `Name`,
`Recording`, `RecordingText` and `Profile`. `Instructions` is a natural-language instruction on how to speak for models that take one (CosyVoice 3: dialect, emotion, speed).
Multi-speaker models (VibeVoice) read a script of `Speaker N: text` lines and take one voice per speaker in `SpeakerVoices` (`IReadOnlyDictionary<string, SpeechVoice>`, speaker label
to any kind of voice; the first speaker falls back to `Voice`); `DiffusionSteps` and `GuidanceScale` set the denoising steps per frame and the classifier-free guidance of models whose acoustic features come from a
diffusion head. `ISpeechSynthesizer.SupportedLanguages` lists the language names of models that have them (OmniVoice, Qwen3-TTS; empty for most).

**Streaming synthesis.** `SynthesizeStreamingAsync` yields audio chunks while the model is still generating, so playback can start early. CosyVoice 3 runs
the flow with the chunk-causal attention of the reference's `stream=True` (a `cosyvoice_flow_estimator_chunked` graph next to the full-attention one; packages imported before
it existed stream one buffer per utterance): every 25 speech tokens it decodes the mel so far and the vocoder over it, and emits the samples no later frame can change (the
first chunk is about 0.85 s of audio). XTTS emits after 12 codes and then every 20 within a sentence (vocoder over the latents so far, four rows held back; the chunks add up to the
one-shot audio). Chatterbox emits chunks of speech tokens (the first after 15, then 25), each decoded by the flow and the vocoder with context tokens around it and cross-faded
with the previous chunk. The other models stream per sentence or word. Studio's Speak page plays the chunks back to back on one output stream and reports the time to the first audio.

**Saved voices.** A cloning model (`IVoiceCloner`, taken with `GetService(typeof(IVoiceCloner))`: Chatterbox, XTTS v2, CosyVoice 3, F5-TTS, VibeVoice) turns a recording into a `VoiceProfile`
once (`CreateVoiceAsync(name, recording, referenceText)`): the conditioning tensors the model derived (speaker embeddings, prompt tokens and mel, style latents; F5-TTS keeps the
recording itself with its words). `VoiceLibrary` stores them in the layout's `voices` data folder (`new VoiceLibrary(StorageLayout)`): one folder per voice with `voice.json` (name,
architecture family, reference text, where each tensor lies) and `tensors.bin`. A request passes `SpeechVoice.FromProfile(profile)` (or the profile itself) as `Voice` instead of the recording and gets the same
audio, without running the encoders again; a voice of another model family is rejected. Studio's Speak page saves a voice from the reference recording (a file or the microphone),
lists the saved voices of the chosen model and deletes them.

**Text normalization.** `Sharplight.Speech.Normalization.TextNormalizers.For(language)` spells numbers, ordinals, dates, clock times, currency amounts, percentages and common
abbreviations as words for EN, DE, FR, ES, IT, PT, ZH and JA (`ITextNormalizer`). CosyVoice 3, Chatterbox, XTTS, F5-TTS and Orpheus apply it by default to the request's
`Language` (else the text's script). `SpeechSynthesisOptions.TextNormalizer` decides: null is the model's default, `TextNormalizers.None` passes the text as written,
`TextNormalizers.Default` is the built-in normalizer of the language on every model (Kokoro and OuteTTS included), or pass a custom `ITextNormalizer`.

Every client is an `ITaskClient`: `Metadata` (kind, model name, architecture), `GetService(Type)` for the objects behind it,
`IDisposable` (it owns its compiled graphs, not the model), async calls with a `CancellationToken`. The shape mirrors
Microsoft.Extensions.AI (`IChatClient`, `ISpeechToTextClient`, `ITextToSpeechClient`, `IImageGenerator`), and
`Sharplight.Extensions.AI` adapts the clients to those interfaces; Core itself does not depend on Microsoft.Extensions.AI, whose speech
and image abstractions are still experimental.

Implementations are `ITaskClientFactory` services (kind, client type, `CanCreate(model)`, `Create(model)`), resolved by the
`TaskClientProvider` from the model's kind; the last registration that accepts a model wins. Architecture packages register theirs
next to their adapters (`services.AddTaskClientFactory<MyRecognizerFactory>()`, or from delegates
`services.AddTaskClientDelegate<ISpeechRecognizer>(ModelKinds.SpeechRecognition, model => ...)`); a new kind
(depth estimation, audio codecs, time series, ...) is a new kind string, client interface and factory, without changes to Core types.
Text generation is built in: `LlmModel` is the text-generation model and `LlmModel.CreateTextGenerator()` its client.

A client for a configured model is one registration; the model is loaded once on first use with `TaskLoadOptions` from
Microsoft.Extensions.Options (named per client, so keyed registrations can load different models) and disposed by the container
after the client:

```csharp
var services = new ServiceCollection()
    .AddSharplight()
    .AddTextGenerator(o => { o.ModelPath = "qwen3-4b-q4_k_m.gguf"; o.Devices = [slot]; o.ContextLength = 8192; })
    .AddSpeechRecognizer(o => { o.ModelPath = "whisper-small.slm"; o.Devices = [slot]; }, serviceKey: "whisper");
await using var provider = services.BuildServiceProvider();

var generator = provider.GetRequiredService<ITextGenerator>();
TextGenerationResult completion = await generator.GenerateAsync("The capital of France is", new TextGenerationOptions { MaxTokens = 32 });

var recognizer = provider.GetRequiredKeyedService<ISpeechRecognizer>("whisper");
var decoder = provider.GetRequiredService<IAudioFileDecoder>();   // services.AddWavAudioCodecs() or AddSharplightAudio()
SpeechRecognitionResult text = await recognizer.TranscribeAsync(decoder.Decode("talk.wav"));
```

Without task registrations: `using var model = TaskModel.Load(loader, new TaskLoadOptions { ModelPath = path, Devices = [slot] })`, then
`taskClientProvider.Create<ISpeechRecognizer>(model)`. Task implementations use `TaskModel.CompileComponent(role)` (compiles a
component graph with the component's default bounds, consulting the package's precompiled artifacts), `CreateTokenizer(role)`,
`Metadata(role)` and `ReadAttachment(role, name)`. `TaskModel` is the one loaded-model type: the lower-level text-generation API is a
view of it (`new LlmModel(model)`, sessions, batch decoders); the
compilation artifacts of all of them are `model.Artifacts` (`Export(tiers)` to store them with a package).

Audio and image I/O for the task layer: `AudioBuffer` (interleaved float samples; `ToMono`, `Resample` (band-limited windowed sinc), `ConvertTo(rate, channels)`),
`IAudioFileDecoder` / `IAudioFileEncoder` (audio files, resolved from the container: `services.AddWavAudioCodecs()` is the built-in WAV, read as integer PCM 8/16/24/32-bit and float 32/64-bit, plain or
`WAVE_FORMAT_EXTENSIBLE`, written as `AudioEncodingFormat.WavPcm16`, `WavPcm24`, `WavPcm32` or `WavFloat32`; `services.AddSharplightAudio()` adds FLAC, MP3, Ogg Vorbis and Opus decoding and Ogg Opus encoding;
`AudioEncodeOptions.BitrateKilobitsPerSecond` is null for the encoder's default), `PngCodec` (encode RGB or RGBA); `RgbImage.FromPlanar` / `ToPlanar` convert 8-bit interleaved RGB to and from `[3, height, width]` float planes in any value range.
Image files are decoded by `Sharplight.Images.ImageCodec` (package `Sharplight.Images`): `Decode(bytes)` / `Read(path)` return the
`RgbImage` every vision task takes (through SkiaSharp since #2296: PNG, JPEG, WebP, GIF, BMP, ICO, WBMP; gray replicated to RGB; JPEG 2000, TIFF, Netpbm, PSD, TGA, HEIF / AVIF are not supported), `Decode(bytes, out alpha)`
also returns the transparency plane, and `maxPixels` rejects oversized headers before decoding (#1085: the one decode API; `PngCodec` only encodes).
Engine layers that decode images (served chat image parts, visual document embeddings, the ONNX `ImageDecode` op) carry no codecs: they use the
registered `Sharplight.Runtime.IImageDecoder` (`DecodeRgb(bytes, maxPixels)`), which `services.AddImageCodecs()` registers (`ImageCodecDecoder`;
`AddSharplight()` includes it, #1055). Without it chat reads PNG only and other image inputs are refused with an error naming that call.

### Threading contract

Task clients are safe to call from a UI thread, and implementations (built-in or registered) keep this contract:

- **Every `...Async` method returns to its caller before any compute.** Compiling graphs, running them, tokenizing, decoding audio
  or images and encoding results run on a background thread; built-in clients use dedicated (long-running) threads, since a graph
  run blocks on device fences and would starve the thread pool. `Task.FromResult` over synchronous work is not allowed.
- **Loads stay off the host's thread pool** (#386): `ModelHost` loads on a dedicated thread, the GPU
  providers load kernels / create pipelines on threads of their own while Slang / NVRTC compile (`LoadThreads` in Sharplight.Shaders),
  weight copies and repacks run their parallel loops on its bounded scheduler (`LoadThreads.Options`). A cold load used to grow a
  server's pool to 160 threads and delay its awaited work by 4-5 s; now the pool stays at ~15 threads with sub-10 ms waits.
- **Streams are produced by a background loop** that queues its items for the consumer and never waits for it (a slow consumer, such
  as a UI that renders every preview, does not slow generation down), and the consumer's `MoveNextAsync` never runs a step itself.
- **Cancellation** is observed between steps (a denoising step, a decoded audio window, a generated token). A cancelled or abandoned
  enumeration (`break`, dispose) completes only after the step in progress, so once it has ended the client, and the model behind
  it, are idle and may be disposed or unloaded. Exceptions of the producer surface at the consumer after the items produced before.
- **No synchronization context is captured**: library code awaits with `ConfigureAwait(false)` throughout; results, progress
  callbacks (`IProgress<T>`, `Log`) and stream items arrive on background threads, and applications marshal only state updates to
  their UI thread (throttled: progress can be reported per kernel, per tensor or per token).
- **One request at a time per client**: built-in clients serialize requests (later ones wait for the earlier). Disposing a client while
  a request runs is not supported.
- **Loads and compilations are cancellable** (#638): the token of `TaskModel.Load` / `LoadAsync` (the model's lifetime token; the load options
  carry none since 0.6) abandons the model (and its `LlmModel` view): it is checked between load stages and inside every
  compilation of the model (segments, kernels, weight uploads; `TaskModel.CancellationToken`, also for clients' lazy first compiles), which then
  throws `OperationCanceledException` after releasing what it allocated. Cancel it only to abandon the model. `ModelHost.CancelLoad(name)`
  (`IModelHostManager.CancelLoad`) stops a hosted load; `UnloadAsync` of a loading model cancels it too (a pinned one's only with `force`), and so
  does the host's disposal. The model goes back to `Unloaded` and the requests waiting for it get `ModelLoadCanceledException`
  (`model_load_canceled`, HTTP 503). Hosted loaders observe the token of `IHostedModelLoader.Prepare` through `IPreparedModel.Load(limit, cancellationToken)`.
  A cancel that sees the load in progress always wins: if the load finishes in between, the host disposes the instance instead of publishing a
  model whose token is cancelled (#647). The token of `ModelHost.LoadAsync` / `IModelHostManager.LoadAsync` ends the wait and, when no other
  caller (a request, another `LoadAsync`) still waits for that load, cancels it too; a request's own token (`AcquireAsync`) only ends its wait, so
  a client that gives up does not throw away a load the next request would need. HTTP: `POST /admin/models/{name}/cancel-load` (response
  `canceled`: whether a load was in progress); `POST /admin/models/{name}/load` passes the connection's abort token, so a caller that disconnects
  while it is the only one waiting cancels the load.
- **Requests cancel their client's lazy first compile** (#647): `TaskModel.CompileComponent(role, ..., cancellationToken: token)` and
  `TaskModel.Compile(graph, ..., cancellationToken: token)` (one method each, optional parameters, the token last) compile with the model's token linked to the request's,
  and the built-in clients pass the request's token. The request's token is detached once the compilation returns, so the compiled graph a client
  caches is not tied to it; a cancelled compile caches nothing and the next request compiles again.
  A cancel during a cold load's kernel compiles takes effect at the next kernel (CUDA, Qwen3-0.6B, no compilation cache: ~0.1 s after the
  cancel; before #647 the load waited ~14 s for the queued compiles of its state-reset kernels). Measured with
  `LoadProgressRealTests.CancelDuringKernelCompile_EndsTheLoadPromptly` (#694; RTX 4090, Qwen3-0.6B Q8_0, `SHARPLIGHT_COMPILATION_CACHE=off`,
  driver caches off, 3 runs each): cancelled at the first kernel compile, the load ends 48-103 ms later on NVIDIA Vulkan and 45-55 ms on CUDA;
  cancelled half-way through the pipeline / module creation (52 of 104 Vulkan, 49 of 97 CUDA), 28-37 ms on Vulkan and 39-41 ms on CUDA.
  Metal (#1323; Apple M6 Mac mini, macOS 27.2, no Metal toolchain so every kernel compiles from MSL, `SHARPLIGHT_TEST_PROVIDER=metal`,
  `SHARPLIGHT_COMPILATION_CACHE=off`, 3 runs each with a per-process unique declaration in front of every MSL so Metal's system
  library cache misses, as in docs/macos.md #669): cancelled at the first kernel compile (1 of 80), the load ends 59-85 ms later;
  cancelled half-way through the library / pipeline compiles (40 of 80), 40-88 ms. With Metal's warm system cache: 88-141 ms and 10 ms.
- `TaskModel.LoadAsync` loads on a background thread; the synchronous `TaskModel.Load` and `CreateTokenizer`/`CompileComponent` block
  and belong on a worker, never on a UI thread. Synchronous serving calls (`ModelService.Submit`, which builds and tokenizes the
  prompt) likewise.

Sharplight Studio follows the same rule on its side: every page runs engine work on workers (the run queue, `Task.Run` around service
calls), posts only state changes to the dispatcher, throttles progress, streamed text and previews to about 15 UI updates a second,
decodes bitmaps off the UI thread and writes output files from the worker.

### Speech recognition

The built-in `ISpeechRecognizer` serves encoder-decoder models with a prompted decoder (Whisper and its derivatives, from Hugging Face
checkpoints, whisper.cpp `.bin` files or `.slm` packages); `AddSharplightTasks()` registers its factory. Its model description has an
`encoder` and a `decoder` component (graphs), a `tokenizer` component (the tokenizer as a JSON attachment) and a `feature-extractor`
component (log-mel configuration and the mel filter bank as an attachment); the decoder's canonical metadata carries the control
tokens (`SpeechKeys`). A request computes the log-mel features of the whole recording on the host, then per 30 s window runs the
encoder, detects the language when `SpeechRecognitionOptions.Language` is null, and decodes greedily (or with `Sampling`, or with a
beam search of `BeamSize` beams scored like transformers' `num_beams`) with Whisper's timestamp rules. Long recordings advance to the last complete timestamp segment of each window; `ConditionOnPreviousText`
prompts each window with the text so far, `Prompt` conditions the first. `Timestamps = TimestampGranularity.None` decodes without
timestamp tokens (one segment per window, as transformers does by default). Each `TranscriptionSegment` carries its mean log
probability and no-speech probability. `TemperatureFallback` (`TemperatureFallbackOptions.Whisper`: the original Whisper's 0.2 .. 1.0, compression ratio 2.4, log probability -1, best of 5; off by default as in transformers) decodes a failed window again by sampling at rising temperatures. `TimestampGranularity.Word` gives `TranscriptionSegment.Words` from the cross-attention of the checkpoint's alignment heads (the decoder component's `align` graph, `WellKnown.AlignGraph`), aligned with dynamic time warping as in the original Whisper; the word probability is the token's probability among the text tokens while decoding. `TranscriptionSegment.Speaker` names the speaker of models that diarize (VibeVoice-ASR: one pass over a long recording, segments with speaker numbers and start and end times, yielded as each is complete).

The same recognizer serves the other prompted encoder-decoders: Moonshine (raw-waveform encoder over variable-length windows, start token
only, no timestamps) and Canary (FastConformer encoder, a prompt template with source and target language; `Translate` targets English,
requests without `Language` fail unless they translate, since Canary cannot detect the language). Languages (#1462): every recognizer
maps `Language` through `SpeechLanguages` — BCP-47 tags ("de-DE", "de_DE", "DE"), bare codes and English names ("German") select the
model's own code, "auto" means none — and lists what it takes as `ISpeechRecognizer.SupportedLanguages` (empty: the model takes no language).
`CanDetectLanguage` says whether a request may leave the language out; `RequiresLanguage` (cannot detect, several languages: Canary, Cohere
Transcribe) means a request without one throws `ArgumentException` instead of assuming English. Canary's prompt has no language detection; for audio
of unknown language, attach a spoken-language identifier (`recognizer.WithLanguageIdentifier(identifier)`, #2872: a ~20 M-parameter ECAPA-TDNN instead of a
Whisper pass, see `spoken-language-identification` below), which picks the language of such requests from the recognizer's `SupportedLanguages`. A second built-in implementation, registered by `AddSharplightTasks()` as well, serves models
whose decoder component configures a frame-aligned decoding (`decoding` "ctc", "rnnt" or "tdt"; Parakeet): per window (up to 30 s, no
padding) the encoder, then on the host CTC greedy or prefix beam search (`BeamSize`) or greedy RNN-T / TDT over the `predict` and `joint`
graphs. Both answer through the same `ISpeechRecognizer` with the same options, segments and streaming; the frame-aligned one fills
`TranscriptionSegment.Words` for `TimestampGranularity.Word` from the token rows. Which implementation a model gets follows from its
description (`ITaskClientFactory.CanCreate`), so applications, the HTTP endpoints and Studio's Transcribe page need no changes.

```csharp
var services = new ServiceCollection().AddSharplight()
    .AddSpeechRecognizer(o => { o.ModelPath = "ggml-small.bin"; o.Devices = [slot]; });   // or a HF directory / .slm
await using var provider = services.BuildServiceProvider();
var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
var result = await recognizer.TranscribeAsync(decoder.Decode("talk.wav"), new SpeechRecognitionOptions { Language = "en" });
foreach (var segment in result.Segments)
{
    Console.WriteLine($"[{segment.Start:mm\\:ss\\.ff} - {segment.End:mm\\:ss\\.ff}] {segment.Text}");
}
```

The sample `samples/Sharplight.Transcribe` (`sharplight-transcribe model audio.wav [--language en] [--translate] [--beam-size 5] [--format srt] [--audio-features auto|host|graph] [--warm-up on|off]`) is this
in a command-line tool. Models of other speech families (audio LLMs) plug in as their own `ITaskClientFactory` for the
same kind; the feature extraction sits behind a small internal interface so a graph-based front end can replace the host one.

Vision models share host-side preprocessing in Core: `ImageProcessorConfig` (resize mode and filter, center crop, rescale, mean and std;
the neutral form of a model's processor configuration, stored in the `feature-extractor` component's configuration under
`imageProcessor`) and `ImageProcessor` (Pillow-exact antialiased resize, crop, normalize to planar floats, `Patchify`). Importers translate
the model's own processor file into the config; the image clients never see a format name. Models with a `vision-encoder` component
(graph `image_encode`: patches in, pooled embedding and optionally logits out) run through the built-in classifier / embedder
implementation (`ImageEncoderAdapter`: ViT, DINOv2, ...); `services.AddImageClassifier(...)` and `services.AddImageEmbedder(...)` register
configured models like every other kind. CLIP and SigLIP (adapter `ImageTextAdapter`, `vision-encoder` + `text-encoder` + `tokenizer` components, graphs `image_encode` and `text_encode`) add the text tower
to the same embedder: `EmbedTextAsync` embeds a prompt into the image space and `ClassifyZeroShotAsync` scores an image against candidate prompts (softmax for CLIP, sigmoid for SigLIP, with the model's learned scale and bias).
Object detectors (DETR: `DetrAdapter`; RT-DETR: `RtDetrAdapter`; graph `detect`: normalized `pixels` in, per-query `logits` and `boxes` out) run through `services.AddObjectDetector(...)`; the box decoding, thresholding and
non-maximum suppression are generic host-side utilities in Core (`BoundingBox`, `BoxUtilities.NonMaxSuppression`, `ObjectDetectionOptions`). `samples/Sharplight.Vision` (`sharplight-vision classify|detect|depth model image.png [--label prompt]... [-o out.png]`)
is this in a command-line tool (`depth` writes a grayscale PNG, `detect` draws the boxes). Depth Anything (`DepthEstimationAdapter`, graph `estimate_depth`) runs through `services.AddDepthEstimator(...)`. Per-pixel segmentation (SegFormer, `SegformerAdapter`, graph `segment_semantic`, kind `image-segmentation-semantic`) runs through `services.AddSemanticSegmenter(...)` / `ISemanticSegmenter.SegmentAsync(image)`: a label map at the image size, the class names, `Mask(classId)` and, for matting models, `Alpha`.

Promptable segmentation (SAM 2: `Sam2Adapter`, `vision-encoder` + `mask-decoder` components, graphs `segment_encode` and `segment_decode`) separates the expensive image stage from the cheap
prompt stage: `EncodeImageAsync` returns a `SegmentationImage` (embedding and skip features, held by the host), and every click or box of an interactive session is one `SegmentAsync` over it.
A prompt is points (positive or negative) and/or a `BoundingBox` in image pixels; the graph takes them as `point_coords` and `point_kinds` (`SegmentPromptKinds`) with a symbolic point count, so there is no limit
on the number of points. The decoder's low-resolution logits are resampled to the image on the host. OCR (TrOCR: the `encoder_decoder` adapter with an image encoder, `encoder.input` "image") reuses the speech recognizers' decoding machinery
(KV-cached decoder, cross-attention keys and values cached once per source) with the model's tokenizer; `ITextRecognizer` is the task client. Upscalers (Real-ESRGAN: `RrdbNetAdapter`, graph `upscale` of generic Conv, Resize and LeakyRelu ops)
are rebuilt for every input size through the model's dimensions (`height`, `width`); `IImageUpscaler` runs an image that fits one tile whole and cuts a larger one into overlapping tiles (`ImageUpscalingOptions.TileSize`, `TilePadding`)
whose outputs are blended with linear weights, so seams are invisible. The official `RealESRGAN_x4plus.pth` loads through the restricted unpickler of `Sharplight.Import.PyTorch` (`SuperResolutionImporter`).
All three inference paths run on the thread pool, never on the caller's thread.

The importers and architecture adapters for speech and image models come in their own workstreams; the task layer defines the
interfaces, options, results, the description and the host-side plumbing they plug into.

### Audio codecs and voice activity

`audio-codec` models (EnCodec 24 / 48 kHz, DAC 44 kHz, Mimi; architectures `encodec`, `dac`, `mimi` in `Sharplight.Core/Architectures`, imported from Hugging Face
checkpoints by `Sharplight.Import.HuggingFace`) have an `encoder` component with the graph `audio_encode` (time-major samples of `IAudioCodec.Channels` channels in, the code of every residual quantizer
stage out) and a `decoder` component with `audio_decode` (the codes of every stage and a codebook mask in, audio out); `AudioCodecGraphs` documents the
contract, so another codec is an adapter that emits the same graphs. `IAudioCodec.EncodeAsync` converts the audio to the codec's rate and channels, pads it to a whole number of
frames and runs it in segments of at most the component's frame bound (chunked codecs such as EnCodec 48 kHz: 1 s chunks with overlap, each divided by
its RMS, whose scales `CodecCodes.Scales` carries to `DecodeAsync`, which overlap-adds the chunks); `AudioCodecOptions.Codebooks` keeps the first stages (the bit rate); `DecodeAsync` takes any
number of stages up to `CodebookCount` (the others are masked out). Time-domain graphs are built from `Conv1d` (causal reflect or zero padding, dilation, strides),
`ConvTranspose1d`, `Lstm`, the snake and ELU activations, residual quantization as `MatMul` + `ArgMax` + `Gather`, and Mimi's transformers (`Rope`, `Attention` with
a causal sliding window).

```csharp
using var codec = provider.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(model);
CodecCodes codes = await codec.EncodeAsync(decoder.Decode("talk.wav"), new AudioCodecOptions { Codebooks = 8 });
AudioBuffer again = await codec.DecodeAsync(codes);
```

`voice-activity` models (Silero VAD 5.x and 6.x: every ONNX export of the silero-vad package and whisper.cpp's `ggml-silero-v*.bin` through `Sharplight.Import.SileroVad`,
transcribe.cpp's GGUF (`silero-vad-v6.2-F32.gguf`) through the GGUF importer) have one component whose stateful graph `vad_step` runs once
per 512-sample frame (the frame with the 64 samples before it, and the recurrent state in and out). `IVoiceActivityDetector.CreateStream(sampleRate)` (#2873) starts a
stateful frame-by-frame analysis of live audio: push mono samples in pieces of any size (`Push(span)` on the caller's thread, `Push(span, probabilities)` without
allocating, `ProcessAsync` off it) and get the probabilities of the frames each piece completed; the LSTM state and the context samples carry over, so the
probabilities do not depend on the piece sizes. Audio at another rate is resampled on the fly; `Flush` completes the last frame with zeros at the end of an audio,
`Reset` starts over. Several streams of one detector may run at once (their frames are serialized). `IVoiceActivityDetector.GetProbabilitiesAsync` returns the frame
probabilities of a whole buffer (one stream over it, flushed), `DetectAsync` the segments (`SpeechSegmentation.FromProbabilities` is the reference implementation's hysteresis, minimum durations, padding and splitting
of overlong segments, usable with any detector). Long-form speech recognition can use a detector as pre-segmentation:
`new SpeechRecognitionOptions { VoiceActivity = new() }` (a non-null `VoiceActivityDetectionOptions` turns it on; the detector is the container's, see "Registration" below, or one attached with `recognizer.WithVoiceActivityDetector(detector)`) transcribes only the speech, in windows of at most 30 s that start
at speech, with segment and word times on the recording's timeline.

`spoken-language-identification` models (#2872: SpeechBrain's `speechbrain/lang-id-voxlingua107-ecapa`, 107 languages, ~20 M parameters, imported from its
folder by `AddSpeechBrainLanguageIdImporter()` of `Sharplight.Import.PyTorch`; architecture `ecapa_language_id`) run SpeechBrain's ECAPA-TDNN encoder and x-vector
classifier head as one graph `language_id` over the recording's log-mel frames (SpeechBrain's `Fbank` with sentence mean normalization, on the host); the
encoder is the same `EcapaTdnnGraph` as the voice-cloning speaker encoders. `ISpokenLanguageIdentifier.IdentifyAsync` analyzes up to `MaxDuration` (the
first 30 s) and returns the languages, best first, as `LabelScore`s (`Label` an ISO 639 code of `Languages`, `Score` the probability); with
`SpokenLanguageIdentificationOptions.Candidates` (codes, locales or English names, e.g. a recognizer's `SupportedLanguages`) only those count, renormalized and
reported in the candidates' spelling. `recognizer.WithLanguageIdentifier(identifier)` gives a recognizer that needs a language (`RequiresLanguage`: Canary,
Nemotron, Cohere Transcribe) an automatic one: a request without `Language` (or "auto") runs with the identified language; requests with a language,
translations and recognizers that detect the language themselves are passed through. A live transcription (`TranscribeLiveAsync`) without a language holds
its audio back until `LiveTranscriptionOptions.LanguageIdentificationWindow` (default 1 s) of speech arrived after the onset (the first 20 ms frame above
-40 dBFS; the identifier also hears the 250 ms before it), then starts the recognizer's live transcription in the identified language and replays the held-back
audio first, so nothing is lost and the first update comes that much later (#2876); the language then holds for the stream. Leading audio before the onset beyond
10 s is dropped, with the update times still counted from the stream's start. Over HTTP, `SharplightServerOptions.LanguageIdentificationModel` (per request
`SharplightRequestContext.LanguageIdentificationModel`) names the identifier that `/v1/audio/transcriptions` (upload and live WebSocket) and `/v1/realtime` attach
to recognizers that need a language: a `spoken-language-identification` model of the host (leased with the request, no second admission) or an identifier
registered under that key; without a name, the container's unkeyed `ISpokenLanguageIdentifier`. A name the server does not serve is skipped (such requests then
fail as before). On the CPU one request over an 11 s clip takes ~90 ms (Ryzen 9 9950X).
A multilingual Whisper recognizer (`CanDetectLanguage`) is a spoken-language identifier too (#2877): `recognizer.GetService(typeof(ISpokenLanguageIdentifier))`
returns one over the recognizer's own network (owned by the recognizer; null on English-only models) — the encoder over the first 30 s and one decoder step from
the start token, the softmax over the language tokens (the step the recognizer's own detection takes the argmax of; it matches transformers' `detect_language`
step within 2e-5 for whisper-tiny / base on the CPU). `Candidates` and `TopK` work as above.

```csharp
using var identifier = provider.GetRequiredService<TaskClientProvider>().Create<ISpokenLanguageIdentifier>(languageModel);
var best = await identifier.IdentifyAsync(audio);                                  // best.Language "de", best.Probability 0.95
var canary = recognizer.WithLanguageIdentifier(identifier);                       // "Automatic" for a recognizer that needs a language
var result = await canary.TranscribeAsync(audio);                                 // result.Language: the identified one
```

`audio-embedding` models (CLAP, `laion/clap-htsat-unfused`; architecture `clap`) have an `encoder` component with the graph `audio_embed` (the log-mel features of a 10 s clip in, the projected
embedding out), a `text-encoder` component with `text_embed`, a tokenizer and a log-mel feature extractor (`AudioEmbedderGraphs` documents the contract). `IAudioEmbedder` embeds audio and text
into one space and scores audio against candidate texts (zero-shot tagging); audio shorter than a clip is repeated and padded, longer audio uses its first clip or the average of its clips
(`LongAudioMode`). Fusion models (`laion/clap-htsat-fused`, encoder config `views` 4) take four mel views per clip; with `LongAudioMode.Fusion` a longer recording goes through
the model's feature fusion in one pass (the whole mel resized to a clip plus three clip-long crops, at the middle start of each third of the recording).

```csharp
using var embedder = provider.GetRequiredService<TaskClientProvider>().Create<IAudioEmbedder>(model);
var tags = await embedder.ClassifyZeroShotAsync(decoder.Decode("clip.wav"), ["a dog barking", "music", "speech"]);
Console.WriteLine($"{tags.Top!.Label}: {tags.Top.Score:P0}");
```

`music-generation` models (MusicGen; architecture `musicgen`) have a `text-encoder` (graph `text_encode`), a tokenizer, a `decoder` with the cached one-step graphs `decode` and
`decode_unconditional` (the two branches of classifier-free guidance; one code per codebook in, the logits of every codebook out) and a `vocoder` component with the codec's `audio_decode`
graph (`MusicGenerationGraphs`). `IMusicGenerator.GenerateAsync` returns the audio and its seed, and `GenerateStreamingAsync`
updates with the generated code frames and pieces of audio while the codes are being generated (`AudioGenerationUpdate.Preview`: windowed codec decoding with context, so the pieces differ slightly
from the one-shot audio at the borders), the last one with the result. `MusicGenerationOptions { Greedy = true }` is deterministic; otherwise top-k / top-p sampling with an optional seed.
Melody models (MusicGen melody, `IMusicGenerator.Capabilities.SupportsMelody`) also follow a reference melody: `MusicGenerationRequest.Melody` takes an `AudioBuffer` of any rate and channel
count (its chroma conditions the decoder; other models reject it). Their decoder config has `conditioning` = `prepended` and their text encoder the extra graph `chroma_encode`.

```csharp
using var generator = clients.Create<IMusicGenerator>(model);
AudioGenerationResult music = await generator.GenerateAsync(new MusicGenerationRequest { Prompt = "calm piano with soft strings", Duration = TimeSpan.FromSeconds(10) },
    new MusicGenerationOptions { Seed = 1 });
```

`audio-generation` models (ACE-Step 1.5 turbo; architecture `acestep`, imported by `Sharplight.Import.AceStep` from the release's folders) are latent-diffusion audio models: a tokenizer, a `text-encoder`
component (graphs `text_encode` and `lyric_embed`), an `encoder` component (`condition_encode`: lyrics, timbre reference and caption packed into the rows the denoiser attends to), a `denoiser`
(`denoise`: one evaluation of the diffusion transformer, the flow velocity) and a `vae` component (`audio_decode`: the Oobleck decoder, run in overlapping windows for long audio), see
`AudioGenerationGraphs`. `IAudioGenerator.GenerateAsync` returns 48 kHz stereo audio, `GenerateStreamingAsync` an update per
denoising step and the result last; `AudioGenerationRequest` has the prompt, optional lyrics and language and the duration, `AudioGenerationOptions` the steps, shift, seed and guidance (ignored by the distilled model).

```csharp
using var generator = clients.Create<IAudioGenerator>(model);
AudioGenerationResult song = await generator.GenerateAsync(new AudioGenerationRequest { Prompt = "calm acoustic guitar with soft piano", Lyrics = "[Instrumental]", Duration = TimeSpan.FromSeconds(30) },
    new AudioGenerationOptions { Seed = 1 });
```

Stable Audio Open 1.0 (architecture `stable_audio`, imported by `Sharplight.Import.Diffusers` from the diffusers `StableAudioPipeline` folders) is an `audio-generation` model with another graph contract,
`TimedAudioDiffusionGraphs`: a `text-encoder` (`text_encode`, T5), an `encoder` (`timing_encode`: the start and total seconds as two conditioning rows), a `denoiser` (`denoise`: one v-prediction of the
transformer on preconditioned latents) and the same `vae` graph (`audio_decode`). Its client samples with DPM-Solver++(2M) SDE and classifier-free guidance and returns 44.1 kHz stereo audio of up
to 47.5 s; the request's `NegativePrompt` steers the unconditional side. `IAudioGenerator.Capabilities` tells what a model takes (`SupportsLyrics`, `SupportsNegativePrompt`, `SupportsShift`), `IAudioGenerator.Defaults` the default `Steps` and
`GuidanceScale` (null for a model without guidance).

```csharp
using var generator = clients.Create<IAudioGenerator>(model);   // stable-audio-open-1.0
AudioGenerationResult rain = await generator.GenerateAsync(
    new AudioGenerationRequest { Prompt = "heavy rain on a tin roof, distant thunder", NegativePrompt = "music", Duration = TimeSpan.FromSeconds(20) },
    new AudioGenerationOptions { Steps = 100, GuidanceScale = 7, Seed = 1 });
```

Stable Audio 3 (architecture `stable_audio_3`, imported by `Sharplight.Import.StableAudio` from the stable-audio-3 checkpoint folders: `model_config.json`, `model.safetensors`, `t5gemma-b-b-ul2/`)
uses the rectified-flow form of `TimedAudioDiffusionGraphs` (the denoiser's `objective` is `rectified_flow` or `rf_denoiser`): a T5Gemma `text_encode`, a `timing_encode` of the total seconds, a
`denoise` velocity network whose latent length follows the duration, and a SAME autoencoder `audio_decode` over fixed windows. The base models sample with Euler steps and adaptive projected
guidance (50 steps, guidance 7 by default), the post-trained ones with ping-pong steps and no guidance (`Defaults.GuidanceScale` null, no negative prompt). The SAME decoder adds a little random
dither as the reference package does (the parity tests decode without it).

```csharp
using var generator = clients.Create<IAudioGenerator>(model);   // stable-audio-3-small-music-base
AudioGenerationResult loop = await generator.GenerateAsync(
    new AudioGenerationRequest { Prompt = "lofi house loop, 120 BPM", Duration = TimeSpan.FromSeconds(30) },
    new AudioGenerationOptions { Steps = 50, GuidanceScale = 7, Seed = 1 });
```

`audio-separation` models (Demucs `htdemucs`; architecture `demucs`) have one component whose graph `separate` runs one fixed-length segment (the host computes the spectrogram and the
normalizations and rebuilds the audio, see `SeparationGraphs`). `IAudioSeparator.SeparateAsync` converts the mixture to the model's rate and channels, runs overlapping segments with a
triangular cross-fade (`AudioSeparationOptions.Overlap`) and returns one `SeparatedStem` per source.

```csharp
using var separator = clients.Create<IAudioSeparator>(model);
IReadOnlyList<SeparatedStem> stems = await separator.SeparateAsync(decoder.Decode("song.wav"), progress: new Progress<double>(Console.WriteLine));
```

Registration with dependency injection: `AddSharplightTasks()` registers the factories of all audio kinds; `services.AddTaskClient<IVoiceActivityDetector>(options => ..., key)` registers a detector
once (unkeyed), and a speech recognizer resolves it from the container when a request sets `SpeechRecognitionOptions.VoiceActivity`; `recognizer.WithVoiceActivityDetector(detector)`
(an extension in `Sharplight.Speech`) returns a wrapping `ISpeechRecognizer` that uses a given detector instead.

### Image generation

`Sharplight.Import.Diffusers` reads Stable Diffusion 1.x / 2.x / XL checkpoints (diffusers folders, original single-file `.safetensors` or
`.ckpt` (through the restricted unpickler of Sharplight.Import.PyTorch),
stable-diffusion.cpp GGUF files) into the canonical `latent_diffusion` source; `LatentDiffusionAdapter` (Sharplight.Architectures)
builds a text encoder, a UNet denoiser and the VAE decoder / encoder as graphs of generic Core ops and describes them as an
`image-generation` model (components `text-encoder`, `tokenizer`, `denoiser`, `vae`, `scheduler`; SDXL's second text encoder is a
second graph of the `text-encoder` component whose pooled embedding and the size conditions feed the UNet). Core's built-in latent-diffusion
pipeline (`LatentDiffusionGeneratorFactory`, registered by `AddSharplightTasks()`) serves every model whose graphs follow
`DiffusionGraphs`; a family with another pipeline registers its own factory.

FLUX.1 (schnell, dev and fine-tunes) is the second family on the same pipeline: the importer translates diffusers folders,
original-name single files and transformer-only GGUF files (city96 / stable-diffusion.cpp) into the canonical `flux` source and
`FluxAdapter` builds the MMDiT transformer (dual- and single-stream blocks, 3-axis RoPE, modulation), the T5 encoder, the CLIP
encoder (pooled embedding only) and the 16-channel VAE from generic Core ops (components `text-encoder`, `text-encoder-2`,
`tokenizer`, `tokenizer-2`, `denoiser`, `vae`, `scheduler`). The scheduler component describes a rectified-flow schedule
(`predictionType: flow`, static or resolution-dependent shift), which the pipeline samples with `FlowMatchEulerSampler` (the
`euler` sampler of flow models); the transformer takes the pooled embedding and, for guidance-distilled models, the guidance scale
as inputs (`DiffusionGraphs.Guidance`), and the model turns classifier-free guidance off (`DiffusionConfigKeys.ClassifierFreeGuidance`).
The denoiser is built for one row; the pipeline runs a guided step row by row for such denoisers. The same contract fits the
other DiTs (SD3, Chroma, Qwen-Image; video DiTs add a frame axis to the latents).

Transformer-only checkpoints need companion files, given as auxiliary sources by role (`AuxiliaryRoles.TextEncoder` = CLIP-L,
`AuxiliaryRoles.SecondTextEncoder` = T5-XXL as GGUF or safetensors, `AuxiliaryRoles.Vae`); `FluxCompanionAdapter` merges them into
the canonical source, so the model is rebuilt for other sizes and saved as one `.slm` like a complete checkpoint. Roles the caller
leaves out are filled with the files the importer finds beside the transformer (`IModelImporter.FindCompanions`, also offered as
`ModelImporterCatalog.FindCompanions` for UIs):

```csharp
using var model = TaskModel.Load(loader, new TaskLoadOptions
{
    ModelPath = "flux1-schnell-Q8_0.gguf",
    Auxiliary = new Dictionary<string, string>
    {
        [AuxiliaryRoles.TextEncoder] = "clip_l.safetensors",
        [AuxiliaryRoles.SecondTextEncoder] = "t5-v1_1-xxl-encoder-Q8_0.gguf",
        [AuxiliaryRoles.Vae] = "ae.safetensors",
    },
    Devices = [slot],
});
using var generator = clients.Create<IImageGenerator>(model);
var result = await generator.GenerateAsync(new ImageGenerationRequest { Prompt = "a lighthouse at dusk" });   // 4 steps, 1024 × 1024
```

```csharp
var services = new ServiceCollection()
    .AddSharplight()
    .AddImageGenerator(o => { o.ModelPath = "v1-5-pruned-emaonly-Q8_0.gguf"; o.Devices = [slot]; });
await using var provider = services.BuildServiceProvider();
var generator = provider.GetRequiredService<IImageGenerator>();

var request = new ImageGenerationRequest { Prompt = "a lighthouse at dusk", NegativePrompt = "blurry" };
var options = new ImageGenerationOptions { Steps = 20, GuidanceScale = 7.5f, Seed = 42, Sampler = Samplers.DpmPlusPlus2MKarras, PreviewInterval = 5 };
await foreach (var update in generator.GenerateStreamingAsync(request, options))
{
    Console.Write($"\r{update.Step}/{update.TotalSteps}");        // update.Preview: a latent-resolution preview every 5 steps
    if (update.Result is { } result)
    {
        PngCodec.Write("lighthouse.png", result.Images[0]);
    }
}
```

- Samplers (`Samplers`): `euler`, `euler-karras`, `euler-ancestral`, `ddim`, `pndm`, `dpm++2m`, `dpm++2m-karras` (flow models:
  `euler`, diffusers' `FlowMatchEulerDiscreteScheduler`); each follows the diffusers scheduler step by step and is configured from the model's `scheduler` component (`NoiseSchedule`: betas, prediction type,
  timestep spacing, offset; the original scheduler configuration is kept as the attachment `scheduler/source-config.json`). The
  default is the sampler the model was published with. `IImageGenerator.Defaults` (`ImageGenerationDefaults`) reports the values the
  options' `null`s take (size, steps, guidance, sampler, image guidance, aesthetic score); `IImageGenerator.Capabilities`
  (`ImageGenerationCapabilities`) what the model accepts (`SupportsClassifierFreeGuidance`, `MaxReferenceImages`, `SupportsImageGuidance`,
  `SupportsAestheticScore`, `SupportsTinyAutoencoder`, `SupportsControl`, `ControlNets`, `ControlModes`) and `SizeMultiple`, what a requested
  width and height must be a multiple of (64 pixels for SD 1.5 / 2.x, 32 for SDXL, 16 for the transformer models; #2284).
- Classifier-free guidance runs on the host: the negative prompt (or the empty prompt) and the prompt are one batched denoiser run
  per step (two runs for denoisers built for one row). Guidance-distilled models take the scale as a denoiser input instead, and
  models without either (FLUX.1-schnell) ignore it.
- The conditioning of the previous request is reused when the prompts are the same (new seeds, sizes or steps encode nothing).
- Memory: when the weights take more than 80 % of the device memory (FLUX's bf16 files on a 32 GB GPU), the generator holds either
  the text encoders or the denoiser and VAE: the text encoders are released after encoding, and the denoiser and VAE before new
  prompts are encoded (they are compiled again from the cached kernels). Image i of a request uses `Seed + i`; the noise is a counter-based Gaussian stream, identical on every machine and
  provider. `ImageGenerationOptions.InitialNoise` replaces it (reproducing another implementation's run).
- Image-to-image: `ImageGenerationRequest.Image` with `Strength` (default 0.75); inpainting: plus `Mask` (white = regenerate; the input is
  re-imposed outside the mask after every step).
- Two stages (the SDXL base with the SDXL refiner): `generator.WithRefiner(refiner)` (`ImageGeneratorExtensions`) is a generator whose
  second stage takes over the latents after `ImageGenerationOptions.RefinerStart` (default 0.8) of the noise schedule (diffusers'
  `denoising_end` / `denoising_start`), denoises the rest on its own conditioning and decodes; the updates count the steps of both. The
  composition does not own the two clients (create it per request; dispose the clients). Models conditioned on an aesthetic score (the refiner) take
  `AestheticScore` / `NegativeAestheticScore` (6 / 2.5).
- LoRA: LoRA files are auxiliary sources with roles starting with `AuxiliaryRoles.Lora` (`lora`, `lora:2`, ...; a `@scale` suffix sets
  the strength, e.g. `lora@0.8`). Their importer turns them into an `IWeightPatch` (`ModelSource.FormatData`) that `WeightPatches.Merge`
  applies to the primary's canonical weights before the adapter builds the model (W + s · α / r · up · down, computed when the weight
  is read; quantized weights become f16). The diffusers importer reads kohya-ss files (SD 1.x diffusers names, SDXL's SGM names,
  FLUX's original names with fused q/k/v, SD3's MMDiT names, Z-Image's and FLUX.2's original names), diffusers / PEFT files (`lora_A` /
  `lora_B`, also with fused targets split into row blocks) and ComfyUI's, for SD 1.x / 2.x / XL, SD3 / SD3.5, FLUX.1, FLUX.2, Chroma,
  Qwen-Image, Z-Image and Krea 2. LyCORIS files merge the same way (LoCon with its Tucker core, LoHa,
  LoKr, full `diff` modules) and DoRA modules (`dora_scale`, PEFT's `lora_magnitude_vector`) renormalize the merged weight to their
  magnitude as PEFT does (the strength scales the difference inside the norm). A package saved with `sharplight-convert` keeps the
  merged weights.
- Tiny autoencoder (TAESD: taesd, taesdxl, taesd3, taef1): the auxiliary role `AuxiliaryRoles.TinyVae` (`tiny-vae`) adds it as the
  model's `tiny-vae` component (graphs `DiffusionGraphs.TinyVaeDecode` / `TinyVaeEncode`, the VAE graphs' contract) beside its VAE, for
  SD 1.x / 2.x / XL, SD3, FLUX.1, Chroma and Z-Image; a tiny autoencoder for another latent space fails on load. Previews
  (`PreviewInterval`) then come from it at the full size, and `ImageGenerationOptions.TinyAutoencoder` decodes (and encodes) the request's
  images with it instead of the VAE; `ImageGenerationCapabilities.SupportsTinyAutoencoder` tells front ends that it is there.
- ControlNet (SD 1.x / 2.x / XL, FLUX.1, SD3): the auxiliary role `AuxiliaryRoles.ControlNet` (`controlnet`; diffusers' `ControlNetModel` folders or
  the original `control_model.*` files) adds the `controlnet` component with the graph `DiffusionGraphs.DenoiseControl` (the UNet with
  the ControlNet's residuals, inputs `control_image` and `control_scale`). A `ControlCondition` in `ImageGenerationRequest.Controls` (an
  edge map, depth map, ...; resized to the output size, which defaults to its size) turns it on; its `Scale` (default 1), `Start` / `End`
  (fractions of the steps, diffusers' `control_guidance_start` / `_end`) shape it. Both rows of a guided step see the control image.
  FLUX.1 takes FLUX ControlNets (diffusers' `FluxControlNetModel`, InstantX layout) through the same role: their `denoise_control` takes the
  control image's VAE latents (`control_latent`, encoded once per call; the component's config `controlLatent` says so) instead of its pixels.
  Union ControlNets need the condition's `Mode` (`ImageGenerationCapabilities.ControlModes`); XLabs ControlNets take the pixels.
  Multi-ControlNet (FLUX.1 #721, the UNet models #841): more ControlNets by roles `controlnet:2`, `controlnet:3`, ... (`ImageGenerationCapabilities.ControlNets`) and
  more entries in `ImageGenerationRequest.Controls` (a `ControlCondition` per ControlNet, each with its own `Scale` / `Mode` and step range `Start` / `End`,
  diffusers' per-net `control_guidance_start` / `_end`; with one FLUX.1 / SD3 ControlNet every condition runs it, e.g. a union ControlNet with
  a canny and a depth map), residuals summed.
  SD3 / SD3.5 take SD3 ControlNets (diffusers' `SD3ControlNetModel`: InstantX's, Stability's SD3.5 Large canny / depth / blur; #784) the same
  way as FLUX.1's latent ControlNets, multi-ControlNet included. An SD3 inpainting ControlNet (alimama-creative/SD3-Controlnet-Inpainting,
  `extra_conditioning_channels` 1; #842) takes `ImageGenerationRequest.Image` + `Mask` (white = regenerate) instead of a control image: the run
  starts from noise and the ControlNet sees the masked image and the mask (diffusers' `StableDiffusion3ControlNetInpaintingPipeline`); a control
  image with it is refused (one condition repeating the request's `Image` sets its scale and step range), and it runs alone (no multi-ControlNet).
  `ImageGenerationCapabilities.SupportsInpaintingControl` (#986) tells a front end that the loaded ControlNet is one, so it offers image + mask
  for it instead of a control image (Studio's Image page does, with the control scale and step range sent as that one condition).
  Both add-ons are stored in a `.slm` like the model's own components.

```csharp
using var model = TaskModel.Load(loader, new TaskLoadOptions
{
    ModelPath = "sd_xl_base_1.0.safetensors",
    Auxiliary = new Dictionary<string, string> { [$"{AuxiliaryRoles.Lora}@0.8"] = "pixel-art-xl.safetensors" },
    Devices = [slot],
});
```
- Sizes: the graphs are built for the native size (512×512 for SD 1.x, 768×768 for SD 2.x 768-v, 1024×1024 for SDXL and FLUX) and stored
  that way in `.slm`; another `Width` / `Height` (multiples of 64; FLUX: of 16) rebuilds the model once per size through
  `TaskModel.DefinitionFor(dimensions)` (the adapter rebuilds from the canonical metadata and weights, so `.slm` packages work too).
- Classifier-free guidance with SDXL: without a negative prompt the unconditional row is all zeros (the model's
  `force_zeros_for_empty_prompt`); an explicit `NegativePrompt = ""` encodes the empty prompt.
- `sharplight-generate-image` (samples/Sharplight.GenerateImage) is a command-line front end for all of this.
- HTTP: `services.AddSharplightImageGenerator(name: "sd15")` serves the container's `IImageGenerator` on the OpenAI-compatible
  `POST /v1/images/generations` and `POST /v1/images/edits` (`prompt`, `n`, `size`, `response_format: "b64_json"` with PNG data, plus the extensions
  `negative_prompt`, `steps`, `guidance_scale`, `seed`, `sampler`, `image_guidance_scale`, `aesthetic_score`, `negative_aesthetic_score`,
  `refiner_start` and `tiny_autoencoder`; the answer carries `seed` and `steps`, the denoising steps run per image —
  `ImageGenerationResult.Steps`, #2276); `MapSharplightServer()` maps them when a generator is registered (`SharplightEndpointOptions.Images`;
  host task models with `ServeHostModels`). Requests to one generator run one at a time. Image inputs (#1151): both routes take a JSON body
  (images as base64 or data URLs; remote URLs are not fetched) or a multipart form (images as file parts, numbers as text, `controls` as a JSON
  text field):
  - `image` + `mask` + `strength` → `ImageGenerationRequest.Image` / `Mask` / `Strength` (image-to-image, inpainting). A mask with transparency
    is read as OpenAI's (transparent pixels are regenerated), an opaque one as the engine's (bright pixels are regenerated). `/v1/images/edits`
    is OpenAI's edit form: `image` (or `image[]`) is required; an image with transparency and no mask is its own mask; without a mask, the
    images of an editing model (`MaxReferenceImages` > 0: FLUX.1 Kontext, FLUX.2) become its reference images.
  - `reference_images` (array) → `ReferenceImages`, at most the model's `MaxReferenceImages`.
  - `controls: [{"image", "scale", "mode", "start", "end", "encoding"}]` → `Controls` (condition k runs ControlNet k), or the single-condition
    shorthand `control_image` + `control_scale` / `control_mode` / `control_start` / `control_end` / `control_encoding`. `encoding` is
    `ControlCondition.Encoding`: `"signed"` (default, 2x − 1 into the VAE encoder) or `"half-byte-range"` (x · 255 · 0.5 + 0.5, what
    stabilityai/stable-diffusion-3.5-large-controlnet-canny was trained on). With an inpainting ControlNet
    (`SupportsInpaintingControl`) the ControlNet's input is `image` + `mask`: a control image is refused, and the control settings without an
    image set the scale and step range of that condition.
  PNG inputs need no codec; other formats use the host's `IImageDecoder` (`AddImageCodecs()`). Limits: `ImageApiOptions.MaxRequestBodyBytes`
  (32 MB) and `MaxInputPixels` (4096 × 4096). Model info: a loaded image-generation host model carries `image_generation` (in the
  `sharplight` extension of `GET /v1/models[/{id}]`, and in `/admin/models`) with its `ImageGenerationDefaults` and
  `ImageGenerationCapabilities`: `width`, `height`, `steps`, `guidance_scale`, `sampler`, `size_multiple` (`SizeMultiple`, #2284: what a requested width and
  height must be a multiple of — 64 for SD 1.5 / 2.x, 32 for SDXL, 16 for FLUX, SD3 and the other transformer models; other sizes fail), `classifier_free_guidance`,
  `image_guidance_scale` / `aesthetic_score` (null when the model has none), `reference_images` (the maximum), `controlnet`, `controlnets`,
  `control_modes`, `inpainting_controlnet`, `control_encoding` (`SupportsControlImageEncoding`: the ControlNet takes `encoding`), `tiny_autoencoder`. Models load on first use, so an unloaded model has no entry yet.

### Video generation

Video generators are models of kind `video-generation` with the client `IVideoGenerator` (`GenerateAsync(VideoGenerationRequest)`,
`GenerateStreamingAsync` → `VideoGenerationUpdate`), built like the image generators: `Sharplight.Import.Diffusers` reads Wan pipeline
folders (Wan 2.1 text-to-video, Wan 2.2 TI2V text- and image-to-video) into the canonical `wan` source, and `WanAdapter`
(Sharplight.Architectures) builds the umT5 text encoder (with a key mask), the video diffusion transformer (3-D patches, RoPE over
(frame, row, column), cross-attention to the text tokens, per-token timesteps for TI2V) and the causal 3-D VAE as graphs of generic
Core ops (components `text-encoder`, `tokenizer`, `transformer`, `vae`, `scheduler`; graph contract `VideoDiffusionGraphs`). LTX-Video
0.9.0 folders become the canonical `ltx` source (`LtxAdapter`: the unmasked T5 encoder, a transformer with key-masked
cross-attention and fractional RoPE, the non-causal VAE decoder over the whole latent video). Core's
built-in `VideoDiffusionGenerator` (registered by `AddSharplightTasks()`) runs every model that follows the contract.
MiniMax H3 (`minimax_h3`, video with stereo sound) has a generator of its own, `MiniMaxH3VideoGenerator` (registered by
`AddSharplightArchitectures()`, docs/model-support/2339.md): its transformer file finds text encoder and both VAEs beside it, the sound is
`VideoClip.Audio` of the result, first / last frames go into `VideoGenerationRequest.Image` / `LastImage` (fl2va checkpoint) and reference
pictures, videos and sound into `VideoGenerationRequest.References` (`VideoReference.FromImage` / `FromVideo` / `FromAudio`, ref2va checkpoint;
the caller keeps ownership of the media). `Capabilities` reports the limits (`MaxReferences`, `MaxReferenceImages` / `Videos` / `Audio`,
`GeneratesAudio`, `SupportsLastImageAlone`), the valid frame counts (`FrameBase + k · FrameStep`) and what a front end should not offer
(`UsesGuidance` false: guidance scale and negative prompt are ignored; `FixedSampler`: only the default sampler runs).

```csharp
var services = new ServiceCollection()
    .AddSharplight()
    .AddVideoGenerator(o => { o.ModelPath = "Wan2.1-T2V-1.3B-Diffusers"; o.Devices = [slot]; });
await using var provider = services.BuildServiceProvider();
var generator = provider.GetRequiredService<IVideoGenerator>();

var request = new VideoGenerationRequest { Prompt = "a red fox trotting through snow", NegativePrompt = "blurry" };
var options = new VideoGenerationOptions { Width = 832, Height = 480, Frames = 33, Steps = 30, Seed = 7 };
await foreach (var update in generator.GenerateStreamingAsync(request, options))
{
    Console.Write($"\r{update.Phase} {update.Step}/{update.TotalSteps}");   // Denoising steps, then decoded frames (update.Preview)
    if (update.Result is { } result)
    {
        await provider.GetRequiredService<VideoEncoderCatalog>().SaveAsync(result.Video, "fox.mp4");   // result.Video: a VideoClip
    }
}
```

- Options (`VideoGenerationOptions`): width and height (multiples of the VAE's downscale times the patch size: 16 for Wan 2.1, 32
  for Wan 2.2 TI2V), frames (1 + 4k; other counts are rounded down), frames per second of the result, steps, guidance scale, seed,
  sampler (`unipc`, the Wan default, or `euler`: both follow the diffusers schedulers step by step with the model's flow shift),
  explicit initial latents [C, T, h, w] (`InitialNoise`) and preview frames (`PreviewInterval`). `IVideoGenerator.Defaults`
  (`VideoGenerationDefaults`) reports the model's defaults (Wan 2.1: 832×480, 81 frames at 16 fps; Wan 2.2 TI2V: 1280×704, 121 frames at
  24 fps; 50 steps, guidance 5), `IVideoGenerator.Capabilities` (`VideoGenerationCapabilities`) whether it takes (or requires) a start image
  and a last image, its size multiple and frame step.
- Updates (`VideoGenerationUpdate`): `Phase`, `Step` / `TotalSteps`, `Result` on the last one, and `Preview` (a `VideoClip`): the
  latent-resolution preview frames of a denoising step, or the final frames a decoding update delivers.
- Text conditioning: the prompt is tokenized to 512 tokens, encoded with the padding masked out and the padding rows zeroed (the Wan
  pipelines' conditioning); classifier-free guidance runs the conditional and unconditional transformer one after the other.
- Image-to-video (`VideoGenerationRequest.Image`, models with first-frame conditioning such as Wan 2.2 TI2V): the start image is
  encoded by the VAE as the first latent frame, which replaces that frame in every transformer input (its tokens at timestep 0) and
  in the result.
- Decoding streams over the latent frames: the first latent frame decodes to one frame, each further one to four; the causal
  convolutions' last two input frames are carried from chunk to chunk (`CausalDecoderStream`), so memory does not grow with the
  clip length and `VideoGenerationUpdate.Preview` delivers the decoded frames as they come.
- Memory: when the weights take more than 40 % of the device memory (video activations are large), the text encoder is released
  after encoding and the transformer before decoding (compiled again from the cached kernels; the conditioning of the last prompts
  is reused, so the encoder only returns for new prompts).
- Transformer-only checkpoints (Wan GGUF files from city96 / QuantStack, original-name `.safetensors`): give a Wan diffusers folder of
  the same family as `Auxiliary[AuxiliaryRoles.TextEncoder]` and `Auxiliary[AuxiliaryRoles.Vae]` (`WanCompanionAdapter` merges its umT5
  encoder, tokenizer and VAE).
- `sharplight-generate-video` (samples/Sharplight.GenerateVideo) is a command-line front end.

### Time series

`time-series` models forecast one univariate series (`Sharplight.TimeSeries`): Chronos-Bolt (`chronos_bolt`) and the original Chronos (`chronos`), imported from their Hugging Face
checkpoints (T5 configs with a `chronos_config`, so the importer tells them apart by that section). `TimeSeriesGraphs` documents the contracts. Chronos-Bolt is one graph
(`forecast`: scaled patches and the patch mask in, the scaled forecast of each of its nine quantile levels out); the host does the instance normalization and patching, so a
history of any length up to `ContextLength` (2048) runs through the same compiled graph. Chronos is the T5 encoder-decoder of `EncoderDecoderAdapter` over 4096 value bins; the host
mean-scales and quantizes the context, encodes it once and samples `SampleCount` paths token by token (cross-attention cached per context), and the quantiles are the samples'
empirical quantiles. Horizons beyond `DefaultHorizon` (64) follow the reference pipelines (Chronos-Bolt: each quantile forecast extends its own context; Chronos: the median path
does). TimesFM 2.0 (`timesfm`) and 2.5 (`timesfm2_5`) are the third form, a decoder-only patch transformer (`patch_decoder` graph with symbolic patch rows): the host fills
missing values, normalizes the patches (first-patch or running statistics), runs the causal graph over all patches and de-normalizes the next 128-step output patch of the
last one; longer horizons append the point forecast and run again (TimesFM 2.5 also applies its model card's forecast flags: flip invariance, the continuous quantile head,
non-negativity, the quantile-crossing fix). Salesforce's Moirai (uni2ts checkpoints, configs of module arguments) adds two forms: Moirai 2.0 (`moirai2`,
`quantile_decoder` graph) is a causal patch decoder whose last row predicts 64 steps at 9 levels, longer horizons feeding every level back as its own
sequence (packed into one pass); Moirai 1.1 (`moirai`, one `masked_encoder_p<p>` graph per patch size) is a masked encoder that predicts a mixture
distribution (Student-t, normal, negative binomial, log-normal) for every step of the horizon in one pass, from which the host draws `SampleCount`
paths (default 100; `PatchSize` picks one of 8 ... 128, default 32). Levels other than the native ones are interpolated as the reference does. Amazon's
Chronos-2 (`chronos2`, `group_encoder` graph) forecasts several related series jointly: `ForecastAsync(TimeSeriesForecastRequest)` takes target series and
covariates (`TimeSeriesCovariate`: past-only, or known into the future with their values over the horizon), and every layer attends along time within each
series and across the series of the request at each step; 21 quantile levels, up to 1024 steps per pass, context 8192. Models without covariate support
(`SupportsCovariates` false) forecast the targets of a request one by one and reject covariates. `TimeSeriesTable` reads CSV, semicolon- or tab-separated text into a time column and numeric columns.
`ForecastSeriesBatchAsync(histories)` forecasts many independent series (any lengths) with shared options: Chronos-Bolt runs up to 64 contexts per model pass (its
`forecast` graph has a symbolic series axis; long horizons batch the per-level context copies too), the other models forecast the series one after another.

HTTP: `POST /v1/timeseries/forecast` (Sharplight.AspNetCore `TimeSeriesApi`; no OpenAI convention exists) takes `{ "model", "series": [[...], ...], "horizon",
"quantile_levels", "samples", "temperature", "top_k", "seed", "patch_size" }` (missing values `null`, a flat array is one series; `"patch_size": "auto"`
lets Moirai 1.x pick the patch size by validation loss, `TimeSeriesForecastOptions.AutoPatchSize`) and returns
`{ "object": "timeseries.forecast", "model", "horizon", "quantile_levels", "forecasts": [{ "index", "mean", "quantiles": [per level, every step] }], "usage": { "series", "observations" } }`.
The series go through `ForecastSeriesBatchAsync`; with `covariates` (`[{ "name", "history", "future" }]`) or `"joint": true` they are the targets of one
`TimeSeriesForecastRequest`. Register forecasters with `services.AddSharplightTimeSeriesForecaster(forecaster, name)` (limits in `TimeSeriesApiOptions`), or serve the
host's task models (`SharplightServerOptions.ServeHostModels`; `sharplight serve --model bolt=PATH,task=time-series` turns it on; with a per-request resolver
whose context has aliases, `SharplightRequestContext.Models`, the `model` field is an alias of a host model and other names are not served, as for every
host task model endpoint); `MapSharplightServer()` maps the
endpoint (`SharplightEndpointOptions.TimeSeries`).

```csharp
using var forecaster = provider.GetRequiredService<TaskClientProvider>().Create<ITimeSeriesForecaster>(model);
var table = TimeSeriesTable.Load("sales.csv");
TimeSeriesForecast forecast = await forecaster.ForecastSeriesAsync(table.Column("sales").Values, new TimeSeriesForecastOptions { Horizon = 48 });
IReadOnlyList<float> median = forecast.Quantile(0.5f), low = forecast.Quantile(0.1f), high = forecast.Quantile(0.9f);

// Chronos-2: a target with a past-only covariate and a known-future one (its 48 values over the horizon set the horizon).
var joint = await forecaster.ForecastAsync(new TimeSeriesForecastRequest
{
    Targets = [table.Column("sales").Values],
    Covariates =
    [
        new TimeSeriesCovariate { Name = "visits", History = table.Column("visits").Values },
        new TimeSeriesCovariate { Name = "promo", History = promoHistory, Future = promoPlan },
    ],
});
TimeSeriesForecast sales = joint.Targets[0];
```

### Biological sequences

`bio-sequence` models are protein (and later nucleotide) language models (`Sharplight.Bio.IBioSequenceModel`, `services.AddBioSequenceModel(...)`): ESM-2
(Hugging Face `esm` with rotary positions: `EsmForMaskedLM` / `EsmModel`) imports onto the canonical decoder as a bidirectional encoder (pre-norm layer
norms, rotary over the whole head, plain GELU MLP, final layer norm), keeps its masked-LM head as `mlm_head.*` and marks itself with
`bio.alphabet` (`CanonicalKeys.BioSequenceAlphabet`), which adds the packed-sequence graph `predict_masked` (`WellKnown.PredictMaskedGraph`: per token the
masked-LM logits followed by the final hidden state). ESM's token dropout (mask-token embeddings zeroed, all embeddings scaled by 0.88 / (1 − the
sequence's mask share)) is part of the graph (`decoder.token_dropout.*`, `MaskedTokenDropout`). Its `EsmTokenizer` (vocab.txt only) becomes the tokenizer
model `greedy` (leftmost-longest match over the vocabulary, whitespace dropped). The client reads three things from one pass:

- `EmbedAsync(sequences, options)`: the mean final hidden state over the residue tokens (special tokens left out), optionally one vector per residue
  (`IncludeResidues`). The result owns pooled buffers (`using var`).
- `PredictAsync(sequence)`: log-probabilities over `Vocabulary` at every residue position; write `MaskToken` (`<mask>`) where a residue is unknown.
  `MostLikelySequence()` fills them in.
- `ScoreVariantsAsync(sequence, ["K2R", "A4G:Y5F"], options)`: zero-shot variant effects, Σ log p(mutant) − log p(wild type) per substitution
  (`BioVariantScoring.MaskedMarginal`, one pass per substituted position with it masked, the default; `WildTypeMarginal`, one pass).

DNA language models (#1829) use the same client with `Alphabet` "dna": the Nucleotide Transformer v2 (ESM with a SwiGLU MLP, 6-mer `EsmTokenizer`
vocabulary: whole 6-mers left to right, single nucleotides for the tail and around `N`, no end token), DNABERT-2 (MosaicBERT on the canonical encoder:
ALiBi, GeGLU, BPE) and DNABERT (BERT over overlapping k-mers, `bio.kmer`: a plain sequence is written as its overlapping k-mers separated by spaces; text
that already has spaces is tokenized as it is, e.g. with `[MASK]` in place of k-mers). Their positions are tokens (k-mers / BPE pieces), not nucleotides:
residue vectors and prediction rows are per token, `MostLikelySequence()` joins the most likely pieces (overlapping k-mers: one letter each), and
`ScoreVariantsAsync` throws `ArgumentException`. The alphabet comes from the vocabulary (`bio.alphabet`, set by the importer when every
non-special entry is made of A / C / G / T (or U) / N).

The text embedder (`ITextEmbedder`) also serves these models (mean over all rows, specials included). Hosts detect the kind from the graph
(`TaskKindClients.DetectTaskKind`).

HTTP (#1832; Sharplight.AspNetCore `BioSequenceApi`, no OpenAI convention exists) for the host's `bio-sequence` models
(`SharplightServerOptions.ServeHostModels`; `sharplight serve --model esm=PATH,task=bio-sequence` turns it on; aliases as for every host task model endpoint):

- `POST /v1/bio/embeddings` `{ "model", "sequences": [...] (or one string), "residues": false }` →
  `{ "object": "list", "model", "data": [{ "object": "bio.embedding", "index", "embedding": [...], "residues": [[...], ...] }], "usage": { "tokens" } }`
  (`residues` only when asked for; tokens = residue tokens, special tokens left out).
- `POST /v1/bio/predict` `{ "model", "sequence", "top_k": 5, "all_positions": false }` → `{ "object": "bio.prediction", "model", "sequence": the
  filled sequence (`MostLikelySequence`), "positions": [{ "position" (1-based), "residue" (the input token, `<mask>` where masked), "masked",
  "top": [{ "residue", "probability", "logprob" }] }], "usage": { "tokens" } }`. Only the masked positions are listed unless the sequence has no mask
  token or `all_positions` is true; the candidates are the residue letters (single-letter vocabulary entries).
- `POST /v1/bio/variants` `{ "model", "sequence", "variants": ["K2R", "A4G:Y5F"], "method": "masked_marginal" | "wild_type_marginal" }` →
  `{ "object": "bio.variants", "model", "method", "scores": [{ "index", "variant", "score" }], "usage": { "tokens", "variants" } }`.
- `POST /v1/bio/contacts` (#1847) `{ "model", "sequence", "map": true, "top": 0, "min_separation": 6 }` → `{ "object": "bio.contacts", "model",
  "length": L, "contacts": [[L floats], ... L rows] (row i = residue i, symmetric), "top": [{ "i", "j" (1-based, i < j), "probability" }],
  "usage": { "tokens": L } }` — `PredictContactsAsync` of a model with a contact head (`PredictsContacts`: ESM-2, ESM-1b; others get a 400 with
  `param` "model"). `top` = K lists the K most likely pairs with j − i ≥ `min_separation` (6 is the usual contact-precision convention), most likely
  first; `"map": false` leaves the L × L map out (then `top` must be > 0). The first call compiles the contact graph; the host part costs
  layers · heads · L² · D multiply-adds (ESM-2 650M, 300 residues: ~4 GFLOP).
- `POST /v1/bio/likelihood` (#1865) `{ "model", "sequences": [...] (or one string) }` → `{ "object": "bio.likelihood", "model", "data": [{ "index",
  "log_likelihood", "mean_log_likelihood", "scored_tokens" }], "usage": { "tokens" } }` — `ScoreSequencesAsync` of a causal model (`IsCausal`: Evo 1,
  `sharplight serve --model evo=PATH,task=bio-sequence`): Σ log p(token | the tokens before it) over every token but the first (natural log), its mean
  and the tokens scored; usage counts every token (scored + 1 per sequence). Masked language models get a 400 (`param` "model"), and causal models
  get a 400 on `/v1/bio/predict` and `/v1/bio/contacts` (no masked-LM or contact head); their `/v1/bio/variants` default is `log_likelihood_ratio`.
- `POST /v1/bio/structure` (#1871) `{ "model", "sequence", "recycles": null, "pae": false }` → `{ "object": "bio.structure", "model", "length": L,
  "sequence" (upper case, whitespace removed), "recycles" (as run: the model's `DefaultRecycles` when null), "pdb": PDB text (`ProteinStructure.ToPdb()`,
  chain A, pLDDT as B-factor), "mean_plddt", "ptm", "plddt": [L floats, 0-100: each residue's Cα], "pae": [[L floats], ... L rows] (Å; row i = aligned on
  residue i; only with `"pae": true`), "usage": { "tokens": L } }` — a host `protein-structure` model (`IProteinStructurePredictor`, ESMFold;
  `sharplight serve --model esmfold=PATH,task=protein-structure`). Folding runs on the host CPU after the language model, cubic in L (ESMFold on the
  CPU: ~2 s per trunk pass at 72 residues, ~13 s at 256; `recycles` + 1 passes), so `BioSequenceApiOptions.MaxStructureResidues` (1022) and
  `MaxRecycles` (12) bound a request; longer sequences are 400 `context_length_exceeded`. A client that disconnects cancels the fold between trunk blocks.

Malformed variants, wild-type letters that differ from the sequence and too long sequences (`code` "context_length_exceeded") are 400 errors. Limits (sequences per embeddings / likelihood request, variants,
`top_k`, contact pairs `MaxTopContacts`, structure residues `MaxStructureResidues` and `MaxRecycles`, body size) are `BioSequenceApiOptions` (register an instance); `SharplightEndpointOptions.Bio` switches the endpoints off. Usage records name
them `bio.embeddings`, `bio.predict`, `bio.variants`, `bio.contacts`, `bio.likelihood` and `bio.structure`. `/v1/embeddings` does not take `bio-sequence` models: they are `TaskModel` models, not
`Embedding` ones (host the checkpoint as an `embedding` model to get `ITextEmbedder`'s mean over all rows there).

```csharp
services.AddBioSequenceModel(o => { o.ModelPath = "facebook/esm2_t33_650M_UR50D"; o.Devices = [slot]; });
var esm = provider.GetRequiredService<IBioSequenceModel>();
using var embeddings = await esm.EmbedAsync(["MKTAYIAKQRQISFVKSHFSRQ"]);
ReadOnlyMemory<float> vector = embeddings.Embeddings[0].Vector;
using var prediction = await esm.PredictAsync("MKTAYIAK" + esm.MaskToken + "QRQISFVKSHFSRQ");
string filled = prediction.MostLikelySequence();
IReadOnlyList<BioVariantScore> scores = await esm.ScoreVariantsAsync("MKTAYIAKQRQISFVKSHFSRQ", ["K2R", "A4G:Y5F"]);
```

`protein-structure` models predict a protein's 3D structure from its sequence (`Sharplight.Bio.IProteinStructurePredictor`,
`services.AddProteinStructurePredictor(...)`, #1851). ESMFold (`facebook/esmfold_v1`) runs its ESM-2 3B language model as the graph
`predict_structure` (`WellKnown.PredictStructureGraph`: the softmax-weighted mix of every layer's hidden state through `esm_s_mlp`). The folding
trunk (48 blocks over an [L, L, 128] pair representation), the structure module (invariant point attention, 8 shared blocks) and the pLDDT /
pTM heads run in f32: on a GPU as one graph per padded length (everything but the pLDDT head and the recycling distogram bins; ~0.06 s per pass
at 72 residues, 1.5 s at 512 on an RTX 4090), on the CPU as host code (about 2 s per pass at 72 residues and 13 s at 256 on a 16-core CPU).
The default is 4 passes (3 recycles). The result holds atom37 coordinates and mask, per-atom and mean pLDDT (0-100), pTM and the predicted aligned error.
`ToPdb()` writes PDB ATOM records with the pLDDT as B-factor.

```csharp
services.AddProteinStructurePredictor(o => { o.ModelPath = "facebook/esmfold_v1"; });
var folder = provider.GetRequiredService<IProteinStructurePredictor>();
using var structure = await folder.PredictStructureAsync("MKTAYIAKQRQISFVKSHFSRQ", new ProteinStructureOptions { Recycles = 3 });
File.WriteAllText("prediction.pdb", structure.ToPdb());
Console.WriteLine($"pLDDT {structure.MeanPlddt:F1}, pTM {structure.Ptm:F3}");
```

### Video enhancement

Video restoration and super-resolution models are of kind `video-enhancement` with the client `IVideoEnhancer`: the frames of a clip
(or one image) in, restored and usually enlarged frames out, one per input frame. The kind and its types are model-agnostic and live in
Core (`Sharplight.VideoEnhancement`); implementations are architectures. SeedVR2 (3B and 7B, one-step restoration DiT with a
causal video VAE) is the first: `Sharplight.Import.SeedVr` reads its checkpoints, Core's `Sharplight.Architectures` builds the graphs and
registers the client (`services.AddSeedVrImporter().AddSharplightArchitectures()`; `AddSharplight()` includes both).

```csharp
var services = new ServiceCollection()
    .AddSharplight()
    .AddVideoEnhancer(o => { o.ModelPath = "SeedVR2-3B"; o.Devices = [slot]; });   // seedvr2_ema_3b.pth, ema_vae.pth, pos_emb.pt
await using var provider = services.BuildServiceProvider();
var enhancer = provider.GetRequiredService<IVideoEnhancer>();

var clip = await provider.GetRequiredService<VideoDecoderCatalog>().ReadClipAsync("input-480p.mp4");
var options = new VideoEnhancementOptions { Height = 1080, FramesPerBatch = 33, Seed = 7 };
await foreach (var update in enhancer.EnhanceStreamingAsync(VideoEnhancementRequest.FromClip(clip), options))
{
    Console.Write($"\r{update.Phase} batch {update.Step + 1}/{update.TotalSteps}");   // update.Preview: a finished batch as a VideoClip
    if (update.Result is { } result)
    {
        await provider.GetRequiredService<VideoEncoderCatalog>().SaveAsync(result.Video, "output-1080p.mp4");
    }
}

RgbImage still = await enhancer.EnhanceImageAsync(ImageCodec.Read("photo.png"), new VideoEnhancementOptions { Scale = 2 });
```

- Options (`VideoEnhancementOptions`): `Width` / `Height` (one of them keeps the input's aspect ratio) or `Scale` (default: the model's, 2);
  the result has exactly that size (the network runs on the next multiple of its size step, 16 for SeedVR2, with edge padding that is
  cropped off). `FramesPerBatch`: frames restored together (default 0, the whole clip; a batch is padded to 1 + 4k frames with copies of
  its last frame, as the official script does); smaller batches bound memory for long clips. `ColorCorrection`: `Wavelet` (default: the
  output's high frequencies over the input's low frequencies), `AdaIn` (per-frame channel mean and deviation) or `None`. `Seed`, and for
  reproducing another implementation's run exactly the explicit `InitialNoise` and `EncoderNoise` (the encoder's latent sample).
- `IVideoEnhancer.Defaults` (`VideoEnhancementDefaults`) reports the default scale, colour correction and frames per batch,
  `IVideoEnhancer.Capabilities` (`VideoEnhancementCapabilities`) the size and frame multiples. The result (`VideoEnhancementResult`) holds the
  frames as a `VideoClip` (`Video`) and the seed.
- Stages: all batches are encoded first, then restored, then decoded. Compiled graphs stay for later requests; when the device runs out of
  memory they are released and the graph compiled again from the cached kernels, so only one network's weights and activations need to
  fit at a time.
- `sharplight-enhance-video` (samples/Sharplight.EnhanceVideo) enhances a video file or a PNG:
  `sharplight-enhance-video -m SeedVR2-3B -i input.mp4 -H 1080 -b 33 -o output.mp4`.

## 1. Load a model (text generation)

The rest of this page covers text generation in depth: `LlmModel` and the serving stack around it. A model of every kind is loaded the
same way, `TaskModel.Load(loader, options)` (the path in `options.ModelPath`): it reads the file and builds the compute graphs.
`LlmModel` is the text-generation view of the loaded `TaskModel` (`new LlmModel(model)`; disposing the view disposes the model unless it
was created with `leaveOpen: true`). Nothing is compiled or uploaded to a device until you create a session, a batch decoder or a vision
encoder from the model. Dispose the model after everything created from it. `TaskLoadOptions.Devices` may be empty for a model that is
only inspected or sized; a model of which only the start of the files is there (a partial download) is loaded from
`loader.OpenHeader(path)` with `TaskModel.Load(loader, sources, options)` and can be sized (`EstimateFootprint`) but not run.

```csharp
var load = new LlmLoadOptions { ModelPath = "qwen3-4b-q4_k_m.gguf", Devices = [slot] };
using var model = new LlmModel(TaskModel.Load(loader, load));   // loader: the container's ModelLoader
Console.WriteLine(model.Definition.Name);        // architecture, weights, metadata
string? template = model.ChatTemplate;           // the model's Jinja chat template, if it has one
```

`LlmLoadOptions` controls the devices (several devices split the layers; a CPU `Fallback` takes what does not fit), the context
length, the maximum rows per forward pass (`MaxBatchTokens`), disabled device features and auxiliary files such as a vision
projector (`Auxiliary = { [AuxiliaryRoles.Mmproj] = path }`). It extends `TaskLoadOptions` (the settings every model kind shares) and
has settable properties, so it binds from configuration like every options class.

## 2. Generate

One sequence at a time: `LlmModel.CreateTextGenerator()` returns an `ITextGenerator` (the text-generation task client, also resolved from
the container with `services.AddTextGenerator(...)`). Each call starts from an empty context. The low-level single-sequence types
behind it (`InferenceSession` with its raw logits, `Generator`) are internal since #1093.

```csharp
using var generator = model.CreateTextGenerator();
var options = new TextGenerationOptions
{
    MaxTokens = 128,
    Sampling = new SamplingOptions { Temperature = 0.7f, TopP = 0.95f, Seed = 42 },   // defaults: the model's distribution; SamplingOptions.Greedy = arg-max
    StopStrings = ["\n\n"],
};
await foreach (var token in generator.GenerateStreamingAsync("The capital of France is", options))
{
    Console.Write(token.Text);
}

var result = await generator.GenerateAsync("The capital of France is", options);
Console.WriteLine($"{result.Stats?.DecodeTokensPerSecond:F1} tok/s");
```

Images and audio go through the engine and the chat layer (section 3): `LlmModel.CreateEngine` loads the vision and audio towers with the
decoder (`ChatModelOptions.RgbImage` / `AudioInput`), and `ModelService` takes image and audio parts in chat messages.

## 3. Serve many requests: the engine

An engine (`IGenerationEngine`, #1946) admits requests from any thread, runs them on the model and streams results. Use it
instead of a text generator whenever more than one caller is involved. `LlmModel.CreateEngine(ChatModelOptions)` builds the engine of
`ChatModelOptions.Engine` (an `IGenerationEngineFactory`; null = `SequentialEngineFactory.Default`); it is the same engine a hosted chat
model serves. The open packages' engine is sequential: each request runs alone on a session of the model with its own sampling, further
requests wait in a bounded FIFO queue (`MaxQueue`; past it `QueueFullException`, HTTP 429), `MaxConcurrentRequests` > 1 runs that many
independent sessions (each its own KV cache) side by side, never merged into one step. A session keeps its context for the next turn
(a request runs on the idle session whose context holds most of its prompt, so a conversation or a warmed-up prefix is found again with
several sessions, #2320; the session keeps the start the prompt shares with its context and drops the rest, #2345: the next turn, the
same prompt again, another conversation with the same system message; models with recurrent state reuse a context only when the prompt
continues all of it, docs/kv-cache.md section 1), decodes one token per step and keeps output constraints.
`GenerationRequest.PromptOnly` computes a prompt into a session without generating (what `ModelService.WarmUpAsync` submits).
Continuous batching (one forward pass over many sequences, the paged KV cache with cross-request prefix sharing, chunked-prefill
scheduling, micro-batches) and speculative decoding (draft heads, n-gram drafts) are Sharplight Server features (#1947); they are not in
the open packages. The open packages keep the pieces a batching engine is built from (the multi-sequence graph transforms, paged-attention
ops, `IBatchDecoder`, `LlmModel.PlanBatchDecoder` / `PlanDraftHead`, `MultiSequenceCompilation.Compile`, `PagedKvLayout`; see
[Extension points for a batching engine](#extension-points-for-a-batching-engine)). Dispose the engine before the model.

```csharp
using var engine = model.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 1 });

var request = new GenerationRequest
{
    PromptTokens = model.Tokenizer.Encode("Once upon a time", addSpecial: true, parseSpecial: false),
    MaxTokens = 64,
    StopStrings = ["."],
    Timeout = TimeSpan.FromSeconds(30),
};
await foreach (var chunk in engine.GenerateStreamingAsync(request))   // or engine.Submit(request) for a handle
{
    Console.Write(chunk.Text);               // the last chunk carries Finish and Usage
}

var snapshot = engine.GetMetrics();          // queue depth, running requests, TTFT / inter-token histograms, tokens held by the sessions
```

Admission failures are exceptions with a machine-readable `Code` (`QueueFullException`, `PromptTooLongException`,
`EngineStoppedException`, all deriving from `EngineException`). `DrainAsync` stops admission and waits for running requests.

A request that fails ends with `FinishReason.Error` and the exception in `GenerationChunk.Failure` / `GenerationResult.Failure` (also
`ChatEvent.Failure`, `ChatChoice.Failure`; its `Message` is the error text). Failed work on a device is a
`DeviceExecutionException` (the device stays usable; the engine drops cached contexts and keeps serving) or a `DeviceLostException`
(#668: Vulkan `VK_ERROR_DEVICE_LOST` from any device call, a Metal command buffer whose device was removed or whose GPU access was revoked,
CUDA results that leave the context unusable: 46, 214, 700, 702, 714-719, 999). After a loss every running and waiting request ends with it,
`IGenerationEngine.DeviceLost` is set, `Submit` throws it, and the engine serves nothing any more: dispose the model, retire the device
(`DevicePool.Retire(lost.ComputeDevice)`, so the next open creates a new one; a CUDA reopen resets the primary context) and load again.
`ModelHost` does that by itself (see hosting.md, "Devices and placement"); `ServingChatClient` rethrows the loss, HTTP answers 503
(`device_lost` when the request was rejected).

On top of the engine, `ModelService` is the chat layer: it renders messages and tools through the chat template, parses
reasoning blocks and tool calls out of the output (`ToolCallFormats`, picked from the chat template: Hermes / Qwen `<tool_call>`,
Mistral `[TOOL_CALLS]`, Llama 3 `<|python_tag|>`, Gemma 4 `<|tool_call>call:name{...}<tool_call|>` with arguments in Gemma 4's
own notation, converted to JSON, Phi-4-mini `<|tool_call|>[{...}, ...]<|/tool_call|>`) and returns typed events. Templates that
declare tools from the system message's `tools` field instead of the `tools` variable (Phi-4-mini: `<|tool|>{{ message['tools'] }}<|/tool|>`)
get the function declarations as a JSON list there (`ChatTemplate.Render`; a system message with empty content in front when there is none). Gemma 4 may start a call inside its open thought
channel: the call's start marker then ends the reasoning (`ReasoningMarkers.EndsAtToolCall`).

```csharp
var service = new ModelService(engine, new ModelServiceOptions { ModelName = "qwen3" });   // the model's chat template comes with the engine
var result = await service.Submit(new ChatRequest
{
    Messages = [new ChatTurn("system", "Answer briefly."), new ChatTurn("user", "Name three primary colours.")],
    MaxTokens = 128,
}).CompleteAsync();
Console.WriteLine(result.Choices[0].Text);             // also .Reasoning, .ToolCalls, .Usage
```

The three request types (`GenerationRequest` for tokens, `ChatRequest`, `CompletionRequest`) derive from `GenerationRequestBase`, which
holds what they share with one name and one default each (#1082): `Sampling` (one `SamplingOptions` record for every generation path:
temperature, top-k / top-p / min-p, repetition / presence / frequency penalties, logit bias, seed; the defaults leave the model's
distribution as it is, `SamplingOptions.Greedy` is arg-max), `StopStrings`, `StopTokenIds`, `StopAtEog` (false = OpenAI `ignore_eos`),
`MinTokens`, `SkipSpecialTokens` (true everywhere, also on `TextGenerationOptions`), `Priority`, `Tenant`, `CachePartition`, `CacheSalt`,
`Timeout`, `QueueTimeout`, `Logprobs` / `TopLogprobs` and `TextDiffusion`. Chat controls: `ToolChoice` (`ToolChoice.Auto` / `None` /
`Required` / `Function("name")`), `Reasoning` (`ChatReasoning.On` / `Off` / `WithEffort("high")`: the template's `enable_thinking` and the
effort of models that steer by it; null = the model's default; `.WithMaxTokens(n)` a reasoning budget, see below) and `ResponseFormat` (`OutputFormat.JsonObject` is JSON mode;
`WithPromptHint(false)` keeps its instruction out of the prompt). Results: one `FinishReason` (with `ToolCalls` for chat), `Text` for
generated text on `GenerationChunk` / `GenerationResult` / `ChatEvent` / `ChatChoice`, `Failure` (the exception) for errors, and
`TokenLogprob(Id, Text, ...)` like `GeneratedToken(Id, Text)`. `IGenerationEngine.Submit` / `ModelService.Submit` return handles,
`engine.GenerateStreamingAsync` streams.

Reasoning budget (#2642): `ChatReasoning.MaxTokens` (`ChatReasoning.On.WithMaxTokens(512)`) caps the reasoning block. When the model has
written that many tokens inside it, the engine writes the template's end marker (`</think>`, Gemma 4's `<channel|>`) in its place, so the
answer starts; the model's own end marker before the budget ends the block as usual. With a budget, `ChatRequest.MaxTokens` (or
`ModelServiceOptions.DefaultMaxTokens`) counts the answer: the constraint counts the tokens after the end marker and ends the output with
finish reason `Length` at the answer limit however much of the budget the block used (#2668: a block that ends early, or none, leaves its
unused budget to nobody; `IConstraintMatcher.IsAtLengthLimit` tells an engine to report `Length`), and the engine's limit is budget + marker
tokens + answer limit. `ChatReasoning.AnswerTakesUnusedBudget` (Anthropic messages) instead gives the unused budget to the answer. Usage counts reasoning and
answer together in `CompletionTokens`; the reasoning part, markers included, is `GenerationUsage.ReasoningTokens` (#2648; OpenAI
`usage.completion_tokens_details.reasoning_tokens`, Responses `usage.output_tokens_details.reasoning_tokens`, MEAI
`UsageDetails.ReasoningTokenCount`; Anthropic messages have no such field). It is enforced as an output constraint (`ReasoningBudgetConstraint`, wrapping a response format's or
strict tools' grammar), so it works on any engine that honours `GenerationRequest.Constraint`, but such a request samples on the CPU like
other constrained requests. Templates with reasoning markers only (`ReasoningMarkers`, also models that steer by effort, Raon-1); Harmony
models (gpt-oss) and templates without a reasoning block ignore it. HTTP: chat completions `reasoning: {"max_tokens": n}` (OpenRouter's shape,
also `reasoning.effort` / `reasoning.enabled`; `max_tokens` / `max_completion_tokens` then count the answer), Responses `reasoning.max_tokens`
(`max_output_tokens` counts the answer), Anthropic messages `thinking: {"type": "enabled", "budget_tokens": n}` (Anthropic's `max_tokens`
bounds both and must exceed the budget; the answer gets the rest, also what the thinking leaves of its budget). `Sharplight.Extensions.AI`: the `ServingChatClient.ReasoningMaxTokensProperty`
(`"sharplight.reasoning_max_tokens"`) additional property of `ChatOptions` (`MaxOutputTokens` then counts the answer; `SharplightChatClient`
does not apply it).

A budget that keeps the template's default thinking (#2652): `ChatReasoning.Default` (`Enabled` null: `enable_thinking` is not set, the model's
default effort) with `.WithMaxTokens(n)` caps the reasoning of a template that thinks by default and turns thinking on for none. The engine
applies it when the prompt opens the reasoning block or when rendering it with `enable_thinking` on gives the same prompt (Qwen3, which opens
`<think>` itself; a template that does not read the flag): the constraint then counts from the model's own start marker. A template that adds
a thinking switch only when asked (Gemma 4's `<|think|>`) keeps thinking off, no marker is forced and the request's `MaxTokens` stays the
whole limit. This is what a budget alone means on every API: chat completions `reasoning: {"max_tokens": n}` without `effort` / `enabled` /
`enable_thinking`, Responses `reasoning.max_tokens` without an effort, and `ReasoningMaxTokensProperty` without `ChatOptions.Reasoning` or a
`DefaultReasoning` (before #2652 these turned thinking on). Explicit thinking (`ChatReasoning.On`, an effort, `reasoning.enabled: true`) still
applies the budget whatever the default.

### Scheduling

The sequential engine takes queued requests in arrival order (`Priority` and `Tenant` fair share are Sharplight Server features) and
feeds a prompt in chunks of the decoder's batch size. A cancelled request (token or client disconnect) frees its session at the next
step boundary, a queued one leaves the queue. `MinTokens` suppresses end-of-
generation and stop tokens until reached; `StopAtEog = false` generates through them (benchmarks).
A chat request whose last message is a tool result (and is not continued) gets `MinTokens` of at least 1 (#2639): the answer after a tool
result never ends before its first token. End-of-generation tokens are the declared EOS ids plus llama.cpp's well-known end names
(`<eos>`, `<turn|>`, `<|im_end|>`, ...) also when a GGUF types them normal, except a normal `</s>` (HTML text in Gemma 4's vocabulary).

### Structured outputs

A request can carry an `IOutputConstraint`; the engine asks it for the allowed tokens before every sample, masks the logits
(a packed `TokenMask` bitset, so a GPU sampler can take the same mask as an input) and reports the chosen token back.
`GrammarConstraint` implements it for a byte-level context-free `Grammar` built from GBNF (the llama.cpp format), a regular
expression or a JSON schema. Masks are computed by walking a precompiled vocabulary trie of the tokenizer in step with the
grammar; per-stack-top results are cached and shared between requests, so a JSON string body costs a few hundred
microseconds after its first use (151k-token Qwen3 vocabulary).

```csharp
var schema = """{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}""";
var constraint = new GrammarConstraint(Grammar.FromJsonSchema(schema), model.Tokenizer);   // reuse across requests
var request = new GenerationRequest { PromptTokens = prompt, MaxTokens = 200, Constraint = constraint };
```

The chat layer does this for you: `ChatRequest.ResponseFormat = OutputFormat.JsonSchema(schema)` (also `JsonObject`,
`Regex`, `Gbnf`, `Choice`) constrains the answer while a reasoning block before it stays free, and tool calls are constrained
to the model's tool-call syntax and each tool's parameter schema when the call is forced (`ToolChoiceMode.Required` /
`Function`) or the tool is `Strict` (then the grammar starts at the call marker, plain answers stay free). Supported
JSON-schema subset: see `JsonSchemaCompiler` (types, properties/required in order, enums/consts, anyOf/oneOf/allOf, local
`$ref` incl. recursion, array bounds, string lengths, patterns, common formats). Gemma 4's arguments follow the same schema in its
notation (`Gemma4ArgumentGrammar`: members sorted by lower-case name as its template writes them, required / optional, types, enums,
anyOf / oneOf, local `$ref`, array items; bounds and patterns are not enforced).

### Speculative decoding

Speculative decoding (MTP / NextN draft heads, n-gram prompt lookup, EAGLE-3 / DFlash drafters) is a Sharplight Server feature (#1947).
The open engine decodes one token per step: `ChatModelOptions.NgramDraftTokens` / `MtpDraftTokens` / `DraftMinConfidence`, the hosting
keys of the same names and the CLI's `--speculate-ngram` / `--speculate-mtp` / `--draft` are gone (see docs/migration.d/1947.md). The
open code keeps what a speculating engine needs from the model: `LlmModel.PlanDraftHead` (a `DraftHeadPlan`: the draft graph and its
sizes), `LlmModel.PlanBatchDecoder` (with draft rows and rollback), the row-invariant verification lowering
(`CompileOptions.RowInvariantRows`, `WellKnown.RowInvariantStepSymbol`, #794), `Graph.RecurrentRollback` / `RecurrentSnapshots` for models
with recurrent state, and `IBatchDecoder.CaptureHiddenStates` / `MaxSpeculativeRows`. `LlmModel.EstimateFootprint(..., draftTokens, ...)`
still counts the rollback states and verification rows of a decoder planned with them.

### Extension points for a batching engine

A scheduler that merges many requests into one forward pass lives outside the open packages (Sharplight Server, a separate repository).
It is built on these public types, which stay in `Sharplight.Core` and follow the same API rules as the rest:

- Planning and compiling: `LlmModel.PlanBatchDecoder` (a `MultiSequenceDecoderSpec`: slots, step rows, paged pool and window sizing),
  `LlmModel.PlanDraftHead`, `MultiSequenceCompilation.Compile`, `PagedKvLayout` (block and window-pool sizing).
- The decoder contract: `IBatchDecoder`, `SequenceInput`, and the graph helpers `MultiSequence`, `RecurrentRollback`,
  `RecurrentSnapshots`, `SamplingHead`.
- Request state and shared rules: `EngineSequence`, `EngineSlot`, `EngineMetrics` (recorders), `RequestSampler`, `StopStringFilter`,
  `PromptLayout`, `RequestAdmission`, `SequenceSampling`, `ChatEngineBuilder`, and the `FeatureToggles` readers.
- Streaming: an engine sets `GenerationChunk.TokenCount` on each chunk it writes (the tokens committed since the previous chunk,
  `EngineSequence.Generated - EngineSequence.Streamed`; the final chunk carries the rest), so a request's counts add up to
  `CompletionTokens`. The chat layer counts reasoning tokens from them (#2648); without counts it falls back to one token per text chunk.

The open sequential engine uses the same request checks and sampling (`RequestAdmission`, `SequenceSampling`), so both engines answer a
request the same way.

### Weight sharing between compiled models

Compiled models of the same `ModelSource` use one device buffer per weight (a `SharedWeights` registry, passed in
`CompileOptions.SharedWeights`; public again since #1948): buffers are keyed by device, weight source, type, size and the provider's
layout (repack), reference counted, filled by the first holder and freed with the last. Providers opt in through
`IComputeDevice.SharesWeights` (CPU and Vulkan do); placement does not count weights already resident. `LlmModel` passes its
registry to every decoder and draft head it compiles.

### Profiling compiled segments

The GPU providers' segments (internal since #1096) implement `IProfiledSegment` (`Sharplight.Runtime`), the provider-neutral view
benchmarks use: `compiled.Segments.OfType<IProfiledSegment>()`, then `Profile = true` (per-launch timestamps, synchronous),
`ProfileData` / `ProfileReport(top)`, `ResetProfile()`, `LastGpuMs` (GPU time of the last non-profiled run), `Stats(tokens)`
(launches and barriers per run) and `Schedule(tokens)` (launch order with barriers; Vulkan only). Diagnostics only: the keys and
the report format are not stable.

### Several machines

Multi-node pipeline-parallel inference (segment workers on other machines) is a Sharplight Server feature (#1948).

### Extension points for remote segments

An execution provider whose devices run in other processes (Sharplight Server's segment workers) is built on these public members of
`Sharplight.Core`:

- `DeviceInfo.IsRemote`: the provider marks its devices as running in another process; schedulers treat each such device as a stage that
  runs concurrently with the others. Core and placement know no provider by name.
- `SegmentCodec` (`Sharplight.Package`): `Write` / `WriteNode` serialize a placed segment, `Read` rebuilds it as a graph against the
  reader's copy of the model, `ResolveSplitWeight` / `ResolveMergedWeight` resolve the weights placement derives (row pieces, merged
  products), `WithSubgraphs` lists a graph's subgraphs, `IsView` tells cheap-to-read weight views. Both sides must run the same build.
- `SharedWeights` with `CompileOptions.SharedWeights` (one device buffer per weight across the segments a worker compiles) and
  `ExpertStore.Create` with `CompileOptions.DiskExperts` (routed experts left on disk).
- `FeatureToggles.Normalize` (canonical toggle names, for toggles a coordinator forwards to its workers).

### Several models

`ModelHost` registers models by name, loads them on first use within the device memory budget, evicts the least recently used
idle model when memory is short, unloads idle ones after a timeout and hands out leases so a model in use is never unloaded.

```csharp
using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 2L << 30, IdleTimeout = TimeSpan.FromMinutes(10) });
host.Register(new ModelRegistration
{
    Name = "qwen3-4b",
    Loader = new LlmChatModelLoader(loader, "qwen3-4b", "qwen3-4b-q4_k_m.gguf", load, new ChatModelOptions { MaxConcurrentRequests = 2 }),
});

using var lease = await host.AcquireAsync("qwen3-4b");            // loads if needed
var chat = lease.As<IChatModel>().Service;
```

## 4. Serve over HTTP

`Sharplight.AspNetCore` maps OpenAI-compatible (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/models`) and Anthropic-compatible
(`/v1/messages`, `/v1/messages/count_tokens`) endpoints, `/v1/embeddings` and `/v1/rerank` for registered retrieval models, `/v1/audio/transcriptions` and `/v1/audio/translations` for
registered speech recognizers (`services.AddSharplightSpeechRecognizer(name: "whisper-1")` serves the container's `ISpeechRecognizer`; multipart
upload of any format the registered `IAudioFileDecoder` reads (`AddSharplightServer` registers the WAV one), `json`, `text`, `srt`, `vtt` and `verbose_json` responses (its `tokens` array is always empty); `timestamp_granularities[]=word` adds `words` to `verbose_json`, and
`temperature` 0 (the default) decodes greedily with the temperature fallback, as OpenAI documents it),
`/health` (summary), `/health/live` and `/health/ready` (probes; ready answers 200 only while a model is resident, 503 while draining, loading or with every model unloaded; all three answer 503
`restart_required` after a device loss the driver keeps for the process, #744; see
[hosting.md](hosting.md#readiness)), `/metrics`
(Prometheus, per model: queue depth, running requests, sessions, throughput, request / token counters, TTFT, inter-token, queue-wait and request-duration
histograms, steps and step time; the KV gauges count the tokens the sessions hold against `sessions x context`. The batch-size, shared-block and
speculation series are 0 on the sequential engine) and
`/admin/models`. Beyond the standard fields the APIs accept `ignore_eos`, `min_tokens`, `priority`, `user` (the
tenant for usage records; fair-share queueing is a Sharplight Server feature), `response_format` (`json_object`, `json_schema`), strict tools (`tools[].function.strict`), the
vLLM guided-decoding fields (`guided_json`, `guided_regex`, `guided_grammar`, `guided_choice`, `structured_outputs`), vLLM's
`continue_final_message` on `/v1/chat/completions` (#2281: the trailing assistant message is continued, not answered — the prompt ends with
its text, `ChatTemplate.RenderContinuation`, and the response holds the text after it, leading whitespace kept; `ChatRequest.ContinueFinalMessage`,
in the MEAI clients `ChatOptions.AdditionalProperties["continue_final_message"] = true`, `ServingChatClient.ContinueFinalMessageProperty`) and,
on `/v1/messages`, `output_format` and `metadata.user_id`. A full queue answers 429 with `Retry-After`.

Chat media parts on `/v1/chat/completions`: `image_url`, `input_audio` and (#1067) `video_url` as vLLM takes it, `{"type": "video_url",
"video_url": {"url": "data:video/mp4;base64,..."}}` (base64 data URLs only; remote URLs are refused, never fetched). Video files are decoded by
`ModelServiceOptions.VideoDecoder`, which hosting sets to a `ChatVideoDecoder` over the registered `IVideoDecoder` (`AddSharplightVideo()`, part of
`AddSharplight()`: the bundled FFmpeg): frames sampled as qwen-omni-utils does (`ChatVideoSampling`: 2 per second, 4 … 768 frames in multiples of 2,
smart-resized to multiples of 28 within a pixel budget; the clip's rate is the sampled one) and the audio track as mono. Models with audio in
video (Qwen2.5-Omni) hear the track unless the request sets `"use_audio_in_video": false` (also accepted in vLLM's `mm_processor_kwargs`;
`VideoData.UseAudio` per part in .NET).

Image token budgets (#2115): `image_url.detail` (and `input_image.detail` on `/v1/responses`) sets how many tokens an image may become —
`low` (`ModelServiceOptions.LowDetailImageTokens`, 256), `auto` or absent (`ModelServiceOptions.DefaultImageTokens`; unset = the compiled
bound) or `high` (the vision encoder's compiled bound, `LlmLoadOptions.ImageTokens`, default 1,024; `VisionEncoder.MaxImageTokens`); other
values answer 400. Larger images are scaled down to the budget, smaller ones keep their size, and no budget exceeds the compiled bound. In .NET
it is `ImageData.Detail`, or an exact `ImageData.MaxTokens`; the MEAI chat client reads `DataContent.AdditionalProperties["detail"]`
(`ServingChatClient.ImageDetailProperty`, the key Microsoft.Extensions.AI's OpenAI client uses: `"low"` / `"high"` / `"auto"` or an
`ImageDetail`); `ImagePrompts.WithImages(..., imageTokens)` takes the budgets per image. Towers with a fixed image size or tile grid (CogVLM,
PaliGemma, Idefics3, InternVL, MiniCPM-V, LFM2-VL, Llama 4, DeepSeek-OCR views) ignore them.

### OpenAI Responses API

`POST /v1/responses` (#1007) is the OpenAI Responses API over the same chat engine as `/v1/chat/completions` (mapped with the OpenAI API,
`SharplightEndpointOptions.OpenAi`; usage records name it `openai.responses`), so clients that prefer it, such as Codex CLI
(`wire_api = "responses"`, what Studio's *Settings > Coding tools* writes), need no chat wire API:

- `input` is a string (one user message) or an item list: messages (`user`, `assistant`, `system`, `developer` = system; `input_text`,
  `output_text`, `input_image` with an `image_url`), `reasoning` (its `reasoning_text` content, else its summary, is replayed as the next assistant
  turn's reasoning), `function_call` and `function_call_output`. Assistant text, reasoning and function calls in a row form one assistant turn;
  `instructions` and the system / developer messages before the conversation form one system message.
- `tools` (function tools; hosted tools such as `web_search` are left out), `tool_choice` (`auto` / `none` / `required` / `{"type": "function", "name"}`),
  `max_output_tokens`, `temperature`, `top_p` (and the sampling extensions of the chat endpoint), `text.format` (`text`, `json_object`, `json_schema`),
  `reasoning.effort` (the request's thinking, as `reasoning_effort` on chat completions), `reasoning.max_tokens` (a reasoning budget, #2642), `safety_identifier` / `user` (the tenant).
- The answer is a `response` object whose `output` holds a `reasoning` item (the raw reasoning as `reasoning_text`; no summary, no encrypted
  content), a `message` item (`output_text`) and `function_call` items (`call_id` is the chat API's tool-call id). The token limit ends it as
  `status: "incomplete"` with `incomplete_details.reason = "max_output_tokens"`; a failed generation answers with the chat endpoint's error status.
- `stream: true` sends OpenAI's named events, each with a `sequence_number`: `response.created`, `response.in_progress`, per item
  `response.output_item.added` / `.done` with `response.content_part.added` / `.done` and `response.output_text.delta` / `.done` or
  `response.reasoning_text.delta` / `.done`, `response.function_call_arguments.delta` / `.done` (the arguments arrive as one delta), and
  `response.completed`, `response.incomplete` or `response.failed` (with `response.error`) at the end.
- Stateless: no response is stored (`store` is answered as false), so `previous_response_id`, `conversation`, `item_reference` items and
  `background` are refused with 400, and there is no `GET /v1/responses/{id}`. Send the whole conversation in `input`, as Codex does
  (`store: false`).

### Live transcription over HTTP

`/v1/audio/transcriptions` (#958) has two streaming forms beside the plain upload:

- `stream=true` in the multipart upload (json or text `response_format`): server-sent events as OpenAI sends them for a file,
  `data: {"type": "transcript.text.delta", "delta", "start", "end", "words"?}` per segment as the recognizer finishes it
  (`TranscribeStreamingAsync`; the deltas concatenate to the text, the first without its leading space) and then
  `data: {"type": "transcript.text.done", "text", "duration"}`; a failure after the start is an `{"type": "error", "error": {...}}` event.
- `GET` with a WebSocket upgrade: live transcription (`ISpeechRecognizer.TranscribeLiveAsync`, docs/model-support.md section 13 "Live
  transcription"). Query parameters: `model`, `language`, `prompt`, `input_audio_format` (`pcm16` default, `float32`; little-endian mono),
  `input_sample_rate` (default the recognizer's, usually 16000; other rates are resampled), `update_interval` (seconds of new audio per update,
  0.1-30, default 1), `agreement_passes` (1-10, default 2), `max_pending_audio` (seconds, default 24) and `partial_results` (default true).
  Recognizers without a streaming form re-decode the unconfirmed audio once per interval (local agreement), so shorter intervals cost compute.

  | direction | message | meaning |
  |---|---|---|
  | client → server | binary message / `{"type": "input_audio_buffer.append", "audio": <base64 PCM>}` | audio (a sample may be split across messages) |
  | client → server | `{"type": "session.update", "session": {language, prompt, update_interval, agreement_passes, max_pending_audio, partial_results}}` | settings, only before the first audio (answered by `session.updated`) |
  | client → server | `{"type": "input_audio_buffer.end"}` | the input ended: the rest is confirmed, then `transcript.done` |
  | server → client | `{"type": "session.created", "session": {model, sample_rate, input_audio_format, input_sample_rate, settings...}}` | first message |
  | server → client | `{"type": "transcript.partial", "text", "start", "end", "words": [{"word", "start", "end"}], "language", "received"}` | the unconfirmed text after the last final text; replaces the previous partial (empty clears it) |
  | server → client | `{"type": "transcript.final", ...same fields}` | newly confirmed text (keeps its leading space), never changes again |
  | server → client | `{"type": "transcript.done", "text", "language", "end"}` | then the server closes the socket (1000) |
  | server → client | `{"type": "error", "error": {"type", "message", "code"}}` | an invalid client event (the session goes on) or a failure (then close 1011) |

  Times are seconds from the stream's first sample; `received` is the audio received when the update was made (latency = `received` − `end`).
  The event names are our own (`transcript.partial` / `.final`), since OpenAI's Realtime transcription deltas only append while partial text
  here is replaced. A recognizer runs one live transcription at a time: a connection waits for a free one up to
  `AudioApiOptions.LiveTranscriptionQueueTimeout` (default 30 s), then gets 429 `model_busy`; uploads are not gated (the recognizer queues them
  between passes). A hosted `speech-recognition` model has `slots` recognizers (default 1; docs/hosting.md), so it runs that many live
  transcriptions at once, and uploads go to its least busy recognizer. `AudioApiOptions.MaxLiveTranscriptionDuration` ends long sessions' input. Closing the socket before `input_audio_buffer.end`
  abandons the session. Authentication, the `sharplight-realtime` / `sharplight-insecure-api-key.<key>` subprotocols, back-pressure and
  `app.UseWebSockets()` work as on the conversation WebSocket below; the usage record's API name is `openai.audio.transcriptions` for both forms.

### OpenAI Realtime transcription over HTTP

`GET /v1/realtime?intent=transcription` with a WebSocket upgrade (#1773) speaks OpenAI's Realtime API in its transcription form over the same
live transcription, so OpenAI's SDKs and browser samples work unchanged (point their base URL at the server). Both of OpenAI's event shapes are
taken: the GA one (`session.update` with `session.type` `transcription` and `session.audio.input.{format, transcription, turn_detection}`) and
the beta one (`transcription_session.update` with `input_audio_format`, `input_audio_transcription`, `turn_detection`; a client sending the
header `OpenAI-Beta: realtime=v1` gets `transcription_session.created` / `.updated` instead of `session.created` / `.updated`). Settings can
change at any time and apply from the next turn; the input format only before the first audio. Only transcription sessions are served:
another `intent` is 400, another session type an `error` event (spoken conversations are `/v1/audio/conversation`).

- **Model**: the query's `model` (looked up before the upgrade: 404 / 429 `model_busy` as HTTP), else the session's `transcription.model`, else
  the only registered recognizer (OpenAI's model names such as `gpt-4o-transcribe` / `whisper-1` fall back to it). The session holds one live
  transcription of the recognizer for its whole length, like the `/v1/audio/transcriptions` WebSocket.
- **Audio**: `input_audio_buffer.append` with base64 audio (binary messages also work); 16-bit PCM at 24 kHz by default (`audio/pcm` with
  any `rate`, `audio/pcmu` / `audio/pcma` = G.711 mu-law / A-law at 8 kHz; beta `pcm16`, `g711_ulaw`, `g711_alaw`; Sharplight also takes
  `float32` and an `input_sample_rate`); other rates are resampled to the recognizer's.
- **Turns**: with `turn_detection` `server_vad` (the default; `semantic_vad` is taken as `server_vad`) the server opens a turn when the audio's
  RMS level rises above `threshold` (0-1 mapped onto -60..-20 dBFS, default 0.5 = -40 dBFS) and closes it after `silence_duration_ms` (500)
  below it, with `prefix_padding_ms` (300) of audio before the start; it sends `input_audio_buffer.speech_started` / `.speech_stopped`
  (`audio_start_ms` / `audio_end_ms`, `item_id`). With `turn_detection: null` the client ends each turn with `input_audio_buffer.commit`
  (an empty buffer: `error` `input_audio_buffer_commit_empty`); `input_audio_buffer.clear` drops the open turn (`input_audio_buffer.cleared`).
  A commit also closes a server-detected turn early.
- **Turns with a voice activity model** (#1780, #1786): when a voice activity detector applies, `server_vad` classifies the 10 ms
  frames by the detector's speech probability instead of the level. The detector is, first that exists: the model the client names
  (Sharplight's extension `turn_detection.model`, or the query's `vad_model`: a `voice-activity` model of the host, leased for the session as a
  companion of the recognizer without a second admission, or an `IVoiceActivityDetector` registered under that key; an unknown name is 404
  `model_not_found` before the upgrade, an `error` event in a `session.update`; it can change only before the first audio); the recognizer's
  attached detector (`recognizer.WithVoiceActivityDetector(detector)`; without `?model=` the recognizer is bound at the first audio, so this
  counts for `transcription.model` too); the server's default model (`SharplightServerOptions.VoiceActivityModel`, per request
  `SharplightRequestContext.VoiceActivityModel`, same lookup) when this server serves it — a default it does not serve (another node of a
  cluster holds it) is skipped silently; the container's `IVoiceActivityDetector` (`services.AddVoiceActivityDetector(...)`, e.g. Silero).
  `session.*` events echo the client's name as `turn_detection.model`. With a detector a frame is speech when a detector frame overlapping it reaches `threshold`
  (a probability, as OpenAI defines it; default 0.5), so loud background noise opens no turn. The audio runs through one `IVoiceActivityStream` of the
  detector (#2873), which keeps its state, so a 10 ms frame is classified as soon as the detector frames covering it are complete: turn events lag the
  input by about one detector frame (Silero: 32 ms); a commit or the end of the input classifies what is held back first (the last detector frame
  completed with zeros), after which the detector's analysis starts over. Without a detector the energy rule above applies.
- **Text**: each turn (item, `item_…` id) is its own live transcription. `conversation.item.input_audio_transcription.delta` (`item_id`,
  `content_index` 0, `delta`) carries confirmed text as soon as it is confirmed, so text streams while the speaker talks (OpenAI's own models send
  deltas only after the commit); deltas concatenate to the transcript. At the turn's end the server sends `input_audio_buffer.committed`
  (`item_id`, `previous_item_id`), the remaining deltas and `conversation.item.input_audio_transcription.completed` (`transcript`, `usage`
  `{"type": "duration", "seconds"}`). Turns run one after the other; audio of the next turn waits (back-pressure) while the previous finishes.
- Sharplight's live settings (`update_interval`, `agreement_passes`, `max_pending_audio`, `partial_results`) are taken from the query or the
  session's top level and reported under `session.sharplight`. `partial_results` (off here by default) adds our own
  `conversation.item.input_audio_transcription.partial` events (`item_id`, `text`: the unconfirmed text after the deltas, replacing the
  previous one) that OpenAI clients ignore.
- Server events carry an `event_id`; `input_audio_buffer.end` (ours) ends the input, the open turn completes and the server closes (1000).
  Authentication also takes OpenAI's browser subprotocol `openai-insecure-api-key.<key>` (the server selects `realtime` when offered). The
  usage record's API name is `openai.realtime.transcription` (input audio as on the other WebSockets).

### Saved voices over HTTP

With `ServeHostModels`, `/v1/audio/voices` (#1163) keeps voices taken from recordings in the server's `VoiceLibrary` (a registered `VoiceLibrary` service,
else `StorageLayout`'s `voices` folder, the one Studio uses; 501 without either):

- `POST` (multipart): `model`, `name`, `file` (the recording, any format the registered decoder reads) and optional `reference_text`. The model is a host task
  model with an `IVoiceCloner` client (voice-cloning speech synthesizers, MiniCPM-o 4.5's token2wav codec when imported with its ONNX encoders) or a chat model
  whose own voice takes voices (`IChatSpeechOutput.VoiceArchitecture`, MiniCPM-o 4.5). The voice is saved (replacing one of that name) and described as
  `{"id", "object": "voice", "name", "architecture", "created_at", "model"}`; the recording is metered as input audio. 404 for a task model that takes no
  voices, 400 for a built-in voice's name or a chat model without a cloning voice.
- `GET` (optional `?architecture=`): `{"object": "list", "data": [voice, ...]}`.
- `DELETE /v1/audio/voices/{name}`: `{"id", "object": "voice", "deleted": true}`, 404 when there is none.

A saved voice's name then works as `voice` of `/v1/audio/speech` and `audio.voice` of chat completions: for a voice-cloning synthesizer that has no voice of
that name, the library's voice of its `VoiceArchitecture` is passed as `SpeechVoice.FromProfile`; a chat model's own voice (MiniCPM-o 4.5) lists the
library's `minicpmo-token2wav` voices among its voices and streams them from the library's file (`ChatModelOptions.VoiceLibrary`, set by hosting).

Multi-tenant hosts (#1206) give each request a library of its own with `SharplightRequestContext.VoiceLibrary` (from their `IModelEndpointResolver`): the three
routes, `/v1/audio/speech` and chat `audio.voice` then use only that library, so a tenant cannot list, use or delete another's voices. A library can be bounded
(`VoiceLibrary.MaxVoices`, `MaxBytes`; `Save` throws `VoiceLibraryFullException`, a voice of the same name is replaced and does not count twice): `POST` checks
the bounds before the model pass and again at the save, and answers 409 `voice_library_full`. Chat models with their own voice (MiniCPM-o 4.5, #1222) take
part too: `IChatSpeechOutput.CreateVoiceAsync` / `GetVoicesAsync` / `BeginAnswerAsync` take the caller's `VoiceLibrary` per call (null: the model's,
`ChatModelOptions.VoiceLibrary`), so a voice is saved in the request's library and chat `audio.voice` finds saved names there only. token2wav keeps no
saved voice in its voice table: each answer reads the voice's prompt cache from its library (the small parts once per answer, the estimator's caches streamed
from the file), so two libraries' voices of the same name neither collide nor leak. With saved voices off (`SavedVoicesDisabled`) the own voice speaks its built-in voices only. Usage is reported as `audio.voices`
(`SharplightApiNames.AudioVoices`, all three routes); a creation carries the recording as input audio once the model has taken the voice.
`SharplightRequestContext.SavedVoicesDisabled` (#1225) turns saved voices off for a request: the three routes are 404 and `/v1/audio/speech` / chat
`audio.voice` resolve no saved names, also not from the application's library (`VoiceLibrary = null` alone falls back to it). A chat model's own voice
(MiniCPM-o 4.5) still speaks the voices of its model library.

### Spoken conversation over HTTP

`/v1/audio/conversation` (#876) serves `speech-to-speech` models (`ISpeechConversation`, Moshi): registered ones
(`services.AddSharplightSpeechConversation(conversation, "moshi")`) and, with `ServeHostModels`, the host's (`task` models with `task`
`speech-to-speech`; `slots` = concurrent conversations, [hosting.md](hosting.md)). A client runs one conversation at a time; a request waits for a free
one up to `AudioApiOptions.ConversationQueueTimeout` (default 30 s), then gets 429 `model_busy` with `Retry-After`.

A hosted chat model that hears recordings and speaks in its own voice (Qwen2.5-Omni with its talker, #1193) serves the route too, by its chat name:
its turn-based `ChatSpeechConversation` (`Sharplight.Llm.Serving.Chat`; `ChatSpeechConversation.Supports(service)`, one per service via `For`) runs
on the chat model's engine, one conversation at a time. The reply starts when the input ends (`POST`: silence as long as the input, then the reply;
WebSocket: nothing until `input_audio_buffer.end`, then the reply with its text), `listen_after` and `chunk_frames` do not apply, `voice` picks one
of the model's voices (Chelsie, Ethan; an unknown voice is a 400), `temperature` / `top_k` are the talker's and `text_temperature` / `text_top_k`
the answer's (unset: greedy). A chat model without audio input or own voice answers 404 "cannot hold a spoken conversation".

- `POST` (multipart, like `/v1/audio/transcriptions`): `file` (any format the registered decoder reads, any rate / channels), `model`, `response_format` `json` (default:
  `{"text", "words": [{"text", "start"}], "duration", "sample_rate", "audio": <base64 WAV>}`) or `wav` (the reply alone), and the settings
  `listen_after` (seconds of silence the model listens to after the input for its reply, default 5), `seed`, `temperature` / `top_k` (the audio codes;
  unset: the model's own sampling, 0: greedy), `text_temperature` / `text_top_k`. Runs `RespondAsync`; the reply is on the input's timeline (as long
  as the input plus `listen_after`, whole 80 ms frames).
- `GET` with a WebSocket upgrade (the live form, `RespondStreamingAsync`): the same settings as query parameters plus `input_audio_format` /
  `output_audio_format` (`pcm16`, the default, or `float32`; little-endian mono), `input_sample_rate` (default the model's 24000; other rates are
  resampled), `chunk_frames` (frames per reply chunk, default 4 = 320 ms) and `binary_audio=true`. The events follow OpenAI's Realtime API where
  they fit:

  | direction | message | meaning |
  |---|---|---|
  | client → server | binary message | PCM in the input format (a sample may be split across messages) |
  | client → server | `{"type": "input_audio_buffer.append", "audio": <base64 PCM>}` | the same as JSON |
  | client → server | `{"type": "input_audio_buffer.end"}` | the input ended: the model listens `listen_after` more, then the reply ends |
  | server → client | `{"type": "session.created", "session": {model, sample_rate, frame_samples, input/output format, ...}}` | first message |
  | server → client | `{"type": "response.audio.delta", "delta": <base64 PCM>, "time": s}` (a binary message with `binary_audio=true`) | the model's next audio at its rate, continuing the last chunk (silence included: the model speaks on the conversation's timeline) |
  | server → client | `{"type": "response.audio_transcript.delta", "delta": "text", "time": s}` | text the model says, after the chunk it came with |
  | server → client | `{"type": "response.done", "text", "duration"}` | then the server closes the socket (1000) |
  | server → client | `{"type": "error", "error": {"type", "message", "code"}}` | an invalid client event (the conversation goes on) or a failure (then close 1011) |

  Closing the socket before `input_audio_buffer.end` abandons the conversation. Input is read only as fast as the model consumes it (32 buffers queued,
  then the server stops reading the socket), so a client that sends faster than real time is slowed by TCP. `AudioApiOptions.MaxConversationDuration`
  ends the input of long conversations. Browsers cannot set headers on a WebSocket: they offer the subprotocols `sharplight-realtime` (selected by the
  server) and `sharplight-insecure-api-key.<key>` (read as the API key), as with OpenAI's Realtime API. The WebSocket needs `app.UseWebSockets()`
  (`UseSharplightServer` adds it); it opens over HTTP/1.1 (`GET` upgrade) and over HTTP/2 (RFC 8441 extended `CONNECT`, which Kestrel offers over TLS and
  browsers use then; both WebSocket routes are mapped for `GET` and `CONNECT`, #929). The usage record's API name is `audio.conversation` (`SharplightApiNames.AudioConversation`).

### Spoken chat answers

`/v1/chat/completions` answers with speech when the request asks for it as OpenAI's audio models do (#998): `"modalities": ["text", "audio"]` and
`"audio": {"voice": ..., "format": "wav" | "pcm16"}` (both optional; `wav` is the default, streams need `pcm16`; `n` must be 1). The answer is spoken by a
speech synthesis model: `audio.model` (extension) names a synthesizer registered with `AddSharplightSpeechSynthesizer` or (with `ServeHostModels`) a host
model; without it the request context's `SharplightRequestContext.ChatSpeechModel` (a per-request default set by the resolver, e.g. per endpoint; #1060),
else `SharplightServerOptions.ChatSpeechModel`, else the default registered synthesizer (none at all: 400, an unknown name: 404). A name that is neither
registered nor a host model may still be served by `SharplightRequestContext.RemoteSynthesizer` (a per-request factory of the resolver, e.g. a cluster node
whose speech model runs on another node, #1181; also for `/v1/audio/speech`; the synthesizer is disposed after the response). Endpoints mapped with
`SharplightEndpointOptions.Audio` off refuse audio output with 400 (`param` `modalities`). The spoken seconds are reported as
`SharplightUsage.OutputAudioSeconds` of the `openai.chat.completions` request, next to its tokens, so they can be billed like `/v1/audio/speech`; a host-served
synthesizer is leased without a second `IRequestAdmission` call, and the request's model (usage, response) stays the chat model. Markdown
markup and code blocks are not spoken (`SpeakableText`).
- Not streamed: `message.audio` = `{id, data (base64 WAV or 16-bit PCM), transcript, expires_at, format, sample_rate}` and `content` null, as OpenAI answers.
- Streamed: the text arrives as `delta.audio.transcript`, the speech as `delta.audio.data` chunks (base64 16-bit little-endian mono PCM at `sample_rate`,
  the synthesizer's rate). The answer is spoken sentence by sentence while it is generated (`SpeakableSentences`: cut after `. ! ? …` plus white space
  or at a blank line, never inside a code fence), so audio starts after the first sentence; the finish chunk follows the last audio chunk (and a
  `delta.audio.expires_at`). Reasoning and tool calls are streamed as without audio.
- The model's own voice (#1058): a chat model with `ModelServiceOptions.SpeechOutput` (an `IChatSpeechOutput`) speaks itself when the request names no
  `audio.model`. That covers MiniCPM-o 4.5: hosting sets it when `tts/MiniCPM-o-4_5-tts-*.gguf` and `token2wav-gguf/` lie beside the text GGUF (the Hub
  repo's layout, `IModelImporter.FindPairedModels`, roles `AuxiliaryRoles.SpeechGenerator` / `SpeechDecoder`). Both models load on the first spoken answer,
  on the chat model's first device (its fallback device when that has no room left by then). Their memory is part of the model's requirement on that
  device (#1187, `LlmChatModelLoader.EstimateOwnVoiceFootprint`); `ChatModelOptions.OwnVoice = false` (hosting `ownVoice`) turns them off. `audio.voice` picks one of token2wav's prompt caches (`default`; an unknown voice
  is a 400 naming the voices). In code: `var answer = await service.Options.SpeechOutput!.BeginAnswerAsync(voice)`, then submit
  `request with { Speech = answer }` (n = 1). The prompt is rendered with `use_tts_template` (it ends in `<|tts_bos|>`, thinking off) and stops at
  `<|tts_eos|>`. The engine keeps the final hidden states of the answer tokens (`GenerationRequest.HiddenStates`, a per-request sink). The TTS model
  turns them into S3 tokens, and token2wav decodes those in one-second chunks as they arrive (`answer.ReadAudioAsync()`). MiniCPM-o's streaming mode
  (#1158, `streaming_generate`) is the default: the text reaches the TTS model in chunks of 10 tokens while the answer is still generated, so speech
  starts after the first chunk rather than after the whole text. A row counts once the engine's next step has begun after it, so rows a rejected draft
  replaces are never spoken. A generation that fails or is cancelled keeps the audio already sent. `new MiniCpmoChatSpeech(..., streaming: false)` speaks
  each answer only after its whole text.
  Streamed, the audio follows the whole transcript rather than each sentence.
  Qwen2.5-Omni speaks too (#1029, docs/model-support/1029.md): hosting pairs a release folder with its talker (`<folder>/talker`) and token2wav
  (`spk_dict.pt`); its voices are Chelsie (default) and Ethan. Its spoken answers add the release's speech system prompt when the conversation has none,
  and the talker reads the hidden states of the whole turn (the prompt is computed in full, without prefix-cache reuse); token2wav streams about a second per chunk.
  The same model is a turn-based `ISpeechConversation` (`TaskClientProvider.Create<ISpeechConversation>(thinker)`; `SpeechConversationOptions.Voice`).
  MiniCPM-o 2.6 speaks too (#1162, docs/model-support.md section 12.7): hosting pairs its text model (openbmb/MiniCPM-o-2_6-gguf, or the release folder) with
  a `tts/` folder beside the GGUF (inside the release folder) holding its TTS, as `fetch_minicpmo26_tts.py` builds it; one voice, `default`. Its spoken
  prompt uses the release's TTS chat template (the assistant turn opens with `<|spk_bos|><|spk|><|spk_eos|><|tts_bos|>`, no default system prompt) and stops
  at `<|tts_eos|>`; the final hidden state at `<|spk|>` (computed in full, without prefix-cache reuse) is the speaker row and the answer text is spoken by
  the ChatTTS decoder + Vocos at 24 kHz, in one chunk after the text.

Control tokens in the text (#677): like llama.cpp's server and vLLM, generated control / special tokens are left out of the text
(`skip_special_tokens`, default true on `/v1/chat/completions` and `/v1/completions`; `ChatRequest` / `CompletionRequest.SkipSpecialTokens`;
false renders them). A chat keeps the ones its chat template writes and the output parser's markers (turn, channel, reasoning and
tool-call markers; `SpecialTokenSets.ReferencedBy`), and every request keeps those a stop string names and those that are HTML table
markup (`SpecialTokenSets.Markup`, #2181: DeepSeek-OCR declares `<td>`, `</td>`, `<tr>`, `</tr>` special, and hiding them glued every table's
cells together; its remote code decodes with special tokens). Token ids and logprobs report
all tokens. Example: Gemma 4 12B QAT greedily emits the image-end token `<image|>` inside German answers ("auf<image|>die"); the
text is now "aufdie", as in llama-server. The Microsoft.Extensions.AI clients (`SharplightChatClient`, `ServingChatClient`) and Studio
do the same, and so do `Generator` and the raw engine since #1082 (`TextGenerationOptions` / `GenerationRequest.SkipSpecialTokens` default
to true too); set it to false to see every token.

JSON response formats and the prompt (#650): a grammar enforces `response_format` / `output_format` while the answer is sampled, and
by default the JSON instruction `OutputFormat.PromptHint` ("Respond only with valid JSON that matches this JSON schema, and no other
text:" plus the schema, or the JSON-object sentence) is also appended to the first system message (or becomes one). The hint keeps
models from spending tokens fighting the mask, but it costs prompt tokens (the whole schema) and makes the prompt differ from the same
conversation without a format, so prefix-cache warm-ups without it miss its tail. `"response_format_hint": false` in a request
(both APIs) leaves it out: the rendered prompt is then identical to the request without a format, and the output still matches the
schema. Defaults, most specific first: the request field, `SharplightRequestDefaults.ResponseFormatHint` (per endpoint / model from an
`IModelEndpointResolver`), `SharplightServerOptions.ResponseFormatHint`, the model's `ModelServiceOptions.ResponseFormatHint` (hosting
JSON `responseFormatHint`, defaults or per model; on by default). In process: `OutputFormat.WithPromptHint(bool?)` on `ChatRequest.ResponseFormat`; Extensions.AI clients
`ServingChatClientOptions.ResponseFormatHint` / `SharplightChatClientOptions.ResponseFormatHint` and per call
`ChatOptions.AdditionalProperties[ServingChatClient.ResponseFormatHintProperty]` (`"sharplight.response_format_hint"`, a bool).
`SharplightChatClient` does not constrain decoding, so there the hint is the only thing asking for JSON. Both clients and the HTTP
APIs use the same wording.
Chat answers in a JSON format may come inside a Markdown code fence (`` ```json\n `` or `` ```\n `` before the value, `` ``` `` after it), as
llama.cpp's chat parsers allow (#753): models such as Gemma 4 open JSON answers with one, and forcing `{` there puts the answer far off the
model's distribution. The output parser drops the fence, so `content` is the JSON value either way. `/v1/completions` and the other formats
(regex, grammar, choice) stay exact.

```csharp
var builder = WebApplication.CreateBuilder(args);
builder.Services.AddSharplightServer(host, o =>               // a ModelHost the application owns (or none: the container's)
{
    o.ApiKeys.Add("secret");
    o.DefaultSampling = new SamplingOptions { Temperature = 0.7f, TopP = 0.95f };
});

var app = builder.Build();
app.UseSharplightServer();                          // CORS, API keys, error mapping; call before MapSharplightServer
app.MapSharplightServer(o => o.Anthropic = false);   // every API the endpoint options switch on
app.Run();
```

`SharplightServerOptions` sets keys, CORS origins, request limits and timeouts, default sampling, which host models are served
(`ModelFilter`, `ServeHostModels`) and whether an unknown `model` falls back to the default one. Which APIs are mapped is decided per
`MapSharplightServer` call by `SharplightEndpointOptions`, plain flags that are all on by default: `OpenAi`, `Anthropic`, `Retrieval`,
`Audio`, `Images`, `TimeSeries`, `Classification`, `Operations` (`/health*`), `Metrics` (`/metrics`) and `Admin`. A single
`ModelService` is served by adopting it into a host (`host.Adopt(service.ModelName, service)`, with
`UnknownModelFallsBackToDefault` for clients that send arbitrary model names). Existing OpenAI / Anthropic clients only change their base URL.

Task models the application created itself are registered next to the server with one method per client interface, named after it:
`AddSharplightTextEmbedder`, `AddSharplightSparseEmbedder`, `AddSharplightMultiVectorEmbedder`, `AddSharplightTextReranker`,
`AddSharplightTextClassifier`, `AddSharplightZeroShotTextClassifier`, `AddSharplightTokenClassifier`, `AddSharplightEntityExtractor`,
`AddSharplightSpeechRecognizer`, `AddSharplightSpeechSynthesizer`, `AddSharplightSpeechConversation`, `AddSharplightImageGenerator` and
`AddSharplightTimeSeriesForecaster`, each `(client, name, configure)`: the name defaults to the client's model name, and the speech
recognizer, image generator and forecaster also take `null` for the container's client (e.g. from `services.AddSpeechRecognizer(...)`,
served as `default` unless named). `configure` adjusts the endpoints' limits and default models: `AudioApiOptions`, `ImageApiOptions`,
`RetrievalApiOptions`, `ClassificationApiOptions`, `TimeSeriesApiOptions` (also registrable as a container instance before any model,
e.g. for a server whose task models all come from the host).

With Sharplight.Hosting, `services.AddSharplightHosting(...)` plus `services.AddSharplightServer(o => ...)` serves the container's
`ModelHost` (chat models, and embedding / reranker models of the host on `/v1/embeddings` and `/v1/rerank`, ColBERT also on
`/v1/multi-vector`; section 5); `GET /admin/status`
returns the hosting status. Multi-tenant hosts map the APIs into route groups with their own authentication, per-request resolver
(models and aliases, defaults, allowed tools, isolation scope), admission hooks and usage reporting: see
[serving-multitenant.md](serving-multitenant.md).

## 5. Embeddings and reranking

Text embeddings and reranking are task clients like every other kind (kinds `text-embedding` and `text-reranking`).
`ITextEmbedder` runs encoder embedders (BERT family, bge, e5, MiniLM, nomic) and decoder embedders (Qwen3-Embedding):
inputs are tokenized, truncated, packed and run in batches; pooling and normalization follow the model's metadata (override them
with `TaskLoadOptions.Adapter.EmbeddingPooling` / `EmbeddingNormalize`). `AddTextEmbedder` / `AddTextReranker` (and the hosting loader) start the load
options from the encoder defaults (`TaskLoadOptions.ForKind(kind)`: 8192 tokens per batch and F32
matrices stored as F16 on GPUs, `TaskLoadOptions.WeightStorage = WeightStorage.HalfOnGpu`). Text embedders and rerankers read an input up to the model's own
maximum (`MaxSequenceLength`: Qwen3-Embedding 32,768, bge-m3 8,192; #2707), also beyond the batch tokens: their packed graph is then compiled for that many
rows (activations grow with them: Qwen3-Embedding-0.6B 0.8 GB at 8,192 rows, 2.2 GB at 32,768) and a longer input runs in a pass of its own, while shorter
inputs keep sharing passes of the batch tokens. `TaskLoadOptions.MaxSequenceLength` lowers the limit (hosting `maxSequenceLength`). The other encoder kinds
(classifiers, sparse and multi-vector embedders, ...) keep the batch tokens as their longest input. The embedding clients live in `Sharplight.Embeddings`; queries and
documents are told apart the same way on every embedder: `InputType = EmbeddingInputType.Query` / `Document` on the options (the
model's "query" / "document" prompt, ColBERT's markers and query expansion, SPLADE's query side). `Tokenizer` is the model's tokenizer.

```csharp
services.AddTextEmbedder(o => { o.ModelPath = "bge-small-en-v1.5"; o.Devices = [slot]; });
services.AddTextReranker(o => { o.ModelPath = "bge-reranker-v2-m3"; o.Devices = [slot]; });
var embedder = provider.GetRequiredService<ITextEmbedder>();

using TextEmbeddingResult result = await embedder.EmbedAsync(["first text", "second text"]);   // owns a pooled block: dispose it (#1515)
ReadOnlyMemory<float> vector = result.Embeddings[0];         // embedder.Dimensions long, L2-normalized when the model says so; a view, valid until Dispose
using var query = await embedder.EmbedAsync(["what is a vector?"], new TextEmbeddingOptions { InputType = EmbeddingInputType.Query });   // the model's "query" prompt
using var small = await embedder.EmbedAsync(["text"], new TextEmbeddingOptions { Dimensions = 256 });          // Matryoshka cut
var block = new float[texts.Count * embedder.Dimensions];
await embedder.EmbedIntoAsync(texts, block);                  // straight into your own buffer (vector-DB ingestion), nothing to dispose
```

`ITextReranker` scores documents against a query with a cross-encoder or a yes/no decoder reranker:

```csharp
var reranker = provider.GetRequiredService<ITextReranker>();
TextRerankingResult scores = await reranker.RerankAsync("what is a vector?", ["a quantity with direction", "a kind of animal"]);
// scores.Scores in [0, 1] per document, in input order
```

Classification (#274) has three more kinds over the encoders' classifier heads (BERT, RoBERTa / XLM-RoBERTa, DeBERTa-v2 / v3, ModernBERT;
docs/model-support.md section 39). `ITextClassifier` (`text-classification`, `*ForSequenceClassification`) scores texts or text pairs:
softmax over the labels, or each label's sigmoid for one-label and multi-label (`problem_type`) heads, as transformers' text-classification
pipeline does (`TextClassificationOptions.Scoring`, `TopK`). `IZeroShotTextClassifier` (`zero-shot-classification`, NLI heads with an
"entailment" label) is transformers' zero-shot pipeline: every candidate label becomes a hypothesis (`This example is {}.`) read as a pair
with the text, scored by the softmax of the entailment logits over the candidates, or with `MultiLabel` by (contradiction, entailment) per
candidate. `ITokenClassifier` (`token-classification`, `*ForTokenClassification`) labels every token (softmax), finds its character offsets
in the text and merges word pieces and BIO / IOB2 tags into entities with the pipeline's aggregation strategies (`TokenAggregation` None,
Simple (default), First, Average, Max; "O" ignored); texts longer than the model's window are read in consecutive windows. The clients
live in `Sharplight.Classification` and return one result per text (`TextClassificationResult.Predictions`, `TokenClassificationResult.Entities`,
`EntityExtractionResult.Entities`; entities of both kinds are `TextEntity` records).

```csharp
services.AddZeroShotTextClassifier(o => { o.ModelPath = "DeBERTa-v3-base-mnli-fever-anli"; o.Devices = [slot]; });
services.AddTokenClassifier(o => { o.ModelPath = "wikineural-multilingual-ner"; o.Devices = [slot]; });

var zeroShot = provider.GetRequiredService<IZeroShotTextClassifier>();
var topics = await zeroShot.ClassifyAsync(["The new GPU doubles the frame rate"], ["technology", "sports", "politics"]);
string best = topics[0].Top!.Label;                       // "technology"

var ner = provider.GetRequiredService<ITokenClassifier>();
var found = await ner.ClassifyAsync(["Angela Merkel met Emmanuel Macron in Paris."]);
// found[0].Entities: PER "Angela Merkel" [0, 13), PER "Emmanuel Macron" [18, 33), LOC "Paris" [37, 42)
```

`IEntityExtractor` (`entity-extraction`, #771, docs/model-support.md section 44) is zero-shot NER with GLiNER models: the caller names
the entity types, every span of up to `MaxEntityWords` words is scored against every type (sigmoid), and spans above
`EntityExtractionOptions.Threshold` (0.5) are kept greedily by score (`Flat`, `MultiLabel`), as the `gliner` package's `predict_entities` does.

```csharp
services.AddEntityExtractor(o => { o.ModelPath = "gliner_small-v2.1"; o.Devices = [slot]; });
var gliner = provider.GetRequiredService<IEntityExtractor>();
var people = await gliner.ExtractAsync(["Tim Cook became CEO of Apple in 2011."], ["person", "organization", "date"]);
// people[0].Entities: person "Tim Cook" [0, 8), organization "Apple" [23, 28), date "2011" [32, 36)
```

Bi-encoder GLiNER models (knowledgator/gliner-bi-*, `PrecomputesEntityTypes`) embed the entity types apart from the text, so the
types can be prepared once and reused for any number of requests:

```csharp
var types = await gliner.PrepareEntityTypesAsync(["person", "organization", "date"]);
foreach (var batch in documents.Chunk(32))
{
    var found = await gliner.ExtractAsync(batch, types);
}
```

An NLI model is both an `ITextClassifier` (its own three labels on premise / hypothesis pairs, `ClassifyPairsAsync`) and an
`IZeroShotTextClassifier`; rerankers (one-label cross-encoders) are text classifiers too.

Late-interaction and sparse retrieval (#26) are two more kinds. `IMultiVectorEmbedder` (ColBERT: Stanford checkpoints such as
colbertv2.0 and answerai-colbert-small-v1, PyLate models such as GTE-ModernColBERT-v1) keeps one normalized vector per token; queries
and documents get their marker token, expanded queries are padded with [MASK], punctuation vectors are dropped from documents, and
`LateInteraction.MaxSim` scores a pair. The same client is an `ITextReranker` (MaxSim logits, scores divided by the query's vector count).
ColPali, ColQwen2 (#221) and ColModernVBERT (#560) embed page images: their client is also an `IVisualDocumentEmbedder` (`EmbedImagesAsync(images)`, RGB `RgbImage`s).
`ISparseEmbedder` (SPLADE: sentence-transformers SparseEncoder folders, BertForMaskedLM + SpladePooling) returns `SparseVector`s over the
vocabulary (log(1 + relu(logits)) max-pooled in the graph, `sparse_embed`); `Tokenizer.TokenString(index)` names the terms, `MaxEntries` prunes.

```csharp
services.AddMultiVectorEmbedder(o => { o.ModelPath = "colbertv2.0"; o.Devices = [slot]; });   // ColPali / ColQwen2: the client is an IVisualDocumentEmbedder too
services.AddSparseEmbedder(o => { o.ModelPath = "splade-cocondenser-ensembledistil"; o.Devices = [slot]; });

var colbert = provider.GetRequiredService<IMultiVectorEmbedder>();
using var docs = await colbert.EmbedAsync(["Paris is the capital of France.", "Berlin is the capital of Germany."]);   // pooled token vectors: dispose
using var query = await colbert.EmbedAsync(["capital of France"], new MultiVectorEmbeddingOptions { InputType = EmbeddingInputType.Query });
var q = query.Embeddings[0];
float best = docs.Embeddings.Max(d => LateInteraction.MaxSim(q, d));

var splade = provider.GetRequiredService<ISparseEmbedder>();
var r = await splade.EmbedAsync(["capital of France", "Paris is the capital of France."]);
float score = r.Embeddings[0].Dot(r.Embeddings[1]);
```

Over HTTP (#222) both kinds go through `/v1/embeddings` (register them with `services.AddSharplightSparseEmbedder(splade)` /
`AddSharplightMultiVectorEmbedder(colbert)`, or host them as `embedding` models: Sharplight.Hosting gives a model without a `task` the
client of what it is). The response keeps OpenAI's envelope (`object: list`, `data[i].index`, `usage`); only `embedding` changes shape:

| Model | `embedding` | Request fields |
|---|---|---|
| dense (`ITextEmbedder`) | `[floats]` or a base64 string | `encoding_format` `float` / `base64`, `dimensions`, `prompt_name`, `input_type`, `truncate` |
| sparse (SPLADE) | `{"indices": [ascending vocabulary ids], "values": [weights]}` | `encoding_format` `sparse` (the default; `float` / `base64` are 400), `max_entries` (keep the largest weights), `return_tokens` (adds `tokens`: the vocabulary text of each index), `truncate` |
| multi-vector (ColBERT) | `[[floats] per token]`, or one base64 string per token | `input_type` `query` (also `search_query`, `retrieval.query`) or `document` (default; also `passage`, `search_document`), `encoding_format` / `embedding_type` `float` / `base64`, `truncate` (default **true**: ColBERT documents are short) |
| visual multi-vector (ColPali, ColQwen2, ColModernVBERT; `IVisualDocumentEmbedder`) | `[[floats] per row]` (about 1,000 per page) | as multi-vector, and page images as items: `{"image": "<data URL or base64>"}`, mixed with strings and `{"text": ...}` |

`{indices, values}` is Qdrant's sparse vector as is; Milvus takes it as `dict(zip(indices, values))`, Vespa as the cells of a mapped
tensor, Elasticsearch / OpenSearch `rank_features` with `return_tokens`. A dedicated route was not needed: the model decides the shape,
and a sparse request to a dense model (`encoding_format: "sparse"`) or the reverse is a 400. `POST /v1/multi-vector` is Jina's
multi-vector API (`embedding_type`, `input_type`; items `{"object": "embeddings", "embeddings": [[...]]}`) and serves multi-vector models
only. Image items (#528; Jina's shape) are documents (`input_type` `query` with an image is a 400), are never fetched from URLs, and are
decoded by the registered `IImageDecoder` (`services.AddImageCodecs()`, part of `AddSharplight()`: PNG, JPEG, WebP, GIF, BMP...; without one image
items are a 400 naming that call) within `RetrievalApiOptions.MaxImageInputs` (256 per request) and
`MaxImagePixels` (64 Mi per image; larger groups are embedded in parts); every other model answers them with a 400.
Token-id inputs are refused for both kinds. A ColBERT model reranks on `/v1/rerank` (MaxSim) when it is registered with
`AddSharplightTextReranker` (the client is an `ITextReranker`) or hosted as a `reranker` model.

Text, zero-shot and token classification have routes of their own (Sharplight.AspNetCore `ClassificationApi`; there is no OpenAI convention, so
the names follow the transformers pipelines and the envelope is the embeddings one: `{"object": "list", "model", "data": [{"index", ...}],
"usage": {"prompt_tokens", "total_tokens"}}`). `input` is a string or an array of strings in all three.

| Route | Client | Request fields | `data[i]` |
|---|---|---|---|
| `POST /v1/classify` | `ITextClassifier` | `model`, `input`, `text_pair` (string or array, one per input: reads each as a pair), `top_k` (default all labels), `function_to_apply` `softmax` / `sigmoid` / `none` (default: the model's own), `truncate` (default true) | `labels`: `[{"label", "score", "logit", "index"}]`, best first |
| `POST /v1/classify/zero-shot` | `IZeroShotTextClassifier` | `model`, `input`, `candidate_labels` (array, required), `hypothesis_template` (contains `{}`; default `This example is {}.`), `multi_label` (default false), `truncate` | `labels` as above, over the candidates (`index` = position in `candidate_labels`, `logit` = the entailment logit) |
| `POST /v1/classify/tokens` | `ITokenClassifier` | `model`, `input`, `aggregation_strategy` `none` / `simple` (default) / `first` / `average` / `max`, `ignore_labels` (default `["O"]`) | `entities`: `[{"entity_group", "score", "word", "start", "end", "index"}]`; with `none` the label field is `entity` (the token's own `B-PER`) |
| `POST /v1/classify/entities` | `IEntityExtractor` | `model`, `input`, `labels` (array of entity types, required), `threshold` (0-1, default 0.5), `flat_ner` (default true), `multi_label` (default false) | `entities`: `[{"label", "score", "text", "start", "end"}]` |

`start` / `end` are character offsets into the input text, `index` of an entity the position of its first token. Invalid fields
(an unknown `function_to_apply` or `aggregation_strategy`, a `top_k` below 1, `text_pair` of another length than `input`, a
`hypothesis_template` without `{}`, no `candidate_labels`) are 400 errors with the field as `param`, as are inputs over the model's length
when `truncate` is false. Register classifiers with `services.AddSharplightTextClassifier(classifier, name)`,
`AddSharplightZeroShotTextClassifier`, `AddSharplightTokenClassifier` and `AddSharplightEntityExtractor` (limits in `ClassificationApiOptions`), or serve the host's `task`
models of kind `text-classification`, `zero-shot-classification`, `token-classification` and `entity-extraction` (`SharplightServerOptions.ServeHostModels`;
they load with the encoder defaults of `TaskLoadOptions.ForKind` like the retrieval kinds and stay `Task` models). A model of another kind than the route's is a
404, an unknown name too unless exactly one classifier of the route's kind is registered (it answers to any name). `MapSharplightServer` maps
the routes (`SharplightEndpointOptions.Classification`).

Language models describe themselves as `text-generation`; the embedding and reranking factories serve them too when they carry an
`embed` / `classify` graph, so `TaskClientProvider.Create<ITextEmbedder>(model)` works on any such `TaskModel`. The server and the
Microsoft.Extensions.AI adapter depend only on the interfaces, so a test double or a remote implementation can stand in.


Decision models (`clef`, `vllm-decision2`; kind `span-scoring`, `Sharplight.Scoring`) score options instead of documents: a prompt holds
questions and their options as `PromptSegment`s in the model's prompt format, and `ISpanScorer.ScoreAsync` returns one score per option
(`SpanScoringResult.Best(question)`, `Probabilities()` per question). Register it with `services.AddSpanScorer(o => ...)`; it loads with the
encoder defaults, `MaxBatchTokens` bounds the prompt, and the graph takes up to `MaxQuestions` (64) questions and `MaxOptions` (512) options.
Over HTTP they are served on `POST /v1/score/spans` (below).

```csharp
services.AddSpanScorer(o => { o.ModelPath = "Decision-2.0-Kai-0.6B.gguf"; o.Devices = [slot]; });
var scorer = provider.GetRequiredService<ISpanScorer>();
var result = await scorer.ScoreAsync([
    new PromptSegment("Context: the app crashes on start.\nQuestion: which team?\nOptions:"),
    new PromptSegment("\n<option>mobile</option>", PromptSegmentRole.Option),
    new PromptSegment("\n<option>billing</option>", PromptSegmentRole.Option),
    new PromptSegment("\nDecision:", PromptSegmentRole.Question),
]);
int best = result.Best(question: 0);
```

Span scoring over HTTP (#1115, Sharplight.AspNetCore `SpanScoringApi`): `POST /v1/score/spans` takes `model`, the prompt as `segments`
(an array of `{"text", "role": "text" | "question" | "option", "kind": "binary" | "choice" | "score"}` objects, `kind` only on questions, default
`choice`, `noul` accepted for `binary`; a plain string is a `text` segment) or several prompts as `prompts` (an array of such arrays, one forward pass
each, at most `SpanScoringApiOptions.MaxPrompts`, 64), and `parse_special_tokens` (default true; set it false for untrusted text). The
response has the classification envelope; `data[i]` holds `options` (`[{"index", "question", "score", "probability"}]` in option order: the raw
score and the softmax among the options of its question, `SpanScoringResult.Probabilities()`) and `questions` (`[{"index", "kind", "best",
"probability"}]`: the best option and its probability), `usage.prompt_tokens` the tokens of all prompts. The segments are the model's own prompt
format (the server builds no prompt), so the request is the `ISpanScorer` call; the typed `/v1/systemone` (below) renders the prompt
instead. The route is not `/v1/score`, which vLLM uses for
cross-encoder text pairs. A prompt without a question, a question without an option, an empty question or option text, an unknown `role` /
`kind`, more questions or options than the model's `MaxQuestions` / `MaxOptions` are 400 errors with `param` `segments` (or `prompts` /
`prompts[i]`); a prompt over `MaxPromptTokens` is a 400 with code `context_length_exceeded`. Register scorers with
`services.AddSharplightSpanScorer(scorer, name)` (limits in `SpanScoringApiOptions`), or serve the host's `task` models of kind `span-scoring`
(`ServeHostModels`); `SharplightEndpointOptions.SpanScoring` switches the route.

```json
POST /v1/score/spans
{"model": "decision", "segments": [
  "Context: the app crashes on start.\nOptions:",
  {"text": "\n<option>mobile</option>", "role": "option"}, {"text": "\n<option>billing</option>", "role": "option"},
  {"text": "\nWhich team?\nDecision:", "role": "question", "kind": "choice"}]}
→ {"object": "list", "model": "decision", "data": [{"index": 0,
    "options": [{"index": 0, "question": 0, "score": 3.1, "probability": 0.96}, {"index": 1, "question": 0, "score": -0.1, "probability": 0.04}],
    "questions": [{"index": 0, "kind": "choice", "best": 0, "probability": 0.96}]}],
   "usage": {"prompt_tokens": 27, "total_tokens": 27}}
```

Typed decisions (#1150, `Sharplight.Scoring.DecisionPrompts`, `ISpanScorer.DecideAsync`): a `DecisionRequest` holds a `State` (text or a JSON
value) and `DecisionQuestion`s (`Choice(id, instructions, options)`, `Score(id, instructions, levels)` with the keys "0", "1", ...,
`Binary(id, instructions, descriptions)`, llama.cpp's "noul"). `DecisionPrompts.Render(format, request)` turns them into `PromptSegment`s in
the model's own format, `ISpanScorer.DecisionFormat` (from the span head type): `Clef` (`joint_schema`: one ChatML prompt with every question,
decided jointly; choices sorted by key, yes/no as [true, false]) or `VllmDecision2` (`endpoint`: one prompt per question, the options before the
question; request order, yes/no as [false, true] unless the criteria describe "true" first). The prompts follow the models' reference encoders
(cloudflare/clef-flash `encode_record`, Decision-2.0 `segments`) and llama.cpp's "systemone" templates: a value that is not a string becomes
compact JSON with sorted keys (`json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=False)`). `DecideAsync` scores the prompts and
returns a `DecisionAnswer` per question: the softmax over its options (`Probabilities`, model order), `Choice` and `Confidence` ((p_max - 1/n) /
(1 - 1/n); Decision 2.0: the normalized entropy), `Score` (Σ level · p), `Legend` and `Confidence` (1 - mean distance to the mode / that of a
uniform distribution; Decision 2.0: entropy), or `ProbabilityTrue`. The probabilities are calibrated as llama.cpp's `/v1/systemone` does
(#1203, `ISpanScorer.DecisionCalibration`, passed to `DecisionPrompts.Answer(format, question, options, scores, calibration)`): a score
question with n levels first gets the model's score bias for n levels added to its scores (Decision 2.0's `score_bias.json`, GGUF
`<arch>.decision.score_bias.<n>.<level>`), then every question's scores are divided by its temperature (GGUF `<arch>.decision.temperature.<kind>`
or `<kind>.<bucket>`, buckets of the option count `2`, `3_5`, `6_10`, `11`; default 1) before the softmax. Models without them answer
uncalibrated (`DecisionCalibration.None`).

```csharp
var result = await scorer.DecideAsync(new DecisionRequest("Customer message: I was charged twice.", [
    DecisionQuestion.Choice("route", "Which team?", new DecisionOption("billing", "payments"), new DecisionOption("shipping")),
    DecisionQuestion.Binary("angry", "Is the customer angry?"),
    DecisionQuestion.Score("urgency", "How urgent?", "can wait", "this week", "today", "right now"),
]));
string? team = result.Answers[0].Choice;
```

Over HTTP (Sharplight.AspNetCore `DecisionApi`) the same request is llama.cpp's `POST /v1/systemone` ("TypeSafe-compatible System One API"):
`{"model", "state", "questions": {id: {"type": "choice" | "score" | "noul", "instructions", "criteria"}}}` → `{"model", "answers": {id: {"type",
"choice", "probabilities", "confidence"} | {"type", "score", "legend", "probabilities", "confidence"} | {"type", "noul"}}, "usage": {"input_tokens",
"output_tokens": 0}}`, answers in request order. Errors: 400 for an invalid request (llama.cpp's rules, `param` `state`, `questions` or
`questions.<id>`; Decision 2.0 also wants text / object / array payloads), 501 for a model that is not a decision model (no known prompt format,
or a host model of another kind), for images to a model that takes none and for `audio` / `videos`. Images (#1204) come as llama.cpp takes them:
`"images"` (alias `"files"`) is an array of data URLs, at most 8 in all (`DecisionPrompts.MaxImages`; 400 for more, for an entry that is not a
data URL or an image that does not decode, `SpanScoringApiOptions.MaxImagePixels` bounds the decoded size). Only Clef loaded with its vision
tower takes them (`ISpanScorer.SupportsImages`: Clef-Flash's HF checkpoint keeps `model.visual.*`, a GGUF needs its mmproj as the `mmproj`
auxiliary file); in C# they are `DecisionRequest.Images` (`RgbImage`s). The Clef prompt puts one `<|vision_start|><|image_pad|><|vision_end|>`
per image and a newline after `STATE:\n` (a `PromptSegmentRole.Media` segment, encode_record's `_encode_media`); `ISpanScorer.ScoreWithImagesAsync`
expands each placeholder into the image's rows (M-RoPE positions of the model's image layout) and scores on the model's
`score_spans_multimodal` graph; image rows count as input tokens. Decision 2.0 takes no images (501). Served for the same models as `/v1/score/spans`;
`SharplightEndpointOptions.Decisions` switches the route. `GET /v1/models` marks the host's decision models (task kind `span-scoring`, or loaded
with an `ISpanScorer`) as llama.cpp does: `"architecture": {"input_modalities": ["text"], "output_modalities": ["decisions"]}`; a loaded one
whose scorer takes images (`ISpanScorer.SupportsImages`, Clef with its tower, #1250) lists `"input_modalities": ["text", "image"]` (a model not
loaded yet is listed as text: whether it has a tower is known only once loaded).

## 6. Microsoft.Extensions.AI

`SharplightChatClient` implements `IChatClient`: messages and tools are rendered with the model's chat template, reasoning
becomes `TextReasoningContent`, tool calls become `FunctionCallContent` (wrap with `UseFunctionInvocation()` to run them) and
images are `DataContent`. `SharplightEmbeddingGenerator` implements `IEmbeddingGenerator<string, Embedding<float>>`.

```csharp
var services = new ServiceCollection().AddSharplight();
services.AddSharplightChatClient(o => { o.ModelPath = "qwen3-4b-q4_k_m.gguf"; o.Devices = [slot]; }, client => client.DefaultReasoning = ChatReasoning.Off)
    .UseFunctionInvocation();
services.AddSharplightEmbeddingGenerator(o => { o.ModelPath = "bge-small-en-v1.5"; o.Devices = [slot]; });

var provider = services.BuildServiceProvider();
var chat = provider.GetRequiredService<IChatClient>();
var answer = await chat.GetResponseAsync("Why is the sky blue?");
Console.WriteLine(answer.Text);
```

`ServingChatClient` is the `IChatClient` over the serving engine (a `ModelService`, e.g. a chat model of a `ModelHost`): calls share
the model with every other request through the engine's FIFO queue (`Tenant` and `Priority` take effect on a batching
engine from Sharplight Server, the sequential engine ignores them; `CachePartition` / `CacheSalt` keep a session's reusable context apart). Both clients take options of the same
shape, classes with settable properties and the same names for the same things: `ModelId`, `DefaultMaxOutputTokens`, `DefaultSampling`
(`SamplingOptions`), `DefaultReasoning` (`ChatReasoning`; per call `ChatOptions.Reasoning`) and `ResponseFormatHint`; the serving client adds
`Tenant`, `CachePartition`, `CacheSalt`, `Priority`, `DefaultSystemPrompt` and `Timeout`, the session client `ToolCallParsers`, `ImageDecoder`
and `TemplateVariables`. A custom `IToolCallParser` names its own block markers (`StartMarker` / `EndMarker`); without a parser list the
client picks the built-in parsers by chat template (Gemma 4, else Hermes / Qwen3 JSON and Qwen3.5 XML).

The default backend of `SharplightChatClient` runs one generation at a time. To let many concurrent callers share a model, implement
`ITextGenerationBackend` (`GenerateAsync(TextGenerationBackendRequest, TextGenerationBackendResult, ...)`) and pass it to the
`SharplightChatClient` constructor (`ownsModel` disposes it with the client), or use `ServingChatClient`. See also
[extensions-ai.md](extensions-ai.md).

The other task kinds map the same way: `SharplightSpeechToTextClient` (`ISpeechToTextClient` over an `ISpeechRecognizer`, WAVE input),
`SharplightTextToSpeechClient` (`ITextToSpeechClient` over an `ISpeechSynthesizer`, WAVE output) and `SharplightImageGenerator`
(`IImageGenerator` over a Sharplight image generator, PNG output). `services.AddSharplightSpeechToTextClient(key)`,
`.AddSharplightTextToSpeechClient(key)` and `.AddSharplightImageGenerator(key)` wrap the container's task clients.

## 7. Precompilation: portable code and device code for every provider

Every execution provider implements a two-stage code generation contract on `IExecutionProvider`; the CPU returns empty sets, so
hosts treat all providers alike (details and the Metal mapping: [model-format.md](model-format.md#two-stage-precompilation)).

```csharp
using var services = SharplightDefaults.CreateServiceProvider();
foreach (var (provider, availability) in services.GetRequiredService<ExecutionProviderCatalog>().Discover().Where(p => p.Availability.IsAvailable))
{
    foreach (var info in provider.GetDevices())
    {
        using var device = provider.OpenDevice(info);
        // Stage 1: portable code (SPIR-V for Vulkan) for the device's profile; needs no driver, works for absent devices too.
        PortableCodeSet portable = await provider.CompilePortableAsync(new PortableCompilationRequest(device.CreateProfile(), workload), ct);
        // Stage 2: the driver's compiled form for exactly this device and driver (Vulkan: pipeline binaries or a pipeline cache).
        DeviceCodeSet binaries = await provider.CompileDeviceSpecificAsync(device, portable, ct);
        packages.AddArtifacts(path, [portable.ToArtifactSet(), binaries.ToArtifactSet()]); // PackageTools from the container
    }
}
```

`workload` (a `CompilationWorkload`) compiles the model's graphs on the device it is given, recording into the
`CompilationArtifacts` it is given. For packages, `PackageTools.PrecompileAsync(path, [PrecompileTarget.AllDevices(provider)], options, progress, ct)` does
all of this: the loaders' graphs as the workload, identical devices sharing their sets, a `PackagePrecompileResult`, and one
crash-safe in-place write. Loads pick the best stored stage per kernel on their own (device binary, else portable code, else
compile), and validate device code before the driver sees it. After a load, `CompilationArtifacts.CompileDeviceCodeAsync(providers)`
turns what it compiled into device code (`LlmModel.Artifacts`, `TaskModel.Artifacts`).

The same artifact sets also live in a second place: the per-user `ArtifactStore` (`artifacts` in the cache folder of the storage
layout, `ArtifactStore.DirectoryFor(layout)`; see [storage.md](storage.md)). It uses the descriptors, set ids, keys, tiers and matching of the sets in a package, one subdirectory per set with
its descriptor in `descriptor.json`. Loads look in the package's sets first, then in the store, and only then compile. New SPIR-V
is written to the store, and so is the driver's pipeline cache, in the pipeline-cache set of the device and driver. Packages change
only when a host precompiles or converts on purpose. The store helps whenever a package cannot: GGUF, Hugging Face and ONNX models
loaded straight from their files, graphs built in code (tests), and kernel development (entries are content addressed, so only
changed kernels compile again). Device code a host made for such a model can be kept there with `ArtifactStore.Add(deviceCodeSet)`.
Every entry file holds its key and a SHA-256, and every descriptor must hash to its directory name, so damaged, foreign or stale
entries are ignored rather than trusted. Writes are atomic, several processes can share the store, and it is size capped
(least recently used entries are evicted past 2 GiB). It lives in the storage layout (`StorageLayout.ArtifactsDirectory`, or the
layout in `DeviceOptions.Storage`); per device `DeviceOptions.KernelCacheDirectory` picks another directory and
`DeviceOptions.UseCompilationCache = false` turns it off (`ArtifactStore.For` has the precedence). `SHARPLIGHT_COMPILATION_CACHE=<dir>` / `=off`
stays a process override of the process's own layout (CI, measurements).

```csharp
var options = new DeviceOptions { KernelCacheDirectory = "/data/sharplight-artifacts" };  // or leave it null: the storage layout's store
using var device = provider.OpenDevice(info, options);
ArtifactStore? store = device.ArtifactStore;                // the store this device reads and records into
foreach (var set in store?.ArtifactSets ?? [])
{
    Console.WriteLine(ArtifactDescriptor.Format(set.Descriptor));
}
```

## Conventions

- Types that own device memory or threads (`LlmModel`, `TaskModel`, every task client, `IGenerationEngine`,
  `ModelHost`, `VisionEncoder`) are `IDisposable`; dispose them in reverse order of creation (a
  service container does that for the clients and models it created).
- Engines (`IGenerationEngine`), `ModelHost`, and `ModelService` are thread-safe (task clients serialize their requests). Sessions, generators and
  samplers are not: one thread at a time.
- Request options are immutable records with defaults that work. Load and host options are classes with settable properties for
  Microsoft.Extensions.Options: `TaskLoadOptions` and its kind-specific subclass `LlmLoadOptions`
  (`TaskLoadOptions.ForKind(kind)` gives a kind's defaults), plus `AdapterOptions`, the provider and importer options and `SharplightServerOptions`.
  Only `Devices` is required (checked when the model is compiled or loaded).
- Collections on options: a settable options class has `ISet<string> DisabledFeatures { get; set; }` (`DeviceOptions`,
  `KnownDeviceOptions`, `TaskLoadOptions`), initialized empty and case-insensitive; an immutable record has
  `IReadOnlySet<string> DisabledFeatures { get; init; }` (`CompileOptions`, `PrecompileOptions`). The hosting JSON shapes keep lists.
- Execution providers have one shape (#1091): a single constructor `XxxProvider(XxxProviderOptions? options = null)` (what
  `services.AddXxxProvider(o => ...)` calls), a `public const string ProviderName` (`cpu`, `vulkan`, `cuda`, `metal`), and
  provider-specific compile stages and capability queries only through the Core interfaces (`IExecutionProvider.CompletePortableCodeAsync` /
  `SupportsWeightType`, `IOfflineDeviceCodeCompiler`). Which GPUs a provider lists is an `Include*` switch named after the kind it adds:
  `VulkanProviderOptions.IncludeIntegrated` / `CudaProviderOptions.IncludeIntegrated` (default true), `MetalProviderOptions.IncludeDiscrete`
  (default false: Apple silicon only); `VulkanProviderOptions.VisibleDevices` pins enumeration indices.
  Device-level choices are typed `DeviceOptions` properties: `Threads` (CPU; overrides `CpuProviderOptions.Threads`, the provider's
  default), `MemoryBudget`, `SubmissionBudget`, `ConcurrentWorkgroups`, `SubgroupSize` / `MaxSharedMemoryBytes` (Vulkan diagnostics), the
  kernel store (`UseCompilationCache`, `KernelCacheDirectory`, `Storage`, in that precedence, see `ArtifactStore.For`), `DisabledFeatures`
  and `MemoryLimits`.
- Native libraries are located by options (#1091), with the old variable as the fallback: `VulkanProviderOptions.LibraryPath`
  (`SHARPLIGHT_VULKAN_LIBRARY`, macOS / Android), `CudaProviderOptions.RuntimeDirectory` / `BlasDirectory` (`SHARPLIGHT_CUDA_RUNTIME_DIR` /
  `SHARPLIGHT_CUDA_BLAS_DIR`), `SharplightVideoOptions.FfmpegDirectory` (`SHARPLIGHT_FFMPEG_DIR`), `NativeAudioDeviceOptions.LibraryPath`
  (`SHARPLIGHT_AUDIO_LIBRARY`). The loaders are process-wide and load once: an option takes effect when the provider / codec that carries it
  is created before the first load, and a different value afterwards throws `InvalidOperationException`.
- Failures that a caller can act on are typed exceptions: `EngineException` and its subclasses for admission, `ModelHostException`
  and its subclasses for hosting, `DeviceOutOfMemoryException` (an `OutOfMemoryException`) when a device has no memory left after
  every fallback.
- Feature toggles (#491): the engine's diagnostic, tuning and A/B switches (`SHARPLIGHT_NO_DUAL`, `SHARPLIGHT_CPU_INT_GEMM`, ...,
  documented on each project's `DiagnosticSwitches`) are process-wide and read through `Sharplight.Runtime.FeatureToggles`. Hosts set
  them process-wide — `SharplightHostingOptions.FeatureToggles` (`"featureToggles": { "NO_DUAL": "1" }` in the hosting JSON / configuration
  section) or `FeatureToggles.Set` / `Apply` at startup; names may leave out the `SHARPLIGHT_` prefix. Options carry no toggles (#1081:
  `TaskLoadOptions.FeatureToggles`, #1091: `DeviceOptions.FeatureToggles` are gone — a second model or device with other values could only
  fail). Reading is engine-internal (#1091: `Read`, `Peek`, `Normalize`, `Prefix` are internal; `FeatureToggles.ParseAssignment(name + "=").Key`
  gives a canonical name); every on / off toggle parses the same way (`1` / `true` / `on` / `yes`, `0` / `false` / `off` / `no`) and numeric
  toggles ignore malformed values instead of throwing.
  A value set from code wins over the environment variable of the same name, which remains the fallback. Most toggles are read once,
  so changing one that was already read to another value throws `InvalidOperationException` instead of being ignored.
  `FeatureToggles.InEffect` lists the toggles read with a value.
  Choices made per model or deployment are typed properties instead (#493), with the toggle of the same meaning only as a process-wide
  measurement override: `DeviceOptions.Threads` (CPU kernel threads; `SHARPLIGHT_CPU_THREADS` is the default for devices opened without it),
  `DeviceOptions.SubmissionBudget` / `ConcurrentWorkgroups` (`SHARPLIGHT_SUBMISSION_BUDGET_MS` / `SHARPLIGHT_CONCURRENT_WORKGROUPS`),
  `VulkanProviderOptions.EnableValidation` / `VisibleDevices` (`SHARPLIGHT_VK_VALIDATION` / `SHARPLIGHT_VK_DEVICES`), the native library
  locations above, the kernel store (`StorageLayout` + `DeviceOptions.UseCompilationCache`; `SHARPLIGHT_COMPILATION_CACHE=<dir>|off` relocates
  or disables the store of the process's own layout),
  `TaskLoadOptions.MatrixPrecision` `Strict` / `Fast` / `Full` / `Reduced` (`SHARPLIGHT_MATRIX_PRECISION`; the one precision knob,
  #1081, with the precedence of the rest in its documentation), `.Experts` (`ExpertOptions`: `.ReadDepth` `SHARPLIGHT_EXPERT_READ_DEPTH`,
  `.PredictionLayers` 0 / 1 / 2 `SHARPLIGHT_EXPERT_PREDICT` / `_PREDICT_AHEAD`, `.Reader` `SHARPLIGHT_EXPERT_READER`, `.CachePolicy`
  `SHARPLIGHT_EXPERT_CACHE_POLICY`, `.HostReserveBytes` `SHARPLIGHT_EXPERT_HOST_RESERVE_MIB`, `.SplitFromLayers` `SHARPLIGHT_SPLIT_EXPERTS`),
  `.SegmentReserveBytes` (`SHARPLIGHT_SEGMENT_RESERVE_MIB`), `.SegmentTiming` (`CompileOptions.SegmentTiming`, `SHARPLIGHT_SEGMENT_TIMING`),
  `.LoadTiming` (`SHARPLIGHT_LOAD_TIMING`, lines to `Log`), `.WeightWarmup` (`SHARPLIGHT_WEIGHT_WARMUP`), `.WarmUp` (task clients prepared at
  load: compiled and run once on a short input, `ITaskClient.PrepareAsync`, `SHARPLIGHT_TASK_WARMUP`, #1463 / #1468), `.FragmentationCheck`
  (`SHARPLIGHT_FRAGMENTATION_CHECK`), `.Adapter.OptimizeGraphs` (`SHARPLIGHT_NO_GRAPH_OPT`), `.AudioFeatureExtraction` `Auto` / `Host` /
  `Graph` (speech recognizers' log-mel front end, `SHARPLIGHT_AUDIO_FEATURES=auto|host|graph`, #752; `Auto`, the default, is the graph on
  CUDA, #817, Metal, #1170, and discrete Vulkan GPUs, #1546), next to `DeviceReserveBytes`,
  `.Performance` (`PerformanceOptions`, #1966: per-load overrides of the speed / precision defaults of the vLLM comparisons, null = the
  engine's rule — `.Bf16ResidualStream` `SHARPLIGHT_RESIDUAL_BF16`, `.Bf16GatedActivations` `SHARPLIGHT_FP4_DUAL_BF16`,
  `.Bf16ProjectionOutputs` `SHARPLIGHT_QKV_OUT_BF16`, `.FusedAttentionGate` `SHARPLIGHT_ATTN_GATE`, `.F16RerankerAttention` (#2059), `.Bf16ConvWindows` `SHARPLIGHT_CONV_WINDOW_BF16` (#2415: bf16 causal-convolution windows beside an f32 recurrent state, resolved into `AdapterOptions.ConvWindowType`), `.QuantizedDenoiserActivations` (#2558: int8 activations in diffusion denoisers' quantized products, default off); carried as `CompileOptions.Performance`),
  `RecurrentStateType` (`SHARPLIGHT_RECURRENT_STATE`), `LlmLoadOptions.DeviceSampling`, `ModelServiceOptions.SpokenFirstAudioHold` /
  `ChatSpokenAnswer.FirstAudioHold` (the longest a spoken answer's voice holds the generation for its first audio, default 1 s,
  `SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS`, #1969; hosting JSON `spokenFirstAudioHold`, serve `--model` key `first-audio-hold-ms`, #1978). The batching scheduler's switches (step floor, rows per sequence, tile-aware prompts, tile
  edges, shape buckets and their price, step pace divisor, spoken first-audio share, step stretch, wave hold, KV admission) are typed
  properties of Sharplight Server's `EngineOptions` since #1969 (server configuration `inference:batching:scheduler:*`). The overrides are read in one internal place (`ProcessOverrides`) when a load resolves
  its settings or `CompiledModel.Compile` runs, never in option initializers.
  Where loads are configured (#497, #1081): hosting JSON `defaults` / `models` entries `matrixPrecision` (`strict` / `fast` / `full` /
  `reduced`), `batchInvariant` (`LlmLoadOptions.BatchInvariant`, #1453), `performance` (`{ "bf16ResidualStream": false, ... }`, member by member over the defaults', #1966), `experts` (`readDepth`, `predictionLayers`, `reader`, `cachePolicy`, `hostReserve`, `splitFromLayers`, `reproducibleDecode`, ...),
  `audioFeatureExtraction` (`auto` / `host` / `graph`, #819), `warmUp` (`TaskLoadOptions.WarmUp`, #1463), `ownVoice` (`ChatModelOptions.OwnVoice`, #1187) and the host-wide
  `cpuThreads`; the CLIs' `--matrix-precision`, `--batch-invariant on|off`, `--bf16-residual` / `--bf16-gated-activations` /
  `--bf16-projection-outputs` / `--fused-attention-gate` / `--f16-reranker-attention` / `--bf16-conv-windows` / `--quantized-denoiser-activations on|off` (serve `--model` keys of the same names), `--expert-read-depth`,
  `--expert-predict 0|1|2`, `--threads`, `--segment-timing`, `--audio-features`, `--warm-up on|off` (both also `sharplight-transcribe`; `serve --model` keys `precision`,
  `expert-read-depth`, `expert-predict`, `audio-features`, `warm-up`, `own-voice`, `first-audio-hold-ms`, `image-tokens`, `default-image-tokens`);
  Studio's load options (*Matrix precision*, *Performance overrides*, *Experts on disk* depth / prediction, *Audio features* and *Warm up at load* for speech recognizers, *Own voice* for language models) and *Settings > Engine > CPU threads*.
  Other ways in (#494): `--toggle NAME=VALUE` of the `sharplight` CLI and the bench tools (`FeatureToggles.ParseAssignment`), Studio's *Settings > Engine >
  Engine toggles*.
- No provider assumes a memory topology or size: memory types, staging sizes and blocks adapt to the device, and
  `DeviceOptions.MemoryLimits` (or `SHARPLIGHT_LIMIT_*`) simulates smaller hardware; see [hardware.md](hardware.md) for each
  provider's requirements and fallbacks.
- The CPU provider's kernels do not depend on the application's JIT settings. By default .NET first compiles a method with loops as
  unoptimized tier-0 code and switches to optimized code only after on-stack replacement and tiering catch up, so the first runs of a
  model (and short benchmarks) would measure unoptimized kernels. Every method with a loop in `Sharplight.Cpu` is marked
  `MethodImplOptions.AggressiveOptimization` and compiled fully optimized on first use, whatever `TieredCompilationQuickJitForLoops`
  the application sets. In an application with the .NET defaults, runs 1-5 of resnet50 on the CPU averaged about 48 ms without the
  attribute and 10 ms with it.
