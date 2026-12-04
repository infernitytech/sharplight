# Code shared by the importers (#1528)

The 18 `Sharplight.Import.*` projects (about 108k lines) were audited for logic written more than once (2026-12-04). This
page lists what was found, where the shared copy lives (or will live) and what is still open. Graph-level fusions and
BatchNorm folding are out of scope here (#1526, #1527).

**Rule** (human, 2026-12-04: "we do not want duplicate code"): format-neutral building blocks live in `Sharplight.Core`;
code tied to one file format lives in the project that owns the format and the others reference it; no importer references
another importer only to borrow a helper. Before writing a helper in an importer, look here and in the CLAUDE.md note
"Where shared import code lives".

## Done in #1528

| Duplicate | Copies before | Shared home now | Lines saved |
| --- | --- | --- | --- |
| Decode a stored tensor to f32 (f32 / f16 / bf16 / f64 / ints / FP8 / block types) | `HfTransforms.DecodeF32` (HuggingFace), `WeightConversions.ReadFloats` (Core/Architectures), `DiffusionLoraPatch.Decode` and `Conv3dKernels.Floats` / `F32Bytes` (Diffusers), `TorchWeightNorm.Floats` (PyTorch), `Inkling2DsparkHfMapping.ReadRows` | `Sharplight.Models.WeightValues` (`ReadFloats`, ranged `ReadFloats`, `ToBytes`, `ToF32`, `IsFloat`) | ~150 |
| Lazy f32 conversion / reshape | `HfTransforms.ToF32`, `WeightConversions.ToF32` | `WeightValues.ToF32` | ~20 |
| Generic weight transforms (`Plain`, `Elementwise`, `NormPlusOne`, `ReorderVHeads`) borrowed by AceStep, SeedVr, StableAudio, VoxCpm through HuggingFace's InternalsVisibleTo | `HfTransforms` (HuggingFace) | `Sharplight.Models.WeightTransforms` (Core) | 0 (de-borrowing) |
| weight_norm fold `g·v/‖v‖`, last-axis fold, LSTM bias sum | `HfWeightNormFolding` (HuggingFace) and `TorchWeightNorm.Fold` / `Sum` (PyTorch), same arithmetic | `Sharplight.Models.WeightNormFolding`; `TorchWeightNorm.Fold` / `Sum` are one-line adapters over it | ~60 |
| FP8 (E4M3 / E5M2 / block-scaled E4M3) decoding | `HfFp8Codec` (HuggingFace), needed by Core's decode too | `Sharplight.Tensors.Fp8Codec` | 0 (move) |
| Managed ggml block decoders (Q*_0/1, K-quants, IQ, TQ, MXFP4, NVFP4) | `GgmlBlockDecoder` (Gguf), borrowed by Diffusers | `Sharplight.Tensors.BlockDecoder` | 0 (de-borrowing) |
| GPT-2 `bytes_to_unicode` table | Core `Tokenizers/Bpe/ByteEncoding`, `HfTokenizerTranslator.ByteToUnicode` (Tiktoken / Tekken / Whitespace), `WhisperCppVocabulary.ByteAlphabet`, `DeepseekV41Engram.ByteLevelBytes` (inverse) | `Sharplight.Tokenizers.Bpe.ByteEncoding` (`ByteToChar`, `TryGetByte`) | ~45 |

Verification: weights, attachments and metadata of 15 models hashed through `ModelImporterCatalog` with the `main` build
and with the branch were identical (HF: EnCodec 24 kHz, wav2vec2-base-960h, MusicGen small, MiniCPM-o 2.6 ChatTTS,
tiny Inkling2, tiny Zaya1, tiny Kimi K2.5-VL, tiny DeepSeek-V4, torchao float8wo / int4-f8dyn; Gguf: Parakeet Q8_0;
Diffusers: tiny Wan 2.x, SD 1.5 Q8_0 GGUF; WhisperCpp: ggml-tiny f16 / q5_1).

## Done in #1534 (graph builders)

The importers build no graphs; the builders they feed in `Sharplight.Core/Architectures` repeated small blocks.

| # | Duplicate | Copies before | Shared home now |
| --- | --- | --- | --- |
| G1 | `Linear` / `LayerNorm` / `Conv1d` module wrappers | private `Linear` in AceStep, HiggsAudioCodec, Hunyuan3D, Conformer encoder / ASR, Zapformer, `AudioTowerLayers.Linear`; ~20 LayerNorm wrappers (Da3, Hunyuan3D, Kokoro text, Higgs, SAM / SAM2, Vggt, TripoSR, SwinIR, Wav2Vec2, Stable Audio, Vocos, Chatterbox, MiniCPM-o token2wav, `TowerBlocks` / `DiffusionBlocks` / `SpanScoring.LayerNorm`); Conv1d wrappers in Dac, Higgs, Oobleck, SNAC, `KokoroBlocks.Conv` (Kokoro, Chatterbox), CosyVoice `Causal`, Chatterbox estimator / flow encoder, MiniCPM-o token2wav, Qwen3-TTS codec, Qwen2.5-Omni token2wav; identical 2-D `Conv` / `ConvTranspose` wrappers in Da3, Vggt, SAM2 image encoder, ConvNeXt, RRDBNet | `GraphBuilder` extension members `LinearModule`, `LayerNormModule` (bias when present), `Conv1dModule` (optional bias, symmetric or explicit padding, stride / dilation / groups / pad mode), `Conv2dModule`, `ConvTranspose2dModule` in `Graph/GraphBuilderModules.cs` |
| G2 | Snake epsilon + wrapper; SnakeBeta | `SnakeEpsilon` + wrapper in Dac, Higgs, AudioVaeV2, SNAC; SnakeBeta in Oobleck, Qwen3-TTS codec, Qwen2.5-Omni token2wav | `SnakeActivation.Apply(b, x, alphaName)` (`SnakeActivation.Epsilon`), `ApplyModule`, `ApplyBeta` |
| G3 | Snake residual blocks | `KokoroBlocks.SnakeResBlock` (AdaIN), Chatterbox / CosyVoice (causal) HiFT ResBlock1; the DAC residual unit in Dac, Higgs, Oobleck | `VocoderBlocks.SnakeResBlock` (alpha / conv name formats, pre-activation hook, causal flag), `VocoderBlocks.SnakeResidualUnit` |
| G4 | Hann / Hamming window constants | CosyVoice, Kokoro, Vocos, Chatterbox, WavTokenizer; hand-rolled Hamming in MiniCPM-o token2wav | `VocoderBlocks.HannWindow`, `Window.Hamming` |
| G5 | float[] → constant bytes | `KokoroBlocks.Bytes` (used by 10 graphs) and private copies in Da3, Conformer, DisentangledPositions, WavTokenizer, DETR, RF-DETR, RT-DETR (+ PP-DocLayout), VisionTower, Zapformer | `b.Constant(name, shape, ReadOnlySpan<float>)`, `WeightValues.ToBytes` |
| G6 | f32-only weight readers | MiniCpmoToken2WavVoice, Qwen25OmniToken2Wav (`IWeightSource`), SeedVrTransformerGraphBuilder | `WeightValues.ReadF32(IWeightSource)`, `WeightValues.ReadFloats` |

Graphs keep their nodes, inputs, value ids and constant data; Conv1d nodes may now carry their default attributes explicitly
(`stride` / `dilation` = 1) or drop explicit defaults (`groups` = 1, `pad_mode` = "zeros"), and Qwen2.5-Omni's SnakeBeta multiplies
`alpha · x` instead of `x · alpha`. Left alone: wrappers with model-specific logic (Chronos / T5 / TimesFM / Moirai f32-activation
MatMuls, Gemma 4 / vision-tower clamped linears, Mimi / Encodec / AudioVaeV2 streaming convolutions, 2-D convolutions with weight permutes, fused activations or a bias read first).

## Open (follow-up issues)

Rows are grouped by follow-up issue; each issue lists its files so they can run in parallel.

| # | Duplicate | Copies | Proposed shared home | Est. lines saved | Issue |
| --- | --- | --- | --- | --- | --- |
| R1 | Safetensors reader (`SafetensorsFile` / `Tensor` / `Checkpoint`, `OpenTorch`) lives in HuggingFace; 9 importers reach it through InternalsVisibleTo (F5Tts, SeedVr only for this) | `Import.HuggingFace/Safetensors*.cs` | a small neutral checkpoint project (or Import.PyTorch) every importer may reference | 0 (de-borrowing) | #1532 |
| R2 | mmap file wrapper | `Onnx/MappedFile.cs`, `Gguf/GgufFile.cs`, `HuggingFace/SafetensorsFile.cs`, `PyTorch/TorchCheckpointFile.cs`, `WhisperCpp/WhisperCppFile.cs` | `Core/Storage/MappedFile.cs` | 100-130 | #1532 |
| R3 | torch tensor `IWeightSource` | `PyTorch/TorchTensorSource.cs`, `PyTorch/TorchTensorWeightSource.cs`, `Diffusers/TorchWeightSource.cs` | one class in Import.PyTorch | ~50 | #1532 |
| R4 | torch dtype → `DataType`, open-by-extension | `Diffusers/TorchCheckpoints.cs`, `Diffusers/CheckpointTensors.cs`, `HuggingFace/SafetensorsFile.cs`, `HfHiggsWeights.cs`, `HfVptqModule.cs`, `SeedVr/SeedVrFiles.cs` | `TorchDType.ToDataType()`, one `CheckpointFiles` helper | 60-80 | #1532 |
| P1 | DI registration of torch-checkpoint importers | 10 `DependencyInjection/*ServiceCollectionExtensions.cs` | `AddTorchModelImporter<T>` in Import.PyTorch | 80-120 | #1533 |
| P2 | dispose-on-failure + model name from path | 9 small `*Importer.cs` | `ImporterScope` in Core/Models | 70-90 | #1533 |
| P3 | weight_norm pair loop (gain/direction suffixes) | Chatterbox, CosyVoice, VoxCpm, Xtts, Kokoro, Snac, HF Wav2Vec2 / Oobleck / MiniCPM-o / StableAudio | `WeightNormFolding.Pairs` | 60-80 | #1533 |
| P4 | torch options boilerplate | Xtts (3×), SeedVr, VoxCpm, Chatterbox, AceStep, Qwen2.5-Omni talker, Hunyuan3D, Diffusers | `TorchCheckpointOptions.With(...)` | 60-80 | #1533 |
| P5 | read a torch tensor in logical order | AceStep, Chatterbox, Xtts | `TorchTensorEntry.ReadLogical` | ~30 | #1533 |
| P6 | tokenizer discovery + translator glue | AceStep, StableAudio, Chatterbox, VoxCpm, PocketTts, Qwen2.5-Omni talker, MiniCPM-o | `HfTokenizerTranslator.TryAddFromDirectory` | 40-60 | #1533 |
| P7 | ONNX-derived importer probe | SileroVad, Ultralytics | `OnnxProbe.TryProbe` | ~40 | #1533 |
| C1 | JSON scalar getters with fallback | ~46 private statics in ~33 HF / VoxCpm / StableAudio files | `JsonElement` extension members in Core `Models/JsonValues.cs` | 150-200 | #1535 |
| C2 | CLIP / ImageNet / 0.5 normalization constants | ~20 HF vision mappings | `Core/Tasks/Vision/ImageNormalization.cs` | 40-50 | #1535 |
| C3 | `image_mean` / `image_std` readers | 11 HF vision mappings | `HfImageProcessorConfig` | 30-40 | #1535 |
| C4 | `model.` prefix stripping / re-rooting | ~10 HF mappings | `HfNames` | 30-40 | #1535 |
| C5 | per-folder `config.json` reads | ~30 Diffusers `*Folder.cs` | `ComponentFolder.ReadConfig` | 40-60 | #1535 |
| N1 | bf16 round-to-nearest-even (NaN handling differs!) | ~11 copies in Core, Cpu, Distributed, HF quant files | `Core/Tensors` `BFloat16` helper | 50-60 | #1536 |
| N2 | E4M3 / E2M1 tables | `HfFpQuantWeights`, `HfFp4Weights`, `HfQuarkFloatWeights`, `Cpu/Quant.Fp8.cs` | `Fp8Codec` | 40-50 | #1536 |
| N3 | span / ranged f16-bf16 decoders | ~14 sites (HF quant, Gguf PrismHadamard / Nvfp4, Onnx OnnxConst, Diffusers LoraCheckpoint, Core synthesizers, HostTensor) | `WeightValues.Decode(type, bytes, span)` | 100-150 | #1536 |
| N4 | managed block decoders vs CPU reference paths | `Tensors/BlockDecoder*.cs`, `Cpu/Quant*.cs` | share reference paths only | unknown | #1536 |
| N5 | RoPE row permutation (interleaved ↔ rotate-half) | Gguf `DecoderGgufMapping` (+ Chameleon, GraniteSwitch), HF `MoshiImporter`, `Mistral3VisionHfMapping` | `RopePermutation` in Core/Models | 30-40 | #1536 |
| N6 | lazy 2-D transpose | Gpt2, OpenClip, CosyVoice ONNX mapping, Dia, VoxCpm2, Zapformer | `WeightTransforms.Transpose2D` | 70-90 | #1536 |

## Checked, no duplication

- Mel filter banks and STFT parameters: one implementation (`SlaneyMelFilterBank`, `HtkMelFilterBank` in
  `Core/Tasks/Audio`); importers only write metadata or ship the filters as attachments.
- Rotary tables: importers copy `rope_theta` into metadata; tables are built in Core.
- GPTQ / AWQ unpacking: one implementation each (Onnx and HF paths are different layouts).
- The GGUF and HF tokenizer paths share only the byte-level table (done above); `GgufMetadataView` and `HfConfig` are typed
  accessors of different file formats.
- `ClipVocabulary.ByteSymbols` (Diffusers) lists the byte symbols in CLIP's vocabulary order, not by byte value; it is not a
  copy of `ByteEncoding`.
