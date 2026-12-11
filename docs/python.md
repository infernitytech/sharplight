# Python

`bindings/python` is the `sharplight` Python package (#2038): Python bindings of the [C API](c-api.md), the NativeAOT library
`Sharplight.Native`, through `ctypes`. No .NET runtime, compiler or other Python package is needed (numpy is optional); the platform
wheels bundle the native library. The package's [README](../bindings/python/README.md) is the user guide (also the PyPI page); this
page is the maintainer's view.

```python
import sharplight

with sharplight.Engine() as engine:
    model = engine.load_model("SmolLM2-135M-Instruct-Q8_0.gguf", device="cpu")
    print(model.chat("What is the capital of France?").text)
    for piece in model.stream("Tell me a story."):
        print(piece, end="", flush=True)
```

## What it covers

| Python | C API |
| --- | --- |
| `Engine(storage_root, providers, log_level, on_log, vulkan_library, vulkan_devices, device_memory_limit, max_allocation, feature_toggles)`, `close()` / `with` | `sharplight_engine_create` / `_destroy`; logs go to the `logging` logger `sharplight` unless `on_log` is given |
| `Engine.devices`, `select_device`, `restart_required`, `plan_fit`, `precompile` | `sharplight_engine_get_devices`, `_select_device`, `_get_restart_required`, `_plan_fit`, `_precompile` |
| `Engine.create_model` / `load_model`, `Model.load` (progress, cancellation), `unload`, `info`, `load_statistics`, `task_info`, `close` | `sharplight_model_*` |
| `Model.chat` (messages as strings or OpenAI-shaped dicts with text / image / audio / video parts — an image part's token budget: `detail` (`auto` / `low` / `high`) or `max_tokens`, mapped by `_engine._image_budget` to `sharplight_chat_part.image_tokens` (#2704); video: video: decoded `frames` + `fps`, optional audio track, tools, JSON schema, stop strings, penalties, logit bias, thinking, `on_text`, `on_audio`), `Model.stream` (an iterator of text pieces), `Model.warm_up` | `sharplight_model_chat`, `_warm_up` |
| `Model.transcribe` (a WAV path, `Audio`, numpy / `array('f')` / list samples) | `sharplight_model_transcribe` |
| `Model.transcribe_live` → `LiveTranscription` (`push`, `finish`, context manager; `TranscriptUpdate`s to `on_update` or by iterating / `poll`; `text`, `final_text`) | `sharplight_live_transcription_start` / `_push` / `_finish` |
| `Model.converse` → `SpeechConversation` (`push`, `finish`, `cancel`; `ConversationText` / `Audio` to `on_text` / `on_audio` or by iterating) | `sharplight_speech_conversation_*` |
| `Model.embed` (`out=`), `rerank`, `classify_text`, `synthesize_speech` (`out=`) | `sharplight_model_embed`, `_rerank`, `_classify_text`, `_synthesize_speech`; `out` = `sharplight_output_allocator` |
| `Model.embed_multi_vector` (`out=`; `MultiVectorEmbeddings.max_sim`), `embed_sparse` (`SparseVector.dot`) | `sharplight_model_embed_multi_vector`, `_embed_sparse` |
| `Model.classify_zero_shot`, `classify_tokens`, `extract_entities` (entity offsets as Python character offsets) | `sharplight_model_classify_zero_shot`, `_classify_tokens`, `_extract_entities` |
| `Model.score_spans`, `decide` (questions as dicts; `Decisions["id"]`) | `sharplight_model_score_spans`, `_decide` |
| `Model.forecast` (one or several series, quantiles, covariates, joint forecasts) | `sharplight_model_forecast` |
| `Image` (`PixelFormat` RGB8 / RGBA8 / BGRA8 / GRAY8 + stride; `from_numpy`, `from_pil`, `open`, `to_numpy`, `to_pil`, `save`); image arguments also take a path, a numpy array, a Pillow image or a dict | `sharplight_image` |
| `Model.classify_image` (labels or zero-shot candidates), `embed_images`, `embed_image_texts`, `detect_objects`, `estimate_depth`, `segment_image`, `encode_image` → `EncodedImage.segment` / `size` / `close`, `segment_semantic`, `recognize_text`, `upscale_image` | `sharplight_model_classify_image`, `_embed_images`, `_embed_image_texts`, `_detect_objects`, `_estimate_depth`, `_segment_image`, `_encode_image`, `sharplight_segmentation_image_*`, `_segment_semantic`, `_recognize_text`, `_upscale_image` |
| `Model.image_generation_info`, `generate_image` (image-to-image, inpainting, reference images, `ImageControl` ControlNets, tiny autoencoder) | `sharplight_model_get_image_generation_info`, `_generate_image` |
| `Model.video_generation_info`, `generate_video` (first / last frame), `video_enhancement_info`, `enhance_video` → `Video` (frames, sound track) | `sharplight_model_get_video_generation_info`, `_generate_video`, `_get_video_enhancement_info`, `_enhance_video` |
| `Model.mesh_generation_info`, `generate_mesh` (images or `MeshView`s, prompt) → `Mesh` (positions, normals, colors, indices, GLB bytes) | `sharplight_model_get_mesh_generation_info`, `_generate_mesh` |
| `on_progress=` of the generations: `GenerationProgress` (phase, step, fraction, preview images), cancellation | `sharplight_generation_progress`, `sharplight_generation_callback` |
| `Model.detect_voice`, `embed_audio`, `embed_audio_text`, `classify_audio`, `identify_language` (`LanguageIdentification`), `separate_audio`, `encode_audio` / `decode_audio` (`AudioCodes`), `generate_music` (melody, `on_audio` previews), `generate_audio` (lyrics); `AudioProgress` | `sharplight_model_detect_voice`, `_embed_audio`, `_embed_audio_text`, `_classify_audio`, `_identify_language`, `_separate_audio`, `_encode_audio`, `_decode_audio`, `_generate_music`, `_generate_audio`, `sharplight_audio_progress` |
| `Model.create_voice_activity_stream` → `VoiceActivityStream` (`push`, `flush`, `reset`, `frame_count`, `info` → `VoiceActivityStreamInfo`, `close` / `with`) | `sharplight_vad_stream_*` |
| `Cancellation` | `sharplight_cancellation_*` |
| `read_wav` / `write_wav` | (Python only: PCM 8 / 16 / 24 / 32-bit and float WAV) |

Every group of the C API is bound.

## Design

- **Modules.** `_native.py` (C layout), `_core.py` (status checks, result access, `_Guard`, `Cancellation`, sample / image buffers, the
  output allocator `_Output`), `_engine.py` (`Engine`, `Model`, chat), `_streams.py` (`LiveTranscription`, `SpeechConversation`),
  `_text_tasks.py`, `_vision.py`, `_generation.py`, `_audio_tasks.py` (the task mixins of `Model`), `_images.py` (`Image`, image
  arguments `image_struct`, which `_core._image` uses too, the internal allocator `Output`), `_types.py` (result dataclasses). Task modules import helpers from `_core`, never
  from `_engine` (which imports them: no cycles).
- **One layout module.** `sharplight/_native.py` mirrors the header's structs (ABI 2) and declares the functions; nothing else knows the
  C layout. `tests/test_layout.py` compiles a C program against `sharplight.h` and compares every struct's size and field offsets with the
  ctypes classes, so a header change that is not mirrored fails the tests (also on Windows and macOS in CI). Results with stride arrays
  are walked by their `*_size` (`_native.at`), fields added later are read only below `struct_size` (`_engine._has`).
- **Copied results.** Every C result is copied into frozen dataclasses (`_types.py`) and released with `sharplight_free` at once; large
  float arrays become `array('f')` (buffer protocol: `numpy.asarray` / `Embeddings.to_numpy()` / `Audio.to_numpy()` without a copy).
  `out=` (#2045; `embed`, `embed_multi_vector`, `synthesize_speech`) passes a `sharplight_output_allocator` instead: the engine writes the
  float array into the caller's buffer (a writable C-contiguous buffer, or a callable `count -> buffer` for sizes known only after the
  run, e.g. `lambda n: numpy.empty(n, numpy.float32)`), and the result's `data` / `samples` is a `memoryview` of it. A too-small or
  read-only buffer makes `allocate` return NULL after recording a `ValueError` in the call's `_Guard`, which the call raises instead of
  the library's `OUT_OF_MEMORY`.
- **Internal output buffers** (#2046). The vision, generation and audio task calls pass a `sharplight_output_allocator` (`_images.Output`, one per
  call): every large array (pixels, frames, samples, depth / class / alpha maps, logits, embeddings, codes, mesh arrays) is allocated as a
  `bytearray` of its own (aligned inside it), the library writes straight into it, and the result holds it as a `memoryview` (`'f'`, `'i'`
  or bytes) — no copy and no `sharplight_free` for those arrays. An array the library did not place through the allocator is copied out
  of the result (`Output.view`), so a library that reserves fewer arrays stays correct. The allocator callback never raises (NULL = out
  of memory). Previews in progress callbacks are copied (valid during the callback only).
- **Images in.** `_images.image_struct` passes the caller's pixels without a copy where it can (bytes, writable buffers, numpy arrays
  incl. row-strided crops: `stride` = the array's row stride); the library copies them during the call.
- **GIL.** ctypes releases the GIL during every foreign call, so requests from several Python threads run at once (`slots`) and
  `Model.stream` runs the request on a worker thread that feeds a queue.
- **Mixins.** The task methods live in `_text_tasks.py` (`_TextTasks`), `_vision.py` (`_VisionTasks`), `_generation.py`
  (`_GenerationTasks`) and `_audio_tasks.py` (`_AudioTasks`), which `Model` inherits; they take the shared helpers from `_core`. Their
  results are frozen dataclasses of the same modules.
- **Callbacks.** Log, progress, text and audio callbacks come on the engine's threads (ctypes takes the GIL). A callback must not unwind
  into the library: `_Guard` keeps the first exception, cancels the call (its own `Cancellation`, or the one passed in) and raises it after
  the call returned. The log callback stays alive until the engine is destroyed (`weakref.finalize`, which also runs at interpreter
  exit, so no callback reaches a finalizing interpreter).
- **Sessions** (live transcription, conversations; #2045): updates come on an engine thread. Without a callback they go into a queue the
  session iterates (blocking until `finish` returned: iterate on another thread than the pusher, or after `finish`) or `poll`s. The
  callbacks write a separate state object, not the session, so an abandoned session is collected: its finalizer cancels and finishes
  it. A caller's `Cancellation` is passed to the library as is (callback errors and `cancel()` cancel it), else the session has its own;
  `cancel()` also works while `finish` waits. `with` finishes at the end of the block, cancelling first when the block raised.
- **Handles.** Engines, models and cancellations are destroyed by `close()`, `with`, or their finalizer; a model keeps its engine alive.
  The library itself cannot be unloaded (NativeAOT).
- **Library lookup** (`_native.load_library`): an explicit path, `SHARPLIGHT_LIBRARY` (file or folder), `sharplight/_lib` of the wheel,
  `ctypes.util.find_library`, the loader's search path. The library's ABI must equal `sharplight.ABI_VERSION`.

## Wheels

`bindings/python/tools/build_wheel.py <sharplight-c-VERSION-RID folder or archive>` builds `sharplight-<version>-py3-none-<platform>.whl`
from a C API package (packaging/c-api/package.sh): the Python sources plus the package's `lib/` as `sharplight/_lib` (the library, Slang;
linux-x64 / win-x64 also NVRTC and the CUDA headers, about 75 MB compressed), its licenses as wheel license files. The version is the
package's in PEP 440 form (`0.6.0-alpha.639` → `0.6.0a639`). Platforms: `manylinux_2_34_x86_64` / `_aarch64` (glibc 2.34: Slang's
floor), `macosx_14_0_arm64`, `win_amd64`, `win_arm64`; no Android wheels. Standard library only, deterministic.

CI (`.github/workflows/c-api.yml`, step "Python wheel" of each runtime's build job): `bindings/python/tools/ci-test.sh` builds the wheel,
installs it into a new environment and runs `bindings/python/tests` against it with the smoke test's SmolLM2-135M-Instruct and
whisper-tiny.en on the CPU. The wheel goes into the `c-api-<rid>` artifact and, from release branches, into the GitHub release assets.
Publishing to PyPI is not set up yet.

## Development and tests

```sh
dotnet publish src/Sharplight.Native -c Release -r linux-x64 -o out
export SHARPLIGHT_LIBRARY=$PWD/out
pip install -e "bindings/python[test]"
pytest bindings/python/tests        # models: SHARPLIGHT_TEST_* in tests/conftest.py, default ~/models paths; missing ones skip
```

Models of the #2045 tests (each skips when missing; `SHARPLIGHT_TEST_*` in tests/conftest.py): the text task kinds load from `.slm` only
(convert with `samples/Sharplight.Convert`): answerai-colbert-small-v1, granite-embedding-30m-sparse, nli-deberta-v3-xsmall, dslim/bert-base-NER,
tiny-random-gliner, chronos-bolt-tiny (all under `~/models/slm`), the tiny Decision 2.0 GGUF (artifact
`models/tiny-random-vllm-decision2-f32-issue-1203.gguf`), tiny-random-qwen2_5-omni (`--no-paired`; video parts) and
tiny-random-qwen2_5-omni-speech (conversations) as `.slm`. Measured on the Mac mini (M6, CPU, 2026-12-07, Python 3.9): 57 tests pass
in 18 s with canary-1b-v2 as the speech model, Qwen3-0.6B Q8_0 as the chat model and tiny-moshi-tts as the TTS model.

The vision, generation and audio task tests (#2046) take their models from `SHARPLIGHT_TEST_<NAME>`, else the C API smoke test's
`SHARPLIGHT_SMOKE_<NAME>` (tools/c-api-check/run.sh), else a default (`tests/task_models.py`): the vision models of `~/models/vision/slm`
and, in `~/models/python-tests`, tiny-random FLUX / CogVideoX (+ I2V) / Stable Audio, Silero VAD and EnCodec 24 kHz as `.slm` (artifact
`models/python-task-models-issue-2046.tar.gz`, extract into `~/models`). Measured on 9031898e6dc8 (EPYC 7543, CPU device, 2026-12-07,
Python 3.12): every vision / generation / audio test but video enhancement, 3D and music runs in about 17 s for the whole suite; CLAP
(`laion/clap-htsat-unfused`) and htdemucs (`KeighBee/demucs`) pass through `SHARPLIGHT_TEST_AUDIO_EMBED_MODEL` /
`SHARPLIGHT_TEST_SEPARATION_MODEL`.

Measured on fedora-blackwell (Ryzen 9 9950X, CPU device, 2026-12-07, Python 3.14 and 3.9): the 39 tests take 3 s with a warm kernel
store (SmolLM2-135M Q8_0 chat / embedding / reranking, whisper-tiny Q8_0 transcribing jfk.wav, pocket-tts speaking a sentence that
whisper transcribes back).
