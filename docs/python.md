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
| `Model.chat` (messages as strings or OpenAI-shaped dicts with text / image / audio parts, tools, JSON schema, stop strings, penalties, logit bias, thinking, `on_text`, `on_audio`), `Model.stream` (an iterator of text pieces), `Model.warm_up` | `sharplight_model_chat`, `_warm_up` |
| `Model.transcribe` (a WAV path, `Audio`, numpy / `array('f')` / list samples) | `sharplight_model_transcribe` |
| `Model.embed`, `rerank`, `classify_text`, `synthesize_speech` | `sharplight_model_embed`, `_rerank`, `_classify_text`, `_synthesize_speech` |
| `Cancellation` | `sharplight_cancellation_*` |
| `read_wav` / `write_wav` | (Python only: PCM 8 / 16 / 24 / 32-bit and float WAV) |

Not bound yet (the C API has them): live transcription, speech conversations, video chat parts, the vision tasks, image / video / 3D
generation, the audio tasks, multi-vector / sparse embeddings, zero-shot / token classification, entities, span scoring, decisions and
time series.

## Design

- **One layout module.** `sharplight/_native.py` mirrors the header's structs (ABI 2) and declares the functions; nothing else knows the
  C layout. `tests/test_layout.py` compiles a C program against `sharplight.h` and compares every struct's size and field offsets with the
  ctypes classes, so a header change that is not mirrored fails the tests (also on Windows and macOS in CI). Results with stride arrays
  are walked by their `*_size` (`_native.at`), fields added later are read only below `struct_size` (`_engine._has`).
- **Copied results.** Every C result is copied into frozen dataclasses (`_types.py`) and released with `sharplight_free` at once; large
  float arrays become `array('f')` (buffer protocol: `numpy.asarray` / `Embeddings.to_numpy()` / `Audio.to_numpy()` without a copy).
  The output allocator (`sharplight_output_allocator`) is not used yet: one copy per result.
- **GIL.** ctypes releases the GIL during every foreign call, so requests from several Python threads run at once (`slots`) and
  `Model.stream` runs the request on a worker thread that feeds a queue.
- **Callbacks.** Log, progress, text and audio callbacks come on the engine's threads (ctypes takes the GIL). A callback must not unwind
  into the library: `_Guard` keeps the first exception, cancels the call (its own `Cancellation`, or the one passed in) and raises it after
  the call returned. The log callback stays alive until the engine is destroyed (`weakref.finalize`, which also runs at interpreter
  exit, so no callback reaches a finalizing interpreter).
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

Measured on fedora-blackwell (Ryzen 9 9950X, CPU device, 2026-12-07, Python 3.14 and 3.9): the 39 tests take 3 s with a warm kernel
store (SmolLM2-135M Q8_0 chat / embedding / reranking, whisper-tiny Q8_0 transcribing jfk.wav, pocket-tts speaking a sentence that
whisper transcribes back).
